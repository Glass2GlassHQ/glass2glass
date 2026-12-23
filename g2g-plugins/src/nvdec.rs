// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Native NVDEC H.264 decode element (`nvdec` feature): the decode half of the
//! gst-`nvcodec`-style pair, the counterpart to the native [`crate::nvenc::NvEnc`]
//! encoder. It promotes NVIDIA hardware decode from a `FfmpegVideoDec` backend
//! flag (`Backend::NvdecCuda`, which reaches NVDEC *through* libavcodec's cuvid
//! hwaccel) to a first-class element that drives the NVIDIA Video Codec SDK's
//! NVCUVID API directly, so the decode path no longer depends on libavcodec.
//!
//! `Caps::CompressedVideo{H264}` (Annex-B) in, `Caps::RawVideo{Nv12}` out in CUDA
//! device memory (`MemoryDomain::Cuda`), the zero-copy hwframe domain a downstream
//! `CudaToWgpu` / `CudaGlSink` / `NvEnc` consumes with no PCIe download. With
//! `NvDec -> ... -> NvEnc` both native, the whole H.264 transcode loop stays on
//! the GPU and out of libavcodec.
//!
//! NVCUVID is callback-driven: a *parser* (`cuvidCreateVideoParser`) is fed the
//! elementary stream and synchronously invokes three callbacks from inside
//! `cuvidParseVideoData`, a sequence callback (creates the decoder once the SPS is
//! parsed), a decode callback (`cuvidDecodePicture`), and a display callback
//! (a picture is ready in display order). Because the display callback cannot
//! `await`, it maps the surface (`cuvidMapVideoFrame64`) and pushes a ready frame
//! onto a queue; `process` drains the queue and emits downstream after the parse
//! call returns. The callbacks reach element state through a `*mut DecoderState`
//! passed as the parser's user-data; that pointer targets a heap `Box` so it
//! stays valid even as the runner moves the element between worker threads.
//!
//! Bindings are hand-rolled FFI linking `libnvcuvid` + `libcuda` directly (no
//! `cudarc`), matching [`crate::nvenc`] and the `cuda` module. NVCUVID exports
//! real symbols (unlike NVENC's `CreateInstance` dispatch table), so the calls
//! are plain `extern "C"`. The version-free structs are transcribed `#[repr(C)]`
//! with compile-time size assertions checked against the installed `cuviddec.h` /
//! `nvcuvid.h` (field offsets verified with `offsetof`); the per-picture
//! `CUVIDPICPARAMS` is opaque (the parser fills it and we pass the pointer
//! straight to `cuvidDecodePicture`).
//!
//! Each mapped output frame carries a [`CudaKeepAlive`] that `cuvidUnmapVideoFrame64`s
//! on drop, and an `Arc` to the decoder so the decoder outlives any frame still in
//! flight. The CUDA context and the NVCUVID context lock are a separate `Arc`
//! ([`CuvidContext`]) shared by every decoder the element builds, so a mid-stream
//! rebuild cannot tear them out from under an older decoder's frames.
//!
//! A mid-stream format change re-enters the sequence callback: a new coded size
//! that still fits the live decoder's ceiling (and keeps its surface format) is
//! applied in place with `cuvidReconfigureDecoder`, anything else (a bigger
//! picture, a bit-depth change) builds a fresh decoder. Either way the next
//! emitted frame carries a new `CapsChanged`.
//!
//! Bit depth follows the stream: 8-bit decodes to NV12, 9- and 10-bit to NVDEC's
//! `P016` surface, announced as [`RawVideoFormat::P010`] (16-bit samples, value in
//! the top bits). Deeper samples, or luma and chroma at different depths, are refused.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use core::sync::atomic::{AtomicU32, Ordering};

use crate::annexb::LatestParameterSets;
use crate::decoderinputs::DecoderInputs;
use crate::inputstamp::InputStamp;
use crate::vp9parse::{frame_header, superframe_frames, Vp9FrameKind};
use g2g_core::g2g_error;
use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::{CudaKeepAlive, DomainSet, GpuDevice, MemoryDomainKind, OwnedCudaBuffer};
use g2g_core::{
    AllocationParams, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim,
    ElementMetadata, G2gError, HardwareError, Interlace, MemoryDomain, OutputSink, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Rate,
    RawVideoFormat, VideoCodec,
};

/// Number of decode surfaces the parser cycles through. Also the cap on the
/// decoder's surface pool; the sequence callback clamps the stream's minimum into
/// this. Bigger = more reorder / in-flight headroom at a memory cost.
const NUM_DECODE_SURFACES: u32 = 20;
/// Default max output surfaces mapped at once, i.e. how many decoded frames the
/// rest of the pipeline may hold before a map fails the decode outright. A
/// display chain holds several at a time (the link queues plus the frame on
/// screen), so the default leaves headroom above that.
const DEFAULT_NUM_OUTPUT_SURFACES: u32 = 20;
/// Upper bound the `num-output-surfaces` property accepts, as gst-nvcodec's.
const NUM_OUTPUT_SURFACES_LIMIT: u32 = 64;
// an RTX 3060 decodes 1080p H.264 at the same 590 fps with 0, 1, 2 and 4
const DEFAULT_MAX_DISPLAY_DELAY: u32 = 0;
/// Upper bound the `max-display-delay` property accepts, as gst-nvcodec's.
const MAX_DISPLAY_DELAY_LIMIT: u32 = 16;

/// Native NVDEC H.264 decoder. Annex-B in, CUDA NV12 out. See the module docs.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::nvdec::NvDec;
///
/// let dec = NvDec::new().with_max_display_delay(2);
/// ```
pub struct NvDec {
    width: u32,
    height: u32,
    framerate: Rate,
    /// Our CUDA context (created at configure), shared into every output frame's
    /// keep-alive so unmap can run in it.
    context: u64,
    /// `CUvideoparser`; created at configure, destroyed on drop.
    parser: *mut core::ffi::c_void,
    /// Callback shuttle on the heap so its address is stable as the runner moves
    /// the element; the parser holds a raw pointer to it as user-data.
    state: Box<DecoderState>,
    input_stamps: DecoderInputs,
    emitted: u64,
    // the last access unit ended with an H.265 end of sequence NAL unit
    after_end_of_sequence: bool,
    vp9_outputs: PacketOutputs<ReadyFrame>,
    vp9_coded_size: Option<(u32, u32)>,
    vp9_awaiting_keyframe: bool,
    parameter_sets: LatestParameterSets,
    // NVDEC's parser forgets the parameter sets when a flush drains it
    resend_parameter_sets: bool,
    /// Caps of the last frame emitted; a decoded frame whose format / geometry
    /// differs (a mid-stream resolution or bit-depth change) re-announces.
    last_caps: Option<Caps>,
    // of the last picture that codes fields, so a deinterlacer keeps its window through the others
    latched_interlace: Interlace,
    /// Latest input caps, refined mid-stream with the parser's VUI colorimetry.
    input_caps: Option<Caps>,
    /// Frames the parser holds back before displaying (`CUVIDPARSERPARAMS::
    /// ulMaxDisplayDelay`), on top of the ones a B-frame stream reorders. Applied
    /// when the parser opens at configure.
    max_display_delay: u32,
    /// Decoded frames that may be mapped at once (`CUVIDDECODECREATEINFO::
    /// ulNumOutputSurfaces`). Every frame still held downstream occupies one, so
    /// a chain that queues more than this decodes until the pool is empty and
    /// then fails. Applied when the decoder is created.
    num_output_surfaces: u32,
    /// CUDA device this decoder opens its context on, carried onto every emitted
    /// frame so a consumer knows which GPU the surface lives on. Read at
    /// configure, when the context is created.
    cuda_device_id: i32,
    configured: bool,
    /// The memory domain the negotiation settled this decoder's output on.
    /// `Cuda` keeps frames device-resident (zero-copy, the default); `System`
    /// downloads each decoded surface to host memory before emitting. Chosen in
    /// `configure_allocation` by reconciling the downstream proposal against
    /// [`Self::OUTPUT_DOMAINS`].
    out_domain: MemoryDomainKind,
    to_host: crate::cuda::CudaToHostCopier,
}

/// State the parser callbacks read and write (decoder handle, geometry, the ready
/// queue, the first error). Lives in a `Box` owned by [`NvDec`]; the parser is
/// given a raw pointer to it.
struct DecoderState {
    /// CUDA context + NVCUVID context lock, shared by every decoder this element
    /// builds (see [`CuvidContext`]). `None` until `open`.
    cuda: Option<Arc<CuvidContext>>,
    /// The `cudaVideoCodec` the parser / decoder were created for (H.264, HEVC or
    /// AV1), from the negotiated input caps.
    codec_cuvid: i32,
    /// `CUvideodecoder`, created in the sequence callback. Raw copy for the decode
    /// / display callbacks; ownership / destruction is the `Arc`'s.
    decoder: *mut core::ffi::c_void,
    /// Shared decoder owner; cloned into each frame keep-alive so the decoder
    /// outlives frames still referenced downstream.
    decoder_owner: Option<Arc<CuvidDecoder>>,
    /// Coded dimensions the live decoder was created for: its reconfigure
    /// ceiling, a bigger picture needs a fresh decoder.
    max_width: u32,
    max_height: u32,
    /// Coded dimensions the decoder is currently set to (moves with each
    /// reconfigure, unlike the ceiling above).
    coded_width: u32,
    coded_height: u32,
    /// Surface geometry NVDEC decodes into, the display size rounded up to even.
    /// Chroma offset uses `target_height`.
    target_width: u32,
    target_height: u32,
    /// Output frame size: the stream's display size, odd sizes included.
    display_width: u32,
    display_height: u32,
    /// Decode-surface count the live decoder was created with; a reconfigure must
    /// stay within it, and the sequence callback keeps reporting it to the parser.
    num_decode_surfaces: u32,
    /// Output-surface count to create the decoder with, copied from the element
    /// when the parser opens (the sequence callback has only this state).
    num_output_surfaces: u32,
    /// Decoders built so far: 1 for a stream whose format changes stayed within
    /// what `cuvidReconfigureDecoder` can apply in place.
    decoders_created: u32,
    /// The live decoder's `cudaVideoSurfaceFormat` and the caps format it maps to
    /// (NV12 for 8-bit, P010 for 9- and 10-bit).
    surface_format: i32,
    out_format: RawVideoFormat,
    /// Frames mapped and ready to emit (drained by `process` after each parse).
    ready: Vec<ReadyFrame>,
    // for VP9, the picture in each reference slot, which NVDEC's parser never shows again
    vp9_slots: [Option<i32>; VP9_REFERENCE_SLOTS],
    // for VP9, the frames of the packet being parsed, in decode order
    vp9_decodes: VecDeque<Vp9Decode>,
    // the live mapping of each decoded picture, which NVDEC refuses to map twice
    mappings: BTreeMap<i32, PictureMapping>,
    /// First error raised inside a callback, surfaced after the parse returns.
    error: Option<G2gError>,
    // cuvidGetDecoderCaps results, one per codec, chroma format and bit depth queried
    decoder_caps: Vec<ffi::DecodeCaps>,
}

/// A decoded, mapped surface ready to hand downstream, with the pixel format the
/// decoder produced it in (the frame's own geometry lives in `buffer`).
struct ReadyFrame {
    buffer: OwnedCudaBuffer,
    pts_ns: u64,
    format: RawVideoFormat,
    interlace: Interlace,
}

const VP9_REFERENCE_SLOTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Vp9Decode {
    refresh_slots: u8,
    // intra coded and refreshing every slot, so no earlier frame is needed from here on
    replaces_every_reference: bool,
}

// what one VP9 packet shows, read from its frame headers before NVDEC parses it
#[derive(Debug, Default, PartialEq, Eq)]
struct Vp9PacketPlan {
    decodes: VecDeque<Vp9Decode>,
    displays: u32,
    // the packet's last shown frame repeats the one in this reference slot
    existing_slot: Option<u8>,
}

fn vp9_packet_plan(frames: &[&[u8]]) -> Result<Vp9PacketPlan, G2gError> {
    let mut plan = Vp9PacketPlan::default();
    for frame in frames {
        let Some(header) = frame_header(frame) else {
            g2g_error!(
                Target::category(short_type_name::<NvDec>()),
                "cannot read a VP9 frame header, so the frame to output is unknown"
            );
            return Err(G2gError::CapsMismatch);
        };
        match header.kind {
            Vp9FrameKind::ShowExisting { slot } => plan.existing_slot = Some(slot),
            Vp9FrameKind::Decoded {
                shown,
                intra,
                refresh_slots,
                ..
            } => {
                plan.decodes.push_back(Vp9Decode {
                    refresh_slots,
                    replaces_every_reference: intra && refresh_slots == u8::MAX,
                });
                if shown {
                    plan.displays += 1;
                    plan.existing_slot = None;
                }
            }
        }
    }
    Ok(plan)
}

// libvpx outputs one frame per VP9 packet, the last one it shows, at the packet's pts
#[derive(Debug)]
struct PacketOutput<T> {
    pts_ns: u64,
    displays_left: u32,
    // false when the packet ends by repeating a reference frame, which replaces its displays
    keeps_displays: bool,
    frame: Option<T>,
}

#[derive(Debug)]
struct PacketOutputs<T> {
    pending: VecDeque<PacketOutput<T>>,
}

impl<T> Default for PacketOutputs<T> {
    fn default() -> Self {
        Self {
            pending: VecDeque::new(),
        }
    }
}

impl<T> PacketOutputs<T> {
    // `existing` is the repeated reference frame when the packet ends with one
    fn packet(&mut self, pts_ns: u64, displays: u32, existing: Option<T>) {
        self.pending.push_back(PacketOutput {
            pts_ns,
            displays_left: displays,
            keeps_displays: existing.is_none(),
            frame: existing,
        });
    }

    // takes the decoder's displayed frames in display order
    fn displayed(&mut self, frame: T) -> Result<(), G2gError> {
        let Some(output) = self
            .pending
            .iter_mut()
            .find(|output| output.displays_left > 0)
        else {
            g2g_error!(
                Target::category(short_type_name::<NvDec>()),
                "NVDEC displayed a VP9 frame that no packet shows"
            );
            return Err(hw());
        };
        output.displays_left -= 1;
        if output.keeps_displays {
            output.frame = Some(frame);
        }
        Ok(())
    }

    // the outputs of the leading packets whose frames have all been displayed
    fn completed(&mut self) -> Vec<(u64, T)> {
        let mut done = Vec::new();
        while self
            .pending
            .front()
            .is_some_and(|output| output.displays_left == 0)
        {
            let output = self.pending.pop_front().expect("front checked above");
            if let Some(frame) = output.frame {
                done.push((output.pts_ns, frame));
            }
        }
        done
    }
}

// SAFETY: `NvDec` holds raw NVCUVID/CUDA handles and a `Box<DecoderState>` with
// raw pointers. The runner moves the element between worker tasks but drives it
// through `&mut self` only (never concurrently), so the handles are owned and
// moved, never aliased, the same contract as `FfmpegVideoDec` / `NvEnc`.
unsafe impl Send for NvDec {}

impl core::fmt::Debug for NvDec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NvDec")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("open", &!self.parser.is_null())
            .field("emitted", &self.emitted)
            .field("configured", &self.configured)
            .finish()
    }
}

impl Default for NvDec {
    fn default() -> Self {
        Self::new()
    }
}

impl NvDec {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            framerate: Rate::Any,
            context: 0,
            parser: core::ptr::null_mut(),
            state: Box::new(DecoderState {
                cuda: None,
                codec_cuvid: ffi::CUDA_VIDEO_CODEC_H264,
                decoder: core::ptr::null_mut(),
                decoder_owner: None,
                max_width: 0,
                max_height: 0,
                coded_width: 0,
                coded_height: 0,
                target_width: 0,
                target_height: 0,
                display_width: 0,
                display_height: 0,
                num_decode_surfaces: 0,
                num_output_surfaces: DEFAULT_NUM_OUTPUT_SURFACES,
                decoders_created: 0,
                surface_format: ffi::CUDA_VIDEO_SURFACE_FORMAT_NV12,
                out_format: RawVideoFormat::Nv12,
                ready: Vec::new(),
                vp9_slots: [None; VP9_REFERENCE_SLOTS],
                vp9_decodes: VecDeque::new(),
                mappings: BTreeMap::new(),
                error: None,
                decoder_caps: Vec::new(),
            }),
            input_stamps: DecoderInputs::default(),
            emitted: 0,
            after_end_of_sequence: false,
            vp9_outputs: PacketOutputs::default(),
            vp9_coded_size: None,
            vp9_awaiting_keyframe: false,
            parameter_sets: LatestParameterSets::default(),
            resend_parameter_sets: false,
            last_caps: None,
            latched_interlace: Interlace::Any,
            input_caps: None,
            max_display_delay: DEFAULT_MAX_DISPLAY_DELAY,
            num_output_surfaces: DEFAULT_NUM_OUTPUT_SURFACES,
            cuda_device_id: crate::cudadeviceid::DEFAULT_CUDA_DEVICE_ID,
            configured: false,
            out_domain: MemoryDomainKind::Cuda,
            to_host: crate::cuda::CudaToHostCopier::default(),
        }
    }

    /// Decode on CUDA device `ordinal` instead of device 0, on a host with more
    /// than one NVIDIA GPU. Also the `cuda-device-id` property; read when the
    /// context opens at configure, and the ordinal every emitted frame carries.
    /// An ordinal the driver does not have fails the configure.
    pub fn with_cuda_device_id(mut self, ordinal: i32) -> Self {
        self.cuda_device_id = ordinal;
        self
    }

    fn device_ordinal(&self) -> i32 {
        match self.cuda_device_id {
            PLACEABLE_CUDA_DEVICE_ID => crate::cudadeviceid::DEFAULT_CUDA_DEVICE_ID,
            ordinal => ordinal,
        }
    }

    /// Frames the parser holds back before displaying (0..=16, default 0), each
    /// one a picture of latency. B-frames come out in display order at any value.
    /// Also the `max-display-delay` property, applied when the parser opens at
    /// configure.
    pub fn with_max_display_delay(mut self, frames: u32) -> Self {
        self.max_display_delay = frames.min(MAX_DISPLAY_DELAY_LIMIT);
        self
    }

    /// Decoded frames that may be held downstream at once (1..=64, default 20).
    /// Also the `num-output-surfaces` property. A chain that holds more frames
    /// than this fails the decode once the pool empties, so raise it for a deep
    /// one; each surface costs a full frame of device memory.
    pub fn with_num_output_surfaces(mut self, surfaces: u32) -> Self {
        self.num_output_surfaces = surfaces.clamp(1, NUM_OUTPUT_SURFACES_LIMIT);
        self
    }

    /// Domains this decoder can emit: `Cuda` (device-resident, zero-copy)
    /// or `System` (downloaded). The producer-capability half of the
    /// two-sided allocation-domain negotiation.
    const OUTPUT_DOMAINS: DomainSet =
        DomainSet::only(MemoryDomainKind::Cuda).with(MemoryDomainKind::System);

    /// Frames decoded and emitted so far.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// NVDEC decoders built for this stream: one, unless a mid-stream format
    /// change went beyond what an in-place reconfigure can apply.
    pub fn decoders_created(&self) -> u32 {
        self.state.decoders_created
    }

    /// Accepted input codecs. AV1 needs an Ampere+ NVDEC; an older GPU fails
    /// decoder creation at the first sequence rather than at negotiation.
    fn input_codecs() -> [VideoCodec; 4] {
        [
            VideoCodec::H264,
            VideoCodec::H265,
            VideoCodec::Vp9,
            VideoCodec::Av1,
        ]
    }

    /// Open-geometry input caps, one alternative per accepted codec.
    fn input_caps_set() -> CapsSet {
        CapsSet::from_alternatives(
            Self::input_codecs()
                .into_iter()
                .map(|codec| Caps::CompressedVideo {
                    codec,
                    width: Dim::Any,
                    height: Dim::Any,
                    framerate: Rate::Any,
                    colorimetry: g2g_core::Colorimetry::UNKNOWN,
                    pixel_aspect: g2g_core::PixelAspect::Any,
                    alignment: g2g_core::BitstreamAlignment::Unspecified,
                })
                .collect(),
        )
    }

    fn query_hardware_input_caps() -> Result<CapsSet, G2gError> {
        require_driver()?;
        // SAFETY: standard CUDA driver bring-up, each result checked before use.
        let context = unsafe {
            crate::cuda_driver_ffi::init_driver()?;
            let mut device = 0i32;
            cuchk(ffi::cu_device_get(
                &mut device,
                crate::cudadeviceid::DEFAULT_CUDA_DEVICE_ID,
            ))?;
            let mut context: *mut core::ffi::c_void = core::ptr::null_mut();
            cuchk(ffi::cu_ctx_create(&mut context, 0, device))?;
            context
        };
        let alternatives = Self::input_codecs()
            .into_iter()
            .filter_map(|codec| Self::query_codec_input_caps(codec).transpose())
            .collect::<Result<Vec<Caps>, G2gError>>();
        // SAFETY: `context` was created above and nothing else holds it.
        unsafe {
            let _ = ffi::cu_ctx_destroy(context);
        }
        Ok(CapsSet::from_alternatives(alternatives?))
    }

    // needs a current CUDA context
    fn query_codec_input_caps(codec: VideoCodec) -> Result<Option<Caps>, G2gError> {
        let Some(codec_type) = Self::cuvid_codec(codec) else {
            return Ok(None);
        };
        let decode_caps = query_decoder_caps(codec_type, ffi::CUDA_VIDEO_CHROMA_FORMAT_420, 0)?;
        if decode_caps.is_supported == 0 {
            return Ok(None);
        }
        Ok(Some(Caps::CompressedVideo {
            codec,
            width: Dim::Range {
                min: decode_caps.min_width as u32,
                max: decode_caps.max_width,
            },
            height: Dim::Range {
                min: decode_caps.min_height as u32,
                max: decode_caps.max_height,
            },
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }))
    }

    pub(crate) fn accepts_input(input: &Caps) -> bool {
        static HARDWARE_INPUT_CAPS: std::sync::OnceLock<Option<CapsSet>> =
            std::sync::OnceLock::new();
        let Some(hardware_input_caps) =
            HARDWARE_INPUT_CAPS.get_or_init(|| Self::query_hardware_input_caps().ok())
        else {
            return false;
        };
        hardware_input_caps
            .alternatives()
            .iter()
            .any(|alternative| input.intersect(alternative).is_ok())
    }

    /// The `cudaVideoCodec` value for a supported input codec.
    fn cuvid_codec(codec: VideoCodec) -> Option<i32> {
        match codec {
            VideoCodec::H264 => Some(ffi::CUDA_VIDEO_CODEC_H264),
            VideoCodec::H265 => Some(ffi::CUDA_VIDEO_CODEC_HEVC),
            VideoCodec::Vp9 => Some(ffi::CUDA_VIDEO_CODEC_VP9),
            VideoCodec::Av1 => Some(ffi::CUDA_VIDEO_CODEC_AV1),
            _ => None,
        }
    }

    /// The output caps for one decoded frame's format and geometry.
    fn frame_caps(&self, format: RawVideoFormat, w: u32, h: u32) -> Caps {
        // The bitstream's colour description rides through decode unchanged
        // (Unknown when the input caps carry none, never a guess here).
        let (colorimetry, pixel_aspect) = match &self.input_caps {
            Some(Caps::CompressedVideo {
                colorimetry,
                pixel_aspect,
                ..
            }) => (*colorimetry, *pixel_aspect),
            _ => (g2g_core::Colorimetry::UNKNOWN, g2g_core::PixelAspect::Any),
        };
        Caps::RawVideo {
            format,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: self.framerate.clone(),
            interlace: self.latched_interlace,
            colorimetry,
            pixel_aspect,
        }
    }

    /// Bring up the CUDA context, the context lock, and the NVCUVID parser. The
    /// decoder is created lazily in the sequence callback (it needs the parsed SPS
    /// geometry). Fails loud if NVDEC / the driver is unavailable.
    fn open(&mut self) -> Result<(), G2gError> {
        require_driver()?;
        // SAFETY: standard CUDA driver bring-up; each result is checked and we
        // bail before using a handle on failure.
        let context = unsafe {
            crate::cuda_driver_ffi::init_driver()?;
            let mut dev = 0i32;
            let rc = ffi::cu_device_get(&mut dev, self.device_ordinal());
            if rc != 0 {
                g2g_error!(
                    Target::category(short_type_name::<NvDec>()),
                    "no CUDA device {} (cuDeviceGet returned {}): set cuda-device-id to an ordinal this host has",
                    self.device_ordinal(),
                    cuda_error_name(rc)
                );
                return Err(G2gError::Hardware(HardwareError::Cuda(rc)));
            }
            let mut ctx: *mut core::ffi::c_void = core::ptr::null_mut();
            cuda_check("cuCtxCreate", ffi::cu_ctx_create(&mut ctx, 0, dev))?;
            if ctx.is_null() {
                return Err(hw());
            }
            ctx as u64
        };
        self.context = context;

        let _ctx = ContextGuard::push(context)?;
        // SAFETY: valid context; on success `ctx_lock` receives the lock handle.
        let ctx_lock = unsafe {
            let mut lock: *mut core::ffi::c_void = core::ptr::null_mut();
            cuda_check(
                "cuvidCtxLockCreate",
                ffi::cuvid_ctx_lock_create(&mut lock, context as *mut core::ffi::c_void),
            )?;
            lock
        };
        self.state.cuda = Some(Arc::new(CuvidContext {
            ctx_lock,
            context,
            device_ordinal: self.device_ordinal(),
        }));

        self.state.num_output_surfaces = self.num_output_surfaces;

        // Create the parser, pointing it at the heap `DecoderState` as user-data.
        let user = self.state.as_mut() as *mut DecoderState as *mut core::ffi::c_void;
        // SAFETY: the NVCUVID param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then fill.
        let mut params: ffi::ParserParams = unsafe { core::mem::zeroed() };
        params.codec_type = self.state.codec_cuvid;
        params.max_num_decode_surfaces = NUM_DECODE_SURFACES;
        params.max_display_delay = self.max_display_delay;
        params.user_data = user;
        params.pfn_sequence_callback = Some(handle_sequence);
        params.pfn_decode_picture = Some(handle_decode);
        params.pfn_display_picture = Some(handle_display);
        let mut parser: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: `params` is fully initialized; on success `parser` receives a
        // valid handle that retains the `user` pointer (stable: it is the boxed
        // state, which does not move when `self` moves).
        cuda_check("cuvidCreateVideoParser", unsafe {
            ffi::cuvid_create_video_parser(&mut parser, &mut params)
        })?;
        self.parser = parser;
        Ok(())
    }

    fn restore_parameter_sets(&mut self, access_unit: &[u8]) -> Option<Vec<u8>> {
        let codec = match self.state.codec_cuvid {
            ffi::CUDA_VIDEO_CODEC_H264 => VideoCodec::H264,
            ffi::CUDA_VIDEO_CODEC_HEVC => VideoCodec::H265,
            _ => return None,
        };
        let carries_parameter_sets = self.parameter_sets.refresh(codec, access_unit);
        let resend = core::mem::replace(&mut self.resend_parameter_sets, false);
        (resend && !carries_parameter_sets).then(|| self.parameter_sets.prepend(codec, access_unit))
    }

    // a CRA after an end of sequence drops the pictures still waiting for output,
    // which NVDEC does only for a BLA with no_output_of_prior_pics_flag set
    fn h265_cra_as_bla(&mut self, access_unit: &[u8]) -> Option<Vec<u8>> {
        use crate::poc::{H265_NAL_BLA_W_LP, H265_NAL_CRA, H265_NAL_END_OF_SEQUENCE};
        const NAL_TYPE_BITS: u8 = 0x7E;
        const NO_OUTPUT_OF_PRIOR_PICS_FLAG: u8 = 0x40;
        if self.state.codec_cuvid != ffi::CUDA_VIDEO_CODEC_HEVC {
            return None;
        }
        let after_end_of_sequence = core::mem::replace(
            &mut self.after_end_of_sequence,
            crate::annexb::nal_units(access_unit)
                .any(|nal| crate::annexb::h265_nal_type(nal) == Some(H265_NAL_END_OF_SEQUENCE)),
        );
        if !after_end_of_sequence {
            return None;
        }
        let mut rewritten: Option<Vec<u8>> = None;
        let mut from = 0;
        while let Some((_, nal)) = crate::annexb::next_start_code(access_unit, from) {
            from = nal;
            let is_cra = crate::annexb::h265_nal_type(&access_unit[nal..]) == Some(H265_NAL_CRA);
            // the flag is the second bit after the 2-byte NAL header
            if !is_cra || access_unit.len() <= nal + 2 {
                continue;
            }
            let bytes = rewritten.get_or_insert_with(|| access_unit.to_vec());
            bytes[nal] = (bytes[nal] & !NAL_TYPE_BITS) | (H265_NAL_BLA_W_LP << 1);
            bytes[nal + 2] |= NO_OUTPUT_OF_PRIOR_PICS_FLAG;
        }
        rewritten
    }

    fn drop_vp9_frames_until_a_keyframe_after_a_size_change<'a>(
        &mut self,
        packet: &'a [u8],
    ) -> Vec<&'a [u8]> {
        // gst's nvvp9dec drops these too, NVDEC outputs broken frames after the size changes
        let mut admitted = superframe_frames(packet);
        admitted.retain(|frame| {
            let Some(header) = frame_header(frame) else {
                return true;
            };
            match header.kind {
                Vp9FrameKind::Decoded {
                    key_frame: true,
                    coded_size,
                    ..
                } => {
                    self.vp9_awaiting_keyframe = false;
                    self.vp9_coded_size = coded_size.or(self.vp9_coded_size);
                    true
                }
                Vp9FrameKind::Decoded { coded_size, .. } if !self.vp9_awaiting_keyframe => {
                    let changes_size = coded_size
                        .zip(self.vp9_coded_size)
                        .is_some_and(|(coded, current)| coded != current);
                    self.vp9_awaiting_keyframe = changes_size;
                    !changes_size
                }
                _ => !self.vp9_awaiting_keyframe,
            }
        });
        admitted
    }

    // NVDEC's parser shows every shown frame of a superframe, never repeats a
    // show_existing_frame, and stamps frames after a hidden one with the wrong pts
    fn vp9_parse(
        &mut self,
        frames: &[&[u8]],
        pts_ns: u64,
        plan: Vp9PacketPlan,
    ) -> Result<Vec<ReadyFrame>, G2gError> {
        self.state.vp9_decodes = plan.decodes;
        // NVDEC rejects some superframes parsed whole, such as two hidden frames then a show_existing_frame
        let displayed = frames.iter().try_fold(Vec::new(), |mut displayed, frame| {
            displayed.extend(self.parse(frame, pts_ns, false)?);
            Ok::<_, G2gError>(displayed)
        });
        // frames NVDEC skipped, such as those before the first keyframe, refresh no slot
        self.state.vp9_decodes.clear();
        let displayed = displayed?;
        let existing = plan
            .existing_slot
            .map(|slot| self.vp9_existing_frame(slot, pts_ns))
            .transpose()?;
        self.vp9_outputs.packet(pts_ns, plan.displays, existing);
        self.vp9_ordered(displayed)
    }

    fn vp9_existing_frame(&mut self, slot: u8, pts_ns: u64) -> Result<ReadyFrame, G2gError> {
        let Some(picture_index) = self.state.vp9_slots[usize::from(slot)] else {
            g2g_error!(
                Target::category(short_type_name::<NvDec>()),
                "a VP9 show_existing_frame repeats reference slot {slot}, which holds no frame"
            );
            return Err(G2gError::CapsMismatch);
        };
        let _ctx = ContextGuard::push(self.context)?;
        // SAFETY: the NVCUVID param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then fill.
        let mut proc: ffi::ProcParams = unsafe { core::mem::zeroed() };
        proc.progressive_frame = 1;
        map_picture(&mut self.state, picture_index, &mut proc, pts_ns)
    }

    fn vp9_ordered(&mut self, displayed: Vec<ReadyFrame>) -> Result<Vec<ReadyFrame>, G2gError> {
        for frame in displayed {
            self.vp9_outputs.displayed(frame)?;
        }
        Ok(self
            .vp9_outputs
            .completed()
            .into_iter()
            .map(|(pts_ns, frame)| ReadyFrame { pts_ns, ..frame })
            .collect())
    }

    fn destroy_parser(&mut self) {
        if self.parser.is_null() {
            return;
        }
        // SAFETY: `parser` was created in `open` and is nulled here, so it is destroyed once.
        unsafe {
            let _ = ffi::cuvid_destroy_video_parser(self.parser);
        }
        self.parser = core::ptr::null_mut();
    }

    /// Feed one Annex-B access unit (or an EOS flush) to the parser, then drain
    /// whatever frames the display callback produced.
    fn parse(
        &mut self,
        payload: &[u8],
        pts_ns: u64,
        eos: bool,
    ) -> Result<Vec<ReadyFrame>, G2gError> {
        let _ctx = ContextGuard::push(self.context)?;
        // SAFETY: the NVCUVID param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then fill.
        let mut pkt: ffi::SourceDataPacket = unsafe { core::mem::zeroed() };
        if eos {
            pkt.flags = ffi::CUVID_PKT_ENDOFSTREAM;
        } else {
            // nvcuvid decodes a picture only once the next one starts unless the packet is marked as exactly one picture
            let one_picture = matches!(
                self.state.codec_cuvid,
                ffi::CUDA_VIDEO_CODEC_H264 | ffi::CUDA_VIDEO_CODEC_HEVC
            );
            pkt.flags = ffi::CUVID_PKT_TIMESTAMP;
            if one_picture {
                pkt.flags |= ffi::CUVID_PKT_ENDOFPICTURE;
            }
            pkt.payload_size =
                core::ffi::c_ulong::try_from(payload.len()).map_err(|_| G2gError::InputRefused)?;
            pkt.payload = payload.as_ptr();
            pkt.timestamp = pts_ns as i64;
        }
        // SAFETY: valid parser; `pkt` describes `payload` (or an empty EOS packet)
        // and is only read for the duration of the call. The callbacks run
        // synchronously here, with `self.context` current, and route through the
        // user-data pointer to `self.state`.
        let rc = unsafe { ffi::cuvid_parse_video_data(self.parser, &mut pkt) };
        // A callback error takes precedence over the parse return code.
        if let Some(e) = self.state.error.take() {
            return Err(e);
        }
        cuda_check("cuvidParseVideoData", rc)?;
        Ok(core::mem::take(&mut self.state.ready))
    }

    async fn emit(
        &mut self,
        frames: Vec<ReadyFrame>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if frames.is_empty() {
            return Ok(());
        }
        for f in frames {
            let input = self.input_stamps.take(f.pts_ns);
            if !input.segment_presents(f.pts_ns) {
                g2g_core::g2g_log!(
                    g2g_core::log::Target::category(g2g_core::AsyncElement::log_category(self)),
                    "dropping frame pts {} outside the segment",
                    g2g_core::log::ClockTime(f.pts_ns)
                );
                continue;
            }
            self.input_stamps.send_segments_before(&input, out).await?;
            if f.interlace.is_interleaved() {
                self.latched_interlace = f.interlace;
            }
            // Announce the frame's own format / geometry, so a mid-stream
            // resolution or bit-depth change re-announces before its first frame.
            let caps = self.frame_caps(f.format, f.buffer.width, f.buffer.height);
            if self.last_caps.as_ref() != Some(&caps) {
                // M16: decode-time caps must overlap the derived output at matching geometry.
                #[cfg(debug_assertions)]
                if let Some(input) = self.input_caps.as_ref() {
                    let geometry_matches = matches!(
                        input,
                        Caps::CompressedVideo { width, height, .. }
                            if *width == Dim::Fixed(f.buffer.width)
                                && *height == Dim::Fixed(f.buffer.height)
                    );
                    if geometry_matches {
                        let expected = derive_output_caps(input);
                        debug_assert!(
                            !expected.intersect(&CapsSet::one(caps.clone())).is_empty(),
                            "nvdec decode-time output {caps:?} inconsistent with derive_output_caps({input:?}) = {expected:?}"
                        );
                    }
                }
                out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                self.last_caps = Some(caps);
            }
            // M352: keep the surface on the GPU (zero-copy) unless negotiation
            // settled this decoder's output on System, in which case download it
            // device->host before emitting.
            let domain = if self.out_domain == MemoryDomainKind::System {
                MemoryDomain::System(self.to_host.download(f.buffer, f.format).await?)
            } else {
                MemoryDomain::Cuda(f.buffer)
            };
            let frame = g2g_core::frame::Frame {
                domain,
                timing: g2g_core::FrameTiming {
                    pts_ns: f.pts_ns,
                    dts_ns: f.pts_ns,
                    arrival_ns: input.arrival_ns,
                    ..Default::default()
                },
                sequence: self.emitted,
                meta: input.meta,
            };
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl Drop for NvDec {
    fn drop(&mut self) {
        // Destroy the parser first so no further callback can fire, then let the
        // boxed state drop (releasing the decoder / context `Arc`s; each is torn
        // down once the last frame referencing it is gone).
        self.destroy_parser();
    }
}

/// Owns the CUDA context and the NVCUVID context lock, destroying them (lock
/// first) when the last reference drops. Held by the element and by every
/// decoder it builds, so a mid-stream decoder rebuild leaves the older decoder's
/// context intact for as long as its frames live.
struct CuvidContext {
    ctx_lock: *mut core::ffi::c_void,
    context: u64,
    /// Ordinal of the device the context was created on, carried onto every
    /// frame's `OwnedCudaBuffer` so a consumer can name the device.
    device_ordinal: i32,
}

// SAFETY: the handles are owned and inert; see `CuvidDecoder` below for the
// shared-access contract they are used under.
unsafe impl Send for CuvidContext {}
// SAFETY: as for `Send` above.
unsafe impl Sync for CuvidContext {}

impl core::fmt::Debug for CuvidContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CuvidContext(<CUcontext>)")
    }
}

impl Drop for CuvidContext {
    fn drop(&mut self) {
        // SAFETY: both handles were created together in `open` and are destroyed
        // once, here, after every decoder built on them has been destroyed (each
        // holds an `Arc` to this). Best-effort; failures are unactionable.
        unsafe {
            if !self.ctx_lock.is_null() {
                let _ = ffi::cuvid_ctx_lock_destroy(self.ctx_lock);
            }
            if self.context != 0 {
                let _ = ffi::cu_ctx_destroy(self.context as *mut core::ffi::c_void);
            }
        }
    }
}

/// Owns one `CUvideodecoder` and pins the context it lives in, tearing the
/// decoder down when the last reference, the element itself or any frame
/// keep-alive still in flight, drops. Boxed as the [`CudaKeepAlive`] of every
/// emitted frame.
struct CuvidDecoder {
    decoder: *mut core::ffi::c_void,
    ctx: Arc<CuvidContext>,
    /// Output surfaces mapped right now. Only read to tell an exhausted pool
    /// apart from any other map failure, so the error can name the cause.
    mapped: AtomicU32,
}

// SAFETY: the handles are owned and inert. `Send` + `Sync` let an output frame
// cross worker threads and fan out through a tee (M213): NVCUVID serializes
// decoder access through the context lock, and unmap-on-drop is the only
// operation a shared keep-alive performs, so concurrent read-only sharing of the
// decoded surface is sound, the same contract as `FfmpegVideoDec`'s frame owner.
unsafe impl Send for CuvidDecoder {}
// SAFETY: as for `Send` above, concurrent read-only sharing of the decoded
// surface is sound (access serialized by the context lock).
unsafe impl Sync for CuvidDecoder {}

impl core::fmt::Debug for CuvidDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CuvidDecoder(<CUvideodecoder>)")
    }
}

impl Drop for CuvidDecoder {
    fn drop(&mut self) {
        // SAFETY: `decoder` is destroyed once, here, after every mapped frame has
        // been unmapped (frames hold an `Arc` to this, so this drop runs only once
        // none remain). The context outlives it via `ctx`. Best-effort.
        unsafe {
            if !self.decoder.is_null() {
                let _ = ffi::cuvid_destroy_decoder(self.decoder);
            }
        }
    }
}

/// Unmaps one NVDEC output surface on drop, releasing it to the decoder's pool.
/// Holds an `Arc` to the decoder so it (and the context unmap runs in) outlive
/// the frame.
struct CuvidMappedFrame {
    owner: Arc<CuvidDecoder>,
    dev_ptr: u64,
    ready: usize,
}

// SAFETY: see `CuvidDecoder`; this only unmaps (serialized by the context lock)
// and pins the decoder via the `Arc`.
unsafe impl Send for CuvidMappedFrame {}
// SAFETY: as for `Send` above; only unmaps (serialized) and pins the decoder.
unsafe impl Sync for CuvidMappedFrame {}

impl core::fmt::Debug for CuvidMappedFrame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CuvidMappedFrame")
    }
}

impl CudaKeepAlive for CuvidMappedFrame {
    fn ready_event(&self) -> Option<u64> {
        Some(self.ready as u64)
    }

    fn wait_until_ready(&self) -> Result<(), G2gError> {
        let _ctx = ContextGuard::push(self.owner.ctx.context)?;
        // SAFETY: the event lives as long as the frame, in the pushed context.
        cuda_check("cuEventSynchronize", unsafe {
            ffi::cu_event_synchronize(self.ready as ffi::CuEvent)
        })
    }
}

impl Drop for CuvidMappedFrame {
    fn drop(&mut self) {
        self.owner.mapped.fetch_sub(1, Ordering::Relaxed);
        // SAFETY: `dev_ptr` was returned by `cuvidMapVideoFrame64` on
        // `owner.decoder` and is unmapped once. Push the context first so the
        // unmap runs in it; best-effort.
        unsafe {
            let _ = ffi::cu_ctx_push_current(self.owner.ctx.context as *mut core::ffi::c_void);
            let _ = ffi::cuvid_unmap_video_frame(self.owner.decoder, self.dev_ptr);
            let _ = ffi::cu_event_destroy(self.ready as ffi::CuEvent);
            let mut popped = core::ptr::null_mut();
            let _ = ffi::cu_ctx_pop_current(&mut popped);
        }
    }
}

// --- Parser callbacks (called synchronously from inside cuvidParseVideoData) ---

/// Record the first callback error on the state and return the failure code the
/// callback ABI expects (0 = fail).
fn fail(state: &mut DecoderState, err: G2gError) -> i32 {
    if state.error.is_none() {
        state.error = Some(err);
    }
    0
}

// NVDEC returns wrong pictures without an error for these coding tools
fn check_coding_tools(codec_cuvid: i32, access_unit: &[u8]) -> Result<(), G2gError> {
    let mut nal_units = crate::annexb::nal_units(access_unit);
    let unsupported_tool = match codec_cuvid {
        ffi::CUDA_VIDEO_CODEC_H264 => nal_units.find_map(h264_unsupported_tool),
        ffi::CUDA_VIDEO_CODEC_HEVC => nal_units
            .any(h265_tiles_with_wavefront)
            .then_some("H.265 tiles together with wavefront parallel processing"),
        ffi::CUDA_VIDEO_CODEC_VP9 => superframe_frames(access_unit)
            .into_iter()
            .filter_map(frame_header)
            .any(|header| header.profile % 2 == 1)
            .then_some("VP9 profiles 1 and 3 (4:2:2, 4:4:0 and 4:4:4 chroma)"),
        _ => None,
    };
    if let Some(tool) = unsupported_tool {
        g2g_error!(
            Target::category(short_type_name::<NvDec>()),
            "cannot decode this stream: NVDEC does not support {tool}"
        );
        return Err(G2gError::CapsMismatch);
    }
    Ok(())
}

fn h264_unsupported_tool(nal: &[u8]) -> Option<&'static str> {
    if h264_switching_slice(nal) {
        return Some("H.264 SP and SI slices");
    }
    h264_slice_groups(nal).then_some("H.264 slice groups (FMO)")
}

fn h264_slice_groups(nal: &[u8]) -> bool {
    const PPS: u8 = 8;
    if crate::annexb::h264_nal_type(nal) != Some(PPS) {
        return false;
    }
    let mut pps = crate::annexb::BitReader::skipping_emulation_prevention(&nal[1..]);
    crate::poc::parse_h264_pps_poc_bits(&mut pps)
        .is_some_and(|(_, _, _, num_slice_groups_minus1)| num_slice_groups_minus1 > 0)
}

fn h264_switching_slice(nal: &[u8]) -> bool {
    const SP_SLICE: u32 = 3;
    const SI_SLICE: u32 = 4;
    if !matches!(crate::annexb::h264_nal_type(nal), Some(1 | 5)) {
        return false;
    }
    let mut header = crate::annexb::BitReader::skipping_emulation_prevention(&nal[1..]);
    let slice_type = header
        .read_ue()
        .and_then(|_first_mb_in_slice| header.read_ue());
    // slice_type 5 to 9 mean the same types as 0 to 4
    slice_type.is_some_and(|slice_type| matches!(slice_type % 5, SP_SLICE | SI_SLICE))
}

fn h265_tiles_with_wavefront(nal: &[u8]) -> bool {
    if crate::annexb::h265_nal_type(nal) != Some(crate::h265parse::PPS_NUT) {
        return false;
    }
    let Some(payload) = nal.get(2..) else {
        return false;
    };
    let rbsp = crate::annexb::strip_emulation_prevention(payload);
    crate::h265parse::parse_h265_pps_head(&rbsp).is_some_and(|(head, _)| {
        head.tiles_enabled_flag == 1 && head.entropy_coding_sync_enabled_flag == 1
    })
}

// 8-bit decodes to NV12, 9- and 10-bit to the 16-bit semi-planar surface g2g calls P010
fn decode_surface(
    luma_bit_depth_minus8: u8,
    chroma_bit_depth_minus8: u8,
) -> Result<(i32, RawVideoFormat), &'static str> {
    if luma_bit_depth_minus8 != chroma_bit_depth_minus8 {
        return Err("luma and chroma have different bit depths");
    }
    match luma_bit_depth_minus8 {
        0 => Ok((ffi::CUDA_VIDEO_SURFACE_FORMAT_NV12, RawVideoFormat::Nv12)),
        1 | 2 => Ok((ffi::CUDA_VIDEO_SURFACE_FORMAT_P016, RawVideoFormat::P010)),
        _ => Err("samples deeper than 10 bits do not fit in P010 output"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutputGeometry {
    display_width: u32,
    display_height: u32,
    target_width: u32,
    target_height: u32,
    area_left: i16,
    area_top: i16,
    area_right: i16,
    area_bottom: i16,
}

// NVDEC scales the display area to the even target, so an odd picture decodes one
// column or row wider and the output frame leaves that column or row out
fn output_geometry(f: &ffi::VideoFormat) -> OutputGeometry {
    let area = &f.display_area;
    let cropped = area.right > area.left && area.bottom > area.top;
    let (left, top, display_width, display_height) = if cropped {
        (
            area.left,
            area.top,
            (area.right - area.left) as u32,
            (area.bottom - area.top) as u32,
        )
    } else {
        (0, 0, f.coded_width, f.coded_height)
    };
    let target_width = (display_width + 1) & !1;
    let target_height = (display_height + 1) & !1;
    OutputGeometry {
        display_width,
        display_height,
        target_width,
        target_height,
        area_left: left as i16,
        area_top: top as i16,
        area_right: (left + target_width as i32) as i16,
        area_bottom: (top + target_height as i32) as i16,
    }
}

/// Sequence callback: the parser hands us the decoded stream format. Create the
/// decoder, or bring the live one to the new format (in place where NVDEC allows
/// it), and report the surface count back to the parser.
extern "C" fn handle_sequence(user: *mut core::ffi::c_void, fmt: *mut ffi::VideoFormat) -> i32 {
    // SAFETY: `user` is the boxed `DecoderState` pointer set in `open`; `fmt` is a
    // valid format struct for the duration of the callback.
    let state = unsafe { &mut *(user as *mut DecoderState) };
    // SAFETY: `fmt` is the valid format struct the parser passes for this callback.
    let f = unsafe { &*fmt };

    let num_surfaces = (f.min_num_decode_surfaces as u32).clamp(1, NUM_DECODE_SURFACES);
    let geometry = output_geometry(f);
    let (surface_format, out_format) =
        match decode_surface(f.bit_depth_luma_minus8, f.bit_depth_chroma_minus8) {
            Ok(formats) => formats,
            Err(reason) => {
                g2g_error!(
                    Target::category(short_type_name::<NvDec>()),
                    "cannot decode this stream: {reason}"
                );
                return fail(state, G2gError::CapsMismatch);
            }
        };
    let caps = match cached_decoder_caps(state, f.chroma_format, f.bit_depth_luma_minus8) {
        Ok(caps) => caps,
        Err(e) => return fail(state, e),
    };
    if let Some(reason) =
        decoder_limit_violation(&caps, surface_format, f.coded_width, f.coded_height)
    {
        g2g_error!(
            Target::category(short_type_name::<NvDec>()),
            "cannot decode this stream: {reason}"
        );
        return fail(state, G2gError::CapsMismatch);
    }

    if state.decoder_owner.is_some() {
        let fits = f.coded_width <= state.max_width
            && f.coded_height <= state.max_height
            && num_surfaces <= state.num_decode_surfaces
            && surface_format == state.surface_format;
        if fits {
            if state.coded_width == f.coded_width
                && state.coded_height == f.coded_height
                && state.target_width == geometry.target_width
                && state.target_height == geometry.target_height
                && state.display_width == geometry.display_width
                && state.display_height == geometry.display_height
            {
                // Same geometry and format: nothing to do.
                return state.num_decode_surfaces as i32;
            }
            // SAFETY: the NVCUVID param structs are plain old data (ints,
            // reserved arrays); all-zero is a valid initial state we then fill.
            let mut re: ffi::ReconfigureDecoderInfo = unsafe { core::mem::zeroed() };
            re.width = f.coded_width;
            re.height = f.coded_height;
            re.target_width = geometry.target_width;
            re.target_height = geometry.target_height;
            // Must stay at the count the decoder was created with.
            re.num_decode_surfaces = state.num_decode_surfaces;
            re.display_area_left = geometry.area_left;
            re.display_area_top = geometry.area_top;
            re.display_area_right = geometry.area_right;
            re.display_area_bottom = geometry.area_bottom;
            // SAFETY: valid decoder; `re` is fully initialized and only read for
            // the duration of the call.
            let rc = unsafe { ffi::cuvid_reconfigure_decoder(state.decoder, &mut re) };
            if let Err(e) = cuda_check("cuvidReconfigureDecoder", rc) {
                return fail(state, e);
            }
            state.coded_width = f.coded_width;
            state.coded_height = f.coded_height;
            state.target_width = geometry.target_width;
            state.target_height = geometry.target_height;
            state.display_width = geometry.display_width;
            state.display_height = geometry.display_height;
            return state.num_decode_surfaces as i32;
        }
        // Beyond what the live decoder can be reconfigured to (a bigger picture,
        // a deeper bit depth, more surfaces): build a fresh one. The old decoder
        // lives on in any frame still downstream and dies with the last of them.
        let replaces_every_reference = state
            .vp9_decodes
            .front()
            .is_some_and(|decode| decode.replaces_every_reference);
        if state.codec_cuvid == ffi::CUDA_VIDEO_CODEC_VP9 && !replaces_every_reference {
            g2g_error!(
                Target::category(short_type_name::<NvDec>()),
                "a {}x{} VP9 frame predicts from earlier frames but needs a bigger decoder than the {}x{} one holding them",
                f.coded_width,
                f.coded_height,
                state.max_width,
                state.max_height
            );
            return fail(state, G2gError::CapsMismatch);
        }
    }

    let Some(cuda) = state.cuda.clone() else {
        return fail(state, hw());
    };

    // SAFETY: the NVCUVID param structs are plain old data (ints, pointers,
    // reserved arrays); all-zero is a valid initial state we then fill.
    let mut info: ffi::DecodeCreateInfo = unsafe { core::mem::zeroed() };
    info.width = core::ffi::c_ulong::from(f.coded_width);
    info.height = core::ffi::c_ulong::from(f.coded_height);
    info.num_decode_surfaces = core::ffi::c_ulong::from(num_surfaces);
    info.codec_type = state.codec_cuvid;
    info.chroma_format = f.chroma_format;
    info.creation_flags = ffi::CUDA_VIDEO_CREATE_PREFER_CUVID;
    info.bit_depth_minus8 = core::ffi::c_ulong::from(f.bit_depth_luma_minus8);
    info.max_width = core::ffi::c_ulong::from(f.coded_width);
    info.max_height = core::ffi::c_ulong::from(f.coded_height);
    info.display_area_left = geometry.area_left;
    info.display_area_top = geometry.area_top;
    info.display_area_right = geometry.area_right;
    info.display_area_bottom = geometry.area_bottom;
    info.output_format = surface_format;
    info.deinterlace_mode = ffi::CUDA_VIDEO_DEINTERLACE_WEAVE;
    info.target_width = core::ffi::c_ulong::from(geometry.target_width);
    info.target_height = core::ffi::c_ulong::from(geometry.target_height);
    info.num_output_surfaces = core::ffi::c_ulong::from(state.num_output_surfaces);
    info.vid_lock = cuda.ctx_lock;

    let mut decoder: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: `info` is fully initialized; on success `decoder` is a valid handle.
    let rc = unsafe { ffi::cuvid_create_decoder(&mut decoder, &mut info) };
    if let Err(e) = cuda_check("cuvidCreateDecoder", rc) {
        return fail(state, e);
    }
    if decoder.is_null() {
        return fail(state, G2gError::Hardware(HardwareError::Cuda(rc)));
    }
    state.decoder = decoder;
    state.max_width = f.coded_width;
    state.max_height = f.coded_height;
    state.coded_width = f.coded_width;
    state.coded_height = f.coded_height;
    state.target_width = geometry.target_width;
    state.target_height = geometry.target_height;
    state.display_width = geometry.display_width;
    state.display_height = geometry.display_height;
    state.num_decode_surfaces = num_surfaces;
    state.decoders_created += 1;
    state.surface_format = surface_format;
    state.out_format = out_format;
    state.decoder_owner = Some(Arc::new(CuvidDecoder {
        decoder,
        ctx: cuda,
        mapped: AtomicU32::new(0),
    }));
    num_surfaces as i32
}

/// Decode callback: submit the parser-filled picture params to the hardware.
extern "C" fn handle_decode(user: *mut core::ffi::c_void, pic: *mut core::ffi::c_void) -> i32 {
    // SAFETY: `user` is the boxed state; `pic` is the parser's `CUVIDPICPARAMS`,
    // opaque to us and passed straight through to the decoder.
    let state = unsafe { &mut *(user as *mut DecoderState) };
    if state.decoder.is_null() {
        return fail(state, hw());
    }
    // SAFETY: valid decoder + parser-owned picture params.
    let rc = unsafe { ffi::cuvid_decode_picture(state.decoder, pic) };
    if let Err(e) = cuda_check("cuvidDecodePicture", rc) {
        return fail(state, e);
    }
    // SAFETY: `pic` is a `CUVIDPICPARAMS`, which starts with the ints
    // PicWidthInMbs, FrameHeightInMbs and CurrPicIdx.
    let picture_index = unsafe { *(pic as *const i32).add(2) };
    state.mappings.remove(&picture_index);
    if state.codec_cuvid == ffi::CUDA_VIDEO_CODEC_VP9 {
        if let Some(decode) = state.vp9_decodes.pop_front() {
            for (slot, picture) in state.vp9_slots.iter_mut().enumerate() {
                if decode.refresh_slots & (1 << slot) != 0 {
                    *picture = Some(picture_index);
                }
            }
        }
    }
    1
}

/// Display callback: a picture is ready in display order. Map it to a device
/// pointer, wrap it as an `OwnedCudaBuffer`, and queue it for `process` to emit.
extern "C" fn handle_display(user: *mut core::ffi::c_void, disp: *mut ffi::ParserDispInfo) -> i32 {
    // SAFETY: `user` is the boxed state; `disp` is valid for the callback.
    let state = unsafe { &mut *(user as *mut DecoderState) };
    // SAFETY: `disp` is the valid display-info struct the parser passes here.
    let d = unsafe { &*disp };
    // SAFETY: the NVCUVID param structs are plain old data (ints, pointers,
    // reserved arrays); all-zero is a valid initial state we then fill.
    let mut proc: ffi::ProcParams = unsafe { core::mem::zeroed() };
    proc.progressive_frame = d.progressive_frame;
    proc.top_field_first = d.top_field_first;
    proc.second_field = 0;
    proc.unpaired_field = (d.repeat_first_field < 0) as i32;
    match map_picture(state, d.picture_index, &mut proc, d.timestamp as u64) {
        Ok(frame) => {
            let interlace = if d.progressive_frame == 0 {
                crate::decoderinputs::woven_fields(d.top_field_first != 0)
            } else {
                Interlace::Any
            };
            state.ready.push(ReadyFrame { interlace, ..frame });
            1
        }
        Err(e) => fail(state, e),
    }
}

// maps a decoded picture for output, it stays mapped until the frame drops
fn map_picture(
    state: &mut DecoderState,
    picture_index: i32,
    proc: &mut ffi::ProcParams,
    pts_ns: u64,
) -> Result<ReadyFrame, G2gError> {
    let Some(owner) = state.decoder_owner.clone() else {
        return Err(hw());
    };
    // a VP9 frame shown again while its first output is still downstream
    let live = state
        .mappings
        .get(&picture_index)
        .and_then(|mapping| Some((mapping, mapping.frame.upgrade()?)))
        .filter(|(_, frame)| Arc::ptr_eq(&frame.owner, &owner));
    if let Some((mapping, frame)) = live {
        return Ok(mapping.ready_frame(frame, pts_ns));
    }
    let mut ready: ffi::CuEvent = core::ptr::null_mut();
    // SAFETY: `ready` is a valid out pointer and `process` pushed the decoder's context.
    cuda_check("cuEventCreate", unsafe {
        ffi::cu_event_create(&mut ready, ffi::CU_EVENT_DISABLE_TIMING)
    })?;
    let mut dev_ptr: u64 = 0;
    let mut pitch: u32 = 0;
    // SAFETY: valid decoder + a picture index the parser decoded into; on success
    // `dev_ptr` / `pitch` describe a mapped NV12 surface valid until unmap.
    let rc = unsafe {
        ffi::cuvid_map_video_frame(owner.decoder, picture_index, &mut dev_ptr, &mut pitch, proc)
    };
    if rc != 0 || dev_ptr == 0 {
        // SAFETY: nothing recorded or waits on the event.
        unsafe { ffi::cu_event_destroy(ready) };
        if owner.mapped.load(Ordering::Relaxed) >= state.num_output_surfaces {
            g2g_error!(
                Target::category(short_type_name::<NvDec>()),
                "the pipeline is holding all {} decoded frames NVDEC can map at once, so there is none left to decode into: raise num-output-surfaces (max {})",
                state.num_output_surfaces,
                NUM_OUTPUT_SURFACES_LIMIT
            );
        }
        cuda_check("cuvidMapVideoFrame64", rc)?;
        return Err(G2gError::Hardware(HardwareError::Cuda(rc)));
    }
    owner.mapped.fetch_add(1, Ordering::Relaxed);
    let frame = Arc::new(CuvidMappedFrame {
        owner,
        dev_ptr,
        ready: ready as usize,
    });
    // cuvidMapVideoFrame queues its post-processing on output_stream, the legacy default stream when it is null
    // SAFETY: the event belongs to the current context.
    cuda_check("cuEventRecord", unsafe {
        ffi::cu_event_record(ready, core::ptr::null_mut())
    })?;
    let mapping = PictureMapping {
        frame: Arc::downgrade(&frame),
        pitch,
        width: state.display_width,
        height: state.display_height,
        target_height: state.target_height,
        format: state.out_format,
    };
    let ready = mapping.ready_frame(frame, pts_ns);
    state.mappings.insert(picture_index, mapping);
    Ok(ready)
}

#[derive(Debug)]
struct PictureMapping {
    frame: Weak<CuvidMappedFrame>,
    pitch: u32,
    width: u32,
    height: u32,
    target_height: u32,
    format: RawVideoFormat,
}

impl PictureMapping {
    fn ready_frame(&self, frame: Arc<CuvidMappedFrame>, pts_ns: u64) -> ReadyFrame {
        // Semi-planar: the chroma plane follows luma at pitch * target_height bytes,
        // at 8 or 16 bits per sample.
        let chroma_ptr = frame.dev_ptr + (self.pitch as u64) * (self.target_height as u64);
        let buffer = OwnedCudaBuffer::new(
            frame.dev_ptr,
            chroma_ptr,
            self.pitch,
            self.pitch,
            self.width,
            self.height,
            frame.owner.ctx.context,
            frame.owner.ctx.device_ordinal,
            frame,
        );
        ReadyFrame {
            buffer,
            pts_ns,
            format: self.format,
            interlace: Interlace::Any,
        }
    }
}

/// Map a CUDA / CUVID result to a `Result`, carrying the code on failure.
pub(crate) fn missing_driver_library() -> Option<&'static str> {
    if crate::cuda_driver_ffi::LibCuda::get().is_none() {
        return Some(crate::cuda_driver_ffi::LIBCUDA);
    }
    ffi::LibNvcuvid::get().is_none().then_some(ffi::LIBNVCUVID)
}

fn require_driver() -> Result<(), G2gError> {
    missing_driver_library().map_or(Ok(()), |file| {
        Err(G2gError::Hardware(HardwareError::LibraryNotFound(file)))
    })
}

fn cuchk(code: i32) -> Result<(), G2gError> {
    if code == 0 {
        Ok(())
    } else {
        Err(G2gError::Hardware(HardwareError::Cuda(code)))
    }
}

// logs which call failed before returning the code as an error
fn cuda_check(call: &str, code: i32) -> Result<(), G2gError> {
    if code != 0 {
        g2g_error!(
            Target::category(short_type_name::<NvDec>()),
            "{call} failed: {}",
            cuda_error_name(code)
        );
    }
    cuchk(code)
}

fn cuda_error_name(code: i32) -> alloc::string::String {
    let mut name: *const core::ffi::c_char = core::ptr::null();
    // SAFETY: cuGetErrorName only stores a pointer to a static string, or null for an unknown code.
    let rc = unsafe { crate::cuda_driver_ffi::cu_get_error_name(code, &mut name) };
    if rc != 0 || name.is_null() {
        return alloc::format!("CUDA error {code}");
    }
    // SAFETY: the driver's error names are static NUL-terminated strings.
    let name = unsafe { core::ffi::CStr::from_ptr(name) };
    alloc::format!("{} ({code})", name.to_string_lossy())
}

// needs a current CUDA context
fn query_decoder_caps(
    codec_type: i32,
    chroma_format: i32,
    bit_depth_minus8: u32,
) -> Result<ffi::DecodeCaps, G2gError> {
    // SAFETY: plain old data, all-zero is valid before the IN fields are set.
    let mut caps: ffi::DecodeCaps = unsafe { core::mem::zeroed() };
    caps.codec_type = codec_type;
    caps.chroma_format = chroma_format;
    caps.bit_depth_minus8 = bit_depth_minus8;
    // SAFETY: `caps` is initialized and the caller made a context current.
    let rc = unsafe { ffi::cuvid_get_decoder_caps(&mut caps) };
    cuda_check("cuvidGetDecoderCaps", rc)?;
    Ok(caps)
}

// runs in the sequence callback, where the parse made the context current
fn cached_decoder_caps(
    state: &mut DecoderState,
    chroma_format: i32,
    bit_depth_minus8: u8,
) -> Result<ffi::DecodeCaps, G2gError> {
    let codec_type = state.codec_cuvid;
    let bit_depth_minus8 = u32::from(bit_depth_minus8);
    let cached = state.decoder_caps.iter().find(|caps| {
        caps.codec_type == codec_type
            && caps.chroma_format == chroma_format
            && caps.bit_depth_minus8 == bit_depth_minus8
    });
    if let Some(caps) = cached {
        return Ok(*caps);
    }
    let caps = query_decoder_caps(codec_type, chroma_format, bit_depth_minus8)?;
    state.decoder_caps.push(caps);
    Ok(caps)
}

// why this GPU cannot decode a stream of the format `caps` was queried for at this coded size
fn decoder_limit_violation(
    caps: &ffi::DecodeCaps,
    surface_format: i32,
    coded_width: u32,
    coded_height: u32,
) -> Option<alloc::string::String> {
    let codec = match caps.codec_type {
        ffi::CUDA_VIDEO_CODEC_H264 => "H.264",
        ffi::CUDA_VIDEO_CODEC_HEVC => "HEVC",
        ffi::CUDA_VIDEO_CODEC_VP9 => "VP9",
        ffi::CUDA_VIDEO_CODEC_AV1 => "AV1",
        _ => "this codec",
    };
    let chroma = match caps.chroma_format {
        ffi::CUDA_VIDEO_CHROMA_FORMAT_MONOCHROME => "4:0:0",
        ffi::CUDA_VIDEO_CHROMA_FORMAT_420 => "4:2:0",
        ffi::CUDA_VIDEO_CHROMA_FORMAT_422 => "4:2:2",
        ffi::CUDA_VIDEO_CHROMA_FORMAT_444 => "4:4:4",
        _ => "this chroma format",
    };
    let bit_depth = caps.bit_depth_minus8 + 8;
    let size = alloc::format!("{coded_width}x{coded_height}");
    if caps.is_supported == 0 {
        return Some(alloc::format!(
            "this GPU has no {codec} {chroma} {bit_depth}-bit decoder"
        ));
    }
    if caps.output_format_mask & (1 << surface_format) == 0 {
        let surface = match surface_format {
            ffi::CUDA_VIDEO_SURFACE_FORMAT_NV12 => "NV12",
            ffi::CUDA_VIDEO_SURFACE_FORMAT_P016 => "P016",
            _ => "this surface format",
        };
        return Some(alloc::format!(
            "this GPU cannot output {codec} {chroma} {bit_depth}-bit as {surface}"
        ));
    }
    let (min_width, min_height) = (u32::from(caps.min_width), u32::from(caps.min_height));
    if coded_width < min_width || coded_height < min_height {
        return Some(alloc::format!(
            "{size} is below this GPU's {codec} minimum of {min_width}x{min_height}"
        ));
    }
    if coded_width > caps.max_width || coded_height > caps.max_height {
        return Some(alloc::format!(
            "{size} is above this GPU's {codec} maximum of {}x{}",
            caps.max_width,
            caps.max_height
        ));
    }
    const PIXELS_PER_MACROBLOCK: u64 = 16 * 16;
    let macroblocks = u64::from(coded_width) * u64::from(coded_height) / PIXELS_PER_MACROBLOCK;
    if macroblocks > u64::from(caps.max_macroblock_count) {
        return Some(alloc::format!(
            "{size} is {macroblocks} macroblocks, above this GPU's {codec} limit of {}",
            caps.max_macroblock_count
        ));
    }
    None
}

/// Shorthand for the generic hardware error.
fn hw() -> G2gError {
    G2gError::Hardware(HardwareError::Other)
}

/// Pushes a CUDA context current for a scope and pops it on drop.
struct ContextGuard;

impl ContextGuard {
    fn push(context: u64) -> Result<Self, G2gError> {
        // SAFETY: `context` is the valid context created in `open`.
        let code = unsafe { ffi::cu_ctx_push_current(context as *mut core::ffi::c_void) };
        cuda_check("cuCtxPushCurrent", code)?;
        Ok(ContextGuard)
    }
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        let mut popped: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: balances the push in `ContextGuard::push`; best-effort.
        unsafe {
            let _ = ffi::cu_ctx_pop_current(&mut popped);
        }
    }
}

impl AsyncElement for NvDec {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        for alt in Self::input_caps_set().alternatives() {
            if let Ok(narrowed) = upstream_caps.intersect(alt) {
                return Ok(narrowed);
            }
        }
        Err(G2gError::CapsMismatch)
    }

    /// Native `DerivedOutput`: a supported codec (any geometry) in, NV12 or (for a
    /// 9- or 10-bit stream) P010 at the same dims, framerate and colorimetry out.
    /// Any other input yields an empty set, rejected at solve. The runtime
    /// `CapsChanged` carries the actual decoded (cropped) dims and the depth the
    /// stream turned out to be.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(derive_output_caps))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::CompressedVideo {
            codec,
            width,
            height,
            framerate,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        // Pick the NVCUVID codec before opening the parser; reject unsupported ones.
        let codec_cuvid = Self::cuvid_codec(*codec).ok_or(G2gError::CapsMismatch)?;
        if let Dim::Fixed(w) = width {
            self.width = *w;
        }
        if let Dim::Fixed(h) = height {
            self.height = *h;
        }
        self.framerate = framerate.clone();
        self.input_caps = Some(absolute_caps.clone());
        // a parser refining the caps mid-stream keeps the codec, so the open parser still fits
        if self.configured && codec_cuvid == self.state.codec_cuvid {
            return Ok(ConfigureOutcome::Accepted);
        }
        self.destroy_parser();
        self.state.codec_cuvid = codec_cuvid;
        self.open()?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    /// The domain this decoder emits into: CUDA device memory (the zero-copy
    /// hwframe domain, and the default) until the allocation cascade settles it
    /// on System for a host-memory consumer. Reporting the settled domain rather
    /// than the default is what keeps a graph dump honest about which links are
    /// GPU links. [`output_domains`](Self::output_domains) is the full set
    /// it can satisfy.
    fn output_memory(&self) -> g2g_core::memory::MemoryDomainKind {
        self.out_domain
    }

    /// The decoder can keep frames on the GPU *or* download them to System,
    /// so it advertises both. The runner's allocation cascade narrows this against
    /// the downstream consumers' accepted domains (a tee join over the branches),
    /// and [`configure_allocation`](Self::configure_allocation) settles the choice.
    fn output_domains(&self) -> DomainSet {
        Self::OUTPUT_DOMAINS
    }

    fn gpu_device(&self) -> Option<GpuDevice> {
        Some(crate::cudadeviceid::cuda_gpu_device(self.device_ordinal()))
    }

    /// Receive the (possibly tee-joined) downstream allocation proposal and settle
    /// this decoder's output domain. Reconciles the consumer's accepted
    /// domains against what NVDEC can emit (`resolve_for_producer`, the
    /// producer-side of the domain negotiation): a CUDA-capable consumer keeps the
    /// frame device-resident (zero-copy), a System-only consumer makes the decoder
    /// download. No reconcilable domain leaves the default (`Cuda`) in place; the
    /// consumer then rejects the domain at `process` as it would today.
    fn configure_allocation(&mut self, params: &AllocationParams) {
        if let Ok(resolved) = params.clone().resolve_for_producer(Self::OUTPUT_DOMAINS) {
            self.out_domain = resolved.domain;
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "NVDEC H.264 / HEVC / VP9 / AV1 decoder",
            "Codec/Decoder/Video/Hardware",
            "Zero-copy H.264 / HEVC / VP9 / AV1 decode to CUDA NV12 / P010 surfaces via the NVIDIA Video Codec SDK (NVCUVID)",
            crate::AARON_BOXER,
        )
    }

    fn latency(&self) -> g2g_core::query::LatencyReport {
        let framerate = self.input_caps.as_ref().map_or(Rate::Any, Caps::framerate);
        // gst's nvdec counts every decode surface and the display delay as held pictures
        let held = self.state.num_decode_surfaces + self.max_display_delay;
        g2g_core::query::LatencyReport::held_pictures(held, held, framerate)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        NVDEC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "max-display-delay" => {
                let frames = value.as_uint().ok_or(PropError::Type)?;
                if frames > MAX_DISPLAY_DELAY_LIMIT as u64 {
                    return Err(PropError::Value);
                }
                self.max_display_delay = frames as u32;
                Ok(())
            }
            "num-output-surfaces" => {
                let surfaces = value.as_uint().ok_or(PropError::Type)?;
                if surfaces == 0 || surfaces > NUM_OUTPUT_SURFACES_LIMIT as u64 {
                    return Err(PropError::Value);
                }
                self.num_output_surfaces = surfaces as u32;
                Ok(())
            }
            "cuda-device-id" => crate::cudadeviceid::set_cuda_device_id_from(
                &mut self.cuda_device_id,
                self.state.cuda.is_some(),
                &value,
                PLACEABLE_CUDA_DEVICE_ID.into(),
            ),
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "max-display-delay" => Some(PropValue::Uint(self.max_display_delay as u64)),
            "num-output-surfaces" => Some(PropValue::Uint(self.num_output_surfaces as u64)),
            "cuda-device-id" => Some(crate::cudadeviceid::get_cuda_device_id(self.cuda_device_id)),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    check_coding_tools(self.state.codec_cuvid, slice)?;
                    let vp9_packet = if self.state.codec_cuvid == ffi::CUDA_VIDEO_CODEC_VP9 {
                        let frames =
                            self.drop_vp9_frames_until_a_keyframe_after_a_size_change(slice);
                        if frames.is_empty() {
                            return Ok(());
                        }
                        let plan = vp9_packet_plan(&frames)?;
                        Some((frames, plan))
                    } else {
                        None
                    };
                    let cra_as_bla = self.h265_cra_as_bla(slice);
                    let access_unit = cra_as_bla.as_deref().unwrap_or(slice);
                    let with_parameter_sets = self.restore_parameter_sets(access_unit);
                    let access_unit = with_parameter_sets.as_deref().unwrap_or(access_unit);
                    let pts_ns = frame.timing.pts_ns;
                    self.input_stamps.insert(pts_ns, InputStamp::of(&frame));
                    let frames = match vp9_packet {
                        Some((vp9_frames, plan)) => self.vp9_parse(&vp9_frames, pts_ns, plan)?,
                        None => self.parse(access_unit, pts_ns, false)?,
                    };
                    self.emit(frames, out).await?;
                }
                PipelinePacket::Eos => {
                    // Flush the parser's display queue; the runner forwards EOS.
                    let mut frames = self.parse(&[], 0, true)?;
                    if self.state.codec_cuvid == ffi::CUDA_VIDEO_CODEC_VP9 {
                        frames = self.vp9_ordered(frames)?;
                    }
                    self.emit(frames, out).await?;
                    self.input_stamps.send_all_segments(out).await?;
                }
                // The decoder announces its own raw caps from the decoded frames.
                PipelinePacket::CapsChanged(caps @ Caps::CompressedVideo { .. }) => {
                    self.input_caps = Some(caps);
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Segment(segment) => {
                    self.input_stamps.add_segment(segment, out).await?;
                }
                gap @ PipelinePacket::Gap { .. } => {
                    self.input_stamps.add_gap(gap, out).await?;
                }
                PipelinePacket::Flush => {
                    // an end-of-stream packet resets NVDEC's parser, references and display queue included
                    drop(self.parse(&[], 0, true)?);
                    self.state.vp9_slots = [None; VP9_REFERENCE_SLOTS];
                    self.vp9_outputs = PacketOutputs::default();
                    self.vp9_coded_size = None;
                    self.vp9_awaiting_keyframe = false;
                    self.after_end_of_sequence = false;
                    self.last_caps = None;
                    self.resend_parameter_sets = true;
                    self.input_stamps.flush(out).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

fn derive_output_caps(input: &Caps) -> CapsSet {
    match input {
        Caps::CompressedVideo {
            codec: VideoCodec::H264 | VideoCodec::H265 | VideoCodec::Vp9 | VideoCodec::Av1,
            width,
            height,
            framerate,
            colorimetry,
            pixel_aspect,
            alignment: _,
        } => CapsSet::from_alternatives(
            [RawVideoFormat::Nv12, RawVideoFormat::P010]
                .into_iter()
                .map(|format| Caps::RawVideo {
                    format,
                    width: width.clone(),
                    height: height.clone(),
                    framerate: framerate.clone(),
                    interlace: g2g_core::Interlace::Any,
                    colorimetry: *colorimetry,
                    pixel_aspect: *pixel_aspect,
                })
                .collect(),
        ),
        _ => CapsSet::from_alternatives(Vec::new()),
    }
}

impl PadTemplates for NvDec {
    fn pad_templates() -> Vec<PadTemplate> {
        let out = CapsSet::from_alternatives(
            [RawVideoFormat::Nv12, RawVideoFormat::P010]
                .into_iter()
                .map(|format| Caps::RawVideo {
                    format,
                    width: Dim::Any,
                    height: Dim::Any,
                    framerate: Rate::Any,
                    interlace: g2g_core::Interlace::Any,
                    colorimetry: g2g_core::Colorimetry::UNKNOWN,
                    pixel_aspect: g2g_core::PixelAspect::Any,
                })
                .collect(),
        );
        Vec::from([
            PadTemplate::sink(Self::input_caps_set()),
            PadTemplate::source(out),
        ])
    }
}

/// Settable properties: the parser's display delay, the output-surface pool, and
/// the CUDA device, so a `gst-launch` line can trade latency for decode/display
/// pipelining, give a deep chain room to hold frames, or pin the GPU, without the
/// builder. Named as gst-nvcodec's decoders name them.
const PLACEABLE_CUDA_DEVICE_ID: i32 = -1;

static NVDEC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "max-display-delay",
        PropKind::Uint,
        "frames the parser holds back before display, 0..16",
    )
    .with_default("0"),
    PropertySpec::new(
        "num-output-surfaces",
        PropKind::Uint,
        "decoded frames the pipeline may hold at once, 1..64 (default 20); a deeper chain needs more, at a frame of device memory each",
    ),
    PropertySpec::new(
        "cuda-device-id",
        PropKind::Int,
        "CUDA device ordinal the decoder opens its context on, -1 for device 0 unless \
         --placement-profile picks one",
    )
    .with_default("0")
    .with_range("-1", "2147483647"),
];

/// Thin hand-rolled FFI for the NVCUVID decode API (`cuviddec.h` / `nvcuvid.h`)
/// plus the `libcuda` context calls. Only the surface this element uses is
/// transcribed; the per-picture `CUVIDPICPARAMS` is opaque (passed straight
/// through). Every `#[repr(C)]` struct carries a compile-time size assertion
/// checked against the installed headers; field offsets are correct by faithful
/// transcription (verified with `offsetof`). `unsigned long` is 8 bytes here.
// The FFI items are `pub` for 1:1 correspondence with the C headers even though
// this module is private (only `super` uses them), the same shape as the
// `crate::cuda` / `crate::nvenc` FFI blocks.
#[allow(non_upper_case_globals, unreachable_pub)]
mod ffi {
    use core::ffi::{c_ulong, c_void};

    #[cfg(target_os = "linux")]
    pub const LIBNVCUVID: &str = "libnvcuvid.so.1";
    #[cfg(windows)]
    pub const LIBNVCUVID: &str = "nvcuvid.dll";

    // Codec / format enum values (cuviddec.h).
    pub const CUDA_VIDEO_CODEC_H264: i32 = 4;
    pub const CUDA_VIDEO_CODEC_HEVC: i32 = 8;
    pub const CUDA_VIDEO_CODEC_VP9: i32 = 10;
    pub const CUDA_VIDEO_CODEC_AV1: i32 = 11;
    pub const CUDA_VIDEO_CHROMA_FORMAT_MONOCHROME: i32 = 0;
    pub const CUDA_VIDEO_CHROMA_FORMAT_420: i32 = 1;
    pub const CUDA_VIDEO_CHROMA_FORMAT_422: i32 = 2;
    pub const CUDA_VIDEO_CHROMA_FORMAT_444: i32 = 3;
    pub const CUDA_VIDEO_SURFACE_FORMAT_NV12: i32 = 0;
    /// 16-bit semi-planar YUV, the 9- and 10-bit output surface (g2g `P010`).
    pub const CUDA_VIDEO_SURFACE_FORMAT_P016: i32 = 1;
    pub const CUDA_VIDEO_DEINTERLACE_WEAVE: i32 = 0;
    pub const CUDA_VIDEO_CREATE_PREFER_CUVID: c_ulong = 0x04;
    // Packet flags (nvcuvid.h).
    pub const CUVID_PKT_ENDOFSTREAM: c_ulong = 0x01;
    pub const CUVID_PKT_TIMESTAMP: c_ulong = 0x02;
    pub const CUVID_PKT_ENDOFPICTURE: c_ulong = 0x08;

    /// `CUVIDSOURCEDATAPACKET` (32 bytes on Linux). `unsigned long` flags / payload_size.
    #[repr(C)]
    pub struct SourceDataPacket {
        pub flags: c_ulong,
        pub payload_size: c_ulong,
        pub payload: *const u8,
        pub timestamp: i64,
    }
    #[cfg(target_os = "linux")]
    const _: () = assert!(core::mem::size_of::<SourceDataPacket>() == 32);

    // CUVIDDECODECAPS
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DecodeCaps {
        pub codec_type: i32,
        pub chroma_format: i32,
        pub bit_depth_minus8: u32,
        pub reserved1: [u32; 3],
        pub is_supported: u8,
        pub num_nvdecs: u8,
        pub output_format_mask: u16,
        pub max_width: u32,
        pub max_height: u32,
        pub max_macroblock_count: u32,
        pub min_width: u16,
        pub min_height: u16,
        pub is_histogram_supported: u8,
        pub counter_bit_depth: u8,
        pub max_histogram_bins: u16,
        pub reserved3: [u32; 10],
    }
    const _: () = assert!(core::mem::size_of::<DecodeCaps>() == 88);

    /// `CUVIDPARSERDISPINFO` (24 bytes).
    #[repr(C)]
    pub struct ParserDispInfo {
        pub picture_index: i32,
        pub progressive_frame: i32,
        pub top_field_first: i32,
        pub repeat_first_field: i32,
        pub timestamp: i64,
    }
    const _: () = assert!(core::mem::size_of::<ParserDispInfo>() == 24);

    pub type SequenceCb = extern "C" fn(*mut c_void, *mut VideoFormat) -> i32;
    pub type DecodeCb = extern "C" fn(*mut c_void, *mut c_void) -> i32;
    pub type DisplayCb = extern "C" fn(*mut c_void, *mut ParserDispInfo) -> i32;

    /// `CUVIDPARSERPARAMS` (136 bytes). The `bAnnexb:1/uReserved:31` bitfield is
    /// one `u32` (`annexb_bits`); unused callbacks / reserved pointers are null.
    #[repr(C)]
    pub struct ParserParams {
        pub codec_type: i32,
        pub max_num_decode_surfaces: u32,
        pub clock_rate: u32,
        pub error_threshold: u32,
        pub max_display_delay: u32,
        pub annexb_bits: u32,
        pub reserved1: [u32; 4],
        pub user_data: *mut c_void,
        pub pfn_sequence_callback: Option<SequenceCb>,
        pub pfn_decode_picture: Option<DecodeCb>,
        pub pfn_display_picture: Option<DisplayCb>,
        pub pfn_get_operating_point: *mut c_void,
        pub pfn_get_sei_msg: *mut c_void,
        pub reserved2: [*mut c_void; 5],
        pub ext_video_info: *mut c_void,
    }
    const _: () = assert!(core::mem::size_of::<ParserParams>() == 136);

    /// `CUVIDEOFORMAT` (64 bytes). The parser fills it; we read geometry / chroma.
    #[repr(C)]
    pub struct VideoFormat {
        pub codec: i32,
        pub frame_rate_numerator: u32,
        pub frame_rate_denominator: u32,
        pub progressive_sequence: u8,
        pub bit_depth_luma_minus8: u8,
        pub bit_depth_chroma_minus8: u8,
        pub min_num_decode_surfaces: u8,
        pub coded_width: u32,
        pub coded_height: u32,
        pub display_area: Rect,
        pub chroma_format: i32,
        pub bitrate: u32,
        pub display_aspect_ratio_x: i32,
        pub display_aspect_ratio_y: i32,
        pub video_signal_description: [u8; 4],
        pub seqhdr_data_length: u32,
    }
    const _: () = assert!(core::mem::size_of::<VideoFormat>() == 64);

    /// `int` display rectangle inside `CUVIDEOFORMAT`.
    #[repr(C)]
    pub struct Rect {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }

    /// `CUVIDDECODECREATEINFO` (176 bytes on Linux). `unsigned long` fields are 8 bytes there;
    /// the two `short` rectangles are flattened into named `i16` fields.
    #[repr(C)]
    pub struct DecodeCreateInfo {
        pub width: c_ulong,
        pub height: c_ulong,
        pub num_decode_surfaces: c_ulong,
        pub codec_type: i32,
        pub chroma_format: i32,
        pub creation_flags: c_ulong,
        pub bit_depth_minus8: c_ulong,
        pub intra_decode_only: c_ulong,
        pub max_width: c_ulong,
        pub max_height: c_ulong,
        pub reserved1: c_ulong,
        pub display_area_left: i16,
        pub display_area_top: i16,
        pub display_area_right: i16,
        pub display_area_bottom: i16,
        pub output_format: i32,
        pub deinterlace_mode: i32,
        pub target_width: c_ulong,
        pub target_height: c_ulong,
        pub num_output_surfaces: c_ulong,
        pub vid_lock: *mut c_void,
        pub target_rect_left: i16,
        pub target_rect_top: i16,
        pub target_rect_right: i16,
        pub target_rect_bottom: i16,
        pub enable_histogram: c_ulong,
        pub reserved2: [c_ulong; 4],
    }
    #[cfg(target_os = "linux")]
    const _: () = assert!(core::mem::size_of::<DecodeCreateInfo>() == 176);

    /// `CUVIDRECONFIGUREDECODERINFO` (128 bytes), the in-place decoder reset for a
    /// mid-stream resolution change. The two `short` rectangles are flattened into
    /// named `i16` fields, as in [`DecodeCreateInfo`].
    #[repr(C)]
    pub struct ReconfigureDecoderInfo {
        pub width: u32,
        pub height: u32,
        pub target_width: u32,
        pub target_height: u32,
        pub num_decode_surfaces: u32,
        pub reserved1: [u32; 12],
        pub display_area_left: i16,
        pub display_area_top: i16,
        pub display_area_right: i16,
        pub display_area_bottom: i16,
        pub target_rect_left: i16,
        pub target_rect_top: i16,
        pub target_rect_right: i16,
        pub target_rect_bottom: i16,
        pub reserved2: [u32; 11],
    }
    const _: () = assert!(core::mem::size_of::<ReconfigureDecoderInfo>() == 128);

    /// `CUVIDPROCPARAMS` (264 bytes). We set the field/progressive flags; the rest
    /// (raw-YUV I/O, stream, reserved) stays zero.
    #[repr(C)]
    pub struct ProcParams {
        pub progressive_frame: i32,
        pub second_field: i32,
        pub top_field_first: i32,
        pub unpaired_field: i32,
        pub reserved_flags: u32,
        pub reserved_zero: u32,
        pub raw_input_dptr: u64,
        pub raw_input_pitch: u32,
        pub raw_input_format: u32,
        pub raw_output_dptr: u64,
        pub raw_output_pitch: u32,
        pub reserved1: u32,
        pub output_stream: *mut c_void,
        pub reserved: [u32; 46],
        pub histogram_dptr: *mut u64,
        pub reserved2: [*mut c_void; 1],
    }
    const _: () = assert!(core::mem::size_of::<ProcParams>() == 264);

    // NVCUVID exports plain symbols; alias them to snake_case via link_name.
    crate::shared_library::shared_library! {
        pub struct LibNvcuvid = LIBNVCUVID;
        when missing return crate::cuda_driver_ffi::CUDA_ERROR_SHARED_OBJECT_INIT_FAILED;
        pub fn cuvid_create_video_parser = "cuvidCreateVideoParser"(
            parser: *mut *mut c_void,
            params: *mut ParserParams,
        ) -> i32;
        pub fn cuvid_parse_video_data = "cuvidParseVideoData"(parser: *mut c_void, pkt: *mut SourceDataPacket) -> i32;
        pub fn cuvid_destroy_video_parser = "cuvidDestroyVideoParser"(parser: *mut c_void) -> i32;
        pub fn cuvid_create_decoder = "cuvidCreateDecoder"(decoder: *mut *mut c_void, info: *mut DecodeCreateInfo) -> i32;
        pub fn cuvid_destroy_decoder = "cuvidDestroyDecoder"(decoder: *mut c_void) -> i32;
        pub fn cuvid_reconfigure_decoder = "cuvidReconfigureDecoder"(
            decoder: *mut c_void,
            info: *mut ReconfigureDecoderInfo,
        ) -> i32;
        pub fn cuvid_decode_picture = "cuvidDecodePicture"(decoder: *mut c_void, pic: *mut c_void) -> i32;
        pub fn cuvid_map_video_frame = "cuvidMapVideoFrame64"(
            decoder: *mut c_void,
            pic_idx: i32,
            dev_ptr: *mut u64,
            pitch: *mut u32,
            proc: *mut ProcParams,
        ) -> i32;
        pub fn cuvid_unmap_video_frame = "cuvidUnmapVideoFrame64"(decoder: *mut c_void, dev_ptr: u64) -> i32;
        pub fn cuvid_get_decoder_caps = "cuvidGetDecoderCaps"(caps: *mut DecodeCaps) -> i32;
        pub fn cuvid_ctx_lock_create = "cuvidCtxLockCreate"(lock: *mut *mut c_void, ctx: *mut c_void) -> i32;
        pub fn cuvid_ctx_lock_destroy = "cuvidCtxLockDestroy"(lock: *mut c_void) -> i32;
    }

    pub(crate) use crate::cuda_driver_ffi::{
        cu_ctx_create, cu_ctx_destroy, cu_ctx_pop_current, cu_ctx_push_current, cu_device_get,
        cu_event_create, cu_event_destroy, cu_event_record, cu_event_synchronize, CuEvent,
        CU_EVENT_DISABLE_TIMING,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use g2g_core::query::LatencyReport;

    fn h264(w: u32, h: u32) -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    // --- Pure-logic coverage (no GPU): caps + struct layout ---

    #[test]
    fn each_vp9_packet_outputs_its_last_shown_frame_at_its_own_pts() {
        let mut outputs = PacketOutputs::default();
        // three spatial layers in one superframe: only the top one comes out
        outputs.packet(0, 3, None);
        // a hidden frame, shown later by a show_existing_frame packet
        outputs.packet(33, 0, None);
        outputs.packet(66, 0, Some(900));
        // one display, which arrives in a later parse call
        outputs.packet(100, 1, None);
        for layer in [1, 2, 3] {
            outputs.displayed(layer).unwrap();
        }
        assert_eq!(outputs.completed(), std::vec![(0, 3), (66, 900)]);
        outputs.displayed(4).unwrap();
        assert_eq!(outputs.completed(), std::vec![(100, 4)]);
        assert_eq!(
            outputs.displayed(5),
            Err(hw()),
            "no packet shows a fifth frame"
        );
    }

    #[test]
    fn vp9_packet_plan_counts_displays_and_finds_a_repeated_frame() {
        // frame_marker 2, profile 0, then show_existing_frame 1 and slot 6
        let show_existing = [0b1000_1110, 0];
        assert_eq!(
            vp9_packet_plan(&[&show_existing]),
            Ok(Vp9PacketPlan {
                decodes: VecDeque::new(),
                displays: 0,
                existing_slot: Some(6),
            })
        );
        // frame_marker 2, profile 0, keyframe, shown, then the sync code
        let keyframe = [0b1000_0010, 0x49, 0x83, 0x42];
        assert_eq!(
            vp9_packet_plan(&[&keyframe]),
            Ok(Vp9PacketPlan {
                decodes: VecDeque::from([Vp9Decode {
                    refresh_slots: 0xFF,
                    replaces_every_reference: true,
                }]),
                displays: 1,
                existing_slot: None,
            })
        );
        assert_eq!(vp9_packet_plan(&[&[0]]), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn odd_pictures_decode_into_an_even_area_and_keep_their_size() {
        // SAFETY: `VideoFormat` is plain old data, all-zero is a valid value.
        let mut format: ffi::VideoFormat = unsafe { core::mem::zeroed() };
        format.coded_width = 352;
        format.coded_height = 288;
        format.display_area.right = 351;
        format.display_area.bottom = 287;
        assert_eq!(
            output_geometry(&format),
            OutputGeometry {
                display_width: 351,
                display_height: 287,
                target_width: 352,
                target_height: 288,
                area_left: 0,
                area_top: 0,
                area_right: 352,
                area_bottom: 288,
            }
        );
    }

    #[test]
    fn decode_surface_refuses_depths_p010_cannot_hold() {
        assert_eq!(
            decode_surface(2, 2),
            Ok((ffi::CUDA_VIDEO_SURFACE_FORMAT_P016, RawVideoFormat::P010))
        );
        assert!(decode_surface(4, 4).is_err(), "12-bit");
        assert!(decode_surface(2, 1).is_err(), "10-bit luma, 9-bit chroma");
    }

    // what cuvidGetDecoderCaps returns on an RTX 2080 Ti with driver 615.71.09
    fn rtx_2080_ti_caps(
        codec_type: i32,
        chroma_format: i32,
        bit_depth_minus8: u32,
    ) -> ffi::DecodeCaps {
        // SAFETY: plain old data, all-zero is the unsupported answer.
        let mut caps: ffi::DecodeCaps = unsafe { core::mem::zeroed() };
        caps.codec_type = codec_type;
        caps.chroma_format = chroma_format;
        caps.bit_depth_minus8 = bit_depth_minus8;
        let (output_format_mask, max_size, max_macroblock_count, min_width, min_height) =
            match (codec_type, chroma_format, bit_depth_minus8) {
                (ffi::CUDA_VIDEO_CODEC_H264, ffi::CUDA_VIDEO_CHROMA_FORMAT_420, 0) => {
                    (0x41, 4096, 65536, 48, 16)
                }
                (ffi::CUDA_VIDEO_CODEC_HEVC, ffi::CUDA_VIDEO_CHROMA_FORMAT_420, 0) => {
                    (0x41, 8192, 262144, 144, 144)
                }
                (ffi::CUDA_VIDEO_CODEC_HEVC, ffi::CUDA_VIDEO_CHROMA_FORMAT_420, 2) => {
                    (0xc3, 8192, 262144, 144, 144)
                }
                (ffi::CUDA_VIDEO_CODEC_HEVC, ffi::CUDA_VIDEO_CHROMA_FORMAT_444, 0) => {
                    (0x104, 8192, 262144, 144, 144)
                }
                (ffi::CUDA_VIDEO_CODEC_HEVC, ffi::CUDA_VIDEO_CHROMA_FORMAT_422, 2) => return caps,
                other => panic!("no recorded caps for {other:?}"),
            };
        caps.is_supported = 1;
        caps.num_nvdecs = 1;
        caps.output_format_mask = output_format_mask;
        caps.max_width = max_size;
        caps.max_height = max_size;
        caps.max_macroblock_count = max_macroblock_count;
        caps.min_width = min_width;
        caps.min_height = min_height;
        caps
    }

    #[test]
    fn decoder_limits_refuse_sizes_outside_the_gpu_range() {
        let nv12 = ffi::CUDA_VIDEO_SURFACE_FORMAT_NV12;
        let hevc = rtx_2080_ti_caps(
            ffi::CUDA_VIDEO_CODEC_HEVC,
            ffi::CUDA_VIDEO_CHROMA_FORMAT_420,
            0,
        );
        let (min_width, min_height) = (u32::from(hevc.min_width), u32::from(hevc.min_height));
        assert_eq!(
            decoder_limit_violation(&hevc, nv12, min_width, min_height),
            None
        );
        assert_eq!(
            decoder_limit_violation(&hevc, nv12, hevc.max_width, hevc.max_height),
            None
        );
        assert_eq!(
            decoder_limit_violation(&hevc, nv12, 852, 8).as_deref(),
            Some("852x8 is below this GPU's HEVC minimum of 144x144")
        );
        assert_eq!(
            decoder_limit_violation(&hevc, nv12, 1056, hevc.max_height + 256).as_deref(),
            Some("1056x8448 is above this GPU's HEVC maximum of 8192x8192")
        );

        // the largest H.264 picture is exactly at the macroblock limit
        let mut h264 = rtx_2080_ti_caps(
            ffi::CUDA_VIDEO_CODEC_H264,
            ffi::CUDA_VIDEO_CHROMA_FORMAT_420,
            0,
        );
        assert_eq!(
            decoder_limit_violation(&h264, nv12, h264.max_width, h264.max_height),
            None
        );
        h264.max_macroblock_count -= 1;
        assert_eq!(
            decoder_limit_violation(&h264, nv12, h264.max_width, h264.max_height).as_deref(),
            Some("4096x4096 is 65536 macroblocks, above this GPU's H.264 limit of 65535")
        );
    }

    #[test]
    fn decoder_limits_refuse_formats_the_gpu_lacks() {
        let p016 = ffi::CUDA_VIDEO_SURFACE_FORMAT_P016;
        let hevc_main10 = rtx_2080_ti_caps(
            ffi::CUDA_VIDEO_CODEC_HEVC,
            ffi::CUDA_VIDEO_CHROMA_FORMAT_420,
            2,
        );
        assert_eq!(
            decoder_limit_violation(&hevc_main10, p016, 1920, 1080),
            None
        );
        let hevc_422 = rtx_2080_ti_caps(
            ffi::CUDA_VIDEO_CODEC_HEVC,
            ffi::CUDA_VIDEO_CHROMA_FORMAT_422,
            2,
        );
        assert_eq!(
            decoder_limit_violation(&hevc_422, p016, 1920, 1080).as_deref(),
            Some("this GPU has no HEVC 4:2:2 10-bit decoder")
        );
        // 4:4:4 decodes, but only to 4:4:4 surfaces
        let hevc_444 = rtx_2080_ti_caps(
            ffi::CUDA_VIDEO_CODEC_HEVC,
            ffi::CUDA_VIDEO_CHROMA_FORMAT_444,
            0,
        );
        assert_eq!(
            decoder_limit_violation(&hevc_444, ffi::CUDA_VIDEO_SURFACE_FORMAT_NV12, 1920, 1080)
                .as_deref(),
            Some("this GPU cannot output HEVC 4:4:4 8-bit as NV12")
        );
    }

    #[test]
    fn cuda_errors_are_logged_by_driver_name() {
        const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;
        assert_eq!(
            cuda_error_name(CUDA_ERROR_NOT_SUPPORTED),
            "CUDA_ERROR_NOT_SUPPORTED (801)"
        );
        assert_eq!(
            cuda_check("cuvidCreateDecoder", CUDA_ERROR_NOT_SUPPORTED),
            Err(G2gError::Hardware(HardwareError::Cuda(
                CUDA_ERROR_NOT_SUPPORTED
            )))
        );
    }

    #[test]
    fn check_coding_tools_refuses_what_nvdec_decodes_wrong() {
        // non-IDR slice header: first_mb_in_slice 0, then slice_type 0 (P) or 3 (SP)
        let p_slice = [0, 0, 0, 1, 0x01, 0b1100_0000];
        let sp_slice = [0, 0, 0, 1, 0x01, 0b1001_0010];
        assert_eq!(
            check_coding_tools(ffi::CUDA_VIDEO_CODEC_H264, &p_slice),
            Ok(())
        );
        assert_eq!(
            check_coding_tools(ffi::CUDA_VIDEO_CODEC_H264, &sp_slice),
            Err(G2gError::CapsMismatch)
        );
        // PPS: both ids 0, CAVLC, no bottom field order, then num_slice_groups_minus1 0 or 1
        let one_slice_group = [0, 0, 0, 1, 0x68, 0b1100_1000];
        let two_slice_groups = [0, 0, 0, 1, 0x68, 0b1100_0101];
        assert_eq!(
            check_coding_tools(ffi::CUDA_VIDEO_CODEC_H264, &one_slice_group),
            Ok(())
        );
        assert_eq!(
            check_coding_tools(ffi::CUDA_VIDEO_CODEC_H264, &two_slice_groups),
            Err(G2gError::CapsMismatch)
        );

        // PPS with every field zero up to tiles_enabled_flag, entropy_coding_sync_enabled_flag
        let pps =
            |tiles_and_wavefront: u8| [0, 0, 0, 1, 0x44, 0x01, 0xC0, 0x71, tiles_and_wavefront];
        let tiles_only = 0b1000_0101;
        let tiles_and_wavefront = 0b1000_0111;
        assert_eq!(
            check_coding_tools(ffi::CUDA_VIDEO_CODEC_HEVC, &pps(tiles_only)),
            Ok(())
        );
        assert_eq!(
            check_coding_tools(ffi::CUDA_VIDEO_CODEC_HEVC, &pps(tiles_and_wavefront)),
            Err(G2gError::CapsMismatch)
        );
        assert_eq!(
            check_coding_tools(ffi::CUDA_VIDEO_CODEC_HEVC, HEVC_MAIN10),
            Ok(())
        );

        // frame_marker 2, then profile_low_bit and profile_high_bit
        for (profile, first_byte, expected) in [
            (0, 0b1000_0000, Ok(())),
            (1, 0b1010_0000, Err(G2gError::CapsMismatch)),
            (2, 0b1001_0000, Ok(())),
            (3, 0b1011_0000, Err(G2gError::CapsMismatch)),
        ] {
            assert_eq!(
                check_coding_tools(ffi::CUDA_VIDEO_CODEC_VP9, &[first_byte, 0]),
                expected,
                "VP9 profile {profile}"
            );
        }
    }

    #[test]
    fn cra_after_end_of_sequence_becomes_bla_without_prior_pictures() {
        let mut dec = NvDec::new();
        dec.state.codec_cuvid = ffi::CUDA_VIDEO_CODEC_HEVC;
        let trailing_picture_then_end_of_sequence =
            [0, 0, 1, 0x02, 0x01, 0x80, 0, 0, 1, 0x48, 0x01];
        // first_slice_segment_in_pic_flag 1, no_output_of_prior_pics_flag 0
        let cra = [0, 0, 1, 0x2A, 0x01, 0x80];
        let bla_without_prior_pictures = [0, 0, 1, 0x20, 0x01, 0xC0];
        assert_eq!(dec.h265_cra_as_bla(&cra), None, "the first picture");
        assert_eq!(
            dec.h265_cra_as_bla(&trailing_picture_then_end_of_sequence),
            None
        );
        assert_eq!(
            dec.h265_cra_as_bla(&cra).as_deref(),
            Some(&bla_without_prior_pictures[..])
        );
        assert_eq!(dec.h265_cra_as_bla(&cra), None, "a CRA inside a sequence");
    }

    #[test]
    fn caps_constraint_covers_the_decodable_codecs_and_depths() {
        let d = NvDec::new();
        let CapsConstraint::DerivedOutput(derive) = d.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let out = derive(&h264(1920, 1080));
        // Both depths are offered; the runtime CapsChanged says which it is.
        for format in [RawVideoFormat::Nv12, RawVideoFormat::P010] {
            assert!(out.accepts(&Caps::RawVideo {
                format,
                width: Dim::Fixed(1920),
                height: Dim::Fixed(1080),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }));
        }
        let compressed = |codec| Caps::CompressedVideo {
            codec,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        // VP9 and AV1 (Ampere+) decode too.
        for codec in [VideoCodec::Vp9, VideoCodec::Av1] {
            assert!(!derive(&compressed(codec)).alternatives().is_empty());
        }
        // A codec NVDEC has no decoder for yields an empty set, rejected at solve.
        assert!(derive(&compressed(VideoCodec::Png))
            .alternatives()
            .is_empty());
    }

    #[test]
    fn frame_caps_track_the_decoded_format_and_dims() {
        let mut d = NvDec::new();
        d.framerate = Rate::Fixed(30 << 16);
        assert_eq!(
            d.frame_caps(RawVideoFormat::Nv12, 1280, 720),
            Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(1280),
                height: Dim::Fixed(720),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }
        );
        // A 10-bit stream announces the semi-planar 16-bit surface instead.
        assert!(matches!(
            d.frame_caps(RawVideoFormat::P010, 640, 480),
            Caps::RawVideo {
                format: RawVideoFormat::P010,
                width: Dim::Fixed(640),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn raw_output_carries_the_input_colorimetry() {
        let bt709_input = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::BT709,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let raw_colorimetry = |caps: &Caps| match caps {
            Caps::RawVideo { colorimetry, .. } => *colorimetry,
            other => panic!("expected raw video, got {other:?}"),
        };
        let mut d = NvDec::new();
        {
            let CapsConstraint::DerivedOutput(derive) = d.caps_constraint_as_transform() else {
                panic!("expected DerivedOutput");
            };
            let derived = derive(&bt709_input);
            assert!(!derived.alternatives().is_empty());
            for alternative in derived.alternatives() {
                assert_eq!(raw_colorimetry(alternative), g2g_core::Colorimetry::BT709);
            }
        }
        // Skips opening the parser, which needs NVDEC: a CapsChanged never reaches it.
        d.configured = true;
        let mut sink = RecordSink::default();
        d.process(PipelinePacket::CapsChanged(bt709_input), &mut sink)
            .await
            .expect("refined input caps are accepted");
        assert!(
            sink.caps.is_empty(),
            "the compressed caps are not forwarded"
        );
        assert_eq!(
            raw_colorimetry(&d.frame_caps(RawVideoFormat::Nv12, 1920, 1080)),
            g2g_core::Colorimetry::BT709
        );
    }

    #[test]
    fn max_display_delay_property_round_trips() {
        let mut d = NvDec::new();
        assert_eq!(
            d.get_property("max-display-delay"),
            Some(PropValue::Uint(DEFAULT_MAX_DISPLAY_DELAY as u64))
        );
        d.set_property("max-display-delay", PropValue::Uint(4))
            .unwrap();
        assert_eq!(d.max_display_delay, 4);
        assert_eq!(
            d.get_property("max-display-delay"),
            Some(PropValue::Uint(4))
        );
        // Out of the 0..=16 range NVCUVID accepts.
        assert_eq!(
            d.set_property("max-display-delay", PropValue::Uint(64)),
            Err(PropError::Value)
        );
        assert!(d.properties().iter().any(|s| s.name == "max-display-delay"));
        assert_eq!(NvDec::new().with_max_display_delay(3).max_display_delay, 3);
    }

    #[test]
    fn num_output_surfaces_property_round_trips() {
        let mut d = NvDec::new();
        assert_eq!(
            d.get_property("num-output-surfaces"),
            Some(PropValue::Uint(DEFAULT_NUM_OUTPUT_SURFACES as u64))
        );
        d.set_property("num-output-surfaces", PropValue::Uint(32))
            .unwrap();
        assert_eq!(d.num_output_surfaces, 32);
        assert_eq!(
            d.get_property("num-output-surfaces"),
            Some(PropValue::Uint(32))
        );
        // A pool of zero could never map a frame, and 64 is NVCUVID's ceiling.
        assert_eq!(
            d.set_property("num-output-surfaces", PropValue::Uint(0)),
            Err(PropError::Value)
        );
        assert_eq!(
            d.set_property("num-output-surfaces", PropValue::Uint(65)),
            Err(PropError::Value)
        );
        assert!(d
            .properties()
            .iter()
            .any(|s| s.name == "num-output-surfaces"));
        assert_eq!(
            NvDec::new()
                .with_num_output_surfaces(99)
                .num_output_surfaces,
            NUM_OUTPUT_SURFACES_LIMIT
        );
    }

    // --- On-hardware fixture decodes (RTX 3060): mid-stream resolution change,
    // 10-bit (P010) output, AV1, and the display-delay knob. Each skips cleanly
    // when NVDEC is unavailable. ---

    /// 6 frames at 640x480 then 6 at 320x240, concatenated Annex-B.
    const H264_RECONFIG: &[u8] =
        include_bytes!("../tests/fixtures/h264_reconfig_640x480_to_320x240.h264");
    /// 640x480 Main 10 (10-bit) HEVC.
    const HEVC_MAIN10: &[u8] = include_bytes!("../tests/fixtures/h265_640x480_main10.hevc");
    const HEVC_MAIN12: &[u8] = include_bytes!("../tests/fixtures/h265_320x192_main12.hevc");
    /// 640x480 AV1, a raw low-overhead OBU stream.
    const AV1_CLIP: &[u8] = include_bytes!("../tests/fixtures/av1_640x480.obu");
    /// 640x480 H.264, single resolution.
    const H264_CLIP: &[u8] = include_bytes!("../tests/fixtures/h264_640x480.h264");
    const H264_BFRAMES: &[u8] = include_bytes!("../tests/fixtures/h264_64x48_bframes.h264");
    const H264_BFRAMES_I420: &[u8] =
        include_bytes!("../tests/fixtures/h264_64x48_bframes.h264.i420");

    /// Records what reached the sink: announced caps, per-frame geometry, and the
    /// first 64 bytes of the first frame's luma plane (a real decode is not flat).
    #[derive(Default)]
    struct RecordSink {
        caps: Vec<Caps>,
        dims: Vec<(u32, u32)>,
        luma_head: Option<Vec<u8>>,
        pictures: usize,
        system: Vec<Vec<u8>>,
    }

    impl OutputSink for RecordSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                match packet {
                    PipelinePacket::CapsChanged(c) => self.caps.push(c),
                    PipelinePacket::DataFrame(f) => {
                        self.pictures += 1;
                        if let Some(bytes) = f.domain.as_system_slice() {
                            self.system.push(bytes.to_vec());
                        }
                        if let MemoryDomain::Cuda(buf) = &f.domain {
                            self.dims.push((buf.width, buf.height));
                            if self.luma_head.is_none() {
                                let mut row = alloc::vec![0u8; 64];
                                // SAFETY: `buf.luma_ptr` is valid device memory in
                                // `buf.context`; copy a small prefix out of it.
                                unsafe {
                                    let _ = cu::cu_ctx_push_current(
                                        buf.context as *mut core::ffi::c_void,
                                    );
                                    let _ = cu::cu_memcpy_dtoh(
                                        row.as_mut_ptr() as *mut core::ffi::c_void,
                                        buf.luma_ptr,
                                        row.len(),
                                    );
                                    let mut popped = core::ptr::null_mut();
                                    let _ = cu::cu_ctx_pop_current(&mut popped);
                                }
                                self.luma_head = Some(row);
                            }
                        }
                    }
                    _ => {}
                }
                Ok(g2g_core::PushOutcome::Accepted)
            })
        }
    }

    /// Byte offsets of each Annex-B NAL payload (just past its start code).
    fn start_code_offsets(data: &[u8]) -> Vec<usize> {
        let mut offs = Vec::new();
        let mut i = 0;
        while i + 3 <= data.len() {
            if data[i] == 0 && data[i + 1] == 0 {
                if data[i + 2] == 1 {
                    offs.push(i + 3);
                    i += 3;
                    continue;
                }
                if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                    offs.push(i + 4);
                    i += 4;
                    continue;
                }
            }
            i += 1;
        }
        offs
    }

    /// Split an Annex-B stream into access units, one per picture: `is_vcl`
    /// decides which NAL types close a unit (the fixtures are single-slice).
    fn split_access_units(stream: &[u8], is_vcl: fn(&[u8]) -> bool) -> Vec<Vec<u8>> {
        let mut units = Vec::new();
        let mut cur: Vec<u8> = Vec::new();
        let starts = start_code_offsets(stream);
        for (k, &begin) in starts.iter().enumerate() {
            let end = starts.get(k + 1).copied().unwrap_or(stream.len());
            let nal = &stream[begin..end];
            cur.extend_from_slice(&[0, 0, 0, 1]);
            cur.extend_from_slice(nal);
            if is_vcl(nal) {
                units.push(core::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            if let Some(last) = units.last_mut() {
                last.extend_from_slice(&cur);
            }
        }
        units
    }

    fn h264_units(stream: &[u8]) -> Vec<Vec<u8>> {
        split_access_units(stream, |nal| {
            matches!(nal.first().map(|b| b & 0x1F), Some(1) | Some(5))
        })
    }

    fn h265_units(stream: &[u8]) -> Vec<Vec<u8>> {
        // HEVC NAL header is two bytes; VCL types are 0..=31.
        split_access_units(stream, |nal| {
            nal.first().map(|b| (b >> 1) & 0x3F).unwrap_or(63) <= 31
        })
    }

    /// Split a low-overhead AV1 OBU stream into temporal units (each starts at a
    /// temporal delimiter, OBU type 2). Sizes are leb128 after the header byte.
    fn av1_temporal_units(stream: &[u8]) -> Vec<Vec<u8>> {
        let mut units: Vec<Vec<u8>> = Vec::new();
        let mut cur: Vec<u8> = Vec::new();
        let mut i = 0usize;
        while i < stream.len() {
            let header = stream[i];
            let obu_type = (header >> 3) & 0xF;
            let has_extension = header & 0x04 != 0;
            let has_size = header & 0x02 != 0;
            let mut p = i + 1 + usize::from(has_extension);
            if !has_size || p >= stream.len() {
                break;
            }
            // leb128 payload size.
            let mut size = 0usize;
            let mut shift = 0;
            loop {
                if p >= stream.len() || shift > 56 {
                    return units;
                }
                let b = stream[p];
                p += 1;
                size |= ((b & 0x7f) as usize) << shift;
                shift += 7;
                if b & 0x80 == 0 {
                    break;
                }
            }
            let end = match p.checked_add(size) {
                Some(e) if e <= stream.len() => e,
                _ => return units,
            };
            if obu_type == 2 && !cur.is_empty() {
                units.push(core::mem::take(&mut cur));
            }
            cur.extend_from_slice(&stream[i..end]);
            i = end;
        }
        if !cur.is_empty() {
            units.push(cur);
        }
        units
    }

    /// A system-memory frame carrying one access unit.
    fn au_frame(au: &[u8], pts_ns: u64) -> g2g_core::frame::Frame {
        g2g_core::frame::Frame::from_system_bytes(
            au.to_vec(),
            g2g_core::FrameTiming {
                pts_ns,
                ..Default::default()
            },
            0,
        )
    }

    /// Configure a decoder for `codec` at `w`x`h`, or `None` if NVDEC is
    /// unavailable on this host (the test then skips).
    const OPEN_DEC_FRAMERATE_Q16: u32 = 30 << 16;

    fn open_dec(codec: VideoCodec, w: u32, h: u32, display_delay: u32) -> Option<NvDec> {
        let mut dec = NvDec::new().with_max_display_delay(display_delay);
        let caps = Caps::CompressedVideo {
            codec,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(OPEN_DEC_FRAMERATE_Q16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        match dec.configure_pipeline(&caps) {
            Ok(_) => Some(dec),
            Err(_) => {
                std::eprintln!("skipping: NVDEC unavailable on this host");
                None
            }
        }
    }

    #[tokio::test]
    async fn the_default_delay_shows_b_frames_in_display_order() {
        const WIDTH: usize = 64;
        const HEIGHT: usize = 48;
        const LUMA_LEN: usize = WIDTH * HEIGHT;
        const I420_LEN: usize = LUMA_LEN * 3 / 2;
        let Some(mut dec) = open_dec(
            VideoCodec::H264,
            WIDTH as u32,
            HEIGHT as u32,
            DEFAULT_MAX_DISPLAY_DELAY,
        ) else {
            return;
        };
        dec.out_domain = MemoryDomainKind::System;
        let mut sink = RecordSink::default();
        for (index, au) in h264_units(H264_BFRAMES).iter().enumerate() {
            let frame = PipelinePacket::DataFrame(au_frame(au, index as u64));
            dec.process(frame, &mut sink).await.expect("decode AU");
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("flush");
        let shown: Vec<&[u8]> = sink.system.iter().map(|nv12| &nv12[..LUMA_LEN]).collect();
        let reference: Vec<&[u8]> = H264_BFRAMES_I420
            .as_chunks::<I420_LEN>()
            .0
            .iter()
            .map(|i420| &i420[..LUMA_LEN])
            .collect();
        assert_eq!(shown.len(), reference.len());
        for (index, (shown, reference)) in shown.iter().zip(&reference).enumerate() {
            assert!(shown == reference, "picture {index} differs");
        }
    }

    #[tokio::test]
    async fn the_default_delay_returns_each_picture_with_its_access_unit() {
        let Some(mut dec) = open_dec(VideoCodec::H264, 640, 480, DEFAULT_MAX_DISPLAY_DELAY) else {
            return;
        };
        let mut sink = RecordSink::default();
        for (index, au) in h264_units(H264_CLIP).iter().enumerate() {
            let frame = PipelinePacket::DataFrame(au_frame(au, index as u64));
            dec.process(frame, &mut sink).await.expect("decode AU");
            assert_eq!(sink.pictures, index + 1);
        }
    }

    #[test]
    fn refined_caps_keep_the_open_parser() {
        let Some(mut dec) = open_dec(VideoCodec::H264, 640, 480, 1) else {
            return;
        };
        let (parser, context) = (dec.parser, dec.context);
        let refined = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: g2g_core::Colorimetry::BT709,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        dec.configure_pipeline(&refined).expect("reconfigure");
        assert_eq!(dec.parser, parser);
        assert_eq!(dec.context, context);
        assert_eq!(dec.input_caps, Some(refined));
    }

    #[tokio::test]
    async fn mid_stream_resolution_change_reconfigures_the_decoder() {
        let Some(mut dec) = open_dec(VideoCodec::H264, 640, 480, 1) else {
            return;
        };
        let units = h264_units(H264_RECONFIG);
        assert!(units.len() > 6, "fixture split into per-picture AUs");
        let mut sink = RecordSink::default();
        for (i, au) in units.iter().enumerate() {
            dec.process(
                PipelinePacket::DataFrame(au_frame(au, i as u64 * 33_000_000)),
                &mut sink,
            )
            .await
            .expect("decode AU");
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("flush");

        assert!(
            sink.dims.contains(&(640, 480)) && sink.dims.contains(&(320, 240)),
            "both resolutions decoded, got {:?}",
            sink.dims
        );
        let announced: Vec<(RawVideoFormat, u32, u32)> = sink
            .caps
            .iter()
            .filter_map(|c| match c {
                Caps::RawVideo {
                    format,
                    width: Dim::Fixed(w),
                    height: Dim::Fixed(h),
                    ..
                } => Some((*format, *w, *h)),
                _ => None,
            })
            .collect();
        assert_eq!(
            announced,
            std::vec![
                (RawVideoFormat::Nv12, 640, 480),
                (RawVideoFormat::Nv12, 320, 240)
            ],
            "one CapsChanged per resolution, in stream order"
        );
        assert_eq!(
            dec.decoders_created(),
            1,
            "a shrink within the decoder's ceiling reconfigures in place"
        );
    }

    #[tokio::test]
    async fn hevc_main10_decodes_to_p010_surfaces() {
        let Some(mut dec) = open_dec(VideoCodec::H265, 640, 480, 1) else {
            return;
        };
        let units = h265_units(HEVC_MAIN10);
        assert!(!units.is_empty(), "fixture split into AUs");
        let mut sink = RecordSink::default();
        for (i, au) in units.iter().enumerate() {
            dec.process(
                PipelinePacket::DataFrame(au_frame(au, i as u64 * 33_000_000)),
                &mut sink,
            )
            .await
            .expect("decode AU");
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("flush");

        assert!(!sink.dims.is_empty(), "10-bit stream produced frames");
        assert_eq!(
            sink.caps,
            std::vec![Caps::RawVideo {
                format: RawVideoFormat::P010,
                width: Dim::Fixed(640),
                height: Dim::Fixed(480),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }],
            "a 10-bit stream announces the P010 surface"
        );
        assert!(sink.dims.iter().all(|&d| d == (640, 480)));
        // 16-bit samples with the value in the top 10 bits: the low 6 bits of
        // each little-endian word are zero, and the picture is not flat.
        let head = sink.luma_head.expect("luma read back");
        assert!(
            head.as_chunks::<2>().0.iter().all(|w| w[0] & 0x3f == 0),
            "P010 samples sit in the top 10 bits, got {:?}",
            &head[..8]
        );
        let samples: Vec<u16> = head
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| u16::from_le_bytes([w[0], w[1]]) >> 6)
            .collect();
        assert!(
            samples.iter().any(|&s| s != samples[0]),
            "decoded luma is uniform; decode likely failed"
        );
    }

    #[derive(Default)]
    struct TightFrames {
        frames: Vec<Vec<u8>>,
    }

    impl OutputSink for TightFrames {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
                let bytes = match &frame.domain {
                    MemoryDomain::System(slice) => slice.as_slice().to_vec(),
                    MemoryDomain::Cuda(buf) => read_p010_rows(buf),
                    other => panic!("unexpected {:?} frame", other.kind()),
                };
                self.frames.push(bytes);
            }
            core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
        }
    }

    // one cuMemcpyDtoH per row, independent of the 2D copy the System output takes
    fn read_p010_rows(buf: &OwnedCudaBuffer) -> Vec<u8> {
        let (width, height) = (buf.width as usize, buf.height as usize);
        let luma_row = width * 2;
        let chroma_row = width.div_ceil(2) * 4;
        let planes = [
            (buf.luma_ptr, buf.luma_pitch as usize, luma_row, height),
            (
                buf.chroma_ptr,
                buf.chroma_pitch as usize,
                chroma_row,
                height.div_ceil(2),
            ),
        ];
        let mut bytes = Vec::new();
        // SAFETY: the mapped surface is valid device memory in `buf.context` while the frame is held.
        unsafe {
            cu::cu_ctx_push_current(buf.context as *mut core::ffi::c_void);
            for (plane, pitch, row_bytes, rows) in planes {
                for row in 0..rows {
                    let start = bytes.len();
                    bytes.resize(start + row_bytes, 0);
                    cu::cu_memcpy_dtoh(
                        bytes[start..].as_mut_ptr().cast(),
                        plane + (row * pitch) as u64,
                        row_bytes,
                    );
                }
            }
            let mut popped = core::ptr::null_mut();
            cu::cu_ctx_pop_current(&mut popped);
        }
        bytes
    }

    async fn decode_main10(dec: &mut NvDec) -> Vec<Vec<u8>> {
        let mut sink = TightFrames::default();
        for (i, au) in h265_units(HEVC_MAIN10).iter().enumerate() {
            dec.process(
                PipelinePacket::DataFrame(au_frame(au, i as u64 * 33_000_000)),
                &mut sink,
            )
            .await
            .expect("decode AU");
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("flush");
        sink.frames
    }

    #[tokio::test]
    async fn p010_frames_downloaded_to_system_match_the_device_surfaces() {
        let Some(mut on_gpu) = open_dec(VideoCodec::H265, 640, 480, 1) else {
            return;
        };
        let Some(mut to_system) = open_dec(VideoCodec::H265, 640, 480, 1) else {
            return;
        };
        to_system.configure_allocation(&AllocationParams {
            accepts: DomainSet::only(MemoryDomainKind::System),
            ..AllocationParams::default()
        });
        let expected = decode_main10(&mut on_gpu).await;
        let downloaded = decode_main10(&mut to_system).await;
        assert!(!expected.is_empty(), "the 10-bit stream produced frames");
        assert_eq!(downloaded.len(), expected.len());
        for (index, (downloaded, expected)) in downloaded.iter().zip(&expected).enumerate() {
            assert!(downloaded == expected, "frame {index} differs");
        }
    }

    #[tokio::test]
    async fn hevc_main12_is_refused_instead_of_truncated() {
        let Some(mut dec) = open_dec(VideoCodec::H265, 320, 192, 1) else {
            return;
        };
        let mut sink = RecordSink::default();
        let mut result = Ok(());
        for (i, au) in h265_units(HEVC_MAIN12).iter().enumerate() {
            result = dec
                .process(
                    PipelinePacket::DataFrame(au_frame(au, i as u64 * 33_000_000)),
                    &mut sink,
                )
                .await;
            if result.is_err() {
                break;
            }
        }
        assert_eq!(result, Err(G2gError::CapsMismatch));
        assert!(sink.dims.is_empty(), "no 12-bit frame reached the sink");
    }

    #[tokio::test]
    async fn av1_decodes_on_gpu() {
        let Some(mut dec) = open_dec(VideoCodec::Av1, 640, 480, 1) else {
            return;
        };
        let units = av1_temporal_units(AV1_CLIP);
        assert!(units.len() > 1, "fixture split into temporal units");
        let mut sink = RecordSink::default();
        for (i, tu) in units.iter().enumerate() {
            if dec
                .process(
                    PipelinePacket::DataFrame(au_frame(tu, i as u64 * 33_000_000)),
                    &mut sink,
                )
                .await
                .is_err()
            {
                // Pre-Ampere NVDEC has no AV1 decoder: the first sequence fails.
                std::eprintln!("skipping: no AV1 decode on this GPU");
                return;
            }
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("flush");

        assert!(sink.dims.len() > 1, "AV1 clip decoded to several frames");
        assert!(sink.dims.iter().all(|&d| d == (640, 480)));
        assert_eq!(
            sink.caps,
            std::vec![Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(640),
                height: Dim::Fixed(480),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }]
        );
        let head = sink.luma_head.expect("luma read back");
        assert!(
            head.iter().any(|&b| b != head[0]),
            "decoded AV1 luma is uniform; decode likely failed"
        );
    }

    #[tokio::test]
    async fn flush_drops_held_pictures_and_resumes_on_an_idr_without_parameter_sets() {
        const SECOND_GOP_IDR: usize = 5;
        const SEEK_PTS_NS: u64 = 10_000_000_000;
        let Some(mut dec) = open_dec(VideoCodec::H264, 640, 480, 1) else {
            return;
        };
        let units = h264_units(H264_CLIP);
        let mut sink = RecordSink::default();
        for (i, au) in units[..SECOND_GOP_IDR - 1].iter().enumerate() {
            dec.process(
                PipelinePacket::DataFrame(au_frame(au, i as u64 * 33_000_000)),
                &mut sink,
            )
            .await
            .expect("decode AU");
        }
        dec.process(PipelinePacket::Flush, &mut sink)
            .await
            .expect("flush");
        let before_seek = sink.dims.len();
        // a demuxer seeking to the second GOP sends its IDR without the SPS and PPS
        let idr_alone: Vec<u8> = crate::annexb::nal_units(&units[SECOND_GOP_IDR])
            .filter(|nal| crate::annexb::h264_nal_type(nal) == Some(5))
            .flat_map(|nal| [&[0u8, 0, 0, 1][..], nal].concat())
            .collect();
        let resumed = core::iter::once(&idr_alone).chain(&units[SECOND_GOP_IDR + 1..]);
        let resumed_count = units.len() - SECOND_GOP_IDR;
        for (i, au) in resumed.enumerate() {
            dec.process(
                PipelinePacket::DataFrame(au_frame(au, SEEK_PTS_NS + i as u64 * 33_000_000)),
                &mut sink,
            )
            .await
            .expect("decode AU after the flush");
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("drain");
        assert_eq!(
            sink.dims.len() - before_seek,
            resumed_count,
            "every picture after the seek, none from before it"
        );
    }

    #[tokio::test]
    async fn an_access_unit_decodes_before_the_next_one_arrives() {
        let Some(mut dec) = open_dec(VideoCodec::H264, 640, 480, 0) else {
            return;
        };
        let units = h264_units(H264_CLIP);
        let mut sink = RecordSink::default();
        dec.process(PipelinePacket::DataFrame(au_frame(&units[0], 0)), &mut sink)
            .await
            .expect("decode the first access unit");
        assert_eq!(
            sink.dims.len(),
            1,
            "the IDR shows without waiting for the next picture"
        );
    }

    #[tokio::test]
    async fn display_delay_lags_output_by_the_configured_frames() {
        // Same stream, two display delays: the deeper one holds frames back in
        // the parser, so fewer have been emitted by the time the input ends.
        async fn decode(delay: u32) -> Option<(usize, usize, LatencyReport)> {
            let mut dec = open_dec(VideoCodec::H264, 640, 480, delay)?;
            let units = h264_units(H264_CLIP);
            let mut sink = RecordSink::default();
            for (i, au) in units.iter().enumerate() {
                dec.process(
                    PipelinePacket::DataFrame(au_frame(au, i as u64 * 33_000_000)),
                    &mut sink,
                )
                .await
                .expect("decode AU");
            }
            let before_flush = sink.dims.len();
            dec.process(PipelinePacket::Eos, &mut sink)
                .await
                .expect("flush");
            Some((before_flush, sink.dims.len(), dec.latency()))
        }

        const LOW_DELAY: u32 = 1;
        const DEEP_DELAY: u32 = 8;
        let Some((low_before, low_total, low_latency)) = decode(LOW_DELAY).await else {
            return;
        };
        let (deep_before, deep_total, deep_latency) =
            decode(DEEP_DELAY).await.expect("second decoder");
        assert!(
            low_total > 0 && low_total == deep_total,
            "same frame count either way, got {low_total} vs {deep_total}"
        );
        // The parser holds frames back before displaying; how many it can hold is
        // also bounded by the decode-surface pool, so assert the lag, not a count.
        assert!(
            low_before > deep_before,
            "a deeper display delay must lag: {low_before} of {low_total} emitted at delay 1 vs {deep_before} at delay 8"
        );
        let extra = DEEP_DELAY - LOW_DELAY;
        let extra_latency =
            LatencyReport::held_pictures(extra, extra, Rate::Fixed(OPEN_DEC_FRAMERATE_Q16));
        assert_eq!(
            deep_latency.min_ns - low_latency.min_ns,
            extra_latency.min_ns,
            "the deeper delay reports its extra pictures: {low_latency:?} vs {deep_latency:?}"
        );
    }

    // --- On-hardware round trip (RTX 3060): encode an NV12 CUDA surface with the
    // native NvEnc, then decode the Annex-B back through NvDec to NV12 in CUDA
    // device memory. Exercises the whole native loop; skips with no GPU. Needs the
    // `nvenc` feature for the encode leg. ---

    #[cfg(feature = "nvenc")]
    #[tokio::test]
    async fn nvenc_to_nvdec_round_trip_on_gpu() {
        gpu_round_trip(VideoCodec::H264).await;
    }

    #[cfg(feature = "nvenc")]
    #[tokio::test]
    async fn nvenc_to_nvdec_hevc_round_trip_on_gpu() {
        gpu_round_trip(VideoCodec::H265).await;
    }

    /// CUDA driver FFI to synthesize an NV12 surface for the encode leg and to
    /// read a decoded luma plane back for verification. The allocate / upload
    /// half is only used by the `nvenc` round trips.
    mod cu {
        #[cfg(feature = "nvenc")]
        pub(super) use crate::cuda_driver_ffi::{
            cu_ctx_create, cu_ctx_destroy, cu_device_get, cu_init, cu_mem_alloc, cu_mem_free,
            cu_memcpy_htod,
        };
        pub(super) use crate::cuda_driver_ffi::{
            cu_ctx_pop_current, cu_ctx_push_current, cu_memcpy_dtoh,
        };
    }

    #[cfg(feature = "nvenc")]
    #[derive(Debug)]
    struct DevAlloc {
        dptr: u64,
        ctx: u64,
    }
    #[cfg(feature = "nvenc")]
    impl CudaKeepAlive for DevAlloc {}
    #[cfg(feature = "nvenc")]
    impl Drop for DevAlloc {
        fn drop(&mut self) {
            // SAFETY: free on the allocating context; best-effort.
            unsafe {
                let _ = cu::cu_ctx_push_current(self.ctx as *mut core::ffi::c_void);
                let _ = cu::cu_mem_free(self.dptr);
                let mut popped = core::ptr::null_mut();
                let _ = cu::cu_ctx_pop_current(&mut popped);
            }
        }
    }

    #[cfg(feature = "nvenc")]
    async fn gpu_round_trip(codec: VideoCodec) {
        use crate::nvenc::NvEnc;
        // One NVENC session at a time across this binary's test threads.
        let _lock = crate::nvenc::tests::encode_session_lock().await;
        use g2g_core::frame::Frame;
        use g2g_core::FrameTiming;

        const W: u32 = 320;
        const H: u32 = 240;
        let (w, h) = (W as usize, H as usize);
        let size = w * h * 3 / 2;

        // Bring up a context for the encode leg's source surfaces.
        // SAFETY: standard CUDA driver bring-up; each result is checked and the
        // path bails before using a handle on failure.
        let ctx = unsafe {
            if cu::cu_init(0) != 0 {
                std::eprintln!("skipping: cuInit failed (no NVIDIA GPU)");
                return;
            }
            let mut dev = 0i32;
            if cu::cu_device_get(&mut dev, 0) != 0 {
                std::eprintln!("skipping: no CUDA device");
                return;
            }
            let mut ctx: *mut core::ffi::c_void = core::ptr::null_mut();
            if cu::cu_ctx_create(&mut ctx, 0, dev) != 0 || ctx.is_null() {
                std::eprintln!("skipping: cuCtxCreate failed");
                return;
            }
            ctx as u64
        };
        struct CtxGuard(u64);
        impl Drop for CtxGuard {
            fn drop(&mut self) {
                // SAFETY: the context created just above, destroyed once.
                unsafe {
                    let _ = cu::cu_ctx_destroy(self.0 as *mut core::ffi::c_void);
                }
            }
        }
        let _ctx_guard = CtxGuard(ctx);

        // A moving NV12 pattern as a CUDA-resident frame for the encoder.
        let make_frame = |seq: u64| -> Option<Frame> {
            let mut host = alloc::vec![0u8; size];
            for y in 0..h {
                for x in 0..w {
                    host[y * w + x] = ((x + y + seq as usize * 9) & 0xff) as u8;
                }
            }
            for c in &mut host[w * h..] {
                *c = 128;
            }
            // SAFETY: alloc + upload one NV12 surface in `ctx`; `host` outlives it.
            unsafe {
                let _ = cu::cu_ctx_push_current(ctx as *mut core::ffi::c_void);
                let mut dptr = 0u64;
                let ok = cu::cu_mem_alloc(&mut dptr, size) == 0
                    && cu::cu_memcpy_htod(dptr, host.as_ptr() as *const core::ffi::c_void, size)
                        == 0;
                let mut popped = core::ptr::null_mut();
                let _ = cu::cu_ctx_pop_current(&mut popped);
                if !ok {
                    return None;
                }
                Some(Frame::new(
                    MemoryDomain::Cuda(OwnedCudaBuffer::new(
                        dptr,
                        dptr + (w * h) as u64,
                        W,
                        W,
                        W,
                        H,
                        ctx,
                        crate::cudadeviceid::DEFAULT_CUDA_DEVICE_ID,
                        Arc::new(DevAlloc { dptr, ctx }),
                    )),
                    FrameTiming {
                        pts_ns: seq * 33_000_000,
                        ..FrameTiming::default()
                    },
                    seq,
                ))
            }
        };

        // Sink collecting H.264 Annex-B access units (System memory).
        #[derive(Default)]
        struct AuSink {
            aus: Vec<Vec<u8>>,
        }
        impl OutputSink for AuSink {
            fn poll_push(
                &mut self,
                _cx: &mut core::task::Context<'_>,
                packet_slot: &mut Option<PipelinePacket>,
            ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
                let packet = packet_slot.take().expect("poll_push without a packet");
                core::task::Poll::Ready({
                    if let PipelinePacket::DataFrame(f) = packet {
                        if let Some(s) = f.domain.as_system_slice() {
                            self.aus.push(s.to_vec());
                        }
                    }
                    Ok(g2g_core::PushOutcome::Accepted)
                })
            }
        }

        let nv12_caps = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut enc = NvEnc::new().with_codec(codec);
        enc.configure_pipeline(&nv12_caps).unwrap();
        let mut au_sink = AuSink::default();
        for i in 0..10u64 {
            let Some(frame) = make_frame(i) else {
                std::eprintln!("skipping: CUDA alloc/upload failed");
                return;
            };
            if enc
                .process(PipelinePacket::DataFrame(frame), &mut au_sink)
                .await
                .is_err()
            {
                std::eprintln!("skipping: NVENC unavailable on this host");
                return;
            }
        }
        enc.process(PipelinePacket::Eos, &mut au_sink)
            .await
            .unwrap();
        assert!(
            !au_sink.aus.is_empty(),
            "NVENC produced access units to decode"
        );

        // Decode the Annex-B back through the native NvDec; capture NV12 Cuda
        // frames and verify geometry + that the luma plane holds real content.
        #[derive(Default)]
        struct CudaSink {
            caps: Vec<Caps>,
            dims: Vec<(u32, u32)>,
            luma_varied: bool,
            count: usize,
        }
        impl OutputSink for CudaSink {
            fn poll_push(
                &mut self,
                _cx: &mut core::task::Context<'_>,
                packet_slot: &mut Option<PipelinePacket>,
            ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
                let packet = packet_slot.take().expect("poll_push without a packet");
                core::task::Poll::Ready({
                    match packet {
                        PipelinePacket::CapsChanged(c) => self.caps.push(c),
                        PipelinePacket::DataFrame(f) => {
                            if let MemoryDomain::Cuda(buf) = &f.domain {
                                self.dims.push((buf.width, buf.height));
                                self.count += 1;
                                // Download the first 64 luma bytes; a real decoded
                                // frame is not uniform.
                                if !self.luma_varied {
                                    let mut row = alloc::vec![0u8; 64];
                                    // SAFETY: `buf.luma_ptr` is a valid device ptr
                                    // in `buf.context`; copy a small prefix out.
                                    unsafe {
                                        let _ = cu::cu_ctx_push_current(
                                            buf.context as *mut core::ffi::c_void,
                                        );
                                        let _ = cu::cu_memcpy_dtoh(
                                            row.as_mut_ptr() as *mut core::ffi::c_void,
                                            buf.luma_ptr,
                                            row.len(),
                                        );
                                        let mut popped = core::ptr::null_mut();
                                        let _ = cu::cu_ctx_pop_current(&mut popped);
                                    }
                                    if row.iter().any(|&b| b != row[0]) {
                                        self.luma_varied = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    Ok(g2g_core::PushOutcome::Accepted)
                })
            }
        }

        let mut dec = NvDec::new();
        let in_caps = Caps::CompressedVideo {
            codec,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        if dec.configure_pipeline(&in_caps).is_err() {
            std::eprintln!("skipping: NVDEC unavailable on this host");
            return;
        }
        let mut cuda_sink = CudaSink::default();
        for au in &au_sink.aus {
            let f = Frame::from_system_bytes(au.clone(), FrameTiming::default(), 0);
            dec.process(PipelinePacket::DataFrame(f), &mut cuda_sink)
                .await
                .expect("decode AU");
        }
        dec.process(PipelinePacket::Eos, &mut cuda_sink)
            .await
            .expect("flush decoder");

        assert!(
            cuda_sink.count > 0,
            "NvDec produced decoded NV12 CUDA frames"
        );
        assert_eq!(
            cuda_sink.caps,
            std::vec![Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(W),
                height: Dim::Fixed(H),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }],
            "NV12 output caps announced once at the decoded geometry"
        );
        assert!(
            cuda_sink.dims.iter().all(|&d| d == (W, H)),
            "every decoded frame is {W}x{H}, got {:?}",
            cuda_sink.dims
        );
        assert!(
            cuda_sink.luma_varied,
            "decoded luma holds real (non-uniform) content"
        );
    }
}
