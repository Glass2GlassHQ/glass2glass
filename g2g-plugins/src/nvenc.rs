// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Native NVENC H.264 encode element (`nvenc` feature): the zero-copy,
//! device-resident counterpart of [`crate::ffmpegenc::FfmpegVideoEnc`]. Where the
//! ffmpeg encoder takes system-memory I420 and copies it into libavcodec, this
//! element ingests an NVDEC/CUDA NV12 surface ([`MemoryDomain::Cuda`]) *in place*
//! and drives the NVIDIA Video Codec SDK (`nvEncodeAPI`) directly, so the pixels
//! never leave the GPU. It is the encode-side mirror of the `CudaToWgpu`
//! bridge (which imports NVDEC output for wgpu): here the NVDEC output is handed
//! straight to NVENC, closing the native `NvdecCuda -> NvEnc` loop with no PCIe
//! download.
//!
//! `Caps::RawVideo{Nv12}` in, `Caps::CompressedVideo{H264}` Annex-B out. Caps do
//! not encode the memory domain, so negotiation is identical to a system-memory
//! encoder; at runtime the frame must be `MemoryDomain::Cuda` (an `UnsupportedDomain`
//! error otherwise, the symmetric contract `FfmpegVideoEnc` upholds for `System`).
//! The incoming `OwnedCudaBuffer` must be a contiguous NV12 surface (chroma at
//! `luma_ptr + luma_pitch * height`, a single base pointer + pitch), which is how
//! NVDEC lays out its hwframe pool; NVENC registers that one device pointer.
//! On Windows an NV12 `MemoryDomain::D3D11Texture` (eg from `d3d11convert`) is
//! accepted too: the session then opens on the texture's `ID3D11Device` and
//! NVENC registers the texture itself, with no CUDA involved.
//!
//! Bindings are a thin hand-rolled FFI linking `libnvidia-encode` and `libcuda`
//! directly (no `cudarc`), matching the decision in DESIGN-C3-cuda.md §6 and the
//! [`crate::cuda`] module: the SDK's giant version-tagged structs are transcribed
//! `#[repr(C)]` with compile-time size assertions checked against the installed
//! `nvEncodeAPI.h` (SDK 13.0), and the one field-heavy codec-config union is left
//! opaque (the driver fills it via `nvEncGetEncodePresetConfigEx`, we only tweak
//! rate control / GOP). The session opens lazily on the first frame, on that
//! frame's `CUcontext`, so it runs in the same context as the NVDEC source.
//!
//! Low latency by default, like `FfmpegVideoEnc`: preset P4 + the LOW_LATENCY
//! tuning info, CBR, no B-frames (`frameIntervalP = 1`), and an *infinite GOP* so
//! IDRs are emitted only on demand (the first frame, and on a downstream PLI via
//! [`Reconfigure::ForceKeyframe`]); each forced IDR carries in-band SPS/PPS
//! (`OUTPUT_SPSPPS`), the Annex-B parameter sets a network sink expects. A file /
//! seekable target instead sets `gop-size` for periodic IDRs and
//! `repeat-sequence-header` so each of them carries its own SPS/PPS. The NV12
//! nanosecond PTS round-trips through NVENC's `inputTimeStamp`.
//!
//! 10-bit: a [`RawVideoFormat::P010`] input (NVDEC's 10-bit surface) encodes as
//! HEVC Main 10 (`YUV420_10BIT` input format, the Main10 profile GUID and a
//! 10-bit input/output depth in the codec config). NVENC has no 10-bit H.264, so
//! P010 with `codec=h264` is rejected at configure.
//!
//! Colour: the negotiated caps' colorimetry goes into the SPS / VPS VUI colour
//! description (`NV_ENC_CONFIG_*_VUI_PARAMETERS`, whose colour fields are the CICP
//! codepoints) and rides onto the compressed output caps. An RGBA input is colour
//! converted inside NVENC with a matrix the SDK does not expose, so only its
//! primaries and transfer are written, the matrix as unspecified and the range at
//! H.264's own default; an untagged input writes no video signal type at all.
//!
//! Threading: the encoder is a raw session handle plus a CUDA context, driven
//! through `&mut self` only and never shared; `unsafe impl Send` rests on the
//! same ownership-transfer contract as `FfmpegVideoEnc` / `FfmpegVideoDec`.
//!
//! The output bitstream buffer is pooled (created once at session open, reused
//! every frame), and the target bitrate retargets a live session via
//! `nvEncReconfigureEncoder`: a `set_property("bitrate", ..)` (e.g. a
//! WebRTC BWE drop) is applied before the next frame with no session re-open.
//!
//! A CPU-side NV12 source is fed in via the `CudaUpload` converter, which the
//! domain auto-plug splices ahead of this Cuda-only encoder (`input_domains`
//! declares `{Cuda}`); the encoder itself stays device-resident.
//!
//! Deferred (v1): mid-stream resolution reconfigure.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use alloc::sync::Arc;

use g2g_core::caps::framerate_q16_to_fraction;
use g2g_core::memory::{CudaKeepAlive, DomainSet, MemoryDomainKind, OwnedCudaBuffer};
#[cfg(target_os = "windows")]
use g2g_core::OwnedD3D11Texture;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    HardwareError, MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PixelAspect, PropError, PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, VideoCodec,
};

use crate::display_aspect::display_aspect;
use crate::scte35::SpliceKeyframes;

/// Default constant target bitrate (bits/second). 4 Mbps, a 1080p30 default that
/// matches [`crate::ffmpegenc`].
const DEFAULT_BITRATE_BPS: u32 = 4_000_000;
const DEFAULT_FRAMERATE: (u32, u32) = (30, 1);
/// Default GOP: negative means infinite, so IDRs are emitted only on demand (the
/// low-latency live model). gst-nvcodec spells the same knob `gop-size`.
const DEFAULT_GOP_SIZE: i32 = -1;
// the H.264 and HEVC limit on max_num_ref_frames
const MAX_REFERENCE_FRAMES: u32 = 16;

/// Native H.264 encoder over the NVIDIA Video Codec SDK. NV12 CUDA surfaces in,
/// H.264 Annex-B out. See the module docs.
///
/// # Example
///
/// ```no_run
/// use g2g_core::VideoCodec;
/// use g2g_plugins::nvenc::NvEnc;
///
/// let encoder = NvEnc::new()
///     .with_codec(VideoCodec::H265)
///     .with_bitrate(6_000_000)
///     .with_gop_size(60);
/// ```
pub struct NvEnc {
    width: u32,
    height: u32,
    framerate: Rate,
    /// Negotiated input pixel format: NV12 (the NVDEC hwframe domain), P010 (its
    /// 10-bit sibling) or a packed 8-bit RGBA (the GPU-render domain, e.g. via
    /// `WgpuToCuda`). NVENC color converts RGBA internally.
    input_format: RawVideoFormat,
    /// Output codec: H.264 (default) or HEVC (H.265). Both are NVENC-encodable on
    /// Ampere/3060; AV1 needs RTX 40-series. The encode path is identical bar the
    /// codec GUID and the announced output caps.
    codec: VideoCodec,
    /// How the negotiated input's samples map to colour, as
    /// [`coded_colorimetry`] narrows it to what the encoded YUV really is.
    /// Written into the SPS VUI colour description and carried on the output caps.
    colorimetry: g2g_core::Colorimetry,
    // set as the display aspect NVENC derives the VUI sample aspect from, and carried on the output caps
    pixel_aspect: PixelAspect,
    bitrate_bps: u32,
    /// Frames between IDRs; negative means an infinite GOP (IDRs on demand only).
    gop_size: i32,
    /// Write SPS/PPS ahead of every IDR (`repeatSPSPPS`), so a periodic IDR is a
    /// self-contained entry point.
    repeat_sequence_header: bool,
    // 0 keeps the preset's count
    reference_frames: u32,
    // input timestamps of the frames since the last IDR that can still be references, oldest first
    reference_pts: alloc::collections::VecDeque<u64>,
    invalidate_from_pts_ns: Option<u64>,
    /// The settings currently programmed into the open session. The targets are
    /// applied at session open and re-applied live via `nvEncReconfigureEncoder`
    /// when they diverge (runtime retarget for an adaptive sink, e.g. a
    /// WebRTC BWE drop). `None` until a session is open.
    applied: Option<LiveConfig>,
    /// Open NVENC session (lazy): the SDK function table, the encoder handle, and
    /// the device it was opened on. `None` until the first frame.
    session: Option<Session>,
    /// Monotonic input frame index stamped into `NV_ENC_PIC_PARAMS::frameIdx`.
    frame_no: u32,
    emitted: u64,
    caps_sent: bool,
    input_arrivals: crate::ptsmap::PendingByPts<u64>,
    /// Latched IDR request. Starts `true` so the very first frame is a keyframe;
    /// a downstream PLI re-latches it.
    force_keyframe: bool,
    splice_keyframes: SpliceKeyframes,
    configured: bool,
}

/// The rate-control / GOP settings programmed into a live session, so a change
/// to any of them is spotted and re-applied before the next frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LiveConfig {
    bitrate_bps: u32,
    gop_size: i32,
    repeat_sequence_header: bool,
}

/// A live NVENC session: the loaded API function table, the opaque encoder
/// handle, and the device the handle and all input surfaces live on.
struct Session {
    funcs: Box<ffi::NvEncodeApiFunctionList>,
    encoder: *mut core::ffi::c_void,
    device: SessionDevice,
    /// Output bitstream buffer, created once at session open and reused every
    /// frame: NVENC runs in sync mode (one locked + copied output per
    /// encode), so a single buffer suffices and the per-frame create / destroy
    /// the v1 path paid is gone. Destroyed with the session.
    output: *mut core::ffi::c_void,
    /// Input surfaces registered with NVENC, oldest first. An upstream pool hands
    /// the same few surfaces round, so each is registered once, not every frame.
    registrations: alloc::collections::VecDeque<InputRegistration>,
}

enum SessionDevice {
    Cuda {
        context: u64,
        /// Shared-ownership pin on the producer of the first input frame, so the CUDA
        /// `context` (owned upstream, eg by a `CudaUpload` or `NvDec`) outlives this
        /// session. Without it a producer that created the context can be torn down
        /// (destroying the context) before `Drop` here destroys the encoder in it, a
        /// use-after-free when the producer and encoder run in separate runner arms.
        _keep_alive: Arc<dyn CudaKeepAlive>,
    },
    // the first frame: its keep-alive pins the texture, and its device is the session's ID3D11Device
    #[cfg(target_os = "windows")]
    D3D11(OwnedD3D11Texture),
}

impl SessionDevice {
    fn of(input: EncodeInput<'_>) -> Self {
        match input {
            EncodeInput::Cuda(buf) => Self::Cuda {
                context: buf.context,
                _keep_alive: buf.keep_alive_arc(),
            },
            #[cfg(target_os = "windows")]
            EncodeInput::D3D11(texture) => Self::D3D11(texture.clone()),
        }
    }

    fn device_type_and_handle(&self) -> (u32, *mut core::ffi::c_void) {
        match self {
            Self::Cuda { context, .. } => (
                ffi::NV_ENC_DEVICE_TYPE_CUDA,
                *context as *mut core::ffi::c_void,
            ),
            #[cfg(target_os = "windows")]
            Self::D3D11(texture) => (
                ffi::NV_ENC_DEVICE_TYPE_DIRECTX,
                texture.device as *mut core::ffi::c_void,
            ),
        }
    }

    fn opened_on(&self, input: EncodeInput<'_>) -> bool {
        match (self, input) {
            (Self::Cuda { context, .. }, EncodeInput::Cuda(buf)) => *context == buf.context,
            #[cfg(target_os = "windows")]
            (Self::D3D11(first), EncodeInput::D3D11(texture)) => first.device == texture.device,
            #[cfg(target_os = "windows")]
            _ => false,
        }
    }

    fn make_current(&self) -> Result<Option<ContextGuard>, G2gError> {
        match self {
            Self::Cuda { context, .. } => ContextGuard::push(*context).map(Some),
            #[cfg(target_os = "windows")]
            Self::D3D11(_) => Ok(None),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum EncodeInput<'a> {
    Cuda(&'a OwnedCudaBuffer),
    #[cfg(target_os = "windows")]
    D3D11(&'a OwnedD3D11Texture),
}

impl EncodeInput<'_> {
    fn resource(self) -> InputResource {
        match self {
            Self::Cuda(buf) => InputResource {
                resource_type: ffi::NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR,
                resource: buf.luma_ptr,
                pitch: buf.luma_pitch,
                sub_resource_index: 0,
            },
            // nvEncodeAPI.h: a DirectX resource registers with a pitch of 0
            #[cfg(target_os = "windows")]
            Self::D3D11(texture) => InputResource {
                resource_type: ffi::NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX,
                resource: texture.texture,
                pitch: 0,
                sub_resource_index: texture.subresource,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InputResource {
    resource_type: u32,
    resource: u64,
    pitch: u32,
    sub_resource_index: u32,
}

/// One input surface's NVENC registration and the surface it registers.
struct InputRegistration {
    resource: InputResource,
    buffer_format: u32,
    handle: *mut core::ffi::c_void,
}

// dxgiformat.h
#[cfg(target_os = "windows")]
const DXGI_FORMAT_NV12: u32 = 103;

/// Registrations kept before the oldest is released for a new surface. Covers
/// the decode and upload pools upstream, so a steady stream registers nothing.
const MAX_INPUT_REGISTRATIONS: usize = 32;

// SAFETY: `Session` holds raw NVENC/CUDA handles. The runner moves `NvEnc`
// between worker tasks but drives it through `&mut self` only (never
// concurrently), so the handles are owned and moved, never aliased, the same
// contract upheld by `FfmpegVideoEnc` / `FfmpegVideoDec`.
unsafe impl Send for NvEnc {}

impl core::fmt::Debug for NvEnc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NvEnc")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("bitrate_bps", &self.bitrate_bps)
            .field("open", &self.session.is_some())
            .field("emitted", &self.emitted)
            .field("configured", &self.configured)
            .finish()
    }
}

impl Default for NvEnc {
    fn default() -> Self {
        Self::new()
    }
}

impl NvEnc {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            framerate: Rate::Any,
            input_format: RawVideoFormat::Nv12,
            codec: VideoCodec::H264,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            bitrate_bps: DEFAULT_BITRATE_BPS,
            gop_size: DEFAULT_GOP_SIZE,
            repeat_sequence_header: false,
            reference_frames: 0,
            applied: None,
            session: None,
            frame_no: 0,
            emitted: 0,
            caps_sent: false,
            input_arrivals: Default::default(),
            force_keyframe: true,
            splice_keyframes: SpliceKeyframes::default(),
            reference_pts: alloc::collections::VecDeque::new(),
            invalidate_from_pts_ns: None,
            configured: false,
        }
    }

    /// Set the constant target bitrate (bits/second). Default 4 Mbps.
    pub fn with_bitrate(mut self, bps: u32) -> Self {
        self.bitrate_bps = bps.max(1);
        self
    }

    /// Select the output codec: [`VideoCodec::H264`] (default) or
    /// [`VideoCodec::H265`] (HEVC). Other codecs are rejected at configure.
    pub fn with_codec(mut self, codec: VideoCodec) -> Self {
        self.codec = codec;
        self
    }

    /// Frames between IDRs. Negative (the default) means an infinite GOP: IDRs
    /// only on demand (the first frame and each downstream PLI). Also the
    /// `gop-size` property, applied live.
    pub fn with_gop_size(mut self, frames: i32) -> Self {
        self.gop_size = frames;
        self
    }

    /// Write SPS/PPS ahead of every IDR (NVENC's `repeatSPSPPS`), so a periodic
    /// IDR is a self-contained entry point. Also the `repeat-sequence-header`
    /// property, applied live.
    pub fn with_repeat_sequence_header(mut self, repeat: bool) -> Self {
        self.repeat_sequence_header = repeat;
        self
    }

    /// Force the next encoded picture to be an IDR with in-band SPS/PPS.
    pub fn force_keyframe(&mut self) {
        self.force_keyframe = true;
    }

    /// The settings this element wants programmed into the session.
    fn live_config(&self) -> LiveConfig {
        LiveConfig {
            bitrate_bps: self.bitrate_bps,
            gop_size: self.gop_size,
            repeat_sequence_header: self.repeat_sequence_header,
        }
    }

    /// `NV_ENC_CONFIG::gopLength` / the codec config's `idrPeriod` for the
    /// configured GOP: a negative `gop-size` is NVENC's infinite GOP.
    fn gop_length(&self) -> u32 {
        if self.gop_size < 0 {
            ffi::NVENC_INFINITE_GOPLENGTH
        } else {
            (self.gop_size as u32).max(1)
        }
    }

    /// True when the negotiated input is the 10-bit semi-planar surface.
    fn is_ten_bit(&self) -> bool {
        self.input_format == RawVideoFormat::P010
    }

    /// The NVENC encode GUID for the selected codec.
    fn encode_guid(&self) -> ffi::Guid {
        match self.codec {
            VideoCodec::H265 => ffi::NV_ENC_CODEC_HEVC_GUID,
            _ => ffi::NV_ENC_CODEC_H264_GUID,
        }
    }

    /// Count of H.264 access units emitted.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// The bitrate currently programmed into the live session's rate control (`0`
    /// before the session opens). Diverges from the target ([`with_bitrate`] /
    /// `set_property("bitrate")`) only between a retarget request and the next
    /// encoded frame, which re-applies it. Exposed for observability / tests.
    ///
    /// [`with_bitrate`]: Self::with_bitrate
    pub fn applied_bitrate_bps(&self) -> u32 {
        self.applied.map(|a| a.bitrate_bps).unwrap_or(0)
    }

    /// The accepted input formats: NV12 (the NVDEC hwframe domain), its 10-bit
    /// sibling P010, and packed 8-bit RGBA (the GPU-render domain). NVENC color
    /// converts RGBA internally.
    fn input_formats() -> [RawVideoFormat; 3] {
        [
            RawVideoFormat::Nv12,
            RawVideoFormat::P010,
            RawVideoFormat::Rgba8,
        ]
    }

    /// Open-geometry input caps, one alternative per accepted format.
    fn input_caps_set() -> CapsSet {
        CapsSet::from_alternatives(
            Self::input_formats()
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
        )
    }

    /// The NVENC input buffer format for the negotiated input. RGBA maps to
    /// `ABGR` (NVENC's word-ordered `A8B8G8R8` is byte order R,G,B,A, exactly
    /// wgpu's `Rgba8`); `Bgra8` maps to `ARGB`.
    fn nv_buffer_format(&self) -> u32 {
        match self.input_format {
            RawVideoFormat::Rgba8 => ffi::NV_ENC_BUFFER_FORMAT_ABGR,
            RawVideoFormat::Bgra8 => ffi::NV_ENC_BUFFER_FORMAT_ARGB,
            RawVideoFormat::P010 => ffi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT,
            _ => ffi::NV_ENC_BUFFER_FORMAT_NV12,
        }
    }

    fn output_caps(&self) -> Caps {
        Caps::CompressedVideo {
            codec: self.codec,
            width: Dim::Fixed(self.width),
            height: Dim::Fixed(self.height),
            framerate: self.framerate.clone(),
            colorimetry: self.colorimetry,
            pixel_aspect: self.pixel_aspect,
            alignment: g2g_core::BitstreamAlignment::AccessUnit,
        }
    }

    /// Frames per second as `(num, den)` from the negotiated framerate,
    /// defaulting to 30/1.
    fn framerate_fraction(&self) -> (u32, u32) {
        match self.framerate {
            Rate::Fixed(q16) if q16 > 0 => framerate_q16_to_fraction(q16),
            _ => DEFAULT_FRAMERATE,
        }
    }

    /// Open the NVENC session on `context` (lazy, first frame). Loads the API
    /// function table, opens a CUDA encode session, pulls the low-latency preset
    /// config, tweaks rate control + GOP, and initializes the encoder for the
    /// negotiated geometry. Fails loud (`HardwareError::Other`) if NVENC is
    /// unavailable so the caller can fall back to `FfmpegVideoEnc`.
    fn open_session(&mut self, input: EncodeInput<'_>) -> Result<(), G2gError> {
        if let Some(file) = missing_driver_library() {
            return Err(G2gError::Hardware(HardwareError::LibraryNotFound(file)));
        }
        let device = SessionDevice::of(input);
        let encode_guid = self.encode_guid();
        // Load the SDK dispatch table.
        let mut funcs: Box<ffi::NvEncodeApiFunctionList> =
            // SAFETY: the function-list struct is plain old data; all-zero is the valid
            // "unset" state we then version-tag before NvEncodeAPICreateInstance fills it.
            Box::new(unsafe { core::mem::zeroed() });
        funcs.version = ffi::NV_ENCODE_API_FUNCTION_LIST_VER;
        // SAFETY: `funcs` is a zeroed, version-tagged function-list struct; the
        // SDK fills it with entry points and only reads `version`.
        nvchk(unsafe { ffi::nv_encode_api_create_instance(funcs.as_mut()) })?;

        // Everything below runs in a CUDA session's context (push now, pop at the end).
        let _ctx = device.make_current()?;

        // SAFETY: the NVENC param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then version-tag.
        let mut open: ffi::OpenEncodeSessionExParams = unsafe { core::mem::zeroed() };
        open.version = ffi::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        (open.device_type, open.device) = device.device_type_and_handle();
        open.api_version = ffi::NVENCAPI_VERSION;
        let open_fn = funcs.nv_enc_open_encode_session_ex.ok_or(hw())?;
        let mut encoder: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: `open` is fully initialized and version-tagged; on success
        // `encoder` receives a valid session handle.
        nvchk(unsafe { open_fn(&mut open, &mut encoder) })?;
        if encoder.is_null() {
            return Err(hw());
        }

        // Build the session now so a failure below still destroys the handle on
        // drop. `output` is filled once the bitstream buffer is created below.
        self.session = Some(Session {
            funcs,
            encoder,
            device,
            output: core::ptr::null_mut(),
            registrations: alloc::collections::VecDeque::new(),
        });

        // Pull the low-latency preset config (the driver fills the codec-specific
        // union for us), then tweak rate control + GOP.
        let funcs = &self.session.as_ref().unwrap().funcs;
        // SAFETY: the NVENC param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then version-tag.
        let mut preset: ffi::PresetConfig = unsafe { core::mem::zeroed() };
        preset.version = ffi::NV_ENC_PRESET_CONFIG_VER;
        preset.preset_cfg.version = ffi::NV_ENC_CONFIG_VER;
        let preset_fn = funcs.nv_enc_get_encode_preset_config_ex.ok_or(hw())?;
        // SAFETY: valid encoder handle; GUIDs passed by value per the C ABI; the
        // driver writes the filled config into `preset.preset_cfg`.
        nvchk(unsafe {
            preset_fn(
                encoder,
                encode_guid,
                ffi::NV_ENC_PRESET_P4_GUID,
                ffi::NV_ENC_TUNING_INFO_LOW_LATENCY,
                &mut preset,
            )
        })?;

        let mut config = preset.preset_cfg;
        self.fill_encode_config(&mut config);

        // SAFETY: the NVENC param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then version-tag.
        let mut init: ffi::InitializeParams = unsafe { core::mem::zeroed() };
        self.fill_init_params(&mut init, &mut config)?;
        let init_fn = funcs.nv_enc_initialize_encoder.ok_or(hw())?;
        // SAFETY: valid encoder handle; `init` and the `config` it points at are
        // fully initialized and live across this call (the driver copies them).
        nvchk(unsafe { init_fn(encoder, &mut init) })?;
        self.applied = Some(self.live_config());

        // Create the reusable output bitstream buffer once (M277): sync-mode
        // encode locks + copies + unlocks one output per frame, so one buffer
        // serves the whole session. Destroyed with the session.
        let funcs = &self.session.as_ref().unwrap().funcs;
        let create_fn = funcs.nv_enc_create_bitstream_buffer.ok_or(hw())?;
        // SAFETY: the NVENC param structs are plain old data; all-zero is valid
        // until version-tagged.
        let mut create_bs: ffi::CreateBitstreamBuffer = unsafe { core::mem::zeroed() };
        create_bs.version = ffi::NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        // SAFETY: valid encoder + version-tagged struct.
        nvchk(unsafe { create_fn(encoder, &mut create_bs) })?;
        self.session.as_mut().unwrap().output = create_bs.bitstream_buffer;
        Ok(())
    }

    /// Fill an `NV_ENC_CONFIG` (from the preset) with this element's rate control
    /// and GOP structure. Shared by [`open_session`](Self::open_session) and the
    /// live [`reconfigure_bitrate`](Self::reconfigure_bitrate) so the two stay in
    /// lock-step.
    fn fill_encode_config(&self, config: &mut ffi::Config) {
        config.version = ffi::NV_ENC_CONFIG_VER;
        config.rc_params.version = ffi::NV_ENC_RC_PARAMS_VER;
        // Default is an infinite GOP: IDRs only on demand (first frame +
        // downstream PLI), the low-latency live-streaming model. A finite
        // `gop-size` inserts periodic IDRs instead. No B-frames.
        let gop = self.gop_length();
        config.gop_length = gop;
        config.frame_interval_p = 1;
        // Constant bitrate at the configured target.
        config.rc_params.rate_control_mode = ffi::NV_ENC_PARAMS_RC_CBR;
        config.rc_params.average_bit_rate = self.bitrate_bps;
        config.rc_params.max_bit_rate = self.bitrate_bps;
        // nvenc's default VBV lets the first IDR take about half a second of bitrate, and a one-frame VBV is treated like the default
        const VBV_FRAMES: u64 = 2;
        let (rate_num, rate_den) = self.framerate_fraction();
        let vbv_bits =
            u64::from(self.bitrate_bps) * VBV_FRAMES * u64::from(rate_den) / u64::from(rate_num);
        config.rc_params.vbv_buffer_size = u32::try_from(vbv_bits).unwrap_or(u32::MAX);
        config.rc_params.vbv_initial_delay = config.rc_params.vbv_buffer_size;

        // The codec-specific arm of the config union: IDR period (NVENC leaves
        // it at the preset's value otherwise, so a finite gopLength alone would
        // not give periodic IDRs), the repeat-SPS/PPS bit, the pixel depth, and
        // the VUI colour description.
        let depth = if self.is_ten_bit() {
            ffi::NV_ENC_BIT_DEPTH_10
        } else {
            ffi::NV_ENC_BIT_DEPTH_8
        };
        match self.codec {
            VideoCodec::H265 => {
                if self.is_ten_bit() {
                    config.profile_guid = ffi::NV_ENC_HEVC_PROFILE_MAIN10_GUID;
                }
                // SAFETY: `encode_codec_config` is the `NV_ENC_CODEC_CONFIG`
                // union; `ConfigHevc` is its HEVC member, no larger than the
                // union, and the preset call left a valid HEVC config there.
                let hevc = unsafe {
                    &mut *(config.encode_codec_config.as_mut_ptr() as *mut ffi::ConfigHevc)
                };
                hevc.idr_period = gop;
                if self.reference_frames != 0 {
                    hevc.max_num_ref_frames_in_dpb = self.reference_frames;
                }
                set_flag(
                    &mut hevc.bitfields,
                    ffi::NV_ENC_HEVC_REPEAT_SPSPPS_BIT,
                    self.repeat_sequence_header,
                );
                hevc.input_bit_depth = depth;
                hevc.output_bit_depth = depth;
                fill_vui_color(&mut hevc.vui, self.colorimetry);
            }
            _ => {
                // SAFETY: as above, for the union's H.264 member.
                let h264 = unsafe {
                    &mut *(config.encode_codec_config.as_mut_ptr() as *mut ffi::ConfigH264)
                };
                h264.idr_period = gop;
                if self.reference_frames != 0 {
                    h264.max_num_ref_frames = self.reference_frames;
                }
                set_flag(
                    &mut h264.bitfields,
                    ffi::NV_ENC_H264_REPEAT_SPSPPS_BIT,
                    self.repeat_sequence_header,
                );
                h264.input_bit_depth = depth;
                h264.output_bit_depth = depth;
                fill_vui_color(&mut h264.vui, self.colorimetry);
            }
        }
    }

    /// Fill an `NV_ENC_INITIALIZE_PARAMS` for this element's geometry / codec,
    /// pointing at `config`. Shared by session open and live reconfigure; `config`
    /// must outlive the call that consumes the params (the driver copies them).
    fn fill_init_params(
        &self,
        init: &mut ffi::InitializeParams,
        config: *mut ffi::Config,
    ) -> Result<(), G2gError> {
        init.version = ffi::NV_ENC_INITIALIZE_PARAMS_VER;
        init.encode_guid = self.encode_guid();
        init.preset_guid = ffi::NV_ENC_PRESET_P4_GUID;
        init.encode_width = self.width;
        init.encode_height = self.height;
        (init.dar_width, init.dar_height) = self.display_aspect_ratio()?;
        (init.frame_rate_num, init.frame_rate_den) = self.framerate_fraction();
        init.enable_ptd = 1; // let NVENC decide picture types (we force IDRs per-pic)
        init.tuning_info = ffi::NV_ENC_TUNING_INFO_LOW_LATENCY;
        init.encode_config = config;
        Ok(())
    }

    // NVENC writes the VUI sample aspect that turns the coded size into this display aspect
    fn display_aspect_ratio(&self) -> Result<(u32, u32), G2gError> {
        if self.pixel_aspect == PixelAspect::Any {
            return Ok((self.width, self.height));
        }
        let (width, height) = display_aspect(self.width, self.height, self.pixel_aspect)
            .ok_or(G2gError::CapsMismatch)?;
        let fit = |side: u128| u32::try_from(side).map_err(|_| G2gError::CapsMismatch);
        Ok((fit(width)?, fit(height)?))
    }

    /// Re-apply the rate control / GOP settings to a live session via
    /// `nvEncReconfigureEncoder`, so an adaptive sink (e.g. a WebRTC BWE
    /// drop routed through `set_property("bitrate", ..)`) retargets without a
    /// session re-open or a forced IDR.
    fn reconfigure_live(&mut self) -> Result<(), G2gError> {
        let session = self.session.as_ref().ok_or(G2gError::NotConfigured)?;
        let enc = session.encoder;
        let reconf_fn = session.funcs.nv_enc_reconfigure_encoder.ok_or(hw())?;
        let preset_fn = session
            .funcs
            .nv_enc_get_encode_preset_config_ex
            .ok_or(hw())?;
        let _ctx = session.device.make_current()?;

        // Re-derive the preset config, then overlay the (new) rate control, exactly
        // as session open does, so only the bitrate differs from the live config.
        // SAFETY: NVENC param structs are POD; all-zero until version-tagged.
        let mut preset: ffi::PresetConfig = unsafe { core::mem::zeroed() };
        preset.version = ffi::NV_ENC_PRESET_CONFIG_VER;
        preset.preset_cfg.version = ffi::NV_ENC_CONFIG_VER;
        // SAFETY: valid encoder; GUIDs by value; driver writes `preset.preset_cfg`.
        nvchk(unsafe {
            preset_fn(
                enc,
                self.encode_guid(),
                ffi::NV_ENC_PRESET_P4_GUID,
                ffi::NV_ENC_TUNING_INFO_LOW_LATENCY,
                &mut preset,
            )
        })?;
        let mut config = preset.preset_cfg;
        self.fill_encode_config(&mut config);

        // SAFETY: NVENC param structs are POD; all-zero until version-tagged.
        let mut reconf: ffi::ReconfigureParams = unsafe { core::mem::zeroed() };
        reconf.version = ffi::NV_ENC_RECONFIGURE_PARAMS_VER;
        self.fill_init_params(&mut reconf.re_init_encode_params, &mut config)?;
        // flags = 0: no encoder reset, no forced IDR. A CBR retarget is applied
        // smoothly from the next frame.
        reconf.flags = 0;
        // SAFETY: valid encoder; `reconf` and the `config` it points at are fully
        // initialized and live across the call (the driver copies them).
        nvchk(unsafe { reconf_fn(enc, &mut reconf) })?;
        self.applied = Some(self.live_config());
        Ok(())
    }

    /// Encode one input surface, returning any ready `(annex_b, pts_ns)`
    /// access units. Opens the session lazily on the input's device.
    fn encode(
        &mut self,
        input: EncodeInput<'_>,
        pts_ns: u64,
    ) -> Result<Vec<(Vec<u8>, u64)>, G2gError> {
        if self.session.is_none() {
            self.open_session(input)?;
        }
        match input {
            // nvenc reads the input on the legacy default stream, which does not wait on non-blocking streams
            EncodeInput::Cuda(buf) => buf.keep_alive().wait_until_ready()?,
            #[cfg(target_os = "windows")]
            EncodeInput::D3D11(_) => {}
        }
        // Apply any pending rate-control / GOP change before encoding.
        if self.applied != Some(self.live_config()) {
            self.reconfigure_live()?;
        }
        let session = self.session.as_ref().ok_or(G2gError::NotConfigured)?;
        if !session.device.opened_on(input) {
            // The NVDEC pool keeps one context for the stream; a mid-stream
            // change of CUDA context or D3D11 device is unsupported (would need a
            // session re-open).
            return Err(hw());
        }
        let _ctx = session.device.make_current()?;

        let invalidate_from = core::mem::take(&mut self.invalidate_from_pts_ns);
        let force = core::mem::take(&mut self.force_keyframe)
            || invalidate_from.is_some_and(|from_pts_ns| !self.invalidate_references(from_pts_ns));
        // SAFETY: the input surface is valid on the session's device for the
        // life of this call (the frame's keep-alive pins it); the session
        // handle and function table are live.
        let pkt = unsafe { self.encode_locked(input, pts_ns, force) }?;
        Ok(pkt)
    }

    // true when the next frame can still predict from a frame older than from_pts_ns
    fn invalidate_references(&mut self, from_pts_ns: u64) -> bool {
        let Some(session) = self.session.as_ref() else {
            return false;
        };
        let lost = match self
            .reference_pts
            .iter()
            .position(|pts| *pts == from_pts_ns)
        {
            Some(0) | None => return false,
            Some(lost) => lost,
        };
        let Some(invalidate) = session.funcs.nv_enc_invalidate_ref_frames else {
            return false;
        };
        // SAFETY: a live encoder handle of this session.
        let status = unsafe { invalidate(session.encoder, from_pts_ns) };
        if status != ffi::NV_ENC_SUCCESS {
            g2g_core::g2g_warn!(
                self,
                "nvEncInvalidateRefFrames failed with status {status}, sending an IDR"
            );
            return false;
        }
        self.reference_pts.truncate(lost);
        true
    }

    /// Register -> map -> encode -> drain one surface. A CUDA input must run
    /// with its context current.
    ///
    /// # Safety
    /// The input surface must be valid on the session's device (for CUDA, device
    /// memory in the current context), and a session must be open.
    unsafe fn encode_locked(
        &mut self,
        input: EncodeInput<'_>,
        pts_ns: u64,
        force_keyframe: bool,
    ) -> Result<Vec<(Vec<u8>, u64)>, G2gError> {
        let buffer_format = self.nv_buffer_format();
        // SAFETY: forwarded from this fn's contract.
        let registered = unsafe { self.registered_input(input.resource(), buffer_format) }?;
        let session = self.session.as_ref().ok_or(G2gError::NotConfigured)?;
        let enc = session.encoder;
        let f = &session.funcs;

        // Map it to an input buffer, unmapped again on any later failure.
        // SAFETY: the NVENC param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then version-tag.
        let mut map: ffi::MapInputResource = unsafe { core::mem::zeroed() };
        map.version = ffi::NV_ENC_MAP_INPUT_RESOURCE_VER;
        map.registered_resource = registered;
        let map_fn = f.nv_enc_map_input_resource.ok_or(hw())?;
        // SAFETY: valid encoder + registered handle.
        nvchk(unsafe { map_fn(enc, &mut map) })?;
        let mapped = map.mapped_resource;

        // Reuse the session's pooled output bitstream buffer (M277): created once
        // at session open, locked + copied + unlocked per frame below.
        let output = session.output;
        if output.is_null() {
            // SAFETY: `mapped` is the live handle from above.
            unsafe { self.unmap(mapped) };
            return Err(hw());
        }

        // Submit the picture.
        // SAFETY: the NVENC param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then version-tag.
        let mut pic: ffi::PicParams = unsafe { core::mem::zeroed() };
        pic.version = ffi::NV_ENC_PIC_PARAMS_VER;
        pic.input_width = self.width;
        pic.input_height = self.height;
        pic.input_pitch = match input {
            EncodeInput::Cuda(buf) => buf.luma_pitch,
            // nvEncodeAPI.h: an unknown input pitch is passed as the input width
            #[cfg(target_os = "windows")]
            EncodeInput::D3D11(_) => self.width,
        };
        pic.frame_idx = self.frame_no;
        pic.input_time_stamp = pts_ns;
        pic.input_buffer = mapped;
        pic.output_bitstream = output;
        pic.buffer_fmt = buffer_format;
        pic.picture_struct = ffi::NV_ENC_PIC_STRUCT_FRAME;
        if force_keyframe {
            // Force an IDR and write SPS/PPS in-band so each keyframe is a valid
            // Annex-B entry point.
            pic.encode_pic_flags =
                ffi::NV_ENC_PIC_FLAG_FORCEIDR | ffi::NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
        }
        self.frame_no = self.frame_no.wrapping_add(1);

        // SAFETY: valid encoder + fully-initialized picture referencing the
        // mapped input and output buffers.
        let status = unsafe { (f.nv_enc_encode_picture.ok_or(hw())?)(enc, &mut pic) };

        match status {
            ffi::NV_ENC_SUCCESS => {
                // Output ready (sync mode, no reorder): lock it, copy, release.
                // SAFETY: `output` was just produced; `mapped`/`registered` are live.
                let picture = unsafe { self.lock_copy(output) };
                // The output buffer and the registration are pooled (released with
                // the session); only the per-frame mapping is released here.
                // SAFETY: `mapped` is this frame's live handle.
                unsafe { self.unmap(mapped) };
                let picture = picture?;
                if picture.idr {
                    self.reference_pts.clear();
                }
                self.reference_pts.push_back(picture.pts_ns);
                while self.reference_pts.len() > self.reference_frames as usize {
                    self.reference_pts.pop_front();
                }
                Ok(Vec::from([(picture.data, picture.pts_ns)]))
            }
            ffi::NV_ENC_ERR_NEED_MORE_INPUT => {
                // The encoder is buffering (should not happen with no B-frames +
                // zero reorder delay, but handle it): release this surface; its
                // output is owned by NVENC and will surface on a later frame. We
                // keep no per-frame state for this path in v1, so we cannot emit
                // the deferred output; treat as no packet this call. This is a
                // structural no-op for the low-latency config we initialize.
                // SAFETY: `mapped` is this frame's live handle.
                unsafe { self.unmap(mapped) };
                Ok(Vec::new())
            }
            _ => {
                // SAFETY: `mapped` is this frame's live handle.
                unsafe { self.unmap(mapped) };
                Err(hw())
            }
        }
    }

    /// Lock the output bitstream, copy its Annex-B bytes to a `Vec`, unlock.
    ///
    /// # Safety
    /// `output` must be a valid, encoded bitstream buffer of the open session.
    unsafe fn lock_copy(&self, output: *mut core::ffi::c_void) -> Result<EncodedPicture, G2gError> {
        let session = self.session.as_ref().ok_or(G2gError::NotConfigured)?;
        let enc = session.encoder;
        let f = &session.funcs;
        // SAFETY: the NVENC param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then version-tag.
        let mut lock: ffi::LockBitstream = unsafe { core::mem::zeroed() };
        lock.version = ffi::NV_ENC_LOCK_BITSTREAM_VER;
        lock.output_bitstream = output;
        // SAFETY: valid encoder + the output buffer just encoded.
        nvchk(unsafe { (f.nv_enc_lock_bitstream.ok_or(hw())?)(enc, &mut lock) })?;
        let size = lock.bitstream_size_in_bytes as usize;
        let data = if lock.bitstream_buffer_ptr.is_null() || size == 0 {
            Vec::new()
        } else {
            // SAFETY: the driver guarantees `bitstream_buffer_ptr` points at
            // `size` valid bytes until the matching unlock below.
            unsafe {
                core::slice::from_raw_parts(lock.bitstream_buffer_ptr as *const u8, size).to_vec()
            }
        };
        // SAFETY: matching unlock for the lock above.
        nvchk(unsafe { (f.nv_enc_unlock_bitstream.ok_or(hw())?)(enc, output) })?;
        Ok(EncodedPicture {
            data,
            pts_ns: lock.output_time_stamp,
            idr: lock.picture_type == ffi::NV_ENC_PIC_TYPE_IDR,
        })
    }

    /// # Safety: `mapped` must be a live mapped input resource of the session.
    unsafe fn unmap(&self, mapped: *mut core::ffi::c_void) {
        if let Some(s) = self.session.as_ref() {
            if let Some(unmap) = s.funcs.nv_enc_unmap_input_resource {
                // SAFETY: valid encoder + mapped handle; best-effort cleanup.
                let _ = unsafe { unmap(s.encoder, mapped) };
            }
        }
    }

    /// The session's registration of an input surface, registering it (and
    /// releasing the oldest registration once [`MAX_INPUT_REGISTRATIONS`] are
    /// held) the first time the surface arrives. For RGBA the pitch is the full
    /// row in bytes and the single plane lives at `luma_ptr`; NVENC color
    /// converts internally.
    ///
    /// # Safety
    /// `resource` must be valid on the session's device (for CUDA, device memory
    /// in the current context), and a session must be open.
    unsafe fn registered_input(
        &mut self,
        resource: InputResource,
        buffer_format: u32,
    ) -> Result<*mut core::ffi::c_void, G2gError> {
        let (width, height) = (self.width, self.height);
        let session = self.session.as_mut().ok_or(G2gError::NotConfigured)?;
        let cached = session
            .registrations
            .iter()
            .find(|r| r.resource == resource && r.buffer_format == buffer_format);
        if let Some(registration) = cached {
            return Ok(registration.handle);
        }
        if session.registrations.len() >= MAX_INPUT_REGISTRATIONS {
            if let Some(oldest) = session.registrations.pop_front() {
                // SAFETY: a live registration of this session, never mapped
                // outside `encode_locked`.
                unsafe { session.unregister(oldest.handle) };
            }
        }
        // SAFETY: the NVENC param structs are plain old data (ints, pointers,
        // reserved arrays); all-zero is a valid initial state we then version-tag.
        let mut reg: ffi::RegisterResource = unsafe { core::mem::zeroed() };
        reg.version = ffi::NV_ENC_REGISTER_RESOURCE_VER;
        reg.resource_type = resource.resource_type;
        reg.width = width;
        reg.height = height;
        reg.pitch = resource.pitch;
        reg.sub_resource_index = resource.sub_resource_index;
        reg.resource_to_register = resource.resource as *mut core::ffi::c_void;
        reg.buffer_format = buffer_format;
        reg.buffer_usage = ffi::NV_ENC_INPUT_IMAGE;
        let register = session.funcs.nv_enc_register_resource.ok_or(hw())?;
        // SAFETY: valid encoder + fully-initialized register struct.
        nvchk(unsafe { register(session.encoder, &mut reg) })?;
        session.registrations.push_back(InputRegistration {
            resource,
            buffer_format,
            handle: reg.registered_resource,
        });
        Ok(reg.registered_resource)
    }

    async fn emit(
        &mut self,
        packets: Vec<(Vec<u8>, u64)>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let caps = self.output_caps();
        let feedback = crate::encoder_base::emit_packets(
            &mut self.caps_sent,
            &mut self.emitted,
            &mut self.input_arrivals,
            packets,
            &caps,
            out,
        )
        .await?;
        if feedback.force_keyframe {
            self.force_keyframe = true;
        }
        // zero is a simulcast layer's idle hint, and the next encode reconfigures the live session to any other target
        if let Some(bps) = feedback.bitrate_bps.filter(|&bps| bps != 0) {
            self.bitrate_bps = bps;
        }
        if let Some(from_pts_ns) = feedback.invalidate_from_pts_ns {
            let oldest = self
                .invalidate_from_pts_ns
                .map_or(from_pts_ns, |pending| pending.min(from_pts_ns));
            self.invalidate_from_pts_ns = Some(oldest);
        }
        Ok(())
    }
}

#[derive(Debug)]
struct EncodedPicture {
    data: Vec<u8>,
    pts_ns: u64,
    idr: bool,
}

impl Session {
    /// # Safety: `registered` must be a live registered resource of this session.
    unsafe fn unregister(&self, registered: *mut core::ffi::c_void) {
        if let Some(unregister) = self.funcs.nv_enc_unregister_resource {
            // SAFETY: valid encoder + registered handle; best-effort cleanup.
            let _ = unsafe { unregister(self.encoder, registered) };
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Destroy on the session's context, best-effort.
        if let Ok(_ctx) = self.device.make_current() {
            for registration in &self.registrations {
                // SAFETY: a live registration of this session, unmapped.
                unsafe { self.unregister(registration.handle) };
            }
            // The pooled output buffer must be destroyed before the encoder.
            if !self.output.is_null() {
                if let Some(destroy_bs) = self.funcs.nv_enc_destroy_bitstream_buffer {
                    // SAFETY: `self.output` is the live pooled bitstream buffer.
                    let _ = unsafe { destroy_bs(self.encoder, self.output) };
                }
            }
            if let Some(destroy) = self.funcs.nv_enc_destroy_encoder {
                // SAFETY: `self.encoder` was opened and not yet destroyed.
                let _ = unsafe { destroy(self.encoder) };
            }
        }
    }
}

/// Set or clear one bit of a C bitfield word.
fn set_flag(word: &mut u32, bit: u32, on: bool) {
    if on {
        *word |= bit;
    } else {
        *word &= !bit;
    }
}

/// What the encoded YUV's colorimetry is, given the negotiated input `format`
/// and its caps colorimetry. NV12 / P010 are already the samples NVENC codes, so
/// their tag carries over whole. RGBA / BGRA are colour converted inside NVENC
/// with a matrix the SDK does not expose, so the matrix and range of the coded
/// samples are unknown; the primaries and transfer describe the light and survive
/// the conversion.
fn coded_colorimetry(
    format: RawVideoFormat,
    colorimetry: g2g_core::Colorimetry,
) -> g2g_core::Colorimetry {
    match format {
        RawVideoFormat::Rgba8 | RawVideoFormat::Bgra8 => g2g_core::Colorimetry {
            range: g2g_core::ColorRange::Unknown,
            matrix: g2g_core::MatrixCoefficients::Unknown,
            ..colorimetry
        },
        _ => colorimetry,
    }
}

/// Write `colorimetry` into an NVENC VUI block, which the driver copies into the
/// SPS / VPS colour description. `NV_ENC_VUI_*` are the CICP codepoint values, so
/// each field goes in as the codepoint the caps value names and an unknown one as
/// 2 (unspecified). A fully untagged stream leaves the whole block at the preset's
/// default so no video signal type is written at all.
fn fill_vui_color(vui: &mut ffi::VuiColor, colorimetry: g2g_core::Colorimetry) {
    if colorimetry == g2g_core::Colorimetry::UNKNOWN {
        return;
    }
    vui.video_signal_type_present_flag = 1;
    vui.video_format = ffi::NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
    vui.video_full_range_flag = u32::from(colorimetry.range == g2g_core::ColorRange::Full);
    vui.colour_description_present_flag = 1;
    vui.colour_primaries = colorimetry.primaries.to_cicp() as u32;
    vui.transfer_characteristics = colorimetry.transfer.to_cicp() as u32;
    vui.colour_matrix = colorimetry.matrix.to_cicp() as u32;
}

/// Map an NVENC status to a `Result`.
pub(crate) fn missing_driver_library() -> Option<&'static str> {
    if crate::cuda_driver_ffi::LibCuda::get().is_none() {
        return Some(crate::cuda_driver_ffi::LIBCUDA);
    }
    ffi::LibNvidiaEncode::get()
        .is_none()
        .then_some(ffi::LIBNVIDIA_ENCODE)
}

fn nvchk(status: ffi::NvEncStatus) -> Result<(), G2gError> {
    if status == ffi::NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(G2gError::Hardware(HardwareError::Other))
    }
}

/// Shorthand for the generic NVENC hardware error.
fn hw() -> G2gError {
    G2gError::Hardware(HardwareError::Other)
}

/// Pushes a CUDA context current for the duration of a scope and pops it on drop,
/// leaving the thread's context stack as it was found (the [`crate::cuda`]
/// download path's push/pop, RAII-wrapped).
struct ContextGuard;

impl ContextGuard {
    fn push(context: u64) -> Result<Self, G2gError> {
        // SAFETY: `context` is a valid CUcontext (it came from an
        // `OwnedCudaBuffer` / a session opened on it).
        let code = unsafe { ffi::cu_ctx_push_current(context as *mut core::ffi::c_void) };
        if code == 0 {
            Ok(ContextGuard)
        } else {
            Err(G2gError::Hardware(HardwareError::Cuda(code)))
        }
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

impl g2g_core::log::LogSource for NvEnc {
    fn log_category(&self) -> &'static str {
        "nvenc"
    }
}

impl AsyncElement for NvEnc {
    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<g2g_core::meta::Transform> {
        Some(g2g_core::meta::Transform::Encode)
    }

    fn handles_keyframe_requests(&self) -> bool {
        true
    }

    fn handles_bitrate_requests(&self) -> bool {
        true
    }
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        for alt in Self::input_caps_set().alternatives() {
            if let Ok(narrowed) = upstream_caps.intersect(alt) {
                return Ok(narrowed);
            }
        }
        Err(G2gError::CapsMismatch)
    }

    /// Native `DerivedOutput`: NV12, P010 or packed RGBA (any geometry) in, the
    /// selected codec (H.264 or HEVC) at the same dims and framerate out. Any
    /// other input yields an empty set, rejected at solve. P010 is HEVC-only, so
    /// an H.264 encoder derives nothing from it.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let codec = self.codec;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
            Caps::RawVideo {
                format: RawVideoFormat::P010,
                ..
            } if codec != VideoCodec::H265 => CapsSet::from_alternatives(Vec::new()),
            Caps::RawVideo {
                format:
                    format @ (RawVideoFormat::Nv12
                    | RawVideoFormat::P010
                    | RawVideoFormat::Rgba8
                    | RawVideoFormat::Bgra8),
                width,
                height,
                framerate,
                colorimetry,
                pixel_aspect,
                interlace: _,
            } => CapsSet::one(Caps::CompressedVideo {
                codec,
                width: width.clone(),
                height: height.clone(),
                framerate: framerate.clone(),
                colorimetry: coded_colorimetry(*format, *colorimetry),
                pixel_aspect: *pixel_aspect,
                alignment: g2g_core::BitstreamAlignment::AccessUnit,
            }),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    /// NVENC ingests device-resident frames only (`MemoryDomain::Cuda`, plus
    /// `MemoryDomain::D3D11Texture` on Windows); a System frame is rejected at
    /// `process`. Declaring it lets the converter auto-plug splice a `CudaUpload`
    /// ahead of a CPU-side NV12 source.
    fn input_domains(&self) -> DomainSet {
        let domains = DomainSet::only(MemoryDomainKind::Cuda);
        #[cfg(target_os = "windows")]
        let domains = domains.with(MemoryDomainKind::D3D11Texture);
        domains
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format,
            width,
            height,
            framerate,
            colorimetry,
            pixel_aspect,
            interlace: _,
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !matches!(
            format,
            RawVideoFormat::Nv12
                | RawVideoFormat::P010
                | RawVideoFormat::Rgba8
                | RawVideoFormat::Bgra8
        ) {
            return Err(G2gError::CapsMismatch);
        }
        // Only H.264 / HEVC are NVENC-encodable here (AV1 needs RTX 40-series).
        if !matches!(self.codec, VideoCodec::H264 | VideoCodec::H265) {
            return Err(G2gError::CapsMismatch);
        }
        // 10-bit encode is HEVC Main 10; NVENC has no 10-bit H.264.
        if *format == RawVideoFormat::P010 && self.codec != VideoCodec::H265 {
            return Err(G2gError::CapsMismatch);
        }
        let (Dim::Fixed(w), Dim::Fixed(h)) = (width, height) else {
            return Err(G2gError::CapsMismatch);
        };
        let previous = (self.input_format, self.output_caps());
        self.width = *w;
        self.height = *h;
        self.input_format = *format;
        self.framerate = framerate.clone();
        self.colorimetry = coded_colorimetry(*format, *colorimetry);
        self.pixel_aspect = *pixel_aspect;
        if previous != (self.input_format, self.output_caps()) {
            self.session = None;
            self.force_keyframe = true;
            self.caps_sent = false;
        }
        // The NVENC session opens lazily on the first frame (it needs the frame's
        // CUDA context), so configure only records geometry.
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "NVENC H.264 / HEVC encoder",
            "Codec/Encoder/Video/Hardware",
            "Zero-copy H.264 / HEVC encode of CUDA NV12 / RGBA surfaces via the NVIDIA Video Codec SDK",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        NVENC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "bitrate" => {
                let bps = value.as_uint().ok_or(PropError::Type)?;
                self.bitrate_bps = (bps as u32).max(1);
                Ok(())
            }
            "codec" => {
                self.codec = match value.as_str().ok_or(PropError::Type)? {
                    "h264" | "avc" => VideoCodec::H264,
                    "h265" | "hevc" => VideoCodec::H265,
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            "gop-size" => {
                let frames = value.as_int().ok_or(PropError::Type)?;
                self.gop_size = frames.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                Ok(())
            }
            "repeat-sequence-header" => {
                self.repeat_sequence_header = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "ref-frames" => {
                let frames = value.as_uint().ok_or(PropError::Type)?;
                self.reference_frames = u32::try_from(frames)
                    .ok()
                    .filter(|frames| *frames <= MAX_REFERENCE_FRAMES)
                    .ok_or(PropError::Value)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "bitrate" => Some(PropValue::Uint(self.bitrate_bps as u64)),
            "codec" => Some(PropValue::Str(
                match self.codec {
                    VideoCodec::H265 => "h265",
                    _ => "h264",
                }
                .into(),
            )),
            "gop-size" => Some(PropValue::Int(self.gop_size as i64)),
            "repeat-sequence-header" => Some(PropValue::Bool(self.repeat_sequence_header)),
            "ref-frames" => Some(PropValue::Uint(u64::from(self.reference_frames))),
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
            self.force_keyframe |= self.splice_keyframes.starts_at(&packet)?;
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.input_arrivals
                        .insert(frame.timing.pts_ns, frame.timing.arrival_ns);
                    let input = match &frame.domain {
                        MemoryDomain::Cuda(buf) => EncodeInput::Cuda(buf),
                        #[cfg(target_os = "windows")]
                        MemoryDomain::D3D11Texture(texture) => {
                            let nv12 = texture.dxgi_format == DXGI_FORMAT_NV12
                                && self.input_format == RawVideoFormat::Nv12;
                            if !nv12 {
                                return Err(G2gError::CapsMismatch);
                            }
                            EncodeInput::D3D11(texture)
                        }
                        _ => return Err(G2gError::UnsupportedDomain),
                    };
                    let packets = self.encode(input, frame.timing.pts_ns)?;
                    self.emit(packets, out).await?;
                }
                PipelinePacket::Eos => {
                    // The low-latency config emits each frame's output inline, so
                    // there is nothing buffered to flush; the runner forwards EOS.
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    self.force_keyframe = true;
                    out.push(PipelinePacket::Flush).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for NvEnc {
    fn pad_templates() -> Vec<PadTemplate> {
        let out = CapsSet::from_alternatives(
            [VideoCodec::H264, VideoCodec::H265]
                .into_iter()
                .map(|codec| Caps::CompressedVideo {
                    codec,
                    width: Dim::Any,
                    height: Dim::Any,
                    framerate: Rate::Any,
                    colorimetry: g2g_core::Colorimetry::UNKNOWN,
                    pixel_aspect: g2g_core::PixelAspect::Any,
                    alignment: g2g_core::BitstreamAlignment::AccessUnit,
                })
                .collect(),
        );
        Vec::from([
            PadTemplate::sink(Self::input_caps_set()),
            PadTemplate::source(out),
        ])
    }
}

/// Settable properties: the target bitrate, the output codec (`h264` | `hevc`)
/// and the GOP structure, so a `gst-launch` line can pick them without the
/// builder. Named / scaled as gst-nvcodec's encoders name them.
static NVENC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "bitrate",
        PropKind::Uint,
        "constant target bitrate, bits/second",
    ),
    PropertySpec::new("codec", PropKind::Str, "output codec: h264 | hevc"),
    PropertySpec::new(
        "gop-size",
        PropKind::Int,
        "frames between IDRs (-1 = infinite, the default)",
    ),
    PropertySpec::new(
        "repeat-sequence-header",
        PropKind::Bool,
        "write SPS/PPS ahead of every IDR",
    ),
    PropertySpec::new(
        "ref-frames",
        PropKind::Uint,
        "reference frames the decoder keeps, 0 for the preset's count. Read when the session opens",
    )
    .with_range("0", "16")
    .with_default("0"),
];

/// Thin hand-rolled FFI for the NVIDIA Video Codec SDK (`nvEncodeAPI.h`, SDK
/// 13.0) plus the two `libcuda` context calls NVENC needs. Only the surface this
/// element uses is transcribed; the field-heavy codec-config / per-picture unions
/// are left opaque (the driver fills the config via the preset call). Every
/// `#[repr(C)]` struct carries a compile-time size assertion checked against the
/// installed header, so a mismatched SDK fails the build rather than corrupting
/// the wire layout. Field offsets are correct by faithful transcription
/// (verified against `offsetof` on this header).
// The FFI items are `pub` for 1:1 correspondence with the C header even though
// this module is private (only `super` uses them), the same shape as the
// `crate::cuda` FFI block.
#[allow(non_upper_case_globals, unreachable_pub)]
mod ffi {
    use core::ffi::c_void;

    pub type NvEncStatus = i32;
    pub const NV_ENC_SUCCESS: NvEncStatus = 0;
    pub const NV_ENC_ERR_NO_ENCODE_DEVICE: NvEncStatus = 1;
    #[cfg(target_os = "linux")]
    pub const LIBNVIDIA_ENCODE: &str = "libnvidia-encode.so.1";
    #[cfg(windows)]
    pub const LIBNVIDIA_ENCODE: &str = "nvEncodeAPI64.dll";
    pub const NV_ENC_ERR_NEED_MORE_INPUT: NvEncStatus = 17;
    pub const NV_ENC_PIC_TYPE_IDR: u32 = 3;

    pub const NVENCAPI_MAJOR_VERSION: u32 = 13;
    pub const NVENCAPI_MINOR_VERSION: u32 = 0;
    pub const NVENCAPI_VERSION: u32 = NVENCAPI_MAJOR_VERSION | (NVENCAPI_MINOR_VERSION << 24);

    /// `NVENCAPI_STRUCT_VERSION(ver)` from the header.
    pub const fn struct_version(ver: u32) -> u32 {
        NVENCAPI_VERSION | (ver << 16) | (0x7 << 28)
    }
    /// Some structs OR an extra high bit on top of `struct_version`.
    const fn struct_version_hi(ver: u32) -> u32 {
        struct_version(ver) | (1 << 31)
    }

    pub const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = struct_version(2);
    pub const NV_ENC_INITIALIZE_PARAMS_VER: u32 = struct_version_hi(7);
    pub const NV_ENC_CONFIG_VER: u32 = struct_version_hi(9);
    pub const NV_ENC_PRESET_CONFIG_VER: u32 = struct_version_hi(5);
    pub const NV_ENC_RC_PARAMS_VER: u32 = struct_version(1);
    pub const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 = struct_version(1);
    pub const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = struct_version(1);
    pub const NV_ENC_REGISTER_RESOURCE_VER: u32 = struct_version(5);
    pub const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = struct_version(4);
    pub const NV_ENC_PIC_PARAMS_VER: u32 = struct_version_hi(7);
    pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = struct_version_hi(2);
    pub const NV_ENC_RECONFIGURE_PARAMS_VER: u32 = struct_version_hi(2);

    // Enum values used (all int-sized C enums).
    pub const NV_ENC_DEVICE_TYPE_CUDA: u32 = 0x1;
    pub const NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR: u32 = 0x1;
    #[cfg(target_os = "windows")]
    pub const NV_ENC_DEVICE_TYPE_DIRECTX: u32 = 0x0;
    #[cfg(target_os = "windows")]
    pub const NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX: u32 = 0x0;
    pub const NV_ENC_INPUT_IMAGE: u32 = 0x0;
    pub const NV_ENC_BUFFER_FORMAT_NV12: u32 = 0x1;
    /// Packed `A8R8G8B8` (word order), byte order B,G,R,A on little-endian.
    pub const NV_ENC_BUFFER_FORMAT_ARGB: u32 = 0x0100_0000;
    /// Packed `A8B8G8R8` (word order), byte order R,G,B,A, i.e. wgpu `Rgba8`.
    pub const NV_ENC_BUFFER_FORMAT_ABGR: u32 = 0x1000_0000;
    /// Semi-planar 4:2:0 with 16-bit samples in the top 10 bits, i.e. P010.
    pub const NV_ENC_BUFFER_FORMAT_YUV420_10BIT: u32 = 0x0001_0000;
    pub const NV_ENC_BIT_DEPTH_8: u32 = 8;
    pub const NV_ENC_BIT_DEPTH_10: u32 = 10;
    pub const NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED: u32 = 5;
    pub const NV_ENC_PIC_STRUCT_FRAME: u32 = 0x1;
    pub const NV_ENC_PARAMS_RC_CBR: u32 = 0x2;
    pub const NV_ENC_TUNING_INFO_LOW_LATENCY: u32 = 0x2;
    pub const NV_ENC_PIC_FLAG_FORCEIDR: u32 = 0x2;
    pub const NV_ENC_PIC_FLAG_OUTPUT_SPSPPS: u32 = 0x4;
    pub const NVENC_INFINITE_GOPLENGTH: u32 = 0xffff_ffff;

    /// `GUID` (`_GUID`): {u32, u16, u16, [u8;8]}, 16 bytes. Passed by value to
    /// the preset / initialize calls (SysV: one 16-byte INTEGER class struct).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Guid {
        pub data1: u32,
        pub data2: u16,
        pub data3: u16,
        pub data4: [u8; 8],
    }
    const _: () = assert!(core::mem::size_of::<Guid>() == 16);

    const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Guid {
        Guid {
            data1,
            data2,
            data3,
            data4,
        }
    }

    pub const NV_ENC_CODEC_H264_GUID: Guid = guid(
        0x6bc82762,
        0x4e63,
        0x4ca4,
        [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
    );
    pub const NV_ENC_CODEC_HEVC_GUID: Guid = guid(
        0x790cdc88,
        0x4522,
        0x4d7b,
        [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03],
    );
    pub const NV_ENC_PRESET_P4_GUID: Guid = guid(
        0x90a7b826,
        0xdf06,
        0x4862,
        [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
    );
    /// HEVC Main 10, the 10-bit encode profile.
    pub const NV_ENC_HEVC_PROFILE_MAIN10_GUID: Guid = guid(
        0xfa4d2b6c,
        0x3a5b,
        0x411a,
        [0x80, 0x18, 0x0a, 0x3f, 0x5e, 0x3c, 0x9b, 0xe5],
    );

    /// `NV_ENC_QP` (3 x u32).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Qp {
        pub qp_inter_p: u32,
        pub qp_inter_b: u32,
        pub qp_intra: u32,
    }

    /// `NV_ENC_RC_PARAMS` (128 bytes). Only `rate_control_mode`, the bitrates and
    /// the VBV size are set; the rest comes from the preset.
    /// The C bitfield block is one `u32` (`bitfields`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct RcParams {
        pub version: u32,
        pub rate_control_mode: u32,
        pub const_qp: Qp,
        pub average_bit_rate: u32,
        pub max_bit_rate: u32,
        pub vbv_buffer_size: u32,
        pub vbv_initial_delay: u32,
        pub bitfields: u32,
        pub min_qp: Qp,
        pub max_qp: Qp,
        pub initial_rc_qp: Qp,
        pub temporal_layer_idx_mask: u32,
        pub temporal_layer_qp: [u8; 8],
        pub target_quality: u8,
        pub target_quality_lsb: u8,
        pub lookahead_depth: u16,
        pub low_delay_key_frame_scale: u8,
        pub y_dc_qp_index_offset: i8,
        pub u_dc_qp_index_offset: i8,
        pub v_dc_qp_index_offset: i8,
        pub qp_map_mode: u32,
        pub multi_pass: u32,
        pub alpha_layer_bitrate_ratio: u32,
        pub cb_qp_index_offset: i8,
        pub cr_qp_index_offset: i8,
        pub reserved2: u16,
        pub lookahead_level: u32,
        pub view_bitrate_ratios: [u8; 7],
        pub reserved3: u8,
        pub reserved1: u32,
    }
    const _: () = assert!(core::mem::size_of::<RcParams>() == 128);

    /// `NV_ENC_CONFIG` (3584 bytes). The codec-specific union is opaque
    /// (`encode_codec_config`, 1792 bytes = the largest member); the driver fills
    /// it via the preset call.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Config {
        pub version: u32,
        pub profile_guid: Guid,
        pub gop_length: u32,
        pub frame_interval_p: i32,
        pub mono_chrome_encoding: u32,
        pub frame_field_mode: u32,
        pub mv_precision: u32,
        pub rc_params: RcParams,
        pub encode_codec_config: [u32; 448],
        pub reserved: [u32; 278],
        pub reserved2: [*mut c_void; 64],
    }
    const _: () = assert!(core::mem::size_of::<Config>() == 3584);

    /// The `repeatSPSPPS` bit inside `NV_ENC_CONFIG_H264`'s leading bitfield word
    /// (bit 12) and `NV_ENC_CONFIG_HEVC`'s (bit 7, the word at offset 16).
    pub const NV_ENC_H264_REPEAT_SPSPPS_BIT: u32 = 1 << 12;
    pub const NV_ENC_HEVC_REPEAT_SPSPPS_BIT: u32 = 1 << 7;

    /// `NV_ENC_CONFIG_H264` (1792 bytes), the H.264 arm of the `NV_ENC_CODEC_CONFIG`
    /// union inside [`Config`]. Only the fields this element writes are named; the
    /// runs between them are opaque so the preset's values survive untouched. The
    /// leading C bitfield block is one `u32` (`bitfields`).
    /// The colour half of `NV_ENC_CONFIG_*_VUI_PARAMETERS`, which both codecs
    /// embed at their own offset. The fields ahead of it (`overscanInfo*`) and
    /// behind it (chroma sample location onward) stay with the enclosing struct's
    /// opaque runs, so the preset's values survive.
    #[repr(C)]
    pub struct VuiColor {
        pub video_signal_type_present_flag: u32,
        pub video_format: u32,
        pub video_full_range_flag: u32,
        pub colour_description_present_flag: u32,
        /// CICP `colour_primaries` (`NV_ENC_VUI_COLOR_PRIMARIES` is codepoint-valued).
        pub colour_primaries: u32,
        /// CICP `transfer_characteristics`.
        pub transfer_characteristics: u32,
        /// CICP `matrix_coefficients`.
        pub colour_matrix: u32,
    }
    const _: () = assert!(core::mem::size_of::<VuiColor>() == 28);

    #[repr(C)]
    pub struct ConfigH264 {
        pub bitfields: u32,
        pub level: u32,
        pub idr_period: u32,
        pub opaque1: [u8; 48],
        pub max_num_ref_frames: u32,
        pub opaque1b: [u8; 16],
        pub vui: VuiColor,
        pub opaque2: [u8; 104],
        pub output_bit_depth: u32,
        pub input_bit_depth: u32,
        pub opaque3: [u8; 1572],
    }
    const _: () = assert!(core::mem::size_of::<ConfigH264>() == 1792);
    const _: () = assert!(core::mem::offset_of!(ConfigH264, idr_period) == 8);
    const _: () = assert!(core::mem::offset_of!(ConfigH264, max_num_ref_frames) == 60);
    const _: () = assert!(core::mem::offset_of!(ConfigH264, vui) == 80);
    const _: () = assert!(core::mem::offset_of!(ConfigH264, output_bit_depth) == 212);
    const _: () = assert!(core::mem::offset_of!(ConfigH264, input_bit_depth) == 216);

    /// `NV_ENC_CONFIG_HEVC` (1560 bytes), the HEVC arm of the same union. Its
    /// bitfield block sits at offset 16, after `level` / `tier` / the two CU sizes.
    #[repr(C)]
    pub struct ConfigHevc {
        pub opaque0: [u8; 16],
        pub bitfields: u32,
        pub idr_period: u32,
        pub opaque1: [u8; 8],
        pub max_num_ref_frames_in_dpb: u32,
        pub opaque1b: [u8; 36],
        pub vui: VuiColor,
        pub opaque2: [u8; 100],
        pub output_bit_depth: u32,
        pub input_bit_depth: u32,
        pub opaque3: [u8; 1352],
    }
    const _: () = assert!(core::mem::size_of::<ConfigHevc>() == 1560);
    const _: () = assert!(core::mem::offset_of!(ConfigHevc, bitfields) == 16);
    const _: () = assert!(core::mem::offset_of!(ConfigHevc, idr_period) == 20);
    const _: () = assert!(core::mem::offset_of!(ConfigHevc, max_num_ref_frames_in_dpb) == 32);
    const _: () = assert!(core::mem::offset_of!(ConfigHevc, vui) == 72);
    const _: () = assert!(core::mem::offset_of!(ConfigHevc, output_bit_depth) == 200);
    const _: () = assert!(core::mem::offset_of!(ConfigHevc, input_bit_depth) == 204);

    /// `NV_ENC_PRESET_CONFIG` (5128 bytes).
    #[repr(C)]
    pub struct PresetConfig {
        pub version: u32,
        pub reserved: u32,
        pub preset_cfg: Config,
        pub reserved1: [u32; 256],
        pub reserved2: [*mut c_void; 64],
    }
    const _: () = assert!(core::mem::size_of::<PresetConfig>() == 5128);

    /// `NV_ENC_INITIALIZE_PARAMS` (1800 bytes). Bitfield block + the ME-hint
    /// counts array are opaque (`bitfields`, `me_hint_counts`).
    #[repr(C)]
    pub struct InitializeParams {
        pub version: u32,
        pub encode_guid: Guid,
        pub preset_guid: Guid,
        pub encode_width: u32,
        pub encode_height: u32,
        pub dar_width: u32,
        pub dar_height: u32,
        pub frame_rate_num: u32,
        pub frame_rate_den: u32,
        pub enable_encode_async: u32,
        pub enable_ptd: u32,
        pub bitfields: u32,
        pub priv_data_size: u32,
        pub reserved: u32,
        pub priv_data: *mut c_void,
        pub encode_config: *mut Config,
        pub max_encode_width: u32,
        pub max_encode_height: u32,
        pub me_hint_counts: [u32; 8],
        pub tuning_info: u32,
        pub buffer_format: u32,
        pub num_state_buffers: u32,
        pub output_stats_level: u32,
        pub reserved1: [u32; 284],
        pub reserved2: [*mut c_void; 64],
    }
    const _: () = assert!(core::mem::size_of::<InitializeParams>() == 1800);

    /// `NV_ENC_RECONFIGURE_PARAMS` (1816 bytes): a full re-init params block plus a
    /// flags word (`resetEncoder:1`, `forceIDR:1`, reserved). Used to retarget the
    /// rate control of a live session without a re-open. `version` is at offset 0
    /// and `re_init_encode_params` at 8 (4 bytes auto-padding, matching the C
    /// struct); the trailing flags word pads the struct to its 8-byte alignment.
    #[repr(C)]
    pub struct ReconfigureParams {
        pub version: u32,
        pub re_init_encode_params: InitializeParams,
        /// Bitfield word: bit 0 `resetEncoder`, bit 1 `forceIDR`, rest reserved.
        pub flags: u32,
    }
    const _: () = assert!(core::mem::size_of::<ReconfigureParams>() == 1816);

    /// `NV_ENC_OPEN_ENCODE_SESSIONEX_PARAMS` (1552 bytes).
    #[repr(C)]
    pub struct OpenEncodeSessionExParams {
        pub version: u32,
        pub device_type: u32,
        pub device: *mut c_void,
        pub reserved: *mut c_void,
        pub api_version: u32,
        pub reserved1: [u32; 253],
        pub reserved2: [*mut c_void; 64],
    }
    const _: () = assert!(core::mem::size_of::<OpenEncodeSessionExParams>() == 1552);

    /// `NV_ENC_CREATE_BITSTREAM_BUFFER` (776 bytes).
    #[repr(C)]
    pub struct CreateBitstreamBuffer {
        pub version: u32,
        pub size: u32,
        pub memory_heap: u32,
        pub reserved: u32,
        pub bitstream_buffer: *mut c_void,
        pub bitstream_buffer_ptr: *mut c_void,
        pub reserved1: [u32; 58],
        pub reserved2: [*mut c_void; 64],
    }
    const _: () = assert!(core::mem::size_of::<CreateBitstreamBuffer>() == 776);

    /// `NV_ENC_REGISTER_RESOURCE` (1536 bytes).
    #[repr(C)]
    pub struct RegisterResource {
        pub version: u32,
        pub resource_type: u32,
        pub width: u32,
        pub height: u32,
        pub pitch: u32,
        pub sub_resource_index: u32,
        pub resource_to_register: *mut c_void,
        pub registered_resource: *mut c_void,
        pub buffer_format: u32,
        pub buffer_usage: u32,
        pub p_input_fence_point: *mut c_void,
        pub chroma_offset: [u32; 2],
        pub chroma_offset_in: [u32; 2],
        pub reserved1: [u32; 244],
        pub reserved2: [*mut c_void; 61],
    }
    const _: () = assert!(core::mem::size_of::<RegisterResource>() == 1536);

    /// `NV_ENC_MAP_INPUT_RESOURCE` (1544 bytes).
    #[repr(C)]
    pub struct MapInputResource {
        pub version: u32,
        pub sub_resource_index: u32,
        pub input_resource: *mut c_void,
        pub registered_resource: *mut c_void,
        pub mapped_resource: *mut c_void,
        pub mapped_buffer_fmt: u32,
        pub reserved1: [u32; 251],
        pub reserved2: [*mut c_void; 63],
    }
    const _: () = assert!(core::mem::size_of::<MapInputResource>() == 1544);

    /// `NV_ENC_PIC_PARAMS` (3360 bytes). Everything from the codec-specific
    /// per-picture union onward (offset 80) is opaque (`tail`); we only set the
    /// leading scalar fields and leave the union zeroed.
    #[repr(C)]
    pub struct PicParams {
        pub version: u32,
        pub input_width: u32,
        pub input_height: u32,
        pub input_pitch: u32,
        pub encode_pic_flags: u32,
        pub frame_idx: u32,
        pub input_time_stamp: u64,
        pub input_duration: u64,
        pub input_buffer: *mut c_void,
        pub output_bitstream: *mut c_void,
        pub completion_event: *mut c_void,
        pub buffer_fmt: u32,
        pub picture_struct: u32,
        pub picture_type: u32,
        pub _pad: u32,
        pub tail: [u8; 3280],
    }
    const _: () = assert!(core::mem::size_of::<PicParams>() == 3360);

    /// `NV_ENC_LOCK_BITSTREAM` (1544 bytes). The C bitfield block is one `u32`
    /// (`bitfields`); we read `bitstream_size_in_bytes`, `output_time_stamp`, and
    /// `bitstream_buffer_ptr`.
    #[repr(C)]
    pub struct LockBitstream {
        pub version: u32,
        pub bitfields: u32,
        pub output_bitstream: *mut c_void,
        pub slice_offsets: *mut u32,
        pub frame_idx: u32,
        pub hw_encode_status: u32,
        pub num_slices: u32,
        pub bitstream_size_in_bytes: u32,
        pub output_time_stamp: u64,
        pub output_duration: u64,
        pub bitstream_buffer_ptr: *mut c_void,
        pub picture_type: u32,
        pub picture_struct: u32,
        pub frame_avg_qp: u32,
        pub frame_satd: u32,
        pub ltr_frame_idx: u32,
        pub ltr_frame_bitmap: u32,
        pub temporal_id: u32,
        pub intra_mb_count: u32,
        pub inter_mb_count: u32,
        pub average_mvx: i32,
        pub average_mvy: i32,
        pub alpha_layer_size_in_bytes: u32,
        pub output_stats_ptr_size: u32,
        pub reserved: u32,
        pub output_stats_ptr: *mut c_void,
        pub frame_idx_display: u32,
        pub reserved1: [u32; 219],
        pub reserved2: [*mut c_void; 63],
        pub reserved_internal: [u32; 8],
    }
    const _: () = assert!(core::mem::size_of::<LockBitstream>() == 1544);

    // Function-pointer types. The common shape is `(encoder, *mut Struct) ->
    // status`; the open / preset / destroy calls differ and are typed explicitly.
    pub type FnOpenSessionEx =
        unsafe extern "C" fn(*mut OpenEncodeSessionExParams, *mut *mut c_void) -> NvEncStatus;
    pub type FnInitialize = unsafe extern "C" fn(*mut c_void, *mut InitializeParams) -> NvEncStatus;
    pub type FnPresetEx =
        unsafe extern "C" fn(*mut c_void, Guid, Guid, u32, *mut PresetConfig) -> NvEncStatus;
    pub type FnCreateBitstream =
        unsafe extern "C" fn(*mut c_void, *mut CreateBitstreamBuffer) -> NvEncStatus;
    pub type FnRegister = unsafe extern "C" fn(*mut c_void, *mut RegisterResource) -> NvEncStatus;
    pub type FnMap = unsafe extern "C" fn(*mut c_void, *mut MapInputResource) -> NvEncStatus;
    pub type FnEncode = unsafe extern "C" fn(*mut c_void, *mut PicParams) -> NvEncStatus;
    pub type FnLock = unsafe extern "C" fn(*mut c_void, *mut LockBitstream) -> NvEncStatus;
    pub type FnInvalidateRefFrames = unsafe extern "C" fn(*mut c_void, u64) -> NvEncStatus;
    pub type FnReconfigure =
        unsafe extern "C" fn(*mut c_void, *mut ReconfigureParams) -> NvEncStatus;
    /// Handle-only calls: unlock / unmap / unregister / destroy-buffer take
    /// `(encoder, handle)`; destroy-encoder takes `(encoder)`.
    pub type FnHandle = unsafe extern "C" fn(*mut c_void, *mut c_void) -> NvEncStatus;
    pub type FnEncoder = unsafe extern "C" fn(*mut c_void) -> NvEncStatus;

    /// `NV_ENCODE_API_FUNCTION_LIST` (2552 bytes). Only the entry points this
    /// element calls are typed; the rest are opaque pointers, in exact order so
    /// the typed slots land at the right offsets (guarded by the size assertion).
    #[repr(C)]
    pub struct NvEncodeApiFunctionList {
        pub version: u32,
        pub reserved: u32,
        pub nv_enc_open_encode_session: *mut c_void,
        pub nv_enc_get_encode_guid_count: *mut c_void,
        pub nv_enc_get_encode_profile_guid_count: *mut c_void,
        pub nv_enc_get_encode_profile_guids: *mut c_void,
        pub nv_enc_get_encode_guids: *mut c_void,
        pub nv_enc_get_input_format_count: *mut c_void,
        pub nv_enc_get_input_formats: *mut c_void,
        pub nv_enc_get_encode_caps: *mut c_void,
        pub nv_enc_get_encode_preset_count: *mut c_void,
        pub nv_enc_get_encode_preset_guids: *mut c_void,
        pub nv_enc_get_encode_preset_config: *mut c_void,
        pub nv_enc_initialize_encoder: Option<FnInitialize>,
        pub nv_enc_create_input_buffer: *mut c_void,
        pub nv_enc_destroy_input_buffer: *mut c_void,
        pub nv_enc_create_bitstream_buffer: Option<FnCreateBitstream>,
        pub nv_enc_destroy_bitstream_buffer: Option<FnHandle>,
        pub nv_enc_encode_picture: Option<FnEncode>,
        pub nv_enc_lock_bitstream: Option<FnLock>,
        pub nv_enc_unlock_bitstream: Option<FnHandle>,
        pub nv_enc_lock_input_buffer: *mut c_void,
        pub nv_enc_unlock_input_buffer: *mut c_void,
        pub nv_enc_get_encode_stats: *mut c_void,
        pub nv_enc_get_sequence_params: *mut c_void,
        pub nv_enc_register_async_event: *mut c_void,
        pub nv_enc_unregister_async_event: *mut c_void,
        pub nv_enc_map_input_resource: Option<FnMap>,
        pub nv_enc_unmap_input_resource: Option<FnHandle>,
        pub nv_enc_destroy_encoder: Option<FnEncoder>,
        pub nv_enc_invalidate_ref_frames: Option<FnInvalidateRefFrames>,
        pub nv_enc_open_encode_session_ex: Option<FnOpenSessionEx>,
        pub nv_enc_register_resource: Option<FnRegister>,
        pub nv_enc_unregister_resource: Option<FnHandle>,
        pub nv_enc_reconfigure_encoder: Option<FnReconfigure>,
        pub reserved1: *mut c_void,
        pub nv_enc_create_mv_buffer: *mut c_void,
        pub nv_enc_destroy_mv_buffer: *mut c_void,
        pub nv_enc_run_motion_estimation_only: *mut c_void,
        pub nv_enc_get_last_error_string: *mut c_void,
        pub nv_enc_set_io_cuda_streams: *mut c_void,
        pub nv_enc_get_encode_preset_config_ex: Option<FnPresetEx>,
        pub nv_enc_get_sequence_param_ex: *mut c_void,
        pub nv_enc_restore_encoder_state: *mut c_void,
        pub nv_enc_lookahead_picture: *mut c_void,
        pub reserved2: [*mut c_void; 275],
    }
    const _: () = assert!(core::mem::size_of::<NvEncodeApiFunctionList>() == 2552);

    crate::shared_library::shared_library! {
        pub struct LibNvidiaEncode = LIBNVIDIA_ENCODE;
        when missing return NV_ENC_ERR_NO_ENCODE_DEVICE;
        // Populate the function table (must have `version` set on input).
        pub fn nv_encode_api_create_instance = "NvEncodeAPICreateInstance"(list: *mut NvEncodeApiFunctionList) -> NvEncStatus;
    }

    pub(crate) use crate::cuda_driver_ffi::{cu_ctx_pop_current, cu_ctx_push_current};
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn nv12(w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    // --- Pure-logic coverage (no GPU): caps, domain, and the version macro ---

    #[test]
    fn struct_versions_match_the_sdk_macro() {
        // The probed values from nvEncodeAPI.h 13.0 (NVENCAPI_STRUCT_VERSION,
        // with the high bit for the *_VER_HI structs). Catches a macro slip.
        assert_eq!(ffi::NV_ENCODE_API_FUNCTION_LIST_VER, 1879179277);
        assert_eq!(ffi::NV_ENC_INITIALIZE_PARAMS_VER, 4026990605);
        assert_eq!(ffi::NV_ENC_CONFIG_VER, 4027121677);
        assert_eq!(ffi::NV_ENC_PRESET_CONFIG_VER, 4026859533);
        assert_eq!(ffi::NV_ENC_RC_PARAMS_VER, 1879113741);
        assert_eq!(ffi::NV_ENC_REGISTER_RESOURCE_VER, 1879375885);
        assert_eq!(ffi::NV_ENC_MAP_INPUT_RESOURCE_VER, 1879310349);
        assert_eq!(ffi::NV_ENC_PIC_PARAMS_VER, 4026990605);
        assert_eq!(ffi::NV_ENC_LOCK_BITSTREAM_VER, 4026662925);
        assert_eq!(ffi::NV_ENC_RECONFIGURE_PARAMS_VER, 4026662925);
        assert_eq!(ffi::NVENCAPI_VERSION, 13);
    }

    #[test]
    fn h264_codec_guid_bytes() {
        // {6BC82762-4E63-4ca4-AA85-1E50F321F6BF}
        let g = ffi::NV_ENC_CODEC_H264_GUID;
        assert_eq!(g.data1, 0x6bc82762);
        assert_eq!(g.data2, 0x4e63);
        assert_eq!(g.data3, 0x4ca4);
        assert_eq!(g.data4, [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf]);
    }

    #[test]
    fn caps_constraint_is_nv12_to_h264() {
        let e = NvEnc::new();
        let CapsConstraint::DerivedOutput(derive) = e.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        // NV12 in -> H.264 at the same geometry.
        let out = derive(&nv12(1920, 1080));
        assert!(out.accepts(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }));
        // Non-NV12 (I420) yields an empty set, rejected at solve.
        let i420 = Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert!(derive(&i420).alternatives().is_empty());
    }

    #[test]
    fn hevc_codec_selects_h265_output_and_guid() {
        let e = NvEnc::new().with_codec(VideoCodec::H265);
        // The encode GUID switches to HEVC.
        let g = e.encode_guid();
        assert_eq!(g.data1, ffi::NV_ENC_CODEC_HEVC_GUID.data1);
        // NV12 (and RGBA) in -> H.265 out at the same geometry.
        let CapsConstraint::DerivedOutput(derive) = e.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let out = derive(&nv12(1280, 720));
        assert!(out.accepts(&Caps::CompressedVideo {
            codec: VideoCodec::H265,
            width: Dim::Fixed(1280),
            height: Dim::Fixed(720),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }));
        assert!(!out.accepts(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1280),
            height: Dim::Fixed(720),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }));
    }

    #[test]
    fn gop_properties_round_trip_onto_the_encode_config() {
        let mut e = NvEnc::new();
        // Default: an infinite GOP, IDRs only on demand.
        assert_eq!(e.get_property("gop-size"), Some(PropValue::Int(-1)));
        assert_eq!(e.gop_length(), ffi::NVENC_INFINITE_GOPLENGTH);
        assert_eq!(
            e.get_property("repeat-sequence-header"),
            Some(PropValue::Bool(false))
        );

        e.set_property("gop-size", PropValue::Int(30)).unwrap();
        e.set_property("repeat-sequence-header", PropValue::Bool(true))
            .unwrap();
        assert_eq!(e.get_property("gop-size"), Some(PropValue::Int(30)));
        assert_eq!(
            e.get_property("repeat-sequence-header"),
            Some(PropValue::Bool(true))
        );
        assert_eq!(e.gop_length(), 30);
        for name in ["gop-size", "repeat-sequence-header"] {
            assert!(e.properties().iter().any(|s| s.name == name));
        }

        // Both land in the codec-specific arm of the config union: IDR period
        // and the repeat-SPS/PPS bit.
        // SAFETY: the config struct is plain old data; all-zero is the state the
        // driver's preset call would otherwise fill.
        let mut config: ffi::Config = unsafe { core::mem::zeroed() };
        e.fill_encode_config(&mut config);
        assert_eq!(config.gop_length, 30);
        // SAFETY: reading back the H.264 arm this element just wrote.
        let h264 = unsafe { &*(config.encode_codec_config.as_ptr() as *const ffi::ConfigH264) };
        assert_eq!(h264.idr_period, 30);
        assert_eq!(
            h264.bitfields & ffi::NV_ENC_H264_REPEAT_SPSPPS_BIT,
            ffi::NV_ENC_H264_REPEAT_SPSPPS_BIT
        );
        assert_eq!(h264.input_bit_depth, ffi::NV_ENC_BIT_DEPTH_8);
    }

    #[test]
    fn ten_bit_input_selects_main10_and_the_10bit_buffer_format() {
        let mut e = NvEnc::new().with_codec(VideoCodec::H265);
        let p010 = Caps::RawVideo {
            format: RawVideoFormat::P010,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        e.configure_pipeline(&p010).unwrap();
        assert_eq!(e.nv_buffer_format(), ffi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT);
        // SAFETY: plain-old-data config, as above.
        let mut config: ffi::Config = unsafe { core::mem::zeroed() };
        e.fill_encode_config(&mut config);
        assert_eq!(
            config.profile_guid.data1,
            ffi::NV_ENC_HEVC_PROFILE_MAIN10_GUID.data1
        );
        // SAFETY: reading back the HEVC arm this element just wrote.
        let hevc = unsafe { &*(config.encode_codec_config.as_ptr() as *const ffi::ConfigHevc) };
        assert_eq!(hevc.input_bit_depth, ffi::NV_ENC_BIT_DEPTH_10);
        assert_eq!(hevc.output_bit_depth, ffi::NV_ENC_BIT_DEPTH_10);

        // P010 into an H.264 encoder derives nothing and is rejected at configure.
        let mut avc = NvEnc::new();
        assert_eq!(
            avc.configure_pipeline(&p010).err(),
            Some(G2gError::CapsMismatch)
        );
        let CapsConstraint::DerivedOutput(derive) = avc.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        assert!(derive(&p010).alternatives().is_empty());
    }

    #[test]
    fn configure_rejects_non_nv12() {
        let mut ok = NvEnc::new();
        assert!(ok.configure_pipeline(&nv12(1280, 720)).is_ok());
        assert_eq!(ok.width, 1280);
        assert_eq!(ok.height, 720);

        let mut bad = NvEnc::new();
        let i420 = Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(1280),
            height: Dim::Fixed(720),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert_eq!(
            bad.configure_pipeline(&i420).err(),
            Some(G2gError::CapsMismatch)
        );
    }

    #[tokio::test]
    async fn system_memory_frame_is_rejected() {
        // NvEnc is the device-resident encoder: a System frame is the wrong
        // domain (FfmpegVideoEnc handles that path). No GPU needed for this.
        use g2g_core::frame::Frame;

        use g2g_core::FrameTiming;

        struct NullSink;
        impl OutputSink for NullSink {
            fn poll_push(
                &mut self,
                _cx: &mut core::task::Context<'_>,
                packet_slot: &mut Option<PipelinePacket>,
            ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
                packet_slot.take();
                core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
            }
        }

        let mut enc = NvEnc::new();
        enc.configure_pipeline(&nv12(320, 240)).unwrap();
        let frame = Frame::from_system_bytes(
            alloc::vec![0u8; 320 * 240 * 3 / 2],
            FrameTiming::default(),
            0,
        );
        let err = enc
            .process(PipelinePacket::DataFrame(frame), &mut NullSink)
            .await;
        assert_eq!(err.err(), Some(G2gError::UnsupportedDomain));
    }

    /// Owns the CUDA context the test's source surfaces live in, destroyed after
    /// every `DevAlloc` on it (so it is dropped last).
    struct CtxGuard(u64);

    impl Drop for CtxGuard {
        fn drop(&mut self) {
            // SAFETY: the context created in `test_context`, destroyed once.
            unsafe {
                let _ = cu::cu_ctx_destroy(self.0 as *mut core::ffi::c_void);
            }
        }
    }

    /// Collects the announced caps and every system-memory payload (an encoded
    /// access unit, or a decoded frame on the decode-back leg).
    #[derive(Default)]
    struct CaptureSink {
        caps: Vec<Caps>,
        frames: Vec<Vec<u8>>,
    }

    impl OutputSink for CaptureSink {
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
                        if let Some(s) = f.domain.as_system_slice() {
                            self.frames.push(s.to_vec());
                        }
                    }
                    _ => {}
                }
                Ok(g2g_core::PushOutcome::Accepted)
            })
        }
    }

    /// Serializes the tests that open an NVENC session: several concurrent encode
    /// sessions in one process have been seen to fault inside the driver.
    pub(crate) async fn encode_session_lock() -> tokio::sync::MutexGuard<'static, ()> {
        static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        LOCK.lock().await
    }

    #[cfg(all(
        target_os = "windows",
        feature = "d3d11-convert",
        feature = "mf-decode"
    ))]
    #[test]
    fn a_d3d11_nv12_texture_encodes_and_decodes_back() {
        use g2g_core::frame::Frame;
        use g2g_core::FrameTiming;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_SUBRESOURCE_DATA,
            D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};

        const W: u32 = 320;
        const H: u32 = 240;
        const FRAMES: u64 = 10;
        // measured 0.001 on an RTX 3090, and consecutive patterns differ by 7
        const MAX_MEAN_LUMA_ERROR: f64 = 1.0;

        let _lock = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime")
            .block_on(encode_session_lock());
        if missing_driver_library().is_some() {
            return;
        }
        let Some(device) = crate::d3d11convert::tests::video_device() else {
            return;
        };
        let frames: Vec<PipelinePacket> = (0..FRAMES)
            .map(|seq| {
                let pixels = nv12_pattern(W, H, seq);
                // the bind flags d3d11convert gives its output textures
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: W,
                    Height: H,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_NV12,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32,
                    CPUAccessFlags: 0,
                    MiscFlags: 0,
                };
                let data = D3D11_SUBRESOURCE_DATA {
                    pSysMem: pixels.as_ptr().cast(),
                    SysMemPitch: W,
                    SysMemSlicePitch: 0,
                };
                let mut texture = None;
                // SAFETY: `pixels` is a tight NV12 frame, its chroma rows right after the luma rows at the stated pitch.
                unsafe {
                    device
                        .CreateTexture2D(&desc, Some(&data), Some(&mut texture))
                        .expect("create the nv12 texture");
                }
                let domain = crate::d3d11texture::texture_frame(
                    &device,
                    Arc::new(crate::d3d11texture::TextureOwner(texture.expect("texture"))),
                    W,
                    H,
                    DXGI_FORMAT_NV12,
                );
                PipelinePacket::DataFrame(Frame::new(domain, FrameTiming::default(), seq))
            })
            .collect();

        let encoded = crate::testutil::run_packets(&mut NvEnc::new(), &nv12(W, H), frames);
        let stream = crate::testutil::data_bytes(&encoded.packets);
        let decoded = crate::testutil::decode_h264(&mut crate::mfdecode::MfDecode::new(), &stream);
        let pictures: Vec<&[u8]> = decoded
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
                _ => None,
            })
            .collect();
        assert_eq!(
            pictures.len(),
            FRAMES as usize,
            "every texture decodes back"
        );
        let luma_len = (W * H) as usize;
        for (seq, picture) in pictures.iter().enumerate() {
            let expected = nv12_pattern(W, H, seq as u64);
            let total_error: u64 = picture[..luma_len]
                .iter()
                .zip(&expected[..luma_len])
                .map(|(decoded, source)| u64::from(decoded.abs_diff(*source)))
                .sum();
            let mean_error = total_error as f64 / luma_len as f64;
            assert!(
                mean_error <= MAX_MEAN_LUMA_ERROR,
                "frame {seq} luma is {mean_error} off the texture it was encoded from"
            );
        }
    }

    /// A tight NV12 frame (pitch == width) holding a moving diagonal ramp over
    /// neutral chroma, so the encoder has real content to compress.
    fn nv12_pattern(w: u32, h: u32, seq: u64) -> Vec<u8> {
        let (w, h) = (w as usize, h as usize);
        let mut host = alloc::vec![128u8; w * h * 3 / 2];
        for y in 0..h {
            for x in 0..w {
                host[y * w + x] = ((x + y + seq as usize * 7) & 0xff) as u8;
            }
        }
        host
    }

    /// The same pattern as a tight P010 frame: 16-bit little-endian samples with
    /// the value in the top 10 bits, chroma neutral at mid-scale.
    #[cfg(feature = "nvdec")]
    fn p010_pattern(w: u32, h: u32, seq: u64) -> Vec<u8> {
        let (w, h) = (w as usize, h as usize);
        let mut host = alloc::vec![0u8; w * h * 3];
        let put = |host: &mut Vec<u8>, i: usize, sample: u16| {
            host[2 * i..2 * i + 2].copy_from_slice(&(sample << 6).to_le_bytes());
        };
        for y in 0..h {
            for x in 0..w {
                put(
                    &mut host,
                    y * w + x,
                    ((x + y + seq as usize * 7) & 0x3ff) as u16,
                );
            }
        }
        for i in w * h..w * h * 3 / 2 {
            put(&mut host, i, 512);
        }
        host
    }

    /// Bring up a CUDA context for the source surfaces, or `None` when this host
    /// has no NVIDIA GPU (the test then skips).
    fn test_context() -> Option<CtxGuard> {
        // SAFETY: standard CUDA driver bring-up; every result is checked and the
        // path bails before using a handle on failure.
        unsafe {
            if cu::cu_init(0) != 0 {
                std::eprintln!("skipping: cuInit failed (no NVIDIA GPU)");
                return None;
            }
            let mut dev = 0i32;
            if cu::cu_device_get(&mut dev, 0) != 0 {
                std::eprintln!("skipping: no CUDA device");
                return None;
            }
            let mut ctx: *mut core::ffi::c_void = core::ptr::null_mut();
            if cu::cu_ctx_create(&mut ctx, 0, dev) != 0 || ctx.is_null() {
                std::eprintln!("skipping: cuCtxCreate failed");
                return None;
            }
            Some(CtxGuard(ctx as u64))
        }
    }

    /// Upload one packed semi-planar surface (`host` holds `h` luma rows of
    /// `pitch` bytes then the chroma plane) into `ctx` as a CUDA frame.
    fn upload_frame(
        ctx: u64,
        host: &[u8],
        w: u32,
        h: u32,
        pitch: u32,
        seq: u64,
    ) -> Option<g2g_core::frame::Frame> {
        // SAFETY: allocate + upload one surface in the test context, pushed /
        // popped around the calls; `host` outlives the copy.
        unsafe {
            let _ = ffi::cu_ctx_push_current(ctx as *mut core::ffi::c_void);
            let mut dptr = 0u64;
            let ok = cu::cu_mem_alloc(&mut dptr, host.len()) == 0
                && cu::cu_memcpy_htod(dptr, host.as_ptr() as *const core::ffi::c_void, host.len())
                    == 0;
            let mut popped = core::ptr::null_mut();
            let _ = ffi::cu_ctx_pop_current(&mut popped);
            if !ok {
                return None;
            }
            Some(g2g_core::frame::Frame::new(
                MemoryDomain::Cuda(OwnedCudaBuffer::new(
                    dptr,
                    dptr + (pitch as u64) * (h as u64),
                    pitch,
                    pitch,
                    w,
                    h,
                    ctx,
                    0,
                    alloc::sync::Arc::new(DevAlloc { dptr, ctx }),
                )),
                g2g_core::FrameTiming {
                    pts_ns: seq * 33_000_000,
                    ..Default::default()
                },
                seq,
            ))
        }
    }

    // --- On-hardware round trip (RTX 3060 host): NV12 CUDA surface -> NvEnc ->
    // Annex-B, decoded back through FfmpegVideoDec. Skips cleanly with no NVIDIA
    // GPU / SDK. Needs the `ffmpeg` feature for the decode-back leg. ---

    #[cfg(feature = "ffmpeg")]
    #[tokio::test]
    async fn nvenc_round_trips_a_cuda_nv12_surface() {
        gpu_round_trip().await;
    }

    struct BitrateTargetSink {
        target_bps: u32,
    }

    impl OutputSink for BitrateTargetSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Bitrate(self.target_bps)))
        }
    }

    #[tokio::test]
    async fn a_downstream_bitrate_target_retargets_the_live_session() {
        const W: u32 = 320;
        const H: u32 = 240;
        const TARGET_BPS: u32 = 1_000_000;
        let _lock = encode_session_lock().await;
        let Some(ctx_guard) = test_context() else {
            return;
        };
        let mut enc = NvEnc::new();
        enc.configure_pipeline(&nv12(W, H)).unwrap();
        let mut sink = BitrateTargetSink {
            target_bps: TARGET_BPS,
        };
        for seq in 0..4u64 {
            let Some(frame) = upload_frame(ctx_guard.0, &nv12_pattern(W, H, seq), W, H, W, seq)
            else {
                std::eprintln!("skipping: CUDA alloc/upload failed");
                return;
            };
            if enc
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .is_err()
            {
                std::eprintln!("skipping: NVENC unavailable on this host");
                return;
            }
        }
        assert_eq!(enc.applied_bitrate_bps(), TARGET_BPS);
    }

    // encodes four pictures of `size` numbered from `first_seq`, false without an NVENC to test on
    async fn encode_pictures(
        enc: &mut NvEnc,
        sink: &mut CaptureSink,
        context: u64,
        (width, height): (u32, u32),
        first_seq: u64,
    ) -> bool {
        for seq in first_seq..first_seq + 4 {
            let pixels = nv12_pattern(width, height, seq);
            let Some(frame) = upload_frame(context, &pixels, width, height, width, seq) else {
                std::eprintln!("skipping: CUDA alloc/upload failed");
                return false;
            };
            let encoded = enc.process(PipelinePacket::DataFrame(frame), sink).await;
            if first_seq == 0 && seq == 0 && encoded.is_err() {
                std::eprintln!("skipping: NVENC unavailable on this host");
                return false;
            }
            encoded.expect("encode");
        }
        true
    }

    #[tokio::test]
    async fn a_new_input_size_opens_a_new_session_and_is_announced() {
        use crate::nalparse::NalCodec;
        const SMALL: (u32, u32) = (320, 240);
        const LARGE: (u32, u32) = (640, 480);
        let _lock = encode_session_lock().await;
        let Some(ctx_guard) = test_context() else {
            return;
        };
        let mut enc = NvEnc::new();
        let mut sink = CaptureSink::default();
        for (size, first_seq) in [(SMALL, 0), (LARGE, 4)] {
            enc.configure_pipeline(&nv12(size.0, size.1)).unwrap();
            if !encode_pictures(&mut enc, &mut sink, ctx_guard.0, size, first_seq).await {
                return;
            }
        }
        let announced: Vec<Dim> = sink
            .caps
            .iter()
            .map(|caps| match caps {
                Caps::CompressedVideo { width, .. } => width.clone(),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(announced, [Dim::Fixed(SMALL.0), Dim::Fixed(LARGE.0)]);
        let coded: Vec<(usize, u32, u32)> = sink
            .frames
            .iter()
            .enumerate()
            .filter_map(|(index, unit)| {
                let sps = crate::h264parse::H264Codec::extract_sps_info(unit)?;
                Some((index, sps.width, sps.height))
            })
            .collect();
        assert_eq!(coded, [(0, SMALL.0, SMALL.1), (4, LARGE.0, LARGE.1)]);
    }

    #[tokio::test]
    async fn the_first_picture_after_a_flush_is_an_idr() {
        const SIZE: (u32, u32) = (320, 240);
        let _lock = encode_session_lock().await;
        let Some(ctx_guard) = test_context() else {
            return;
        };
        let mut enc = NvEnc::new();
        enc.configure_pipeline(&nv12(SIZE.0, SIZE.1)).unwrap();
        let mut sink = CaptureSink::default();
        if !encode_pictures(&mut enc, &mut sink, ctx_guard.0, SIZE, 0).await {
            return;
        }
        enc.process(PipelinePacket::Flush, &mut sink).await.unwrap();
        encode_pictures(&mut enc, &mut sink, ctx_guard.0, SIZE, 0).await;
        let keyframes: Vec<bool> = sink
            .frames
            .iter()
            .map(|unit| crate::annexb::au_is_keyframe(VideoCodec::H264, unit))
            .collect();
        assert_eq!(
            keyframes,
            [true, false, false, false, true, false, false, false]
        );
    }

    // low-amplitude noise defeats prediction but still compresses, so rate control sets the IDR size
    fn nv12_noise(w: u32, h: u32, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..w as usize * h as usize * 3 / 2)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                120 + (state % 16) as u8
            })
            .collect()
    }

    #[tokio::test]
    async fn the_first_idr_stays_within_a_few_frames_of_budget() {
        const W: u32 = 320;
        const H: u32 = 240;
        const BITRATE_BPS: u32 = 1_000_000;
        const MOST_FRAMES_OF_BUDGET: usize = 4;
        let _lock = encode_session_lock().await;
        let Some(ctx_guard) = test_context() else {
            return;
        };
        let mut enc = NvEnc::new().with_bitrate(BITRATE_BPS);
        enc.configure_pipeline(&nv12(W, H)).unwrap();
        let mut sink = CaptureSink::default();
        let Some(frame) = upload_frame(ctx_guard.0, &nv12_noise(W, H, 1), W, H, W, 0) else {
            std::eprintln!("skipping: CUDA alloc/upload failed");
            return;
        };
        if enc
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .is_err()
        {
            std::eprintln!("skipping: NVENC unavailable on this host");
            return;
        }
        let (rate_num, rate_den) = DEFAULT_FRAMERATE;
        let frame_budget_bytes = (BITRATE_BPS as usize / 8) * rate_den as usize / rate_num as usize;
        let idr = sink
            .frames
            .first()
            .expect("the first frame encodes at once");
        assert!(
            idr.len() <= frame_budget_bytes * MOST_FRAMES_OF_BUDGET,
            "the first IDR is {} bytes against a {frame_budget_bytes} byte frame budget",
            idr.len()
        );
    }

    /// CUDA driver FFI used only to synthesize a device-resident input surface
    /// for the on-hardware tests (allocate, upload, free).
    mod cu {
        pub(super) use crate::cuda_driver_ffi::{
            cu_ctx_create, cu_ctx_destroy, cu_device_get, cu_init, cu_mem_alloc, cu_mem_free,
            cu_memcpy_htod,
        };
    }

    /// Frees one device allocation when the synthesized frame is dropped.
    #[derive(Debug)]
    struct DevAlloc {
        dptr: u64,
        ctx: u64,
    }
    impl g2g_core::memory::CudaKeepAlive for DevAlloc {}
    impl Drop for DevAlloc {
        fn drop(&mut self) {
            // SAFETY: free on the allocating context; best-effort.
            unsafe {
                let _ = ffi::cu_ctx_push_current(self.ctx as *mut core::ffi::c_void);
                let _ = cu::cu_mem_free(self.dptr);
                let mut popped = core::ptr::null_mut();
                let _ = ffi::cu_ctx_pop_current(&mut popped);
            }
        }
    }

    #[cfg(feature = "ffmpeg")]
    async fn gpu_round_trip() {
        use g2g_core::frame::Frame;

        use g2g_core::FrameTiming;

        let _lock = encode_session_lock().await;
        const W: u32 = 320;
        const H: u32 = 240;

        let Some(ctx_guard) = test_context() else {
            return;
        };
        let ctx = ctx_guard.0;
        // A moving NV12 pattern as a CUDA-resident frame (tight, pitch == width).
        let make_frame = |seq: u64| -> Option<Frame> {
            upload_frame(ctx, &nv12_pattern(W, H, seq), W, H, W, seq)
        };

        const RETARGET_BPS: u32 = 1_000_000; // drop from the 4 Mbps default mid-stream
        let mut enc = NvEnc::new();
        enc.configure_pipeline(&nv12(W, H)).unwrap();
        let mut sink = CaptureSink::default();
        for i in 0..10u64 {
            // Retarget the bitrate mid-stream (M277): the next frame reconfigures
            // the live session. The stream is decoded back below, proving the
            // post-retarget bitstream is still valid.
            if i == 5 {
                enc.set_property("bitrate", PropValue::Uint(RETARGET_BPS as u64))
                    .unwrap();
            }
            let Some(frame) = make_frame(i) else {
                std::eprintln!("skipping: CUDA alloc/upload failed");
                return;
            };
            // First frame opens the session; if NVENC is unavailable, skip.
            if enc
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .is_err()
            {
                std::eprintln!("skipping: NVENC unavailable on this host");
                return;
            }
        }
        enc.process(PipelinePacket::Eos, &mut sink).await.unwrap();
        // The live reconfigure ran: the applied bitrate now tracks the new target.
        assert_eq!(
            enc.applied_bitrate_bps(),
            RETARGET_BPS,
            "nvEncReconfigureEncoder retargeted the live session"
        );

        assert!(!sink.frames.is_empty(), "NVENC produced H.264 access units");
        assert_eq!(
            sink.caps,
            alloc::vec![Caps::CompressedVideo {
                codec: VideoCodec::H264,
                width: Dim::Fixed(W),
                height: Dim::Fixed(H),
                framerate: Rate::Fixed(30 << 16),
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::AccessUnit,
            }],
            "output caps announced once"
        );
        let first = &sink.frames[0];
        let annex_b = first.starts_with(&[0, 0, 0, 1]) || first.starts_with(&[0, 0, 1]);
        assert!(
            annex_b,
            "NVENC output is Annex-B framed, got {:?}",
            &first[..4.min(first.len())]
        );

        // Decode the stream back to prove it is a real, decodable H.264 bitstream.
        let mut dec = crate::ffmpegdec::FfmpegVideoDec::new();
        dec.configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        })
        .expect("open H.264 decoder");
        let mut dsink = CaptureSink::default();
        for au in &sink.frames {
            let f = Frame::from_system_bytes(au.clone(), FrameTiming::default(), 0);
            dec.process(PipelinePacket::DataFrame(f), &mut dsink)
                .await
                .expect("decode AU");
        }
        dec.process(PipelinePacket::Eos, &mut dsink)
            .await
            .expect("drain decoder");

        let geometry = dsink.caps.iter().find_map(|c| match c {
            Caps::RawVideo {
                width: Dim::Fixed(w),
                height: Dim::Fixed(h),
                ..
            } => Some((*w, *h)),
            _ => None,
        });
        assert_eq!(
            geometry,
            Some((W, H)),
            "NVENC stream decodes back to {W}x{H}"
        );
        assert!(
            !dsink.frames.is_empty(),
            "NVENC stream decoded to raw frames"
        );
    }

    // --- On-hardware GOP / 10-bit encodes (RTX 3060 host). Each opens one NVENC
    // session at a time (the session lock) and skips cleanly with no GPU. ---

    /// Annex-B NAL payloads of a byte stream, in order (start codes stripped).
    fn annex_b_nals(stream: &[u8]) -> Vec<&[u8]> {
        let mut starts = Vec::new();
        let mut i = 0;
        while i + 3 <= stream.len() {
            if stream[i] == 0 && stream[i + 1] == 0 {
                if stream[i + 2] == 1 {
                    starts.push(i + 3);
                    i += 3;
                    continue;
                }
                if i + 4 <= stream.len() && stream[i + 2] == 0 && stream[i + 3] == 1 {
                    starts.push(i + 4);
                    i += 4;
                    continue;
                }
            }
            i += 1;
        }
        starts
            .iter()
            .enumerate()
            .map(|(k, &b)| &stream[b..starts.get(k + 1).copied().unwrap_or(stream.len())])
            .collect()
    }

    #[tokio::test]
    async fn finite_gop_repeats_parameter_sets_on_every_idr() {
        let _lock = encode_session_lock().await;
        const W: u32 = 320;
        const H: u32 = 240;
        const GOP: i32 = 4;
        const FRAMES: u64 = 12;

        let Some(ctx_guard) = test_context() else {
            return;
        };
        let ctx = ctx_guard.0;
        let mut enc = NvEnc::new()
            .with_gop_size(GOP)
            .with_repeat_sequence_header(true);
        enc.configure_pipeline(&nv12(W, H)).unwrap();
        let mut sink = CaptureSink::default();
        for i in 0..FRAMES {
            let Some(frame) = upload_frame(ctx, &nv12_pattern(W, H, i), W, H, W, i) else {
                std::eprintln!("skipping: CUDA alloc/upload failed");
                return;
            };
            if enc
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .is_err()
            {
                std::eprintln!("skipping: NVENC unavailable on this host");
                return;
            }
        }
        assert_eq!(sink.frames.len(), FRAMES as usize, "one AU per input frame");

        // Per AU: is it an IDR (NAL type 5), and does it carry SPS (7) + PPS (8)?
        let mut idr_at = Vec::new();
        let mut idrs_with_parameter_sets = 0;
        for (i, au) in sink.frames.iter().enumerate() {
            let types: Vec<u8> = annex_b_nals(au)
                .iter()
                .filter_map(|n| n.first().map(|b| b & 0x1F))
                .collect();
            if types.contains(&5) {
                idr_at.push(i);
                if types.contains(&7) && types.contains(&8) {
                    idrs_with_parameter_sets += 1;
                }
            }
        }
        assert_eq!(
            idr_at,
            std::vec![0, 4, 8],
            "a gop-size of {GOP} puts an IDR every {GOP} frames"
        );
        assert_eq!(
            idrs_with_parameter_sets,
            idr_at.len(),
            "repeat-sequence-header writes SPS/PPS ahead of every IDR"
        );
    }

    /// Sends `reply` back to the encoder for the access unit at `reply_at`, and
    /// accepts every other push.
    #[cfg(feature = "ffmpeg")]
    struct ReplySink {
        capture: CaptureSink,
        reply_at: usize,
        reply: g2g_core::PushOutcome,
    }

    #[cfg(feature = "ffmpeg")]
    impl OutputSink for ReplySink {
        fn poll_push(
            &mut self,
            cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            let replies = matches!(packet_slot, Some(PipelinePacket::DataFrame(_)))
                && self.capture.frames.len() == self.reply_at;
            let pushed = self.capture.poll_push(cx, packet_slot);
            match replies {
                true => core::task::Poll::Ready(Ok(self.reply.clone())),
                false => pushed,
            }
        }
    }

    #[cfg(feature = "ffmpeg")]
    #[derive(Debug)]
    struct FrameAfterLoss {
        mean_luma_error: u64,
        bytes: usize,
        key_frame_bytes: usize,
    }

    /// Encodes frames 0 to 7 with four reference frames, sending `reply` after
    /// frame 6 as a client that lost frames 5 and 6 would, then decodes frames 0
    /// to 4 and 7 and compares the decoded frame 7 with its source.
    #[cfg(feature = "ffmpeg")]
    async fn frame_after_loss(
        codec: VideoCodec,
        reply: g2g_core::PushOutcome,
    ) -> Option<FrameAfterLoss> {
        use g2g_core::frame::Frame;

        use g2g_core::FrameTiming;
        const W: u32 = 320;
        const H: u32 = 240;
        const FRAMES: u64 = 8;
        const LOST: core::ops::RangeInclusive<usize> = 5..=6;

        let ctx_guard = test_context()?;
        let mut enc = NvEnc::new().with_codec(codec);
        enc.set_property("ref-frames", PropValue::Uint(4)).unwrap();
        enc.configure_pipeline(&nv12(W, H)).unwrap();
        let mut sink = ReplySink {
            capture: CaptureSink::default(),
            reply_at: *LOST.end(),
            reply,
        };
        for i in 0..FRAMES {
            let frame = upload_frame(ctx_guard.0, &nv12_pattern(W, H, i), W, H, W, i)?;
            if enc
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .is_err()
            {
                std::eprintln!("skipping: NVENC unavailable on this host");
                return None;
            }
        }
        let encoded = sink.capture.frames;
        assert_eq!(encoded.len(), FRAMES as usize, "one AU per input frame");

        let mut dec = crate::ffmpegdec::FfmpegVideoDec::new();
        dec.configure_pipeline(&Caps::CompressedVideo {
            codec,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        })
        .unwrap();
        let mut decoded = CaptureSink::default();
        for (_, access_unit) in encoded
            .iter()
            .enumerate()
            .filter(|(i, _)| !LOST.contains(i))
        {
            let frame = Frame::from_system_bytes(access_unit.clone(), FrameTiming::default(), 0);
            dec.process(PipelinePacket::DataFrame(frame), &mut decoded)
                .await
                .unwrap();
        }
        dec.process(PipelinePacket::Eos, &mut decoded)
            .await
            .unwrap();
        let last = decoded.frames.last().expect("frame 7 decodes");
        let source = nv12_pattern(W, H, FRAMES - 1);
        let luma = (W * H) as usize;
        let error: u64 = last[..luma]
            .iter()
            .zip(&source[..luma])
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        Some(FrameAfterLoss {
            mean_luma_error: error / luma as u64,
            bytes: encoded[FRAMES as usize - 1].len(),
            key_frame_bytes: encoded[0].len(),
        })
    }

    #[cfg(feature = "ffmpeg")]
    #[tokio::test]
    async fn invalidated_references_let_the_next_frame_decode_after_a_loss() {
        let _lock = encode_session_lock().await;
        for codec in [VideoCodec::H264, VideoCodec::H265] {
            let invalidate =
                g2g_core::PushOutcome::Reconfigure(g2g_core::Reconfigure::InvalidateReferences {
                    from_pts_ns: 5 * 33_000_000,
                });
            let Some(recovered) = frame_after_loss(codec, invalidate).await else {
                return;
            };
            let Some(corrupt) = frame_after_loss(codec, g2g_core::PushOutcome::Accepted).await
            else {
                return;
            };
            assert!(recovered.mean_luma_error <= 1, "{codec:?}: {recovered:?}");
            assert!(
                recovered.bytes * 4 < recovered.key_frame_bytes,
                "{codec:?}: the recovery frame is predicted, not intra: {recovered:?}"
            );
            assert!(corrupt.mean_luma_error >= 10, "{codec:?}: {corrupt:?}");
        }
    }

    #[cfg(feature = "nvdec")]
    #[tokio::test]
    async fn p010_input_encodes_as_hevc_main10() {
        let _lock = encode_session_lock().await;
        use crate::nvdec::NvDec;
        const W: u32 = 320;
        const H: u32 = 240;

        let Some(ctx_guard) = test_context() else {
            return;
        };
        let ctx = ctx_guard.0;
        let p010 = Caps::RawVideo {
            format: RawVideoFormat::P010,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        // 10-bit is HEVC-only on NVENC.
        assert_eq!(
            NvEnc::new().configure_pipeline(&p010).err(),
            Some(G2gError::CapsMismatch),
            "P010 into an H.264 encoder is rejected"
        );

        let mut enc = NvEnc::new().with_codec(VideoCodec::H265);
        enc.configure_pipeline(&p010).unwrap();
        let mut sink = CaptureSink::default();
        for i in 0..8u64 {
            // P010 rows are 2 bytes per sample, so the tight pitch is 2 * width.
            let Some(frame) = upload_frame(ctx, &p010_pattern(W, H, i), W, H, W * 2, i) else {
                std::eprintln!("skipping: CUDA alloc/upload failed");
                return;
            };
            if enc
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .is_err()
            {
                std::eprintln!("skipping: no 10-bit NVENC on this host");
                return;
            }
        }
        assert!(!sink.frames.is_empty(), "NVENC produced HEVC access units");

        // Decode it back: a Main 10 stream comes out of NVDEC as P010, which is
        // what proves the encode really was 10-bit and not silently truncated.
        let mut dec = NvDec::new();
        dec.configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H265,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        })
        .expect("open NVDEC");
        let mut decoded = 0usize;
        let mut out_caps = Vec::new();
        {
            struct DecSink<'a> {
                caps: &'a mut Vec<Caps>,
                count: &'a mut usize,
            }
            impl OutputSink for DecSink<'_> {
                fn poll_push(
                    &mut self,
                    _cx: &mut core::task::Context<'_>,
                    packet_slot: &mut Option<PipelinePacket>,
                ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
                    let packet = packet_slot.take().expect("poll_push without a packet");
                    core::task::Poll::Ready({
                        match packet {
                            PipelinePacket::CapsChanged(c) => self.caps.push(c),
                            PipelinePacket::DataFrame(_) => *self.count += 1,
                            _ => {}
                        }
                        Ok(g2g_core::PushOutcome::Accepted)
                    })
                }
            }
            let mut dsink = DecSink {
                caps: &mut out_caps,
                count: &mut decoded,
            };
            for au in &sink.frames {
                let f = g2g_core::frame::Frame::from_system_bytes(
                    au.clone(),
                    g2g_core::FrameTiming::default(),
                    0,
                );
                dec.process(PipelinePacket::DataFrame(f), &mut dsink)
                    .await
                    .expect("decode AU");
            }
            dec.process(PipelinePacket::Eos, &mut dsink)
                .await
                .expect("flush decoder");
        }
        assert!(decoded > 0, "the Main 10 stream decoded back");
        assert_eq!(
            out_caps,
            std::vec![Caps::RawVideo {
                format: RawVideoFormat::P010,
                width: Dim::Fixed(W),
                height: Dim::Fixed(H),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }],
            "the encoded stream is 10-bit end to end"
        );
    }
}
