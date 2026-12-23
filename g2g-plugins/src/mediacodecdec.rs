// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Android hardware H.264 decode via the NDK MediaCodec (`AMediaCodec`).
//!
//! `MediaCodecDec` is the Android counterpart of `VtDecode` (macOS VideoToolbox)
//! and `MfDecode` (Windows Media Foundation): it consumes Annex-B H.264
//! `DataFrame`s (`MemoryDomain::System`, what `RtspSrc` / `H264Parse` emit) and
//! produces decoded NV12 frames, also `MemoryDomain::System`. It is the first
//! element of the Android platform track (design/TODO.md "Platform: Android"); a
//! zero-copy `AHardwareBuffer` / `SurfaceTexture` path is the follow-up.
//!
//! Unlike VideoToolbox (which wants AVCC + out-of-band parameter sets),
//! MediaCodec takes the access units as Annex-B directly and the SPS/PPS as
//! `csd-0` / `csd-1` buffers in the `MediaFormat`. So the element reuses
//! [`crate::annexb::h264_parameter_sets`] for the codec-specific data but feeds
//! each frame's bytes unchanged (no AVCC conversion). It drives the codec
//! synchronously (queue one input buffer, render+drain ready output), wrapping
//! the safe `ndk` crate rather than raw FFI.
//!
//! **Output via an `ImageReader` Surface.** Modern vendor decoders only deliver
//! decoded frames as graphic (gralloc) buffers; configuring MediaCodec with no
//! Surface and reading ByteBuffers stalls them (validated on a Pixel: the codec's
//! graphic-block handoff corrupts and a binder call hangs ~23 s). So the codec
//! is configured to render into an `ImageReader`'s Surface; each output buffer is
//! released with `render=true`, then the decoded `Image` is acquired and its
//! `YUV_420_888` planes (whose row/pixel strides describe any vendor layout) are
//! packed to NV12. This needs the frame geometry up front (the `ImageReader` and
//! MediaCodec both require it): it arrives via `configure_pipeline`, as
//! `h264parse` supplies it from the SPS.
//!
//! **Binder threadpool (headless callers).** Codec2 allocates the decoder's
//! output graphic buffers by calling back into this process over binder. An
//! Android app gets a binder threadpool from the framework, but a bare native
//! process (a test binary, a CLI) has none, so the allocation transaction stalls.
//! Such a process must start one (`ABinderProcess_startThreadPool`) before
//! decoding; see `tests/android_mediacodec_smoke.rs` for the dlsym helper.
//!
//! Built against the `ndk` 0.9 MediaCodec + ImageReader (api-level-24) API.
//! Cross-compiled to `aarch64-linux-android` by CI; decode is validated on a
//! device (the `android_mediacodec_smoke` test, run via
//! `tools/android-mediacodec-smoke.sh`).

use core::future::Future;
use core::pin::Pin;
use core::time::Duration;

use ndk::media::image_reader::{AcquireResult, Image, ImageFormat, ImageReader};
use ndk::media::media_codec::{DequeuedOutputBufferInfoResult, MediaCodec, MediaCodecDirection};
use ndk::media::media_format::MediaFormat;
use ndk::native_window::NativeWindow;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, FrameTiming, G2gError,
    HardwareError, MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket, Rate,
    RawVideoFormat, VideoCodec,
};
// gpu-output property surface (mediacodec-wgpu only; the underlying field is gated).
#[cfg(feature = "mediacodec-wgpu")]
use g2g_core::{PropError, PropKind, PropValue, PropertySpec};

use crate::annexb::{h264_parameter_sets, h265_parameter_sets};
use crate::decoderinputs::DecoderInputs;
use crate::heldpictures::HeldPictures;
use crate::inputstamp::InputStamp;
use crate::mediacodec_common::{queue_input, BUFFER_FLAG_END_OF_STREAM, MAX_OUTPUT_POLLS};

use alloc::boxed::Box;
use alloc::vec::Vec;

/// Images the `ImageReader` may hold un-acquired. Must exceed the decoder's
/// output reorder depth so rendering never stalls waiting for us to acquire.
const MAX_IMAGES: i32 = 8;

/// One decoded frame ready to emit: NV12 bytes in the CPU path, or (in the
/// zero-copy GPU path) the decoded `AHardwareBuffer` to convert to a wgpu texture.
#[derive(Debug)]
enum DecodedFrame {
    Nv12 {
        nv12: Box<[u8]>,
        width: u32,
        height: u32,
    },
    /// An acquired reference to a decoded frame's `AHardwareBuffer`, held so it
    /// outlives the transient `Image`; converted to RGBA on the GPU in `process`.
    #[cfg(feature = "mediacodec-wgpu")]
    Ahb {
        ahb: ndk::hardware_buffer::HardwareBufferRef,
        width: u32,
        height: u32,
    },
}

/// Live codec plus the parameter sets it was configured with (so a mid-stream
/// SPS/PPS change rebuilds it) and the current output geometry / layout read from
/// the codec's output format.
struct CodecState {
    // `codec` is declared first so it drops (and stops) before the `reader` /
    // `window` backing its output Surface.
    codec: MediaCodec,
    /// The codec renders decoded frames into this reader's Surface; we acquire
    /// `Image`s and read their planes (handles any vendor colour layout).
    reader: ImageReader,
    /// The reader's Surface, handed to `configure`; kept resident for the codec.
    _window: NativeWindow,
    /// The codec-specific data the codec was configured with (Annex-B), kept so a
    /// mid-stream parameter-set change rebuilds it. `csd-0` and optional `csd-1`.
    csd0: Vec<u8>,
    csd1: Option<Vec<u8>>,
    width: u32,
    height: u32,
}

impl core::fmt::Debug for CodecState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CodecState")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// # Example
///
/// ```ignore
/// use g2g_plugins::mediacodecdec::MediaCodecDec;
///
/// let h264 = MediaCodecDec::h264();
/// let h265 = MediaCodecDec::h265();
/// ```
#[derive(Debug)]
pub struct MediaCodecDec {
    codec: VideoCodec,
    width: u32,
    height: u32,
    configured: bool,
    state: Option<CodecState>,
    last_caps: Option<Caps>,
    input_caps: Option<Caps>,
    input_stamps: DecoderInputs,
    held: HeldPictures,
    emitted: u64,
    /// Probe hook: an owned reference to the first decoded frame's backing
    /// `AHardwareBuffer`, captured so the GPU-interop bridge can query its Vulkan
    /// format / import it without re-driving the decode. Acquired (refcount bump)
    /// so it outlives the transient `Image` it came from.
    #[cfg(feature = "mediacodec-wgpu")]
    captured_ahb: Option<ndk::hardware_buffer::HardwareBufferRef>,
    /// Zero-copy output: when set, each decoded frame is converted to an
    /// RGBA `wgpu::Texture` on the GPU (no CPU NV12 pack) and emitted as
    /// `MemoryDomain::WgpuTexture` instead of system memory.
    #[cfg(feature = "mediacodec-wgpu")]
    gpu_output: bool,
    /// The wgpu/Vulkan interop device, created lazily on the first decoded frame
    /// in GPU-output mode (its creation is async).
    #[cfg(feature = "mediacodec-wgpu")]
    interop: Option<crate::mediacodec_wgpu::InteropDevice>,
    /// The reusable YCbCr -> RGBA converter, built lazily once the first decoded
    /// buffer's external format + geometry are known.
    #[cfg(feature = "mediacodec-wgpu")]
    converter: Option<crate::mediacodec_wgpu::YcbcrToRgba>,
}

// SAFETY: `ndk::media::MediaCodec` wraps a raw `AMediaCodec` pointer and is not
// `Send` by default. Like `MfDecode` / `VtDecode`, `MediaCodecDec` is built for a
// single-thread executor: every codec call lands on the element's owning task, so
// the pointer is never touched from two threads. We assert `Send` under that
// documented contract so the multi-thread runner accepts the element.
unsafe impl Send for MediaCodecDec {}

impl Default for MediaCodecDec {
    fn default() -> Self {
        Self::h264()
    }
}

impl MediaCodecDec {
    /// An H.264 MediaCodec decoder.
    pub fn h264() -> Self {
        Self::new(VideoCodec::H264)
    }

    /// An H.265 / HEVC MediaCodec decoder. Same shape as H.264; differs only in
    /// the MIME type and that the VPS+SPS+PPS pack into a single `csd-0`.
    pub fn h265() -> Self {
        Self::new(VideoCodec::H265)
    }

    fn new(codec: VideoCodec) -> Self {
        Self {
            codec,
            width: 0,
            height: 0,
            configured: false,
            state: None,
            last_caps: None,
            input_caps: None,
            input_stamps: DecoderInputs::default(),
            held: HeldPictures::default(),
            emitted: 0,
            #[cfg(feature = "mediacodec-wgpu")]
            captured_ahb: None,
            #[cfg(feature = "mediacodec-wgpu")]
            gpu_output: false,
            #[cfg(feature = "mediacodec-wgpu")]
            interop: None,
            #[cfg(feature = "mediacodec-wgpu")]
            converter: None,
        }
    }

    /// Enable the zero-copy GPU output path: decoded frames are converted to
    /// RGBA `wgpu::Texture`s on the GPU (importing each `AHardwareBuffer` through
    /// an immutable YCbCr-conversion sampler) and emitted as
    /// `MemoryDomain::WgpuTexture`, instead of the default CPU NV12 pack. The
    /// element must run on a single-thread executor in this mode (it submits to
    /// the wgpu device's queue directly), the same contract the codec pointer
    /// already requires.
    #[cfg(feature = "mediacodec-wgpu")]
    pub fn with_gpu_output(mut self) -> Self {
        self.gpu_output = true;
        self
    }

    /// Like [`with_gpu_output`](Self::with_gpu_output), but decode onto a
    /// caller-supplied interop device instead of one created lazily. The
    /// on-screen present path needs the decoder and the [`WgpuSink`] to share a
    /// single wgpu device (a texture binds only to its own device): the app builds
    /// one [`InteropDevice`](crate::mediacodec_wgpu::InteropDevice), derives a
    /// surface + sink from it via
    /// [`gpu_context`](crate::mediacodec_wgpu::InteropDevice::gpu_context) /
    /// [`create_android_surface`](crate::mediacodec_wgpu::create_android_surface),
    /// then hands the device here so the decoder converts frames on that very
    /// device. The same single-thread executor contract as `with_gpu_output`.
    #[cfg(feature = "mediacodec-wgpu")]
    pub fn with_gpu_device(mut self, dev: crate::mediacodec_wgpu::InteropDevice) -> Self {
        self.gpu_output = true;
        self.interop = Some(dev);
        self
    }

    /// Convert a decoded `AHardwareBuffer` to an RGBA `wgpu::Texture` on the GPU
    /// and wrap it as a `MemoryDomain::WgpuTexture`. Creates the interop device
    /// (async) and the reusable converter lazily on the first frame. The buffer
    /// is released back to the decoder as soon as the conversion completes.
    #[cfg(feature = "mediacodec-wgpu")]
    async fn convert_ahb_to_domain(
        &mut self,
        ahb: ndk::hardware_buffer::HardwareBufferRef,
        width: u32,
        height: u32,
    ) -> Result<MemoryDomain, G2gError> {
        use crate::mediacodec_wgpu::{
            ahb_format_info, create_android_interop_device, WgpuRgbaTexture, YcbcrToRgba,
        };

        if self.interop.is_none() {
            self.interop = Some(create_android_interop_device().await?);
        }
        let ahb_ptr = ahb.as_ptr() as *const ash::vk::AHardwareBuffer;
        if self.converter.is_none() {
            let dev = self.interop.as_ref().unwrap();
            // SAFETY: `dev` is the interop device; `ahb` is a live decoded buffer.
            let info = unsafe { ahb_format_info(dev, ahb_ptr)? };
            // SAFETY: same device; `info` is this buffer's format.
            self.converter = Some(unsafe { YcbcrToRgba::new(dev, &info, width, height)? });
        }
        // Clone the context handles before the &mut converter borrow.
        let context = self.interop.as_ref().unwrap().gpu_context();
        // SAFETY: `ahb` is live (held here); the converter was built on this
        // device for this format / geometry. The conversion is pipelined (submit
        // without wait); importing `ahb` gave Vulkan its own reference, so the
        // buffer may be released as soon as `convert` returns.
        let texture = unsafe { self.converter.as_mut().unwrap().convert(ahb_ptr)? };
        drop(ahb);
        let owner = WgpuRgbaTexture::new(context, texture);
        Ok(MemoryDomain::WgpuTexture(g2g_core::OwnedWgpuTexture::new(
            width,
            height,
            alloc::sync::Arc::new(owner),
        )))
    }

    /// Probe accessor: the first decoded frame's `AHardwareBuffer` (owned
    /// reference), once at least one frame has been drained. `None` before then.
    /// Used by the `mediacodec_wgpu` bridge to inspect the vendor buffer's Vulkan
    /// format on-device.
    #[cfg(feature = "mediacodec-wgpu")]
    pub fn captured_hardware_buffer(&self) -> Option<&ndk::hardware_buffer::HardwareBufferRef> {
        self.captured_ahb.as_ref()
    }

    /// The MediaCodec MIME type for this element's codec.
    fn mime(&self) -> &'static str {
        match self.codec {
            VideoCodec::H265 => "video/hevc",
            _ => "video/avc",
        }
    }

    /// Extract the codec-specific data (`csd-0`, optional `csd-1`) for the current
    /// codec from an access unit, or `None` until every parameter set has been
    /// seen. H.264 splits SPS (`csd-0`) and PPS (`csd-1`); H.265 concatenates
    /// VPS+SPS+PPS into `csd-0`. Each NAL is re-prefixed with an Annex-B start code.
    fn codec_specific_data(&self, au: &[u8]) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
        match self.codec {
            VideoCodec::H265 => {
                let (vps, sps, pps) = h265_parameter_sets(au);
                if vps.is_empty() || sps.is_empty() || pps.is_empty() {
                    return None;
                }
                let mut csd0 = annexb_join(&vps);
                csd0.extend_from_slice(&annexb_join(&sps));
                csd0.extend_from_slice(&annexb_join(&pps));
                Some((csd0, None))
            }
            _ => {
                let (sps, pps) = h264_parameter_sets(au);
                if sps.is_empty() || pps.is_empty() {
                    return None;
                }
                Some((annexb_join(&sps), Some(annexb_join(&pps))))
            }
        }
    }

    /// Count of decoded NV12 `DataFrame`s pushed downstream. Useful in tests.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Whether the zero-copy GPU output path is active (always false without the
    /// `mediacodec-wgpu` feature). Drives the negotiated output format.
    fn gpu_output_enabled(&self) -> bool {
        #[cfg(feature = "mediacodec-wgpu")]
        {
            self.gpu_output
        }
        #[cfg(not(feature = "mediacodec-wgpu"))]
        {
            false
        }
    }

    fn output_caps(&self) -> Caps {
        Caps::CompressedVideo {
            codec: self.codec,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    /// (Re)create the codec when the parameter sets first appear or change.
    fn ensure_codec(&mut self, au: &[u8]) -> Result<(), G2gError> {
        let Some((csd0, csd1)) = self.codec_specific_data(au) else {
            return Ok(()); // wait for a keyframe's parameter sets
        };
        if let Some(st) = self.state.as_ref() {
            if st.csd0 == csd0 && st.csd1 == csd1 {
                return Ok(());
            }
        }

        // MediaCodec.configure and the ImageReader both need the frame geometry;
        // it arrives via configure_pipeline (h264parse derives it from the SPS).
        if self.width == 0 || self.height == 0 {
            return Err(G2gError::NotConfigured);
        }

        let codec = MediaCodec::from_decoder_type(self.mime()).ok_or(G2gError::NotConfigured)?;

        // Decode into an ImageReader's Surface, not ByteBuffers: modern vendor
        // decoders only deliver graphic buffers (a no-Surface configure stalls on
        // them), and the YUV_420_888 Image planes expose a uniform, stride-
        // described layout we pack to NV12 regardless of the codec's colour format.
        let reader = ImageReader::new(
            self.width as i32,
            self.height as i32,
            ImageFormat::YUV_420_888,
            MAX_IMAGES,
        )
        .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        let window = reader
            .window()
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;

        let mut format = MediaFormat::new();
        format.set_str("mime", self.mime());
        format.set_i32("width", self.width as i32);
        format.set_i32("height", self.height as i32);
        format.set_buffer("csd-0", &csd0);
        if let Some(csd1) = &csd1 {
            format.set_buffer("csd-1", csd1);
        }

        codec
            .configure(&format, Some(&window), MediaCodecDirection::Decoder)
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        codec
            .start()
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;

        self.state = Some(CodecState {
            codec,
            reader,
            _window: window,
            csd0,
            csd1,
            width: self.width,
            height: self.height,
        });
        Ok(())
    }

    /// Submit one Annex-B access unit, then drain whatever output is ready.
    fn feed(
        &mut self,
        au: &[u8],
        pts_ns: u64,
        stamp: InputStamp,
        out: &mut Vec<DecodedFrame>,
    ) -> Result<(), G2gError> {
        self.ensure_codec(au)?;
        if self.state.is_none() {
            return Ok(()); // pre-keyframe: nothing to decode yet
        }
        self.input_stamps.insert(pts_ns, stamp);
        if pts_ns != FrameTiming::PTS_NONE {
            self.held.fed_access_unit(self.codec, au, pts_ns);
        }
        self.queue_input(au, pts_ns / 1000, 0)?;
        self.pump_output(out, false)
    }

    /// Hand `data` to a free input buffer with the given microsecond pts + flags
    /// (see `mediacodec_common::queue_input`).
    fn queue_input(&self, data: &[u8], pts_us: u64, flags: u32) -> Result<(), G2gError> {
        let st = self.state.as_ref().ok_or(G2gError::NotConfigured)?;
        queue_input(&st.codec, data, pts_us, flags)
    }

    /// Render every ready output buffer into the codec's ImageReader Surface,
    /// then pack the resulting images to NV12. In steady state (`until_eos ==
    /// false`) this makes one non-blocking pass; at EOS it polls (bounded) until
    /// the codec raises the end-of-stream flag, so the reorder queue fully drains.
    fn pump_output(
        &mut self,
        out: &mut Vec<DecodedFrame>,
        until_eos: bool,
    ) -> Result<(), G2gError> {
        let timeout = if until_eos {
            Duration::from_millis(20)
        } else {
            Duration::ZERO
        };
        for _ in 0..MAX_OUTPUT_POLLS {
            let mut got = false;
            let mut eos = false;
            {
                let st = self.state.as_ref().ok_or(G2gError::NotConfigured)?;
                match st
                    .codec
                    .dequeue_output_buffer(timeout)
                    .map_err(|_| G2gError::Hardware(HardwareError::Other))?
                {
                    DequeuedOutputBufferInfoResult::Buffer(buffer) => {
                        got = true;
                        let info = buffer.info();
                        // A zero-size buffer is codec config: release without rendering.
                        let render = info.size() > 0;
                        eos = info.flags() & BUFFER_FLAG_END_OF_STREAM != 0;
                        st.codec
                            .release_output_buffer(buffer, render)
                            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
                    }
                    DequeuedOutputBufferInfoResult::OutputFormatChanged
                    | DequeuedOutputBufferInfoResult::OutputBuffersChanged => got = true,
                    DequeuedOutputBufferInfoResult::TryAgainLater => {}
                }
            }
            // Acquire whatever images the renders have produced so far.
            self.drain_images(out)?;
            if eos {
                break;
            }
            // Steady state: one pass over the currently-ready buffers is enough.
            if !until_eos && !got {
                break;
            }
        }
        Ok(())
    }

    /// Acquire and pack every image the rendered output buffers have produced.
    /// The `YUV_420_888` plane strides describe whatever layout the decoder chose.
    fn drain_images(&mut self, out: &mut Vec<DecodedFrame>) -> Result<(), G2gError> {
        // M304: stash the first decoded frame's AHardwareBuffer for GPU interop.
        // Captured into a local while `st` borrows `self`, then moved onto the
        // element after the loop (can't touch `self.captured_ahb` while borrowed).
        #[cfg(feature = "mediacodec-wgpu")]
        let mut first_ahb: Option<ndk::hardware_buffer::HardwareBufferRef> = None;
        let st = self.state.as_ref().ok_or(G2gError::NotConfigured)?;
        // NoBufferAvailable / MaxImagesAcquired ends the loop: nothing more now.
        while let AcquireResult::Image(img) = st
            .reader
            .acquire_next_image()
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?
        {
            // Acquire an owned reference (refcount bump) before `img` is dropped,
            // so the buffer outlives the transient Image.
            #[cfg(feature = "mediacodec-wgpu")]
            if first_ahb.is_none() && self.captured_ahb.is_none() {
                if let Ok(hb) = img.hardware_buffer() {
                    first_ahb = Some(hb.acquire());
                }
            }
            // Zero-copy GPU path: hand the decoded AHardwareBuffer downstream as
            // an acquired reference (converted to a wgpu texture in `process`),
            // skipping the CPU NV12 pack.
            #[cfg(feature = "mediacodec-wgpu")]
            if self.gpu_output {
                if let Ok(hb) = img.hardware_buffer() {
                    let w = img.width().unwrap_or(0).max(0) as u32;
                    let h = img.height().unwrap_or(0).max(0) as u32;
                    out.push(DecodedFrame::Ahb {
                        ahb: hb.acquire(),
                        width: w,
                        height: h,
                    });
                }
                continue;
            }
            if let Some(frame) = image_to_nv12(&img) {
                out.push(frame);
            }
        }
        #[cfg(feature = "mediacodec-wgpu")]
        if self.captured_ahb.is_none() {
            self.captured_ahb = first_ahb;
        }
        Ok(())
    }
}

impl AsyncElement for MediaCodecDec {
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
        upstream_caps.intersect(&self.output_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let codec = self.codec;
        // GPU-output mode derives RGBA (a WgpuTexture frame), else NV12.
        let rgba = self.gpu_output_enabled();
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| {
            derive_output_caps(codec, rgba, input)
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match absolute_caps {
            Caps::CompressedVideo {
                codec,
                width,
                height,
                ..
            } if *codec == self.codec => {
                // Geometry is a hint for the initial MediaFormat; the codec's
                // output format is authoritative for packing.
                self.width = width.fixed().unwrap_or(0);
                self.height = height.fixed().unwrap_or(0);
                self.configured = true;
                Ok(ConfigureOutcome::Accepted)
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    #[cfg(feature = "mediacodec-wgpu")]
    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[PropertySpec::new(
            "gpu-output",
            PropKind::Bool,
            "decode onto a GPU texture (WgpuTexture) instead of system memory",
        )
        .with_default("false")];
        PROPS
    }

    #[cfg(feature = "mediacodec-wgpu")]
    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "gpu-output" => {
                self.gpu_output = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    #[cfg(feature = "mediacodec-wgpu")]
    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "gpu-output" => Some(PropValue::Bool(self.gpu_output)),
            _ => None,
        }
    }

    fn latency(&self) -> g2g_core::query::LatencyReport {
        self.held
            .latency(self.input_caps.as_ref().map_or(Rate::Any, Caps::framerate))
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
            let mut decoded = Vec::new();
            let ends_stream = matches!(packet, PipelinePacket::Eos);
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.feed(
                        slice,
                        frame.timing.pts_ns,
                        InputStamp::of(&frame),
                        &mut decoded,
                    )?;
                }
                PipelinePacket::CapsChanged(c) => {
                    // Two callers, like FfmpegVideoDec: an input CapsChanged from
                    // upstream (record it), or the runner's pre-fixed output caps
                    // for the downstream sink (the active mode's format),
                    // forwarded so the sink sees them before the first decoded
                    // frame (M733/M734).
                    let out_format = if self.gpu_output_enabled() {
                        RawVideoFormat::Rgba8
                    } else {
                        RawVideoFormat::Nv12
                    };
                    match &c {
                        Caps::CompressedVideo { codec, .. } if *codec == self.codec => {
                            self.input_caps = Some(c);
                        }
                        Caps::RawVideo { format, .. } if *format == out_format => {
                            out.push(PipelinePacket::CapsChanged(c.clone())).await?;
                            self.last_caps = Some(c);
                        }
                        _ => return Err(G2gError::CapsMismatch),
                    }
                }
                PipelinePacket::Flush => {
                    if let Some(st) = self.state.as_ref() {
                        let _ = st.codec.flush();
                    }
                    self.held.clear();
                    self.last_caps = None;
                    self.input_stamps.flush(out).await?;
                    return Ok(());
                }
                PipelinePacket::Eos => {
                    // Signal end of stream with an empty input buffer, then drain.
                    if self.state.is_some() {
                        let _ = self.queue_input(&[], 0, BUFFER_FLAG_END_OF_STREAM);
                        self.pump_output(&mut decoded, true)?;
                    }
                }
                PipelinePacket::Segment(seg) => {
                    self.input_stamps.add_segment(seg, out).await?;
                    return Ok(());
                }
                gap @ PipelinePacket::Gap { .. } => {
                    self.input_stamps.add_gap(gap, out).await?;
                    return Ok(());
                }
                other => {
                    out.push(other).await?;
                    return Ok(());
                }
            }

            // `Any` when the stream declared no rate, never a guess.
            let (out_framerate, out_pixel_aspect, out_colorimetry) = match &self.input_caps {
                Some(Caps::CompressedVideo {
                    framerate,
                    pixel_aspect,
                    colorimetry,
                    ..
                }) => (framerate.clone(), *pixel_aspect, *colorimetry),
                _ => (
                    Rate::Any,
                    g2g_core::PixelAspect::Any,
                    g2g_core::Colorimetry::UNKNOWN,
                ),
            };
            for d in decoded {
                let (new_caps, domain) = match d {
                    DecodedFrame::Nv12 {
                        nv12,
                        width,
                        height,
                    } => (
                        nv12_caps(
                            width,
                            height,
                            out_framerate.clone(),
                            out_pixel_aspect,
                            out_colorimetry,
                        ),
                        MemoryDomain::System(SystemSlice::from_boxed(nv12)),
                    ),
                    // Zero-copy GPU path: convert the decoded AHardwareBuffer to an
                    // RGBA wgpu texture and emit it as MemoryDomain::WgpuTexture.
                    #[cfg(feature = "mediacodec-wgpu")]
                    DecodedFrame::Ahb { ahb, width, height } => {
                        let domain = self.convert_ahb_to_domain(ahb, width, height).await?;
                        (
                            rgba_caps(width, height, out_framerate.clone(), out_pixel_aspect),
                            domain,
                        )
                    }
                };
                let pts_ns = self.held.take_earliest().unwrap_or(FrameTiming::PTS_NONE);
                let input = self.input_stamps.take(pts_ns);
                if !input.segment_presents(pts_ns) {
                    g2g_core::g2g_log!(
                        g2g_core::log::Target::category(g2g_core::AsyncElement::log_category(self)),
                        "dropping frame pts {} outside the segment",
                        g2g_core::log::ClockTime(pts_ns)
                    );
                    continue;
                }
                self.input_stamps.send_segments_before(&input, out).await?;
                if self.last_caps.as_ref() != Some(&new_caps) {
                    out.push(PipelinePacket::CapsChanged(new_caps.clone()))
                        .await?;
                    self.last_caps = Some(new_caps);
                }
                let frame = Frame {
                    domain,
                    timing: FrameTiming {
                        pts_ns,
                        dts_ns: pts_ns,
                        duration_ns: 0,
                        capture_ns: pts_ns,
                        arrival_ns: input.arrival_ns,
                        ..FrameTiming::default()
                    },
                    sequence: self.emitted,
                    meta: input.meta,
                };
                self.emitted += 1;
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
            if ends_stream {
                self.input_stamps.send_all_segments(out).await?;
            }
            Ok(())
        })
    }
}

impl PadTemplates for MediaCodecDec {
    fn pad_templates() -> Vec<PadTemplate> {
        let h264 = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let nv12 = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        // The source advertises both the default NV12 (CPU) output and the M304
        // RGBA WgpuTexture output (GPU mode); `caps_constraint_as_transform`
        // picks the active one per instance.
        let rgba8 = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        Vec::from([
            PadTemplate::sink(CapsSet::one(h264)),
            PadTemplate::source(CapsSet::from_alternatives(Vec::from([nv12, rgba8]))),
        ])
    }
}

/// Concatenate NAL units as Annex-B (each prefixed with a 4-byte start code), for
/// the MediaFormat `csd-*` buffers.
fn annexb_join(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nals {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    out
}

/// Pack a decoded `YUV_420_888` image into a `DecodedFrame::Nv12`; the layout
/// handling lives in `yuv420::pack_yuv420_to_nv12` (shared with camera2src).
fn image_to_nv12(img: &Image) -> Option<DecodedFrame> {
    let (nv12, width, height) = crate::yuv420::pack_yuv420_to_nv12(img)?;
    Some(DecodedFrame::Nv12 {
        nv12: nv12.into_boxed_slice(),
        width,
        height,
    })
}

fn nv12_caps(
    w: u32,
    h: u32,
    framerate: Rate,
    pixel_aspect: g2g_core::PixelAspect,
    colorimetry: g2g_core::Colorimetry,
) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Fixed(w),
        height: Dim::Fixed(h),
        framerate,
        interlace: g2g_core::Interlace::Any,
        colorimetry,
        pixel_aspect,
    }
}

/// Caps for the zero-copy GPU path: RGBA (the converter's output format),
/// carried on a `MemoryDomain::WgpuTexture` frame.
#[cfg(feature = "mediacodec-wgpu")]
fn rgba_caps(w: u32, h: u32, framerate: Rate, pixel_aspect: g2g_core::PixelAspect) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(w),
        height: Dim::Fixed(h),
        framerate,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect,
    }
}

fn derive_output_caps(codec: VideoCodec, rgba: bool, input: &Caps) -> CapsSet {
    let format = if rgba {
        RawVideoFormat::Rgba8
    } else {
        RawVideoFormat::Nv12
    };
    match input {
        Caps::CompressedVideo {
            codec: c,
            width,
            height,
            framerate,
            pixel_aspect,
            colorimetry,
            ..
        } if *c == codec => CapsSet::one(Caps::RawVideo {
            format,
            width: width.clone(),
            height: height.clone(),
            framerate: framerate.clone(),
            interlace: g2g_core::Interlace::Any,
            colorimetry: if rgba {
                g2g_core::Colorimetry::UNKNOWN
            } else {
                *colorimetry
            },
            pixel_aspect: *pixel_aspect,
        }),
        _ => CapsSet::from_alternatives(Vec::new()),
    }
}
