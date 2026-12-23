// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! macOS hardware H.264 / H.265 encode via VideoToolbox
//! (`VTCompressionSession`).
//!
//! `VtEncode` is the encode counterpart of [`VtDecode`](crate::vtdecode) and the
//! macOS analog of `MfEncode` (Windows Media Foundation): it consumes raw NV12
//! `DataFrame`s (`MemoryDomain::System`) and produces H.264 *or* H.265 (HEVC)
//! access units, also `MemoryDomain::System`, in Annex-B framing (what the rest
//! of the pipeline expects). The HEVC-with-alpha variant consumes BGRA instead
//! and carries the alpha plane as a second HEVC layer. The codecs differ only in
//! the session codec FourCC (`'avc1'`, `'hvc1'`, `'muxa'`), the input pixel
//! format, the keyframe-prefix parameter-set accessor
//! (`...GetH264/HEVCParameterSetAtIndex`), and IRAP detection; the session,
//! encode loop, and pixel-buffer fill are shared.
//!
//! VideoToolbox emits length-prefixed (AVCC) NALs and keeps the SPS/PPS in the
//! output `CMVideoFormatDescription`, not in the stream. So the element converts
//! each encoded sample to Annex-B ([`crate::annexb::avcc_to_annexb`]) and, on a
//! keyframe, prepends the parameter sets (pulled from the sample's format
//! description) so the elementary stream is self-contained for a downstream
//! decoder / muxer. Those framing helpers are pure and host-tested; the
//! VideoToolbox session is macOS-only.
//!
//! Gated `#[cfg(all(target_os = "macos", feature = "vtencode"))]`, so it never
//! builds on the Linux dev host; the macOS CI job compiles it and runs the
//! `m731_videotoolbox` tests (encode to Annex-B + decode round trip, H.264 +
//! HEVC), so the encode path is runtime-validated on a real Mac.

use core::ffi::{c_char, c_void};
use core::ptr::{self, NonNull};

use objc2_core_foundation::{CFBoolean, CFDictionary, CFRetained, CFString, CFType};

// OSStatus is `pub(crate)` in the objc2 framework crates; a local i32 alias
// matches the FFI signatures exactly (same as VtDecode).
#[allow(non_camel_case_types)]
type OSStatus = i32;
use crate::scte35::SpliceKeyframes;
use crate::videotoolbox_common::{cm_time, cm_time_invalid, cmtime_to_ns};
use crate::vui::sps_with_vui_head;
use objc2_core_media::{
    kCMVideoCodecType_H264, kCMVideoCodecType_HEVC, kCMVideoCodecType_HEVCWithAlpha, CMBlockBuffer,
    CMFormatDescription, CMSampleBuffer, CMTime, CMVideoCodecType,
    CMVideoFormatDescriptionGetH264ParameterSetAtIndex,
    CMVideoFormatDescriptionGetHEVCParameterSetAtIndex,
};
use objc2_core_video::{
    kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVPixelFormatType_32BGRA,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, CVImageBuffer, CVPixelBuffer,
    CVPixelBufferCreate, CVPixelBufferGetBaseAddress, CVPixelBufferGetBaseAddressOfPlane,
    CVPixelBufferGetBytesPerRow, CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferIsPlanar, CVPixelBufferLockBaseAddress,
    CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
};
use objc2_video_toolbox::{
    kVTCompressionPropertyKey_AllowFrameReordering, kVTCompressionPropertyKey_AverageBitRate,
    kVTCompressionPropertyKey_MaxKeyFrameInterval, kVTCompressionPropertyKey_RealTime,
    kVTCompressionPropertyKey_YCbCrMatrix, kVTEncodeFrameOptionKey_ForceKeyFrame,
    VTCompressionSession, VTEncodeInfoFlags, VTSessionSetProperty,
};

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ColorRange, Colorimetry, ConfigureOutcome, Dim,
    FrameTiming, G2gError, HardwareError, Interlace, MatrixCoefficients, MemoryDomain, OutputSink,
    OwnedCvPixelBuffer, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, PushOutcome, Rate, RawVideoFormat, Reconfigure, VideoCodec,
};

use crate::annexb::{au_is_keyframe, length_prefixed_to_annexb, AVCC_LENGTH_SIZE};

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

#[derive(Debug, Clone, Copy)]
struct SessionFormat {
    codec: VideoCodec,
    input: RawVideoFormat,
    codec_type: CMVideoCodecType,
    pixel_format: u32,
}

impl SessionFormat {
    fn coded_colorimetry(self, input: Colorimetry) -> Colorimetry {
        match self.input {
            RawVideoFormat::Bgra8 => Colorimetry {
                range: ColorRange::Limited,
                matrix: MatrixCoefficients::Bt709,
                ..input
            },
            _ => input,
        }
    }
}

const H264_FROM_NV12: SessionFormat = SessionFormat {
    codec: VideoCodec::H264,
    input: RawVideoFormat::Nv12,
    codec_type: kCMVideoCodecType_H264,
    pixel_format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
};

const H265_FROM_NV12: SessionFormat = SessionFormat {
    codec: VideoCodec::H265,
    input: RawVideoFormat::Nv12,
    codec_type: kCMVideoCodecType_HEVC,
    pixel_format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
};

const H265_WITH_ALPHA_FROM_BGRA: SessionFormat = SessionFormat {
    codec: VideoCodec::H265,
    input: RawVideoFormat::Bgra8,
    codec_type: kCMVideoCodecType_HEVCWithAlpha,
    pixel_format: kCVPixelFormatType_32BGRA,
};

/// One encoded access unit the output callback has framed to Annex-B.
#[derive(Debug)]
struct EncodedFrame {
    annexb: Box<[u8]>,
    pts_ns: u64,
    keyframe: bool,
}

/// Shared sink the VideoToolbox output callback writes into. The session's
/// callback refcon is a raw `*mut Collector`; the box keeps a stable address for
/// the session's life. Written only during `EncodeFrame` / `CompleteFrames`
/// (synchronous, on the element task) and drained by `process` after, so the two
/// never touch it at once. Mirrors `VtDecode::Collector`.
#[derive(Debug)]
struct Collector {
    frames: Vec<EncodedFrame>,
    error: Option<G2gError>,
    /// The session codec, so the output callback picks the H.264 vs HEVC
    /// parameter-set accessor and IRAP detection.
    codec: VideoCodec,
}

/// Live VideoToolbox compression session + the boxed collector its callback
/// writes into.
struct EncoderState {
    session: CFRetained<VTCompressionSession>,
    collector: Box<Collector>,
    format: SessionFormat,
    width: u32,
    height: u32,
}

impl core::fmt::Debug for EncoderState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EncoderState")
            .field("collector", &self.collector)
            .field("format", &self.format)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// # Example
///
/// ```ignore
/// use g2g_plugins::vtencode::VtEncode;
///
/// let encode = VtEncode::h264()
///     .with_bitrate(6_000_000)
///     .with_keyframe_interval(30);
/// ```
#[derive(Debug)]
pub struct VtEncode {
    format: SessionFormat,
    bitrate: u32,
    keyframe_interval: u32,
    coded_caps: Option<Caps>,
    configured: bool,
    state: Option<EncoderState>,
    last_caps: Option<Caps>,
    emitted: u64,
    force_keyframe: bool,
    splice_keyframes: SpliceKeyframes,
}

// SAFETY: a `VTCompressionSession` and the CoreMedia objects are CoreFoundation
// types, thread-safe to retain/release but used here single-threaded. Like
// `VtDecode`, `VtEncode` is built for a single-thread executor: every encode call
// lands on the element's owning task, and the boxed `Collector` the callback
// writes is only read on that same task after `CompleteFrames`. The raw
// `*mut Collector` refcon never escapes the session, which `VtEncode` owns. We
// assert `Send` under that contract so the multi-thread runner accepts it.
unsafe impl Send for VtEncode {}

impl Default for VtEncode {
    fn default() -> Self {
        Self::h264()
    }
}

impl VtEncode {
    /// An H.264 VideoToolbox encoder. Defaults: 4 Mbps, a keyframe every 60
    /// frames, realtime + no frame reordering (DTS == PTS, low latency).
    pub fn h264() -> Self {
        Self::for_format(H264_FROM_NV12)
    }

    /// An H.265 (HEVC) VideoToolbox encoder, same defaults as [`h264`](Self::h264).
    /// Differs only in the session codec FourCC and the keyframe-prefix accessor.
    pub fn h265() -> Self {
        Self::for_format(H265_FROM_NV12)
    }

    pub fn h265_with_alpha() -> Self {
        Self::for_format(H265_WITH_ALPHA_FROM_BGRA)
    }

    fn for_format(format: SessionFormat) -> Self {
        Self {
            format,
            bitrate: 4_000_000,
            keyframe_interval: 60,
            coded_caps: None,
            configured: false,
            state: None,
            last_caps: None,
            emitted: 0,
            force_keyframe: false,
            splice_keyframes: SpliceKeyframes::default(),
        }
    }

    /// Set the target average bitrate (bits/sec).
    pub fn with_bitrate(mut self, bits_per_sec: u32) -> Self {
        self.bitrate = bits_per_sec;
        self
    }

    /// Set the maximum keyframe interval (frames between IDRs).
    pub fn with_keyframe_interval(mut self, frames: u32) -> Self {
        self.keyframe_interval = frames;
        self
    }

    /// Count of encoded access units pushed downstream.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn output_caps(&self) -> Caps {
        Caps::RawVideo {
            format: self.format.input,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    /// Encode one packed frame, packing any produced access units into the state
    /// collector for `process` to drain.
    fn feed(&mut self, picture: &[u8], pts_ns: u64) -> Result<(), G2gError> {
        let Some(state) = self.state.as_mut() else {
            return Err(G2gError::NotConfigured);
        };
        let frame_properties = core::mem::take(&mut self.force_keyframe).then(keyframe_request);
        // SAFETY: the session is live; the pixel buffer is built from `picture`
        // (which outlives the synchronous encode), fed, then completed so the
        // callback fires before we return; the refcon points at the boxed
        // collector that lives as long as the session.
        unsafe { encode_into(state, picture, pts_ns, frame_properties.as_deref())? };
        if let Some(err) = state.collector.error.take() {
            return Err(err);
        }
        Ok(())
    }

    /// Encode a decoded `CVPixelBuffer` frame directly (zero-copy input):
    /// no NV12 staging buffer, the decoder's pixels go straight into the
    /// compression session.
    fn feed_cv(&mut self, buf: &OwnedCvPixelBuffer, pts_ns: u64) -> Result<(), G2gError> {
        let Some(state) = self.state.as_mut() else {
            return Err(G2gError::NotConfigured);
        };
        if (buf.width, buf.height) != (state.width, state.height) {
            // A geometry change would need a session rebuild, like the packed
            // NV12 CapsChanged path; reject loud.
            return Err(G2gError::CapsMismatch);
        }
        // SAFETY: the frame's keep-alive pins the CVPixelBufferRef for the
        // whole call; the session is live and the encode is completed
        // synchronously before we return.
        let pb = unsafe { &*(buf.pixel_buffer as *const CVPixelBuffer) };
        let frame_properties = core::mem::take(&mut self.force_keyframe).then(keyframe_request);
        // SAFETY: as above, `pb` stays pinned and the session is live.
        unsafe { encode_pixel_buffer(state, pb, pts_ns, frame_properties.as_deref())? };
        if let Some(err) = state.collector.error.take() {
            return Err(err);
        }
        Ok(())
    }

    async fn emit(&mut self, e: EncodedFrame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let new_caps = self.coded_caps.clone().ok_or(G2gError::NotConfigured)?;
        // the parameter sets are only in the keyframes
        let access_unit = match e.keyframe {
            true => with_description(&e.annexb, &new_caps)?,
            false => e.annexb,
        };
        if self.last_caps.as_ref() != Some(&new_caps) {
            out.push(PipelinePacket::CapsChanged(new_caps.clone()))
                .await?;
            self.last_caps = Some(new_caps);
        }
        let frame = Frame {
            domain: MemoryDomain::System(SystemSlice::from_boxed(access_unit)),
            timing: FrameTiming {
                pts_ns: e.pts_ns,
                dts_ns: e.pts_ns, // no frame reordering: DTS == PTS
                duration_ns: 0,
                capture_ns: e.pts_ns,
                keyframe: e.keyframe,
                ..FrameTiming::default()
            },
            sequence: self.emitted,
            meta: Default::default(),
        };
        self.emitted += 1;
        if let PushOutcome::Reconfigure(
            Reconfigure::ForceKeyframe | Reconfigure::InvalidateReferences { .. },
        ) = out.push(PipelinePacket::DataFrame(frame)).await?
        {
            self.force_keyframe = true;
        }
        Ok(())
    }

    /// Drain everything the callback has packed and emit it downstream.
    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let encoded = match self.state.as_mut() {
            Some(st) => core::mem::take(&mut st.collector.frames),
            None => Vec::new(),
        };
        for e in encoded {
            self.emit(e, out).await?;
        }
        Ok(())
    }
}

impl AsyncElement for VtEncode {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&self.output_caps())
    }

    /// Native `DerivedOutput`: NV12 (or BGRA) in, the coded stream at the same dims / framerate out.
    /// Mirrors `MfEncode`.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let format = self.format;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| {
            CapsSet::from_alternatives(coded_caps(format, input).into_iter().collect())
        }))
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new("bitrate", PropKind::Uint, "target bitrate, bits/second")
                .with_default("4000000"),
            PropertySpec::new(
                "max-keyframe-interval",
                PropKind::Uint,
                "maximum frames between keyframes",
            )
            .with_default("60"),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "bitrate" => {
                self.bitrate = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "max-keyframe-interval" => {
                self.keyframe_interval = (value.as_uint().ok_or(PropError::Type)? as u32).max(1);
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "bitrate" => Some(PropValue::Uint(self.bitrate as u64)),
            "max-keyframe-interval" => Some(PropValue::Uint(self.keyframe_interval as u64)),
            _ => None,
        }
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let (w, h) = match absolute_caps {
            Caps::RawVideo {
                format,
                width: Dim::Fixed(w),
                height: Dim::Fixed(h),
                ..
            } if *format == self.format.input && *w % 2 == 0 && *h % 2 == 0 => (*w, *h),
            _ => return Err(G2gError::CapsMismatch),
        };
        self.coded_caps = coded_caps(self.format, absolute_caps);
        // SAFETY: dims are validated even/non-zero; the create out-param is a
        // valid slot; the session + boxed collector are stored in the returned
        // state, keeping the refcon's target alive for the session's life.
        let state =
            unsafe { build_session(self.format, w, h, self.bitrate, self.keyframe_interval)? };
        self.state = Some(state);
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<g2g_core::meta::Transform> {
        Some(g2g_core::meta::Transform::Encode)
    }

    fn handles_keyframe_requests(&self) -> bool {
        true
    }

    fn metadata(&self) -> g2g_core::ElementMetadata {
        g2g_core::ElementMetadata::new(
            "VideoToolbox H.264 / H.265 encoder",
            "Codec/Encoder/Video",
            "Hardware H.264 / H.265 encode on macOS via VideoToolbox (NV12, or BGRA for H.265 with alpha -> Annex-B)",
            crate::AARON_BOXER,
        )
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
                    match &frame.domain {
                        MemoryDomain::System(slice) => {
                            self.feed(slice.as_slice(), frame.timing.pts_ns)?;
                        }
                        // M735 zero-copy: a `VtDecode cv-output` frame is already
                        // a CVPixelBuffer; encode it directly, no NV12 staging.
                        MemoryDomain::CvPixelBuffer(buf) => {
                            self.feed_cv(buf, frame.timing.pts_ns)?;
                        }
                        _ => return Err(G2gError::UnsupportedDomain),
                    }
                    self.drain(out).await?;
                }
                PipelinePacket::CapsChanged(c) => {
                    // A mid-stream geometry / format change would need a session
                    // rebuild; reject anything but the exact configured input shape
                    // loud (the bare format check let a new resolution slip past).
                    // The runner's pre-fixed output caps (our compressed codec)
                    // are forwarded so the sink sees them before the first access
                    // unit, like FfmpegVideoDec.
                    let session_dims = self.state.as_ref().map(|s| (s.width, s.height));
                    match &c {
                        Caps::RawVideo {
                            format,
                            width: Dim::Fixed(w),
                            height: Dim::Fixed(h),
                            ..
                        } if *format == self.format.input && session_dims == Some((*w, *h)) => {
                            let changed = coded_caps(self.format, &c);
                            self.force_keyframe |= changed != self.coded_caps;
                            self.coded_caps = changed;
                        }
                        Caps::CompressedVideo { codec, .. } if *codec == self.format.codec => {
                            out.push(PipelinePacket::CapsChanged(c.clone())).await?;
                            self.last_caps = Some(c);
                        }
                        _ => return Err(G2gError::CapsMismatch),
                    }
                }
                PipelinePacket::Flush => {
                    if let Some(st) = self.state.as_ref() {
                        // SAFETY: live session; complete + discard in-flight frames.
                        unsafe { complete_frames(&st.session) };
                    }
                    if let Some(st) = self.state.as_mut() {
                        st.collector.frames.clear();
                        st.collector.error = None;
                    }
                    self.last_caps = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Eos => {
                    if let Some(st) = self.state.as_ref() {
                        // SAFETY: live session; flush delayed frames at EOS.
                        unsafe { complete_frames(&st.session) };
                    }
                    self.drain(out).await?;
                }
                PipelinePacket::Segment(seg) => {
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for VtEncode {
    fn pad_templates() -> Vec<PadTemplate> {
        let raw = |format| Caps::RawVideo {
            format,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let compressed = |codec| Caps::CompressedVideo {
            codec,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(Vec::from([
                raw(RawVideoFormat::Nv12),
                raw(RawVideoFormat::Bgra8),
            ]))),
            PadTemplate::source(CapsSet::from_alternatives(Vec::from([
                compressed(VideoCodec::H264),
                compressed(VideoCodec::H265),
            ]))),
        ])
    }
}

fn coded_caps(session_format: SessionFormat, input: &Caps) -> Option<Caps> {
    let Caps::RawVideo {
        format,
        width,
        height,
        framerate,
        colorimetry,
        pixel_aspect,
        ..
    } = input
    else {
        return None;
    };
    (*format == session_format.input).then(|| Caps::CompressedVideo {
        codec: session_format.codec,
        width: width.clone(),
        height: height.clone(),
        framerate: framerate.clone(),
        colorimetry: session_format.coded_colorimetry(*colorimetry),
        pixel_aspect: *pixel_aspect,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    })
}

fn with_description(access_unit: &[u8], coded_caps: &Caps) -> Result<Box<[u8]>, G2gError> {
    let Caps::CompressedVideo {
        codec,
        colorimetry,
        pixel_aspect,
        ..
    } = coded_caps
    else {
        return Err(G2gError::CapsMismatch);
    };
    let described = sps_with_vui_head(*codec, access_unit, *colorimetry, *pixel_aspect);
    described.map(Vec::into_boxed_slice).ok_or_else(|| {
        g2g_core::g2g_error!(
            g2g_core::log::Target::category(g2g_core::log::short_type_name::<VtEncode>()),
            "cannot write {colorimetry:?} and {pixel_aspect:?} into the encoded SPS"
        );
        G2gError::Hardware(HardwareError::Other)
    })
}

/// VideoToolbox compression output callback: VT hands us an encoded
/// `CMSampleBuffer`; we pull its AVCC bytes, frame them as Annex-B, prepend the
/// SPS/PPS (from the sample's format description) on a keyframe, and push the
/// access unit into the `Collector` the refcon points at.
///
/// SAFETY: invoked by VideoToolbox during `EncodeFrame` / `CompleteFrames` with a
/// valid (or null, on a dropped frame) sample; `refcon` is the `*mut Collector`
/// passed at session create, which outlives the session.
unsafe extern "C-unwind" fn output_callback(
    refcon: *mut c_void,
    _source_frame_refcon: *mut c_void,
    status: OSStatus,
    _info_flags: VTEncodeInfoFlags,
    sample_buffer: *mut CMSampleBuffer,
) {
    // SAFETY: refcon is the boxed Collector's stable address (see Collector).
    let collector = unsafe { &mut *(refcon as *mut Collector) };
    if status != 0 {
        collector.error = Some(G2gError::Hardware(HardwareError::Other));
        return;
    }
    if sample_buffer.is_null() {
        return; // dropped frame, not an error
    }
    // SAFETY: non-null checked above, and VideoToolbox keeps the sample valid
    // for the duration of this callback.
    let sample = unsafe { &*sample_buffer };
    let codec = collector.codec;
    // SAFETY: `sample` is that same valid encoded CMSampleBuffer.
    match unsafe { sample_to_annexb(codec, sample) } {
        Ok((annexb, pts_ns, keyframe)) => collector.frames.push(EncodedFrame {
            annexb,
            pts_ns,
            keyframe,
        }),
        Err(e) => collector.error = Some(e),
    }
}

/// Pull the encoded bytes (AVCC) out of `sample`, frame them as Annex-B, and on a
/// keyframe prepend the SPS/PPS from the format description so the elementary
/// stream is self-contained.
///
/// SAFETY: `sample` is a valid encoded `CMSampleBuffer` for the call's duration.
unsafe fn sample_to_annexb(
    codec: VideoCodec,
    sample: &CMSampleBuffer,
) -> Result<(Box<[u8]>, u64, bool), G2gError> {
    let hw = || G2gError::Hardware(HardwareError::Other);

    // The encoded bytes live in the sample's block buffer in AVCC framing.
    // SAFETY: `sample` is valid per this function's contract, and the block
    // buffer comes back retained.
    let block: CFRetained<CMBlockBuffer> = unsafe { sample.data_buffer() }.ok_or_else(hw)?;
    let mut total_len: usize = 0;
    let mut len_at: usize = 0;
    // c_char (i8) pointer per `CMBlockBuffer::data_pointer`; cast to u8 for the slice.
    let mut data_ptr: *mut c_char = ptr::null_mut();
    // objc2 exposes this as `CMBlockBuffer::data_pointer` (associated fn taking
    // &CMBlockBuffer); the out-params are usize lengths.
    // SAFETY: `block` is live, offset 0 is in range, and the out-params are
    // valid stack slots.
    let st = unsafe {
        CMBlockBuffer::data_pointer(&block, 0, &mut len_at, &mut total_len, &mut data_ptr)
    };
    if st != 0 || data_ptr.is_null() || total_len == 0 {
        return Err(hw());
    }
    // SAFETY: VideoToolbox guarantees `total_len` bytes at `data_ptr` for the
    // contiguous block (the encoder output is a single contiguous block).
    let avcc = unsafe { core::slice::from_raw_parts(data_ptr as *const u8, total_len) };
    let mut annexb = length_prefixed_to_annexb(avcc, AVCC_LENGTH_SIZE).ok_or_else(hw)?;

    // SAFETY: `sample` is valid, and `sample_pts` only reads its timestamp.
    let pts_ns = cmtime_to_ns(unsafe { sample_pts(sample) });
    let keyframe = au_is_keyframe(codec, &annexb);
    if keyframe {
        // Prepend the parameter sets (Annex-B framed) ahead of the IRAP picture.
        // SAFETY: `sample` is valid, and the format description comes back retained.
        if let Some(fmt) = unsafe { sample.format_description() } {
            // SAFETY: `fmt` is the sample's own description, so it describes
            // `codec`, and the retain holds it for this scope.
            let mut prefix = unsafe { parameter_sets_annexb(codec, &fmt)? };
            prefix.append(&mut annexb);
            annexb = prefix;
        }
    }
    Ok((annexb.into_boxed_slice(), pts_ns, keyframe))
}

/// Extract the parameter sets (H.264 SPS/PPS, or H.265 VPS/SPS/PPS) from a
/// `CMVideoFormatDescription`, each Annex-B framed (4-byte start code), in order.
///
/// SAFETY: `fmt` is a valid `CMVideoFormatDescription` for `codec`.
unsafe fn parameter_sets_annexb(
    codec: VideoCodec,
    fmt: &CMFormatDescription,
) -> Result<Vec<u8>, G2gError> {
    let hw = || G2gError::Hardware(HardwareError::Other);
    // The H.264 and HEVC accessors share the exact same signature; pick by codec.
    let get = |fmt: &CMFormatDescription,
               i: usize,
               p: *mut *const u8,
               sz: *mut usize,
               count: *mut usize|
     -> OSStatus {
        // SAFETY: `fmt` is valid for `codec`, and every pointer the callers below
        // pass is a stack slot or null (allowed by the API).
        unsafe {
            match codec {
                VideoCodec::H265 => CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                    fmt,
                    i,
                    p,
                    sz,
                    count,
                    ptr::null_mut(),
                ),
                _ => CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                    fmt,
                    i,
                    p,
                    sz,
                    count,
                    ptr::null_mut(),
                ),
            }
        }
    };
    let mut out = Vec::new();
    // First query index 0 to learn the parameter-set count.
    let mut count: usize = 0;
    let mut ptr0: *const u8 = ptr::null();
    let mut size0: usize = 0;
    let st = get(fmt, 0, &mut ptr0, &mut size0, &mut count);
    if st != 0 {
        return Err(hw());
    }
    for i in 0..count {
        let mut p: *const u8 = ptr::null();
        let mut sz: usize = 0;
        let st = get(fmt, i, &mut p, &mut sz, ptr::null_mut());
        if st != 0 || p.is_null() || sz == 0 {
            return Err(hw());
        }
        // SAFETY: VideoToolbox guarantees `sz` bytes at `p` for the format
        // description's lifetime (longer than this copy).
        let nal = unsafe { core::slice::from_raw_parts(p, sz) };
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    Ok(out)
}

/// Build a VideoToolbox compression session for `w`x`h`, wired to a fresh boxed
/// collector, with realtime + no-reorder + bitrate + keyframe-interval set.
///
/// SAFETY: out-param slot is valid; the boxed collector outlives the session
/// (stored in the returned state); property values are valid CF objects.
unsafe fn build_session(
    format: SessionFormat,
    w: u32,
    h: u32,
    bitrate: u32,
    keyframe_interval: u32,
) -> Result<EncoderState, G2gError> {
    let hw = || G2gError::Hardware(HardwareError::Other);
    let mut collector = Box::new(Collector {
        frames: Vec::new(),
        error: None,
        codec: format.codec,
    });
    let refcon = collector.as_mut() as *mut Collector as *mut c_void;

    let mut session: *mut VTCompressionSession = ptr::null_mut();
    // objc2 exposes this as `VTCompressionSession::create` (associated fn).
    // `output_callback` is the `VTCompressionOutputCallback`.
    // SAFETY: `refcon` points at the boxed collector the returned state keeps
    // alive for the session, and `session` is a valid out slot.
    let st = unsafe {
        VTCompressionSession::create(
            None,
            w as i32,
            h as i32,
            format.codec_type,
            None,
            None,
            None,
            Some(output_callback),
            refcon,
            NonNull::from(&mut session),
        )
    };
    if st != 0 {
        return Err(hw());
    }
    // SAFETY: the create returned 0, so `session` is a +1 reference we adopt.
    let session = unsafe { CFRetained::from_raw(NonNull::new(session).ok_or_else(hw)?) };

    // Low-latency tuning. VTSessionSetProperty takes the session as a VTSession,
    // a CFString key, and a CFType value.
    // SAFETY: the session was just created and each key is a static CFString.
    unsafe {
        set_bool(&session, kVTCompressionPropertyKey_RealTime, true)?;
        set_bool(
            &session,
            kVTCompressionPropertyKey_AllowFrameReordering,
            false,
        )?;
        set_u32(&session, kVTCompressionPropertyKey_AverageBitRate, bitrate)?;
        set_u32(
            &session,
            kVTCompressionPropertyKey_MaxKeyFrameInterval,
            keyframe_interval,
        )?;
        if format.input == RawVideoFormat::Bgra8 {
            set_property(
                &session,
                kVTCompressionPropertyKey_YCbCrMatrix,
                Some(kCVImageBufferYCbCrMatrix_ITU_R_709_2.as_ref()),
            )?;
        }
    }

    Ok(EncoderState {
        session,
        collector,
        format,
        width: w,
        height: h,
    })
}

/// Encode one packed frame: wrap it in a `CVPixelBuffer`, submit, and complete so
/// the callback has fired before returning.
///
/// SAFETY: `state.session` is live; `picture` outlives the synchronous encode.
unsafe fn encode_into(
    state: &EncoderState,
    picture: &[u8],
    pts_ns: u64,
    frame_properties: Option<&KeyframeRequest>,
) -> Result<(), G2gError> {
    // SAFETY: make_pixel_buffer rejects a `picture` shorter than one frame
    // before it copies anything.
    let pixel_buffer =
        unsafe { make_pixel_buffer(picture, state.format, state.width, state.height)? };
    // SAFETY: the session is live per this function's contract, and the staging
    // buffer outlives the synchronous encode.
    unsafe { encode_pixel_buffer(state, &pixel_buffer, pts_ns, frame_properties) }
}

/// Submit one `CVPixelBuffer` to the compression session and complete it, so
/// the output callback fires before returning. Shared by the packed-frame path
/// (a staging buffer) and the zero-copy `CvPixelBuffer` input.
///
/// SAFETY: `state.session` is live; `pb` is a valid pixel buffer that outlives
/// the synchronous encode.
unsafe fn encode_pixel_buffer(
    state: &EncoderState,
    pb: &CVPixelBuffer,
    pts_ns: u64,
    frame_properties: Option<&KeyframeRequest>,
) -> Result<(), G2gError> {
    let hw = || G2gError::Hardware(HardwareError::Other);
    let mut info = VTEncodeInfoFlags::empty();
    // `encode_frame` takes the image buffer, PTS, duration, optional
    // frame-properties dict, source refcon, and an info-flags out-param. A
    // CVPixelBuffer is a CVImageBuffer (typedef).
    // SAFETY: that typedef makes the two layout-identical, and `pb` outlives the borrow.
    let image: &CVImageBuffer = unsafe { &*(pb as *const CVPixelBuffer as *const CVImageBuffer) };
    // SAFETY: session and image buffer are live for the call, `info` is a valid
    // out slot, and a null source refcon is allowed.
    let st = unsafe {
        state.session.encode_frame(
            image,
            cm_time(pts_ns),
            cm_time_invalid(),
            frame_properties.map(|properties| properties.as_opaque()),
            ptr::null_mut(),
            &mut info,
        )
    };
    if st != 0 {
        return Err(hw());
    }
    // Drain this frame (no reordering, so one input yields one output promptly).
    // A pipelined drain that doesn't complete every frame is a follow-up.
    // SAFETY: the session is live per this function's contract.
    unsafe { complete_frames(&state.session) };
    Ok(())
}

type KeyframeRequest = CFDictionary<CFString, CFType>;

fn keyframe_request() -> CFRetained<KeyframeRequest> {
    // SAFETY: the key is a static CFString VideoToolbox exports.
    let key = unsafe { kVTEncodeFrameOptionKey_ForceKeyFrame };
    let force: &CFType = CFBoolean::new(true).as_ref();
    CFDictionary::from_slices(&[key], &[force])
}

/// Complete (flush) all pending frames so their callbacks fire.
///
/// SAFETY: `session` is live.
unsafe fn complete_frames(session: &VTCompressionSession) {
    // Completing up to an invalid PTS flushes everything.
    // SAFETY: `session` is live per this function's contract.
    let _ = unsafe { session.complete_frames(cm_time_invalid()) };
}

/// Build a `CVPixelBuffer` in the session's input format and copy the tightly
/// packed `picture` into it, row by row into the buffer's own stride.
///
/// SAFETY: the created buffer is released on drop.
unsafe fn make_pixel_buffer(
    picture: &[u8],
    format: SessionFormat,
    w: u32,
    h: u32,
) -> Result<CFRetained<CVPixelBuffer>, G2gError> {
    let hw = || G2gError::Hardware(HardwareError::Other);
    let (wu, hu) = (w as usize, h as usize);
    if picture.len() < crate::pixel::frame_byte_size(format.input, w, h) {
        return Err(hw());
    }
    let mut pb: *mut CVPixelBuffer = ptr::null_mut();
    // CVPixelBufferCreate(allocator, w, h, fourcc, attrs, out). None attributes
    // lets CoreVideo pick the plane strides.
    // SAFETY: the fourcc is a CoreVideo constant and `pb` is a valid out slot.
    let st = unsafe {
        CVPixelBufferCreate(
            None,
            wu,
            hu,
            format.pixel_format,
            None,
            NonNull::from(&mut pb),
        )
    };
    if st != 0 {
        return Err(hw());
    }
    // SAFETY: the create returned 0, so `pb` is a +1 reference we adopt.
    let pb = unsafe { CFRetained::from_raw(NonNull::new(pb).ok_or_else(hw)?) };

    // SAFETY: `pb` is a live buffer we own.
    let lock = unsafe { CVPixelBufferLockBaseAddress(&pb, CVPixelBufferLockFlags::empty()) };
    if lock != 0 {
        return Err(hw());
    }
    // CoreVideo answers the plane accessors with null for a packed format like BGRA
    let planar = CVPixelBufferIsPlanar(&pb);
    let copied = (0..format.input.plane_count()).try_for_each(|plane| {
        let (offset, row_bytes, rows) =
            crate::pixel::tight_plane(format.input, plane, wu, hu).ok_or_else(hw)?;
        let (base, stride, buffer_rows) = match planar {
            true => (
                CVPixelBufferGetBaseAddressOfPlane(&pb, plane),
                CVPixelBufferGetBytesPerRowOfPlane(&pb, plane),
                CVPixelBufferGetHeightOfPlane(&pb, plane),
            ),
            false => (
                CVPixelBufferGetBaseAddress(&pb),
                CVPixelBufferGetBytesPerRow(&pb),
                CVPixelBufferGetHeight(&pb),
            ),
        };
        if base.is_null() || stride < row_bytes || buffer_rows < rows {
            return Err(hw());
        }
        for row in 0..rows {
            let source = &picture[offset + row * row_bytes..][..row_bytes];
            // SAFETY: the buffer is locked, row < buffer_rows and row_bytes <= stride.
            let destination = unsafe {
                core::slice::from_raw_parts_mut((base as *mut u8).add(row * stride), row_bytes)
            };
            destination.copy_from_slice(source);
        }
        Ok(())
    });
    // SAFETY: balances the lock above, and no plane pointer is used after it.
    unsafe { CVPixelBufferUnlockBaseAddress(&pb, CVPixelBufferLockFlags::empty()) };
    copied?;
    Ok(pb)
}

unsafe fn set_property(
    session: &VTCompressionSession,
    key: &CFString,
    value: Option<&CFType>,
) -> Result<(), G2gError> {
    // SAFETY: session, key and value are live for the call.
    match unsafe { VTSessionSetProperty(session, key, value) } {
        0 => Ok(()),
        _ => Err(G2gError::Hardware(HardwareError::Other)),
    }
}

/// Set a CFBoolean session property.
unsafe fn set_bool(
    session: &VTCompressionSession,
    key: &objc2_core_foundation::CFString,
    value: bool,
) -> Result<(), G2gError> {
    // `CFBoolean::new` returns the shared `&'static CFBoolean` singleton.
    let v = objc2_core_foundation::CFBoolean::new(value);
    // SAFETY: session and key are live for the call, and `v` is `'static`.
    unsafe { set_property(session, key, Some(v.as_ref())) }
}

/// Set a CFNumber (u32) session property. NOTE: CFNumber handling is compile-pending.
unsafe fn set_u32(
    session: &VTCompressionSession,
    key: &objc2_core_foundation::CFString,
    value: u32,
) -> Result<(), G2gError> {
    let n = value as i64;
    // SAFETY: `n` is a live i64 stack slot matching the SInt64Type we declare.
    let num = unsafe {
        objc2_core_foundation::CFNumber::new(
            None,
            objc2_core_foundation::CFNumberType::SInt64Type,
            &n as *const i64 as *const c_void,
        )
    };
    // SAFETY: session and key are live, and `num` outlives the call.
    unsafe { set_property(session, key, num.as_deref().map(|number| number.as_ref())) }
}

/// The sample's presentation timestamp.
///
/// SAFETY: `sample` is a valid `CMSampleBuffer`.
unsafe fn sample_pts(sample: &CMSampleBuffer) -> CMTime {
    // SAFETY: `sample` is valid per this function's contract.
    unsafe { sample.presentation_time_stamp() }
}
