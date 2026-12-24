// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! WebCodecs hardware video decode element (browser/wasm). Wraps the browser
//! `VideoDecoder`, consuming Annex-B H.264 access units and producing decoded
//! RGBA frames in the system-memory domain: the browser analog of `MfDecode`
//! (Windows) and `FfmpegH264Dec` (Linux).
//!
//! Output is RGBA, not the decoder's native YUV: `VideoFrame.copyTo` is asked
//! to convert via `VideoFrameCopyToOptions::format`, so negotiation fixates one
//! deterministic output format that pairs with the RGBA-consuming elements
//! (e.g. `OrtInference`). A tightly-packed RGBA copy-out is assumed; row-stride
//! de-padding and visible-rect cropping are documented follow-ups.
//!
//! `with_gpu_output()` instead hands the decoded `VideoFrame` forward in
//! `MemoryDomain::WebGPUExternalTexture` for a zero-copy WebGPU import; the
//! frame stays open until the keep-alive owner drops downstream (a
//! VideoFrame-sourced external texture is valid until the frame is closed).
//! Default stays system RGBA so the CPU-consumer sinks are unaffected. (P2.2)
//!
//! Async shape (unlike the synchronous MFT / libav decoders): `decode()` queues
//! work and the browser delivers `VideoFrame`s later through the decoder's
//! output callback, bridged to the `run` loop by a [`crate::webutil::Inbox`].
//! Each `process(DataFrame)` feeds one chunk and drains whatever frames are
//! ready; `process(Eos)` awaits `flush()` then drains the reorder tail.
//!
//! Build requires `--cfg=web_sys_unstable_apis` (the WebCodecs web-sys bindings
//! are unstable). H.264 and H.265 are both accepted; which one is in play comes
//! from the upstream caps at negotiation, so `websocketsrc ! webcodecsdecode`
//! follows the stream without a codec setting.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, FrameTiming, G2gError,
    HardwareError, Interlace, MemoryDomain, OutputSink, OwnedWebGPUExternalTexture, PadTemplate,
    PadTemplates, PipelinePacket, Rate, RawVideoFormat, VideoCodec, WebGPUKeepAlive,
};

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    EncodedVideoChunk, EncodedVideoChunkInit, EncodedVideoChunkType, VideoDecoder,
    VideoDecoderConfig, VideoDecoderInit, VideoFrame, VideoFrameCopyToOptions, VideoPixelFormat,
};

use crate::annexb::au_is_keyframe;
use crate::decoderinputs::{DecoderInput, DecoderInputs};
use crate::h264util::h264_codec_string;
use crate::h265parse::h265_codec_string;
use crate::inputstamp::InputStamp;
use crate::webutil::Inbox;

/// The codecs this element has a WebCodecs `codec`-string builder for. The one
/// in play is whichever the upstream caps name.
const SUPPORTED_CODECS: [VideoCodec; 2] = [VideoCodec::H264, VideoCodec::H265];

/// # Example
///
/// ```ignore
/// use g2g_plugins::webcodecsdecode::WebCodecsDecode;
///
/// let decoder = WebCodecsDecode::new().with_gpu_output();
/// ```
pub struct WebCodecsDecode {
    /// The codec negotiated from the upstream caps, one of [`SUPPORTED_CODECS`].
    /// H.264 until `configure_pipeline` runs.
    codec: VideoCodec,
    /// When set, hand the `VideoFrame` forward as a GPU-resident external
    /// texture instead of copying it out to system RGBA.
    gpu_output: bool,
    configured: bool,
    width: u32,
    height: u32,
    pixel_aspect: g2g_core::PixelAspect,
    decoder: Option<VideoDecoder>,
    inbox: Option<Inbox<VideoFrame>>,
    // Kept alive for the decoder's lifetime; JS holds raw references to them.
    _on_output: Option<Closure<dyn FnMut(VideoFrame)>>,
    _on_error: Option<Closure<dyn FnMut(JsValue)>>,
    /// Whether `decoder.configure()` has run. Deferred to the first access unit
    /// because the WebCodecs `codec` string is derived from the in-band SPS.
    decoder_configured: bool,
    last_caps: Option<Caps>,
    emitted: u64,
    inputs: DecoderInputs,
}

impl Drop for WebCodecsDecode {
    fn drop(&mut self) {
        // the output callback is freed with this element, so the decoder must stop
        // calling it. close() fails only on a decoder the browser already closed.
        if let Some(decoder) = &self.decoder {
            let _ = decoder.close();
        }
        self.close_waiting_frames();
    }
}

impl Default for WebCodecsDecode {
    fn default() -> Self {
        Self::new()
    }
}

impl WebCodecsDecode {
    pub fn new() -> Self {
        Self {
            codec: VideoCodec::H264,
            gpu_output: false,
            configured: false,
            width: 0,
            height: 0,
            pixel_aspect: g2g_core::PixelAspect::Any,
            decoder: None,
            inbox: None,
            _on_output: None,
            _on_error: None,
            decoder_configured: false,
            last_caps: None,
            emitted: 0,
            inputs: DecoderInputs::default(),
        }
    }

    /// Emit decoded frames as GPU-resident `WebGPUExternalTexture` for a
    /// downstream WebGPU import, instead of the default system-RGBA copy-out.
    pub fn with_gpu_output(mut self) -> Self {
        self.gpu_output = true;
        self
    }

    /// Count of decoded `DataFrame`s pushed downstream. Useful in tests.
    pub fn decoded_count(&self) -> u64 {
        self.emitted
    }

    fn close_waiting_frames(&self) {
        // chrome stalls a decoder whose output frames are never closed
        while let Some(frame) = self.inbox.as_ref().and_then(|inbox| inbox.try_pop()) {
            frame.close();
        }
    }

    /// Queue one access unit for decode. Configuration is lazy: the first AU
    /// carrying an SPS supplies the `codec` string; AUs before that are
    /// undecodable and skipped.
    fn feed(&mut self, au: &[u8], pts_ns: u64, stamp: InputStamp) -> Result<(), G2gError> {
        let hevc = self.codec == VideoCodec::H265;
        let decoder = self.decoder.as_ref().ok_or(G2gError::NotConfigured)?;
        if !self.decoder_configured {
            let built = if hevc {
                h265_codec_string(au)
            } else {
                h264_codec_string(au)
            };
            let Some(codec_str) = built else {
                return Ok(()); // no SPS yet: cannot configure, skip until a keyframe
            };
            let config = VideoDecoderConfig::new(&codec_str);
            if self.width != 0 && self.height != 0 {
                config.set_coded_width(self.width);
                config.set_coded_height(self.height);
            }
            decoder
                .configure(&config)
                .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
            self.decoder_configured = true;
        }

        let data = js_sys::Uint8Array::new_with_length(au.len() as u32);
        data.copy_from(au);
        let keyframe = au_is_keyframe(self.codec, au);
        let chunk_type = if keyframe {
            EncodedVideoChunkType::Key
        } else {
            EncodedVideoChunkType::Delta
        };
        // WebCodecs timestamps are microseconds (i64 in the spec). web-sys's
        // constructor takes only i32 (~35 min of microseconds), so set the field
        // as f64, which is exact across the full microsecond range (2^53 us is
        // ~285 years), instead of saturating long streams to a constant.
        // Rounding down puts a frame that starts the segment before the segment
        // start, and the segment check then drops it.
        let timestamp_us = pts_ns.div_ceil(1000);
        self.inputs.insert(timestamp_us.saturating_mul(1000), stamp);
        let init = EncodedVideoChunkInit::new_with_u8_array(&data, 0, chunk_type);
        init.set_timestamp_f64(timestamp_us as f64);
        let chunk =
            EncodedVideoChunk::new(&init).map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        decoder
            .decode(&chunk)
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        Ok(())
    }

    /// Drain every decoded frame currently in the inbox, pushing each
    /// downstream (with a `CapsChanged` on the first frame and on any geometry
    /// change). Each frame goes out as GPU-resident external texture or
    /// system RGBA per the configured output mode.
    async fn drain_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(frame) = self.inbox.as_ref().and_then(|i| i.try_pop()) {
            let input = self.inputs.take(video_frame_pts_ns(&frame));
            if !input.segment_presents(video_frame_pts_ns(&frame)) {
                g2g_core::g2g_log!(
                    g2g_core::log::Target::category(g2g_core::AsyncElement::log_category(self)),
                    "dropping frame pts {} outside the segment",
                    g2g_core::log::ClockTime(video_frame_pts_ns(&frame))
                );
                frame.close();
                continue;
            }
            self.inputs.send_segments_before(&input, out).await?;
            if self.gpu_output {
                self.emit_external_texture(frame, input, out).await?;
            } else {
                self.emit_system_rgba(frame, input, out).await?;
            }
        }
        Ok(())
    }

    /// Announce the output caps if they changed since the last frame.
    async fn announce_caps(
        &mut self,
        w: u32,
        h: u32,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let new_caps = rgba_caps(w, h, self.pixel_aspect);
        if self.last_caps.as_ref() != Some(&new_caps) {
            out.push(PipelinePacket::CapsChanged(new_caps.clone()))
                .await?;
            self.last_caps = Some(new_caps);
        }
        Ok(())
    }

    /// Copy the decoded frame out to system RGBA (the CPU-consumer path).
    async fn emit_system_rgba(
        &mut self,
        frame: VideoFrame,
        input: DecoderInput,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let (bytes, w, h, pts_ns) = copy_out_rgba(&frame).await?;
        frame.close();
        self.announce_caps(w, h, out).await?;
        let mut out_frame = Frame::from_system_bytes(
            bytes,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                capture_ns: pts_ns,
                arrival_ns: input.arrival_ns,
                ..FrameTiming::default()
            },
            self.emitted,
        );
        out_frame.meta = input.meta;
        self.emitted += 1;
        out.push(PipelinePacket::DataFrame(out_frame)).await?;
        Ok(())
    }

    /// Hand the decoded frame forward as a GPU-resident external texture. The
    /// frame is not closed here: a VideoFrame-sourced external texture is valid
    /// until the frame closes, so the keep-alive owner closes it on drop once
    /// downstream has imported and used it.
    async fn emit_external_texture(
        &mut self,
        frame: VideoFrame,
        input: DecoderInput,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        // Visible dims (see `copy_out_rgba` / `visible_dims`): the region the
        // external texture samples, not the SAR-corrected display size.
        let (w, h) = visible_dims(&frame);
        let pts_ns = video_frame_pts_ns(&frame);
        self.announce_caps(w, h, out).await?;
        let domain = MemoryDomain::WebGPUExternalTexture(OwnedWebGPUExternalTexture::new(
            w,
            h,
            // Arc, not Box: shareable so a tee can fan the VideoFrame out to
            // several consumers zero-copy (M213).
            alloc::sync::Arc::new(VideoFrameOwner::new(frame)),
        ));
        let out_frame = Frame {
            domain,
            timing: FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                capture_ns: pts_ns,
                arrival_ns: input.arrival_ns,
                ..FrameTiming::default()
            },
            sequence: self.emitted,
            meta: input.meta,
        };
        self.emitted += 1;
        out.push(PipelinePacket::DataFrame(out_frame)).await?;
        Ok(())
    }
}

impl AsyncElement for WebCodecsDecode {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    /// The codec is whichever supported one upstream offers; an unsupported
    /// codec falls back to H.264 so the intersection rejects it.
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        let supported = Caps::CompressedVideo {
            codec: upstream_codec(upstream_caps).unwrap_or(VideoCodec::H264),
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        upstream_caps.intersect(&supported)
    }

    /// Native `DerivedOutput`: accepts H.264 or H.265 at any geometry and
    /// produces RGBA at the same dims/framerate, mirroring `MfDecode` (which
    /// emits NV12). The closure rejects any other codec with an empty set so the
    /// solver fails it at negotiation time.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(derive_output_caps))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let (codec, w, h, pixel_aspect) = match absolute_caps {
            Caps::CompressedVideo {
                codec,
                width,
                height,
                pixel_aspect,
                ..
            } if SUPPORTED_CODECS.contains(codec) => (
                *codec,
                width.fixed().unwrap_or(0),
                height.fixed().unwrap_or(0),
                *pixel_aspect,
            ),
            _ => return Err(G2gError::CapsMismatch),
        };
        self.codec = codec;
        self.pixel_aspect = pixel_aspect;
        self.width = w;
        self.height = h;

        let inbox: Inbox<VideoFrame> = Inbox::new();
        let on_output = {
            let tx = inbox.sender();
            Closure::<dyn FnMut(VideoFrame)>::new(move |frame: VideoFrame| tx.push(frame))
        };
        let on_error = {
            let tx = inbox.sender();
            Closure::<dyn FnMut(JsValue)>::new(move |_e: JsValue| tx.close())
        };
        let init = VideoDecoderInit::new(
            on_error.as_ref().unchecked_ref(),
            on_output.as_ref().unchecked_ref(),
        );
        let decoder =
            VideoDecoder::new(&init).map_err(|_| G2gError::Hardware(HardwareError::Other))?;

        self.inbox = Some(inbox);
        self._on_output = Some(on_output);
        self._on_error = Some(on_error);
        self.decoder = Some(decoder);
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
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
                    self.feed(slice, frame.timing.pts_ns, InputStamp::of(&frame))?;
                    self.drain_ready(out).await?;
                }
                // The runner's transform arm hands us our *derived output* caps
                // (RGBA), not the H.264 input, and we re-announce our own output caps
                // (with the SPS-derived geometry) from `drain_ready`. Input validation
                // lives in `configure_pipeline`, so swallow this like `FfmpegEnc`
                // rather than rejecting it. (A mid-stream codec swap is a follow-up;
                // it would arrive on the input link, not here.)
                PipelinePacket::CapsChanged(Caps::CompressedVideo { pixel_aspect, .. }) => {
                    self.pixel_aspect = pixel_aspect;
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    if let Some(d) = self.decoder.as_ref() {
                        d.reset()
                            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
                    }
                    self.close_waiting_frames();
                    // After a flush the next AU re-supplies the SPS/config.
                    self.decoder_configured = false;
                    self.last_caps = None;
                    self.inputs.flush(out).await?;
                    return Ok(());
                }
                PipelinePacket::Eos => {
                    if self.decoder_configured {
                        if let Some(d) = self.decoder.as_ref() {
                            // flush() resolves once every queued decode has been
                            // delivered to the output callback (reorder tail).
                            let p: js_sys::Promise = d.flush().unchecked_into();
                            let _ = JsFuture::from(p).await;
                        }
                    }
                    self.drain_ready(out).await?;
                    self.inputs.send_all_segments(out).await?;
                }
                PipelinePacket::Segment(seg) => {
                    self.inputs.add_segment(seg, out).await?;
                }
                gap @ PipelinePacket::Gap { .. } => {
                    self.inputs.add_gap(gap, out).await?;
                }
                // future PipelinePacket variants: forward unchanged.
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for WebCodecsDecode {
    /// Consumes H.264 or H.265 and produces RGBA, all at any geometry (the
    /// decoder derives the output dims from the stream). The memory domain
    /// (System) is not encoded in caps.
    fn pad_templates() -> Vec<PadTemplate> {
        let compressed: Vec<Caps> = SUPPORTED_CODECS
            .iter()
            .map(|codec| Caps::CompressedVideo {
                codec: *codec,
                width: Dim::Any,
                height: Dim::Any,
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            })
            .collect();
        let rgba = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(compressed)),
            PadTemplate::source(CapsSet::one(rgba)),
        ])
    }
}

impl core::fmt::Debug for WebCodecsDecode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WebCodecsDecode")
            .field("codec", &self.codec)
            .field("configured", &self.configured)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("decoder_configured", &self.decoder_configured)
            .field("emitted", &self.emitted)
            .finish_non_exhaustive()
    }
}

// VideoFrame timestamps are microseconds
fn video_frame_pts_ns(frame: &VideoFrame) -> u64 {
    (frame.timestamp().max(0.0) as u64).saturating_mul(1000)
}

/// Copy one `VideoFrame` out as packed RGBA: `(bytes, width, height, pts_ns)`.
/// `copyTo` is asked to convert to RGBA; the copy targets a JS `Uint8Array` (not
/// a wasm-memory slice) because the await can outlive a linear-memory grow that
/// would dangle a raw slice view. Shared with `WebCameraSrc` (getUserMedia
/// capture), which reads `VideoFrame`s from a `MediaStreamTrackProcessor`.
pub(crate) async fn copy_out_rgba(
    frame: &VideoFrame,
) -> Result<(Vec<u8>, u32, u32, u64), G2gError> {
    // Visible-rect dims: `copyTo`/`allocationSize` default to the visible rect,
    // so the RGBA buffer is exactly `visible.w * visible.h * 4`.
    let (w, h) = visible_dims(frame);
    let pts_ns = video_frame_pts_ns(frame);

    let opts = VideoFrameCopyToOptions::new();
    opts.set_format(VideoPixelFormat::Rgba);
    let size = frame
        .allocation_size_with_options(&opts)
        .map_err(|_| G2gError::Hardware(HardwareError::Other))?;

    let buf = js_sys::Uint8Array::new_with_length(size);
    let promise: js_sys::Promise = frame
        .copy_to_with_u8_array_and_options(&buf, &opts)
        .unchecked_into();
    JsFuture::from(promise)
        .await
        .map_err(|_| G2gError::Hardware(HardwareError::Other))?;

    Ok((buf.to_vec(), w, h, pts_ns))
}

/// The decoded frame's VISIBLE pixel dimensions: the region `copyTo` (and an
/// external-texture sample) covers, which the RGBA buffer is sized to. NOT
/// `display_width`/`display_height`, which apply the stream's sample-aspect-ratio
/// (SAR) and diverge from the pixel buffer for non-square pixels (e.g. an
/// anamorphic or stretched source), announcing a geometry the copied bytes don't
/// match (a `CapsMismatch` at the sink). Also correct for the coded-padding case
/// (coded 640x482 for a 640x480 visible rect). Falls back to coded dims if the
/// visible rect is unavailable.
fn visible_dims(frame: &VideoFrame) -> (u32, u32) {
    match frame.visible_rect() {
        Some(r) => (r.width() as u32, r.height() as u32),
        None => (frame.coded_width(), frame.coded_height()),
    }
}

fn rgba_caps(w: u32, h: u32, pixel_aspect: g2g_core::PixelAspect) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(w),
        height: Dim::Fixed(h),
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect,
    }
}

/// The supported codec the caps name, if any.
fn upstream_codec(caps: &Caps) -> Option<VideoCodec> {
    match caps {
        Caps::CompressedVideo { codec, .. } if SUPPORTED_CODECS.contains(codec) => Some(*codec),
        _ => None,
    }
}

/// Output-side caps derivation: a supported codec at any geometry maps to RGBA
/// at the same dims/framerate; any other codec yields an empty set so the solver
/// rejects it. Shared by the `DerivedOutput` constraint closure.
fn derive_output_caps(input: &Caps) -> CapsSet {
    match input {
        Caps::CompressedVideo {
            codec,
            width,
            height,
            framerate,
            pixel_aspect,
            ..
        } if SUPPORTED_CODECS.contains(codec) => CapsSet::one(Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: width.clone(),
            height: height.clone(),
            framerate: framerate.clone(),
            interlace: Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: *pixel_aspect,
        }),
        _ => CapsSet::from_alternatives(Vec::new()),
    }
}

/// Owns a decoded `VideoFrame` handed forward as a
/// [`MemoryDomain::WebGPUExternalTexture`]. A downstream element downcasts the
/// [`WebGPUKeepAlive`] (via `as_any`) to recover the frame for
/// `importExternalTexture`; dropping this owner closes the frame and frees the
/// decoder's output slot.
pub struct VideoFrameOwner {
    frame: VideoFrame,
}

impl VideoFrameOwner {
    fn new(frame: VideoFrame) -> Self {
        Self { frame }
    }

    /// The backing `VideoFrame`, for a consumer to import into WebGPU.
    pub fn frame(&self) -> &VideoFrame {
        &self.frame
    }
}

impl Drop for VideoFrameOwner {
    fn drop(&mut self) {
        self.frame.close();
    }
}

impl core::fmt::Debug for VideoFrameOwner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VideoFrameOwner").finish_non_exhaustive()
    }
}

impl WebGPUKeepAlive for VideoFrameOwner {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

// SAFETY: wasm32-unknown-unknown is single-threaded (built without atomics), so
// the VideoFrame never crosses a thread. Asserting Send satisfies the
// WebGPUKeepAlive contract, matching the D3D11KeepAlive / MfDecode precedent.
unsafe impl Send for VideoFrameOwner {}

// SAFETY: `Sync` (M213) lets a tee share the keep-alive across fan-out branches.
// Sound on the same single-threaded-wasm grounds as `Send` above: the frame
// never actually crosses or is concurrently accessed across a thread, and the
// owner is inert (it only pins the `VideoFrame`), so &-sharing is benign.
unsafe impl Sync for VideoFrameOwner {}
