// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! WebCodecs hardware video encode element (browser/wasm). Wraps the browser
//! `VideoEncoder`, consuming raw RGBA `System` frames and producing H.264 Annex-B
//! access units (`CompressedVideo`, `System`): the browser analog of the native
//! encoders, and the send side of the browser pipeline
//! (`PatternSrc -> WebCodecsEncode -> WebSocketSink`).
//!
//! Output is Annex-B (SPS/PPS in-band on keyframes), forced via the encoder's
//! `avc: { format: "annexb" }` config, so the byte stream is self-contained (a
//! plain `.h264` a `WebCodecsDecode` / ffmpeg can consume without a separate
//! description). Async shape mirrors `WebCodecsDecode`: `encode()` queues work and
//! the browser delivers `EncodedVideoChunk`s later through the output callback,
//! bridged to `process` by an [`crate::webutil::Inbox`].
//!
//! Build requires `--cfg=web_sys_unstable_apis`. H.264 only for now.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::element::BoxFuture;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, Colorimetry, ConfigureOutcome, Dim, FrameTiming,
    G2gError, HardwareError, Interlace, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    Rate, RawVideoFormat, VideoCodec,
};

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    EncodedVideoChunk, VideoEncoder, VideoEncoderConfig, VideoEncoderInit, VideoFrame,
    VideoFrameBufferInit, VideoPixelFormat,
};

use crate::encoder_base::emit_packets;
use crate::ptsmap::PendingByPts;
use crate::webutil::{ChunkTimestamps, ColorSpaceMembers, Inbox};

struct EncodedUnit {
    bytes: Vec<u8>,
    timestamp_us: f64,
    // None for a chunk whose metadata has no decoder configuration
    colorimetry: Option<Colorimetry>,
}

// WebCodecs puts a decoderConfig on the first chunk and on each one that changes it
fn metadata_colorimetry(metadata: &JsValue) -> Option<Colorimetry> {
    // a missing member reads as undefined, and a read on anything but an object fails
    let member = |object: &JsValue, name: &str| {
        js_sys::Reflect::get(object, &JsValue::from_str(name))
            .ok()
            .filter(JsValue::is_object)
    };
    let color_space = member(&member(metadata, "decoderConfig")?, "colorSpace")?;
    let field = |name: &str| js_sys::Reflect::get(&color_space, &JsValue::from_str(name)).ok();
    let members = ColorSpaceMembers {
        primaries: field("primaries").and_then(|value| value.as_string()),
        transfer: field("transfer").and_then(|value| value.as_string()),
        matrix: field("matrix").and_then(|value| value.as_string()),
        full_range: field("fullRange").and_then(|value| value.as_bool()),
    };
    Some(members.colorimetry())
}

/// # Example
///
/// ```ignore
/// use g2g_plugins::webcodecsencode::WebCodecsEncode;
///
/// let element = WebCodecsEncode::new();
/// ```
pub struct WebCodecsEncode {
    width: u32,
    height: u32,
    fps: u32,
    configured: bool,
    encoder: Option<VideoEncoder>,
    // `encode` fails on an encoder that was reset and not configured again
    encoder_configured: bool,
    inbox: Option<Inbox<EncodedUnit>>,
    _on_output: Option<Closure<dyn FnMut(EncodedVideoChunk, JsValue)>>,
    _on_error: Option<Closure<dyn FnMut(JsValue)>>,
    caps_sent: bool,
    // what the browser reports, as it picks the matrix the RGBA input is coded with
    colorimetry: Colorimetry,
    emitted: u64,
    timestamps: ChunkTimestamps,
    input_arrivals: PendingByPts<u64>,
}

impl Drop for WebCodecsEncode {
    fn drop(&mut self) {
        self.close_encoder();
    }
}

impl Default for WebCodecsEncode {
    fn default() -> Self {
        Self::new()
    }
}

impl WebCodecsEncode {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            fps: 30,
            configured: false,
            encoder: None,
            encoder_configured: false,
            inbox: None,
            _on_output: None,
            _on_error: None,
            caps_sent: false,
            colorimetry: Colorimetry::UNKNOWN,
            emitted: 0,
            timestamps: ChunkTimestamps::default(),
            input_arrivals: PendingByPts::default(),
        }
    }

    /// Count of encoded access units pushed downstream. Useful in tests.
    pub fn encoded_count(&self) -> u64 {
        self.emitted
    }

    /// Wrap one RGBA `System` frame as a browser `VideoFrame` and queue it for
    /// encode. The pixel buffer is copied into a JS `Uint8Array` (a wasm-memory
    /// slice could dangle across the encode's internal async work).
    fn feed(&mut self, bytes: &[u8], timing: &FrameTiming) -> Result<(), G2gError> {
        if !self.encoder_configured {
            self.configure_encoder()?;
        }
        let encoder = self.encoder.as_ref().ok_or(G2gError::NotConfigured)?;
        let data = js_sys::Uint8Array::new_with_length(bytes.len() as u32);
        data.copy_from(bytes);
        self.input_arrivals.insert(timing.pts_ns, timing.arrival_ns);
        let init = VideoFrameBufferInit::new_with_f64(
            self.height,
            self.width,
            VideoPixelFormat::Rgba,
            self.timestamps.microseconds_for(timing.pts_ns),
        );
        let frame = VideoFrame::new_with_u8_array_and_video_frame_buffer_init(&data, &init)
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        let r = encoder.encode(&frame);
        frame.close();
        r.map_err(|_| G2gError::Hardware(HardwareError::Other))
    }

    fn configure_encoder(&mut self) -> Result<(), G2gError> {
        // avc1.42001f = constrained baseline, widely supported. Force Annex-B output
        // (SPS/PPS in-band) via the `avc` member, which web-sys has no typed setter
        // for, so set it by reflection.
        let config = VideoEncoderConfig::new("avc1.42001f", self.height, self.width);
        config.set_bitrate(2_000_000);
        config.set_framerate(self.fps as f64);
        let avc = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &avc,
            &JsValue::from_str("format"),
            &JsValue::from_str("annexb"),
        );
        let _ = js_sys::Reflect::set(config.as_ref(), &JsValue::from_str("avc"), &avc);
        self.encoder
            .as_ref()
            .ok_or(G2gError::NotConfigured)?
            .configure(&config)
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        self.encoder_configured = true;
        Ok(())
    }

    fn close_encoder(&mut self) {
        // the output callback is freed with this element, so the encoder must stop
        // calling it. close() fails only on an encoder the browser already closed.
        if let Some(encoder) = self.encoder.take() {
            let _ = encoder.close();
        }
    }

    /// Push every encoded access unit currently in the inbox downstream (with a
    /// leading `CapsChanged`).
    async fn drain_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let mut packets = Vec::new();
        while let Some(unit) = self.inbox.as_ref().and_then(|inbox| inbox.try_pop()) {
            let changed = unit
                .colorimetry
                .filter(|reported| *reported != self.colorimetry);
            if let Some(reported) = changed {
                self.emit(core::mem::take(&mut packets), out).await?;
                self.colorimetry = reported;
                self.caps_sent = false;
            }
            let pts_ns = self.timestamps.pts_ns_of(unit.timestamp_us);
            packets.push((unit.bytes, pts_ns));
        }
        self.emit(packets, out).await
    }

    async fn emit(
        &mut self,
        packets: Vec<(Vec<u8>, u64)>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let caps = h264_caps(self.width, self.height, self.fps, self.colorimetry);
        emit_packets(
            &mut self.caps_sent,
            &mut self.emitted,
            &mut self.input_arrivals,
            packets,
            &caps,
            out,
        )
        .await?;
        Ok(())
    }

    async fn finish_stream(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        // flush() is rejected on an encoder with no configuration
        if let Some(encoder) = self.encoder.as_ref().filter(|_| self.encoder_configured) {
            // flush() resolves once every queued frame has been emitted.
            let p: js_sys::Promise = encoder.flush().unchecked_into();
            let _ = JsFuture::from(p).await;
        }
        self.drain_ready(out).await
    }
}

impl AsyncElement for WebCodecsEncode {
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
        upstream_caps.intersect(&rgba_any())
    }

    /// Native `DerivedOutput`: RGBA at any geometry -> H.264 at the same
    /// dims/framerate (mirror of `WebCodecsDecode` in reverse).
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(derive_output_caps))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let (w, h, fps) = match absolute_caps {
            Caps::RawVideo {
                format: RawVideoFormat::Rgba8,
                width,
                height,
                framerate,
                ..
            } => (
                width.fixed().unwrap_or(0),
                height.fixed().unwrap_or(0),
                rate_fps(framerate),
            ),
            _ => return Err(G2gError::CapsMismatch),
        };
        if w == 0 || h == 0 {
            return Err(G2gError::CapsMismatch);
        }
        if self.encoder.is_some() && (self.width, self.height, self.fps) == (w, h, fps) {
            return Ok(ConfigureOutcome::Accepted);
        }
        self.close_encoder();
        self.width = w;
        self.height = h;
        self.fps = fps;
        self.caps_sent = false;
        self.colorimetry = Colorimetry::UNKNOWN;

        let inbox: Inbox<EncodedUnit> = Inbox::new();
        let on_output = {
            let tx = inbox.sender();
            Closure::<dyn FnMut(EncodedVideoChunk, JsValue)>::new(
                move |chunk: EncodedVideoChunk, metadata: JsValue| {
                    let len = chunk.byte_length();
                    let buf = js_sys::Uint8Array::new_with_length(len);
                    if chunk.copy_to_with_u8_array(&buf).is_ok() {
                        tx.push(EncodedUnit {
                            bytes: buf.to_vec(),
                            timestamp_us: chunk.timestamp(),
                            colorimetry: metadata_colorimetry(&metadata),
                        });
                    }
                },
            )
        };
        let on_error = {
            let tx = inbox.sender();
            Closure::<dyn FnMut(JsValue)>::new(move |_e: JsValue| tx.close())
        };
        let init = VideoEncoderInit::new(
            on_error.as_ref().unchecked_ref(),
            on_output.as_ref().unchecked_ref(),
        );
        let encoder =
            VideoEncoder::new(&init).map_err(|_| G2gError::Hardware(HardwareError::Other))?;

        self.inbox = Some(inbox);
        self._on_output = Some(on_output);
        self._on_error = Some(on_error);
        self.encoder = Some(encoder);
        self.configure_encoder()?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn finish_timeline<'a>(
        &'a mut self,
        out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        Some(Box::pin(self.finish_stream(out)))
    }

    fn reset_timeline(&mut self) {
        if let Some(encoder) = &self.encoder {
            // fails only on an encoder the browser already closed, whose next `encode` fails too
            let _ = encoder.reset();
        }
        self.encoder_configured = false;
        while self
            .inbox
            .as_ref()
            .and_then(|inbox| inbox.try_pop())
            .is_some()
        {}
        self.timestamps = ChunkTimestamps::default();
        self.input_arrivals = PendingByPts::default();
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
                    self.feed(slice, &frame.timing)?;
                    self.drain_ready(out).await?;
                }
                // The runner's transform arm hands us our *derived output* caps
                // (H.264), not the RGBA input, and expects the element to re-announce
                // its own output caps from real encoded data (which `drain_ready` does
                // via `emit_packets`). Input validation lives in `configure_pipeline`,
                // so swallow this like `FfmpegEnc` rather than rejecting it.
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Eos => self.finish_stream(out).await?,
                gap @ PipelinePacket::Gap { .. } => {
                    self.finish_stream(out).await?;
                    out.push(gap).await?;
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

impl PadTemplates for WebCodecsEncode {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(rgba_any())),
            PadTemplate::source(CapsSet::one(h264_any())),
        ])
    }
}

impl core::fmt::Debug for WebCodecsEncode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WebCodecsEncode")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("fps", &self.fps)
            .field("configured", &self.configured)
            .field("emitted", &self.emitted)
            .finish_non_exhaustive()
    }
}

fn derive_output_caps(input: &Caps) -> CapsSet {
    match input {
        Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width,
            height,
            framerate,
            ..
        } => CapsSet::one(Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: width.clone(),
            height: height.clone(),
            framerate: framerate.clone(),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }),
        _ => CapsSet::from_alternatives(Vec::new()),
    }
}

fn rgba_any() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

fn h264_any() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

fn h264_caps(w: u32, h: u32, fps: u32, colorimetry: Colorimetry) -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(w),
        height: Dim::Fixed(h),
        framerate: Rate::Fixed(fps << 16),
        colorimetry,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

/// Integer fps from a Q16.16 `Rate::Fixed`, defaulting to 30 for a non-fixed rate.
fn rate_fps(r: &Rate) -> u32 {
    match r {
        Rate::Fixed(q16) => (q16 >> 16).max(1),
        _ => 30,
    }
}
