// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Camera capture source (browser/wasm). Opens a webcam via `getUserMedia`,
//! reads the track's frames through a `MediaStreamTrackProcessor`, and emits each
//! as an RGBA `System` `DataFrame`: the real "capture" side of the browser egress
//! pipeline (`WebCameraSrc -> WebCodecsEncode -> WebSocketSink`), replacing the
//! synthetic `PatternSrc`.
//!
//! `MediaStreamTrackProcessor.readable` is a `ReadableStream<VideoFrame>`; the
//! `run` loop reads one `VideoFrame` at a time (each `read()` is a promise, awaited
//! like the WebCodecs decode path) and copies it out to packed RGBA with the shared
//! `copy_out_rgba` helper, so the frames flow straight into `WebCodecsEncode`.
//!
//! Requires a secure context + camera permission (`getUserMedia` is gated), so it
//! is not headless-testable without a fake device (`--use-fake-device-for-media-stream`).
//! The requested resolution is advertised as the source caps; a browser that hands
//! back a different size still works (real dims land mid-stream via `CapsChanged`),
//! though the paired encoder is sized from the request. Build requires
//! `--cfg=web_sys_unstable_apis` (WebCodecs `VideoFrame` + mediacapture-transform).

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;

use g2g_core::frame::Frame;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, CaptureAnchor, ClockSync, ConfigureOutcome, Dim, FrameTiming,
    G2gError, HardwareError, Interlace, OutputSink, PipelinePacket, Rate, RawVideoFormat,
};

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    MediaStream, MediaStreamConstraints, MediaStreamTrack, MediaStreamTrackProcessor,
    MediaStreamTrackProcessorInit, ReadableStreamDefaultReader, VideoFrame,
};

use crate::webcodecsdecode::copy_out_rgba;
use crate::webutil::read_next;

const NOMINAL_FPS: u32 = 30;

/// # Example
///
/// ```ignore
/// use g2g_plugins::webcamerasrc::WebCameraSrc;
///
/// let src = WebCameraSrc::new(640, 480, 300);
/// ```
#[derive(Debug)]
pub struct WebCameraSrc {
    width: u32,
    height: u32,
    /// Frames to emit before EOS (0 = run until the track ends / is stopped).
    frames: u64,
    configured: bool,
    last_dims: Option<(u32, u32)>,
    clock_sync: Option<ClockSync>,
}

impl WebCameraSrc {
    /// Request a `width` x `height` camera stream, emitting `frames` frames then
    /// EOS (0 = until the track ends).
    pub fn new(width: u32, height: u32, frames: u64) -> Self {
        Self {
            width,
            height,
            frames,
            configured: false,
            last_dims: None,
            clock_sync: None,
        }
    }

    fn caps(&self) -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(self.width),
            height: Dim::Fixed(self.height),
            // A fixable placeholder, not `Rate::Any` (which `fixate()` rejects at
            // negotiation): the true capture rate is not known until frames arrive,
            // and the paired encoder just needs a sane rate to configure with.
            framerate: Rate::Fixed(NOMINAL_FPS << 16),
            interlace: Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::SQUARE,
        }
    }

    /// Announce the current output caps if the frame geometry changed. Mirrors
    /// `WebCodecsDecode`: the real dims come from the delivered `VideoFrame`, which
    /// may differ from the requested resolution.
    async fn announce(&mut self, w: u32, h: u32, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.last_dims != Some((w, h)) {
            let caps = Caps::RawVideo {
                format: RawVideoFormat::Rgba8,
                width: Dim::Fixed(w),
                height: Dim::Fixed(h),
                framerate: Rate::Fixed(NOMINAL_FPS << 16),
                interlace: Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::SQUARE,
            };
            out.push(PipelinePacket::CapsChanged(caps)).await?;
            self.last_dims = Some((w, h));
        }
        Ok(())
    }
}

impl SourceLoop for WebCameraSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(g2g_core::caps::fps_period_ns(NOMINAL_FPS), None)
    }

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(self.caps()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(self.caps()))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let hw = || G2gError::Hardware(HardwareError::Other);

            // getUserMedia({ video: { width, height } }). The constraints are a plain
            // JS object (web-sys's typed MediaTrackConstraints would need extra
            // feature flags for no gain here).
            let devices = web_sys::window()
                .ok_or_else(hw)?
                .navigator()
                .media_devices()
                .map_err(|_| hw())?;
            let video = js_sys::Object::new();
            let _ = js_sys::Reflect::set(
                &video,
                &JsValue::from_str("width"),
                &JsValue::from_f64(self.width as f64),
            );
            let _ = js_sys::Reflect::set(
                &video,
                &JsValue::from_str("height"),
                &JsValue::from_f64(self.height as f64),
            );
            let constraints = MediaStreamConstraints::new();
            constraints.set_video(&video);
            let stream: MediaStream = JsFuture::from(
                devices
                    .get_user_media_with_constraints(&constraints)
                    .map_err(|_| hw())?,
            )
            .await
            .map_err(|_| hw())?
            .dyn_into()
            .map_err(|_| hw())?;

            let track: MediaStreamTrack = stream
                .get_video_tracks()
                .get(0)
                .dyn_into()
                .map_err(|_| hw())?;

            // MediaStreamTrackProcessor exposes the track as a ReadableStream<VideoFrame>.
            let init = MediaStreamTrackProcessorInit::new(&track);
            let processor = MediaStreamTrackProcessor::new(&init).map_err(|_| hw())?;
            let reader: ReadableStreamDefaultReader = processor
                .readable()
                .get_reader()
                .dyn_into()
                .map_err(|_| hw())?;

            let mut sequence = 0u64;
            let mut first_capture_ns: Option<u64> = None;
            let mut anchor = CaptureAnchor::new();
            let frame_period_ns = g2g_core::caps::fps_period_ns(NOMINAL_FPS);
            let result = async {
                loop {
                    let Some(value) = read_next(&reader).await? else {
                        break;
                    };
                    let frame: VideoFrame = value.dyn_into().map_err(|_| hw())?;

                    let (bytes, w, h, capture_ns) = copy_out_rgba(&frame).await?;
                    frame.close();

                    // VideoFrame timestamps count from the browser's capture origin,
                    // not from the pipeline start
                    let elapsed_ns =
                        capture_ns.saturating_sub(*first_capture_ns.get_or_insert(capture_ns));
                    let pts_ns = match &self.clock_sync {
                        Some(sync) => anchor.stamp(sync, elapsed_ns, frame_period_ns),
                        None => elapsed_ns,
                    };
                    self.announce(w, h, out).await?;
                    let out_frame = Frame::from_system_bytes(
                        bytes,
                        FrameTiming {
                            pts_ns,
                            dts_ns: pts_ns,
                            capture_ns,
                            ..FrameTiming::default()
                        },
                        sequence,
                    );
                    sequence += 1;
                    out.push(PipelinePacket::DataFrame(out_frame)).await?;

                    if self.frames != 0 && sequence >= self.frames {
                        break;
                    }
                }
                Ok::<u64, G2gError>(sequence)
            }
            .await;

            // Always release the camera, even on error, then propagate EOS.
            track.stop();
            let count = result?;
            out.push(PipelinePacket::Eos).await?;
            Ok(count)
        })
    }
}
