// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Browser entry points for the glass2glass WebAssembly pipeline.
//!
//! Each `#[wasm_bindgen]` function wires a g2g graph out of `g2g-plugins`' wasm
//! elements and drives it on the browser event loop via `spawn_local`. The runner
//! future is executor agnostic (spin-based channels), so the browser drives it
//! exactly as tokio drives it natively, single threaded (no SharedArrayBuffer, so
//! no cross-origin-isolation headers are required to deploy this).
//!
//! This crate is a thin, deployable cdylib shim: all the real work lives in the
//! reusable elements (`WebSocketSrc`, `WebCodecsDecode`, `CanvasSink`, ...). It is
//! kept out of the workspace so its cdylib / std / wasm-bindgen footprint never
//! touches the no_std baseline. Build it for wasm32 only.

// Everything here is browser-only; guard the whole module so a stray native
// `cargo check` on this excluded crate is a clean no-op rather than a link error
// against the wasm32-gated elements.
#![cfg(target_arch = "wasm32")]

use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{future_to_promise, spawn_local};

use g2g_core::element::DynAsyncElement;
use g2g_core::runtime::{
    run_graph_stateful, run_linear_chain, run_simple_pipeline, run_source_transform_sink,
    GraphNodeRef, SourceLoop, StateController,
};
use g2g_core::{
    AsyncElement, Caps, Dim, Graph, LinkPolicy, PipelineState, PropValue, Rate, VideoCodec,
};

use g2g_plugins::analyticsoverlay::AnalyticsOverlay;
use g2g_plugins::canvassink::CanvasSink;
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::wasmclock::WasmClock;
use g2g_plugins::webcodecsdecode::WebCodecsDecode;
use g2g_plugins::websocketsrc::WebSocketSrc;

use portability_core::overlay_stages;
pub mod webortdetect;
use webortdetect::WebOrtDetect;

/// Install the panic hook once at module load, so a Rust panic surfaces as a
/// readable `console.error` instead of an opaque `unreachable` trap. Called
/// automatically by wasm-bindgen when the module initializes.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Log a pipeline's terminal result to the browser console, so a negotiation /
/// decode error (otherwise swallowed by the fire-and-forget entry points) is
/// visible. `n` is the graph name.
fn report<T: core::fmt::Debug>(n: &str, r: Result<T, g2g_core::G2gError>) {
    match r {
        Ok(stats) => web_sys::console::log_1(&JsValue::from_str(&format!(
            "g2g[{n}]: finished ok: {stats:?}"
        ))),
        Err(e) => web_sys::console::error_1(&JsValue::from_str(&format!(
            "g2g[{n}]: pipeline error: {e:?}"
        ))),
    }
}

// network ingest is not stamped on this pipeline's running time (raw ingest
// leaves every frame at pts 0), so a paced sink drops its frames as late
fn present_on_arrival(mut sink: CanvasSink) -> CanvasSink {
    AsyncElement::set_property(&mut sink, "sync", PropValue::Bool(false))
        .expect("CanvasSink has a sync property");
    sink
}

/// H.264 elementary-stream caps with unknown geometry: the decoder derives the
/// real dimensions from the in-band SPS, announced mid-stream via `CapsChanged`.
/// Shared by every ingest entry point.
///
/// Geometry is a wide placeholder *Range*, not `Dim::Any`: negotiation must
/// fixate the link (Phase-2 `fixate()` rejects `Any`), and a Range fixates to
/// its minimum. Minimum 0 is deliberate, so the fixated 0x0 makes the decoder's
/// `width != 0` guard skip the coded-dims hint and let the browser
/// `VideoDecoder` size itself from the in-band SPS. Framerate mirrors
/// `RtspSrc`'s placeholder (1..240 fps). See the `intercept_caps must survive
/// fixate` design note.
fn h264_ingest_caps() -> Caps {
    ingest_caps(VideoCodec::H264)
}

/// The same placeholder-geometry elementary-stream caps for any codec
/// `WebCodecsDecode` accepts. The decoder follows whichever codec these name.
fn ingest_caps(codec: VideoCodec) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Range { min: 0, max: 8192 },
        height: Dim::Range { min: 0, max: 8192 },
        framerate: Rate::Range {
            min_q16: 1 << 16,
            max_q16: 240 << 16,
        },
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

/// Map a codec name from JS to the ingest codec. `None` for anything the
/// browser `VideoDecoder` path does not handle here.
fn ingest_codec(name: &str) -> Option<VideoCodec> {
    match name {
        "h264" | "avc" => Some(VideoCodec::H264),
        "h265" | "hevc" => Some(VideoCodec::H265),
        _ => None,
    }
}

/// Open `url`, treat the binary frames as an H.264 Annex-B elementary stream, and
/// run `WebSocketSrc -> FakeSink` to completion on the browser event loop. A
/// minimal ingest smoke entry (no decode); returns immediately, runs as a spawned
/// task.
#[wasm_bindgen]
pub fn run_websocket_ingest(url: String) {
    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut sink = FakeSink::new();
        let clock = WasmClock::new();
        let _ = run_simple_pipeline(&mut src, &mut sink, &clock, 8).await;
    });
}

/// Open `url`, decode the H.264 Annex-B access units it delivers with the browser
/// `VideoDecoder`, and run `WebSocketSrc -> WebCodecsDecode -> FakeSink`. The first
/// in-browser receive-to-decoded-pixels pipeline; expects one access unit per
/// WebSocket message, starting at a keyframe.
#[wasm_bindgen]
pub fn run_websocket_decode(url: String) {
    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        let mut sink = FakeSink::new();
        let clock = WasmClock::new();
        let _ = run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await;
    });
}

/// WebSocket ingest -> WebCodecs decode -> canvas: the first in-browser
/// glass-to-glass receive pipeline. `canvas_id` is the id of an existing
/// `<canvas>`. Expects one H.264 access unit per WebSocket message, starting at a
/// keyframe.
#[wasm_bindgen]
pub fn run_websocket_to_canvas(url: String, canvas_id: String) {
    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        report(
            "ws->decode->canvas",
            run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
        );
    });
}

/// WebSocket ingest -> WebCodecs decode -> canvas for a named codec: `"h264"`
/// (or `"avc"`) and `"h265"` (or `"hevc"`). The same graph as
/// [`run_websocket_to_canvas`]; only the ingest caps differ, and the decoder
/// takes its WebCodecs `codec` string from them. HEVC needs a browser with an
/// HEVC decoder (Chrome decodes it in hardware only).
#[wasm_bindgen]
pub fn run_websocket_to_canvas_with_codec(url: String, canvas_id: String, codec: String) {
    spawn_local(async move {
        let Some(video_codec) = ingest_codec(&codec) else {
            web_sys::console::error_1(&JsValue::from_str(&format!(
                "g2g: unknown ingest codec {codec:?}"
            )));
            return;
        };
        let mut src = WebSocketSrc::new(url, ingest_caps(video_codec));
        let mut dec = WebCodecsDecode::new();
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        report(
            "ws->decode->canvas",
            run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
        );
    });
}

/// WebSocket ingest -> decode -> **detect** -> **overlay** -> canvas: the
/// in-browser object-detection chain (Architecture A, Stage 1). Runs a four-hop
/// linear graph `WebSocketSrc -> WebCodecsDecode -> WebDetect -> AnalyticsOverlay
/// -> CanvasSink` via `run_linear_chain` (cooperative on the single browser
/// thread, no worker), reusing the CPU box-draw overlay and 2D canvas sink
/// unchanged. `WebDetect` attaches synthetic detections decoded through the real
/// `DetectionPostprocess`; Stage 2 swaps its synthetic tensor for an `ort-web`
/// YOLOv8 run. Expects one H.264 access unit per WebSocket message, from a
/// keyframe. `canvas_id` is the id of an existing `<canvas>` with no prior WebGPU
/// context (the 2D path).
#[wasm_bindgen]
pub fn run_websocket_detect_to_canvas(url: String, canvas_id: String) {
    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        // The detect + overlay stages come from the SHARED portability core, the
        // exact same `overlay_stages()` the native runner uses.
        let mut stages = overlay_stages(3);
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        let transforms: Vec<&mut dyn DynAsyncElement> =
            vec![&mut dec, &mut stages.detect, &mut stages.overlay];
        report(
            "ws->decode->detect->overlay->canvas",
            run_linear_chain(&mut src, transforms, &mut sink, &clock, 8).await,
        );
    });
}

/// WebSocket ingest -> decode -> **real ONNX YOLOv8 detect** -> overlay -> canvas
/// (Architecture A, Stage 2). Same four-hop linear chain as
/// [`run_websocket_detect_to_canvas`], but `WebDetect`'s synthetic box is replaced
/// by `WebOrtDetect`, which runs a real YOLOv8 model through ONNX Runtime Web
/// (loaded from the CDN by `ort-shim.js`) and decodes the output through the same
/// `DetectionPostprocess`. `model_url` is where the browser fetches the `.onnx`
/// (serve it same-origin, e.g. `models/yolov8n.onnx`). First frame is slow (model
/// download + ort-web wasm compile + session create); steady state is one CPU
/// inference per frame. `canvas_id` is a `<canvas>` with no prior WebGPU context.
#[wasm_bindgen]
pub fn run_websocket_ortdetect_to_canvas(url: String, canvas_id: String, model_url: String) {
    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        let mut det = WebOrtDetect::new(model_url);
        let mut overlay = AnalyticsOverlay::new().with_thickness(3);
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        let transforms: Vec<&mut dyn DynAsyncElement> = vec![&mut dec, &mut det, &mut overlay];
        report(
            "ws->decode->ortdetect->overlay->canvas",
            run_linear_chain(&mut src, transforms, &mut sink, &clock, 4).await,
        );
    });
}

#[wasm_bindgen]
pub async fn load_detector(model_url: String) -> Result<(), JsValue> {
    webortdetect::ort_init(&model_url).await
}

#[wasm_bindgen]
#[derive(Debug)]
pub struct PipelineControl {
    state: StateController,
}

#[wasm_bindgen]
impl PipelineControl {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            state: StateController::new(PipelineState::Playing),
        }
    }

    pub fn pause(&self) {
        self.state.set_state(PipelineState::Paused);
    }

    pub fn play(&self) {
        self.state.set_state(PipelineState::Playing);
    }

    pub fn stop(&self) {
        self.state.set_state(PipelineState::Null);
    }
}

impl Default for PipelineControl {
    fn default() -> Self {
        Self::new()
    }
}

fn linear_graph<'a>(
    source: &'a mut dyn g2g_core::runtime::DynSourceLoop,
    transforms: Vec<&'a mut dyn DynAsyncElement>,
    sink: &'a mut dyn DynAsyncElement,
    source_link: LinkPolicy,
) -> Graph<GraphNodeRef<'a>> {
    let mut graph = Graph::new();
    let mut previous = graph.add_source(GraphNodeRef::source_ref(source));
    let mut policy = source_link;
    for transform in transforms {
        let node = graph.add_transform(GraphNodeRef::element_ref(transform));
        graph
            .link_with(previous, node, policy)
            .expect("a new linear graph links");
        policy = LinkPolicy::Block;
        previous = node;
    }
    let sink = graph.add_sink(GraphNodeRef::element_ref(sink));
    graph
        .link_with(previous, sink, policy)
        .expect("a new linear graph links");
    graph
}

#[wasm_bindgen]
pub fn run_clip_detect_to_canvas(
    clip_url: String,
    canvas_id: String,
    model_url: String,
    control: &PipelineControl,
) -> js_sys::Promise {
    use g2g_core::ByteStreamEncoding;
    use g2g_plugins::mp4demux::Mp4Demux;
    use g2g_plugins::webhttpsrc::WebHttpSrc;

    let state = control.state.clone();
    future_to_promise(async move {
        let mp4 = Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        };
        let mut src = WebHttpSrc::new(clip_url, mp4);
        let mut demux = Mp4Demux::new();
        let mut dec = WebCodecsDecode::new();
        let mut det = WebOrtDetect::new(model_url);
        let mut overlay = AnalyticsOverlay::new().with_thickness(3);
        // a detector slower than the clip's frame rate makes every later frame late,
        // and dropping late frames then leaves the canvas frozen
        let mut sink = CanvasSink::new(canvas_id).with_max_lateness_ns(u64::MAX);
        let clock = WasmClock::new();
        let graph = linear_graph(
            &mut src,
            vec![&mut demux, &mut dec, &mut det, &mut overlay],
            &mut sink,
            LinkPolicy::Block,
        );
        run_graph_stateful(graph, &clock, 4, &state)
            .await
            .map(|_| JsValue::UNDEFINED)
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))
    })
}

#[wasm_bindgen]
pub fn run_camera_detect_to_canvas(
    canvas_id: String,
    model_url: String,
    control: &PipelineControl,
) -> js_sys::Promise {
    use g2g_plugins::webcamerasrc::WebCameraSrc;

    let state = control.state.clone();
    future_to_promise(async move {
        let mut src = WebCameraSrc::new(640, 480, 0);
        let mut det = WebOrtDetect::new(model_url);
        let mut overlay = AnalyticsOverlay::new().with_thickness(3);
        // inference takes longer than a camera frame on the cpu, and a late frame
        // is still the newest one there is
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        // the camera keeps capturing while the detector runs, and a blocking link
        // queues those frames into seconds of lag
        let graph = linear_graph(
            &mut src,
            vec![&mut det, &mut overlay],
            &mut sink,
            LinkPolicy::DropOldest,
        );
        run_graph_stateful(graph, &clock, 1, &state)
            .await
            .map(|_| JsValue::UNDEFINED)
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))
    })
}

/// WebSocket ingest -> decode -> **remote detect** -> overlay -> canvas
/// (Architecture B: server-side inference, thin browser client). The same graph
/// as [`run_websocket_ortdetect_to_canvas`], but the detect element is the
/// **generic** `WsWireTransform`: it ships each decoded frame to a native
/// peer at `detect_url` over the g2g-core wire codec and emits the processed frame
/// it returns (with `AnalyticsMeta` boxes attached), which `AnalyticsOverlay`
/// draws. This is the distributed-graph primitive, not a bespoke shim: the browser
/// element knows nothing about detection, and the peer (a `RemoteWsSrc`-style wire
/// server running the real `OrtInference` -> `DetectionPostprocess` chain) runs
/// whatever subgraph it likes. Inference moved off the browser by swapping one
/// generic element. `detect_url` is the server's WebSocket (e.g. `ws://127.0.0.1:9602`).
/// `in_flight` is the transform's `in-flight` window, 1 when omitted.
/// `passphrase` is sent to a `wss://` peer that serves a certificate.
#[wasm_bindgen]
pub fn run_websocket_remotedetect_to_canvas(
    url: String,
    canvas_id: String,
    detect_url: String,
    in_flight: Option<u32>,
    passphrase: Option<String>,
) {
    use core::num::NonZeroU32;
    use g2g_plugins::wswiretransform::WsWireTransform;

    let mut det = WsWireTransform::new(detect_url);
    if let Some(frames) = in_flight {
        det = det.with_in_flight(NonZeroU32::new(frames).expect("in_flight is at least 1"));
    }
    if let Some(text) = passphrase {
        AsyncElement::set_property(&mut det, "passphrase", PropValue::Str(text))
            .expect("the passphrase has 10 to 79 characters");
    }
    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        let mut overlay = AnalyticsOverlay::new().with_thickness(3);
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        let transforms: Vec<&mut dyn DynAsyncElement> = vec![&mut dec, &mut det, &mut overlay];
        report(
            "ws->decode->remotedetect->overlay->canvas",
            run_linear_chain(&mut src, transforms, &mut sink, &clock, 4).await,
        );
    });
}

/// WebSocket ingest -> WebCodecs decode -> **wire-codec offload** to a native
/// subgraph (the distributed-graph primitive over WebSocket). Decodes the
/// H.264 access units from `url` in the browser, then ships each decoded RGBA
/// frame to a native `RemoteWsSrc` at `wire_url` via `WsWireSink`, which
/// serializes the whole `PipelinePacket` stream with the *same* g2g-core wire
/// codec a native `RemoteWsSink` uses. The graph
/// (`WebSocketSrc -> WebCodecsDecode -> WsWireSink`) cuts its edge right after
/// decode and runs whatever tail the server wires behind `RemoteWsSrc` (e.g.
/// `-> detect -> ...`), so this is the media-agnostic generalization of the
/// bespoke `WebRemoteDetect` shim: the browser no longer needs an element
/// that knows about detection, only the generic transport. `wire_url` is the
/// server's WebSocket (e.g. `ws://127.0.0.1:9601`). `passphrase` is sent to a
/// `wss://` server that serves a certificate.
#[wasm_bindgen]
pub fn run_websocket_decode_offload_to_wire(
    url: String,
    wire_url: String,
    passphrase: Option<String>,
) {
    use g2g_plugins::wswiresink::WsWireSink;

    let mut sink = WsWireSink::new(wire_url);
    if let Some(text) = passphrase {
        AsyncElement::set_property(&mut sink, "passphrase", PropValue::Str(text))
            .expect("the passphrase has 10 to 79 characters");
    }
    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        let clock = WasmClock::new();
        report(
            "ws->decode->wire-offload",
            run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
        );
    });
}

/// **Wire-codec ingest** from a native peer -> canvas (the receive direction of
/// the distributed-graph primitive). A browser can only dial out, so the native
/// side serves (`RemoteWsSink listen=true`) and `WsWireSrc` reads the stream it
/// pushes: the caps come off the wire, then the frames with their timing and
/// metadata, decoded already. `wire_url` is the serving peer's WebSocket (e.g.
/// `ws://127.0.0.1:9601`) and `canvas_id` an existing `<canvas>`. `passphrase`
/// is sent to a `wss://` peer that serves a certificate.
#[wasm_bindgen]
pub fn run_wire_ingest_to_canvas(wire_url: String, canvas_id: String, passphrase: Option<String>) {
    use g2g_plugins::wswiresrc::WsWireSrc;

    let mut src = WsWireSrc::new(wire_url);
    if let Some(text) = passphrase {
        src.set_property("passphrase", PropValue::Str(text))
            .expect("the passphrase has 10 to 79 characters");
    }
    spawn_local(async move {
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        report(
            "wire-ingest->canvas",
            run_simple_pipeline(&mut src, &mut sink, &clock, 8).await,
        );
    });
}

/// WebSocket ingest -> WebCodecs decode -> **WebGPU** canvas: the zero-copy path.
/// The decoder keeps each frame GPU-resident (`with_gpu_output`) and the sink imports
/// it as a `GPUExternalTexture` and renders it, with no CPU readback (the browser
/// analog of the native Vulkan Video -> wgpu wedge). `canvas_id` must be a `<canvas>`
/// with no prior 2D context (a canvas' context type is fixed on first acquisition).
#[wasm_bindgen]
pub fn run_websocket_to_webgpu_canvas(url: String, canvas_id: String) {
    use g2g_plugins::webgpucanvassink::WebGpuCanvasSink;

    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new().with_gpu_output();
        let mut sink = WebGpuCanvasSink::new(canvas_id);
        let clock = WasmClock::new();
        report(
            "ws->decode->webgpu",
            run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
        );
    });
}

/// Run a whole graph **inside a dedicated worker**, presenting to an
/// `OffscreenCanvas` the page transferred in. Same elements, same
/// single-threaded executor, one wasm instance per worker: the worker has no
/// `window` and no `document`, so the clock reads its globals off
/// `WorkerGlobalScope` and the sinks take the canvas object instead of an id.
/// No SharedArrayBuffer and no cross-origin isolation are involved.
///
/// `mode` is `"canvas"` (2D readback), `"detect"` (decode -> detect -> overlay
/// -> 2D canvas) or `"webgpu"` (zero-copy `GPUExternalTexture` present). A
/// transferred canvas belongs to the worker for good, so the page must reload
/// to run a different graph on it.
#[wasm_bindgen]
pub fn run_worker_graph(mode: String, url: String, canvas: web_sys::OffscreenCanvas) {
    use g2g_plugins::webgpucanvassink::WebGpuCanvasSink;

    spawn_local(async move {
        let clock = WasmClock::new();
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        match mode.as_str() {
            "webgpu" => {
                let mut gpu_dec = WebCodecsDecode::new().with_gpu_output();
                let mut sink = WebGpuCanvasSink::from_offscreen_canvas(canvas);
                report(
                    "worker ws->decode->webgpu",
                    run_source_transform_sink(&mut src, &mut gpu_dec, &mut sink, &clock, 8).await,
                );
            }
            "detect" => {
                let mut stages = overlay_stages(3);
                let mut sink = present_on_arrival(CanvasSink::from_offscreen_canvas(canvas));
                let transforms: Vec<&mut dyn DynAsyncElement> =
                    vec![&mut dec, &mut stages.detect, &mut stages.overlay];
                report(
                    "worker ws->decode->detect->overlay->canvas",
                    run_linear_chain(&mut src, transforms, &mut sink, &clock, 8).await,
                );
            }
            "canvas" => {
                let mut sink = present_on_arrival(CanvasSink::from_offscreen_canvas(canvas));
                report(
                    "worker ws->decode->canvas",
                    run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
                );
            }
            other => web_sys::console::error_1(&JsValue::from_str(&format!(
                "g2g: unknown worker mode {other:?}"
            ))),
        }
    });
}

/// Browser EGRESS: synthetic capture -> WebCodecs encode -> WebSocket send.
/// Generates an animated 320x240 RGBA test pattern, encodes it to H.264 Annex-B with
/// the browser `VideoEncoder`, and streams each access unit to `url` over a WebSocket
/// (`PatternSrc -> WebCodecsEncode -> WebSocketSink`). A native receiver can save the
/// bytes as a playable `.h264`. Runs 150 frames (~10 s at 15 fps) then closes.
#[wasm_bindgen]
pub fn run_pattern_encode_to_websocket(url: String) {
    use g2g_plugins::patternsrc::PatternSrc;
    use g2g_plugins::webcodecsencode::WebCodecsEncode;
    use g2g_plugins::websocketsink::WebSocketSink;

    spawn_local(async move {
        let mut src = PatternSrc::new(320, 240, 15, 150);
        let mut enc = WebCodecsEncode::new();
        let mut sink = WebSocketSink::new(url);
        let clock = WasmClock::new();
        report(
            "pattern->encode->ws",
            run_source_transform_sink(&mut src, &mut enc, &mut sink, &clock, 8).await,
        );
    });
}

/// WebSocket ingest -> WebCodecs decode -> **WebGPU inference**: the zero-copy
/// GPU-ML path. The decoder keeps each frame GPU-resident and `WebGpuCanvasSink`
/// (in `with_inference` mode) runs a per-pixel nearest-centroid classifier over it
/// with no CPU readback, presenting the class map. The browser analog of the native
/// GPU-ML pipeline (decode -> GPU compute -> result); a full CNN/ONNX head slots in
/// where the classifier WGSL is.
#[wasm_bindgen]
pub fn run_websocket_to_webgpu_inference(url: String, canvas_id: String) {
    use g2g_plugins::webgpucanvassink::WebGpuCanvasSink;

    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new().with_gpu_output();
        let mut sink = WebGpuCanvasSink::new(canvas_id).with_inference();
        let clock = WasmClock::new();
        report(
            "ws->decode->webgpu-infer",
            run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
        );
    });
}

/// WebSocket ingest -> WebCodecs decode -> **WebGPU CNN**: a real 2-layer
/// convolutional network (conv3x3 -> ReLU -> conv3x3) run over each decoded frame,
/// zero-copy from the GPU external texture, presenting its feature map. The browser
/// GPU-ML wedge with actual conv layers; trained weights / deeper nets slot into the
/// same shader.
#[wasm_bindgen]
pub fn run_websocket_to_webgpu_cnn(url: String, canvas_id: String) {
    use g2g_plugins::webgpucanvassink::WebGpuCanvasSink;

    spawn_local(async move {
        let mut src = WebSocketSrc::new(url, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new().with_gpu_output();
        let mut sink = WebGpuCanvasSink::new(canvas_id).with_cnn();
        let clock = WasmClock::new();
        report(
            "ws->decode->webgpu-cnn",
            run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
        );
    });
}

/// Browser EGRESS from a real camera: `getUserMedia` capture -> WebCodecs encode ->
/// WebSocket send. Opens a `width` x `height` webcam via `WebCameraSrc`, encodes to
/// H.264 Annex-B, and streams each access unit to `url`
/// (`WebCameraSrc -> WebCodecsEncode -> WebSocketSink`) so a native receiver can save
/// a playable `.h264`. Requires camera permission (a secure context + user grant, or
/// a fake device). Runs `frames` frames (0 = until the track ends) then closes.
#[wasm_bindgen]
pub fn run_camera_encode_to_websocket(url: String, width: u32, height: u32, frames: f64) {
    use g2g_plugins::webcamerasrc::WebCameraSrc;
    use g2g_plugins::webcodecsencode::WebCodecsEncode;
    use g2g_plugins::websocketsink::WebSocketSink;

    spawn_local(async move {
        let mut src = WebCameraSrc::new(width, height, frames as u64);
        let mut enc = WebCodecsEncode::new();
        let mut sink = WebSocketSink::new(url);
        let clock = WasmClock::new();
        report(
            "camera->encode->ws",
            run_source_transform_sink(&mut src, &mut enc, &mut sink, &clock, 8).await,
        );
    });
}

/// WebRTC data-channel ingest -> WebCodecs decode -> canvas. `channel` is an
/// already-open `RtcDataChannel` the application negotiated; same decode and
/// presentation path as [`run_websocket_to_canvas`].
#[wasm_bindgen]
pub fn run_datachannel_to_canvas(channel: web_sys::RtcDataChannel, canvas_id: String) {
    use g2g_plugins::webrtcsrc::WebRtcSrc;

    spawn_local(async move {
        let mut src = WebRtcSrc::new(channel, h264_ingest_caps());
        let mut dec = WebCodecsDecode::new();
        let mut sink = present_on_arrival(CanvasSink::new(canvas_id));
        let clock = WasmClock::new();
        report(
            "ws->decode->canvas",
            run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 8).await,
        );
    });
}
