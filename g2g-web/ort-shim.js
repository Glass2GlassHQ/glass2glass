// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// ONNX Runtime Web shim for the g2g browser detection pipeline (Stage 2).
//
// Rust's `WebOrtDetect` element imports `ort_init` / `ort_run` from this module
// via wasm-bindgen. onnxruntime-web is loaded LAZILY from the CDN on the first
// `ort_init` (so merely loading the wasm module, which statically imports this
// file, costs nothing until detection actually starts). Single-threaded
// (`numThreads = 1`) so it needs NO SharedArrayBuffer / cross-origin-isolation
// (COOP/COEP) headers, matching the rest of the single-threaded g2g wasm
// pipeline. The g2g side owns preprocessing (RGBA -> NCHW f32) and postprocessing
// (YOLOv8 decode + NMS via g2g-ml's DetectionPostprocess); this shim owns only
// the ONNX session and `session.run`.
const ORT_VER = '1.31.1';
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
// the runtime ort.webgpu.min.mjs loads, fetched here so its download reports progress
const ORT_RUNTIME_WASM = 'ort-wasm-simd-threaded.asyncify.wasm';

let ort = null;
let session = null;
let session_model_url = null;
let session_ready = null;

// pages draw a loading bar from these
function report_progress(detail) {
  globalThis.dispatchEvent(new CustomEvent('g2g-progress', { detail }));
}

// content-length is the compressed size when the server compresses, while the
// body stream yields decompressed bytes
async function fetch_with_progress(url, stage) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const total = response.headers.get('content-encoding')
    ? 0
    : Number(response.headers.get('content-length') ?? 0);
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    report_progress({ stage, loaded, total });
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

// chrome hands out its software webgpu adapter (swiftshader) when no gpu is usable,
// and yolov8n on it is far slower than the wasm cpu backend
async function execution_providers() {
  const adapter = navigator.gpu && await navigator.gpu.requestAdapter();
  return adapter && !adapter.info.isFallbackAdapter ? ['webgpu', 'wasm'] : ['wasm'];
}

async function create_session(model_url) {
  ort = await import(ORT_BASE + 'ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths = ORT_BASE; // fetch the runtime's js glue from the CDN too
  ort.env.wasm.numThreads = 1;       // no SAB -> no cross-origin isolation
  const [runtime, model] = await Promise.all([
    fetch_with_progress(ORT_BASE + ORT_RUNTIME_WASM, 'runtime'),
    fetch_with_progress(model_url, 'model'),
  ]);
  ort.env.wasm.wasmBinary = runtime;
  const providers = await execution_providers();
  report_progress({ stage: 'session', providers });
  session = await ort.InferenceSession.create(model, { executionProviders: providers });
  report_progress({ stage: 'ready', providers });
  console.log('g2g[ort]: session ready on [' + providers + '] in=[' + session.inputNames + '] out=[' + session.outputNames + ']');
}

// Load onnxruntime-web and create the inference session for `model_url`, once:
// the page starts this early and the detector element awaits the same load.
export function ort_init(model_url) {
  if (session_ready && session_model_url !== model_url) {
    return Promise.reject(new Error(`a session for ${session_model_url} already exists`));
  }
  if (!session_ready) {
    session_model_url = model_url;
    session_ready = create_session(model_url);
  }
  return session_ready;
}

// Run one inference over an NCHW f32 input, returning the first output's flat
// data (Float32Array) and its dims (so g2g configures the decoder from the real
// output shape). `data` arrives from Rust as a Float32Array (a Vec<f32> copy).
export async function ort_run(data, n, c, h, w) {
  if (!session) throw new Error('ort_run before ort_init');
  const input = new ort.Tensor('float32', data, [n, c, h, w]);
  const feeds = {};
  feeds[session.inputNames[0]] = input;
  const results = await session.run(feeds);
  const out = results[session.outputNames[0]];
  return { data: out.data, dims: out.dims };
}
