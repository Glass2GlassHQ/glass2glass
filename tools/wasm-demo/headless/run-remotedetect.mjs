// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// Headless validation for the browser remote transform (M2670).
//
// Drives WebSocketSrc -> WebCodecsDecode -> WsWireTransform -> AnalyticsOverlay
// -> CanvasSink in a WebCodecs-capable Chromium. ws-fixture-server streams the
// bus clip, and detect-server runs native YOLOv8n on each frame the browser
// offloads and returns it with the detections attached. Each run uses one
// `in-flight` window from IN_FLIGHT_WINDOWS.
//
// Asserts per window: the chain finishes without a pipeline error, at least
// NEED_FRAMES frames reach the canvas, every frame the server logs has a
// detection, and the overlay drew the person box (class 0, red). Across
// windows, a wider window spends less time per process call than in-flight 1,
// because it stops waiting out each round trip.
//
// Prereqs: `npm install` here, `./build.sh`, `models/yolov8n.onnx` and
// `models/bus_640.h264` from get-detection-assets.sh, and a full Chromium
// (headless_shell has no WebCodecs). Run from tools/wasm-demo:
//   G2G_CHROME=/usr/bin/chromium-browser node headless/run-remotedetect.mjs
// Env overrides: G2G_WS_SERVER_BIN and G2G_DETECT_SERVER_BIN (prebuilt servers,
// else `cargo run`), G2G_HEADFUL=1.
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join, extname, resolve } from "node:path";
import { chromium } from "playwright-core";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "..");
const HTTP_PORT = 8195;
const WS_PORT = 8194;
const DETECT_PORT = 8193;
const FIXTURE = resolve(ROOT, "models/bus_640.h264");
const MODEL = resolve(ROOT, "models/yolov8n.onnx");
const FIXTURE_FPS = "10";
const IN_FLIGHT_WINDOWS = [1, 4];
// the fixture server loops forever, so stopping it after this long ends the source
const FEED_MS = 3000;
const NEED_FRAMES = 10;
const RUN_TIMEOUT_MS = 60000;
// AnalyticsOverlay's class 0 colour
const PERSON_RED = [0xff, 0x3b, 0x30];

const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
  ".wasm": "application/wasm", ".json": "application/json", ".css": "text/css",
};

function log(...a) { console.log("[harness]", ...a); }
function fail(msg) { console.error("[harness] FAIL:", msg); shutdown(1); }

let http, wsProc, detectProc, browser;
function shutdown(code) {
  try { browser?.close(); } catch {}
  try { wsProc?.kill("SIGKILL"); } catch {}
  try { detectProc?.kill("SIGKILL"); } catch {}
  try { http?.close(); } catch {}
  process.exit(code);
}

function startHttp() {
  return new Promise((res) => {
    http = createServer(async (req, resp) => {
      const path = decodeURIComponent(req.url.split("?")[0]);
      const file = join(ROOT, path === "/" ? "/index.html" : path);
      if (!file.startsWith(ROOT)) { resp.writeHead(403).end(); return; }
      try {
        const body = await readFile(file);
        resp.writeHead(200, { "content-type": MIME[extname(file)] || "application/octet-stream" });
        resp.end(body);
      } catch { resp.writeHead(404).end("not found"); }
    }).listen(HTTP_PORT, "127.0.0.1", () => res());
  });
}

function startServer(name, envBin, manifest, args, readyText, onLine) {
  const bin = process.env[envBin];
  const [cmd, cmdArgs] = bin && existsSync(bin)
    ? [bin, args]
    : ["cargo", ["run", "--release", "--manifest-path", resolve(ROOT, manifest), "--", ...args]];
  log(`${name}:`, cmd, cmdArgs.join(" "));
  const proc = spawn(cmd, cmdArgs, { stdio: ["ignore", "pipe", "pipe"] });
  proc.stderr.on("data", (d) => process.stderr.write(`[${name}] ` + d));
  return new Promise((res) => {
    proc.stdout.on("data", (d) => {
      for (const line of d.toString().split("\n").filter(Boolean)) {
        onLine?.(line);
        if (line.includes(readyText)) res(proc);
      }
    });
  });
}

// detect-server logs a sample of frames, not every one
const answered = [];
function detectLine(line) {
  const m = line.match(/frame \d+: \d+x\d+ -> (\d+) detections/);
  if (m) answered.push(Number(m[1]));
  else log("detect:", line);
}

async function runWindow(inFlight) {
  answered.length = 0;
  wsProc = await startServer("ws", "G2G_WS_SERVER_BIN", "ws-fixture-server/Cargo.toml",
    [`127.0.0.1:${WS_PORT}`, FIXTURE, FIXTURE_FPS], "serving ws://");
  const page = await browser.newPage();
  let finishedOk = null, pipelineError = null;
  page.on("console", (m) => {
    const t = m.text();
    if (t.startsWith("g2g[") && !t.includes("finished ok")) log("page:", t);
    if (t.includes("finished ok")) finishedOk = t;
    if (t.includes("pipeline error")) pipelineError = t;
  });
  page.on("pageerror", (e) => { pipelineError = String(e); });
  const url = `http://127.0.0.1:${HTTP_PORT}/headless/remotedetect.html`
    + `?ws=${encodeURIComponent(`ws://127.0.0.1:${WS_PORT}`)}`
    + `&detect=${encodeURIComponent(`ws://127.0.0.1:${DETECT_PORT}`)}`
    + `&in_flight=${inFlight}`;
  await page.goto(url);
  if (!(await page.evaluate(() => typeof VideoDecoder !== "undefined"))) {
    fail("browser lacks WebCodecs (use a full Chromium, not headless_shell)");
  }
  const started = Date.now();
  setTimeout(() => { wsProc.kill("SIGKILL"); log("stopped the fixture feed"); }, FEED_MS);
  while (!finishedOk) {
    if (pipelineError) fail(`in-flight ${inFlight}: pipeline error: ${pipelineError}`);
    if (Date.now() - started > RUN_TIMEOUT_MS) {
      fail(`in-flight ${inFlight}: chain did not finish, ${answered.length} frames answered`);
    }
    await page.waitForTimeout(200);
  }
  const consumed = Number(finishedOk.match(/frames_consumed: (\d+)/)[1]);
  const processMeanNs = Number(
    finishedOk.match(/name: "RemoteTransform0", proc: LatencySnapshot \{ count: \d+, mean_ns: (\d+)/)[1]);
  if (consumed < NEED_FRAMES) fail(`in-flight ${inFlight}: only ${consumed}/${NEED_FRAMES} frames reached the canvas`);
  if (answered.length === 0 || answered.some((count) => count === 0)) {
    fail(`in-flight ${inFlight}: logged frames without detections: ${JSON.stringify(answered)}`);
  }
  const red = await page.evaluate(([r, g, b]) => {
    const c = document.getElementById("view");
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    for (let i = 0; i < d.length; i += 4) if (d[i] === r && d[i + 1] === g && d[i + 2] === b) return true;
    return false;
  }, PERSON_RED);
  if (!red) fail(`in-flight ${inFlight}: the overlay drew no person box`);
  log(`in-flight ${inFlight}: PASS, ${consumed} frames, ${(processMeanNs / 1e6).toFixed(1)} ms per process call, logged detections ${JSON.stringify(answered)}`);
  await page.close();
  return processMeanNs;
}

async function main() {
  if (!existsSync(join(ROOT, "pkg/g2g_web.js"))) fail("pkg/g2g_web.js missing (run build.sh)");
  if (!existsSync(FIXTURE) || !existsSync(MODEL)) fail("models missing (run get-detection-assets.sh)");
  await startHttp();
  detectProc = await startServer("detect", "G2G_DETECT_SERVER_BIN", "detect-server/Cargo.toml",
    [`127.0.0.1:${DETECT_PORT}`, MODEL], "serving ws://", detectLine);
  browser = await chromium.launch({
    headless: !process.env.G2G_HEADFUL,
    executablePath: process.env.G2G_CHROME || undefined,
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  const processMeans = [];
  for (const inFlight of IN_FLIGHT_WINDOWS) processMeans.push(await runWindow(inFlight));
  if (!processMeans.slice(1).every((mean) => mean < processMeans[0])) {
    fail(`a wider window did not shorten the process call: ${JSON.stringify(processMeans)} ns`);
  }
  log("PASS");
  shutdown(0);
}

setTimeout(() => fail("overall timeout"), RUN_TIMEOUT_MS * IN_FLIGHT_WINDOWS.length + 30000);
main().catch((e) => fail(String(e)));
