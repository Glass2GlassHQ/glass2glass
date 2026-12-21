// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// Drives the project site's browser demo (docs/demo) in a full Chromium: the
// clip source, then the camera source on Chrome's fake camera. Each must load
// the YOLOv8n model, log detections for several frames, draw opaque video to
// the canvas and report no pipeline error.
//
// Needs docs/demo/pkg (build.sh, then copy pkg there) and network access for
// the model and onnxruntime-web. Run from tools/wasm-demo:
//   node headless/run-pages-demo.mjs
// Env: G2G_CHROME (chrome executable), G2G_PLAYWRIGHT (out-of-tree playwright).
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join, extname, resolve } from "node:path";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "../../../docs");
const HTTP_PORT = 8197;
const NEED_FRAMES = 5;
const TIMEOUT_MS = 120000;
const MIME = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".mp4": "video/mp4" };

function log(...a) { console.log("[harness]", ...a); }

let http, browser;
function shutdown(code) {
  try { browser?.close(); } catch {}
  try { http?.close(); } catch {}
  process.exit(code);
}
function fail(msg) { console.error("[harness] FAIL:", msg); shutdown(1); }

function startHttp() {
  return new Promise((res) => {
    http = createServer(async (req, resp) => {
      const path = decodeURIComponent(req.url.split("?")[0]);
      const file = join(ROOT, path.endsWith("/") ? path + "index.html" : path);
      if (!file.startsWith(ROOT)) { resp.writeHead(403).end(); return; }
      try {
        const body = await readFile(file);
        resp.writeHead(200, { "content-type": MIME[extname(file)] || "application/octet-stream" });
        resp.end(body);
      } catch { resp.writeHead(404).end(); }
    }).listen(HTTP_PORT, "127.0.0.1", () => res());
  });
}

async function runSource(button) {
  const page = await browser.newPage();
  let frames = 0, pipelineError = null;
  page.on("console", (m) => {
    const t = m.text();
    if (/frame \d+ -> \d+ detections/.test(t)) frames += 1;
    else if (t.startsWith("g2g[")) log(button, "page:", t);
    if (t.includes("pipeline error")) pipelineError = t;
  });
  page.on("pageerror", (e) => { pipelineError = String(e); });
  await page.goto(`http://127.0.0.1:${HTTP_PORT}/demo/`);
  await page.click(`#${button}`);

  const t0 = Date.now();
  while (frames < NEED_FRAMES && Date.now() - t0 < TIMEOUT_MS) {
    if (pipelineError) fail(`${button}: ${pipelineError}`);
    await page.waitForTimeout(500);
  }
  if (frames < NEED_FRAMES) fail(`${button}: only ${frames}/${NEED_FRAMES} frames reached the detector`);

  const canvas = await page.evaluate(() => {
    const c = document.getElementById("video");
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    let opaque = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] === 255) opaque += 1;
    return { width: c.width, height: c.height, opaque, pixels: d.length / 4 };
  });
  if (canvas.opaque !== canvas.pixels) fail(`${button}: canvas not fully drawn ${JSON.stringify(canvas)}`);
  log(`${button}: ${frames} frames with detections, ${canvas.width}x${canvas.height} canvas drawn`);

  // Stop must end the pipeline, which is also what releases the camera
  await page.click("#stop");
  await page.waitForFunction(() => document.getElementById("status").textContent === "Stopped.", null, { timeout: 10000 })
    .catch(() => fail(`${button}: Stop did not end the pipeline`));
  log(`${button}: stopped`);
  await page.close();
}

async function main() {
  if (!existsSync(join(ROOT, "demo/pkg/g2g_web.js"))) fail("docs/demo/pkg missing (run build.sh and copy pkg)");
  await startHttp();
  const pw = process.env.G2G_PLAYWRIGHT
    ? await import(pathToFileURL(process.env.G2G_PLAYWRIGHT).href)
    : await import("playwright");
  const { chromium } = pw.default || pw;
  browser = await chromium.launch({
    executablePath: process.env.G2G_CHROME || undefined,
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
  });
  await runSource("clip");
  await runSource("camera");
  log("PASS");
  shutdown(0);
}

main().catch((e) => fail(String(e)));
