// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// Headless validation for the send direction of the distributed-graph primitive.
//
// ws-fixture-server streams H.264 access units, the page runs
// `WebSocketSrc -> WebCodecsDecode -> WsWireSink`, and `wire-serve-server receive`
// runs `RemoteWsSrc -> FakeSink` until it has taken FRAMES decoded frames.
//
// Asserts: the native receiver reports every frame it waited for, and the page
// raised no error before that.
//
// Prereqs: `npm i playwright-core` here (or a `playwright` install), a full
// Chromium and models/bus_640.h264 (get-detection-assets.sh). Run from
// tools/wasm-demo:
//   node headless/run-wireoffload.mjs
// Env overrides: G2G_CHROME (chrome executable), G2G_WS_SERVER_BIN and
// G2G_WIRE_SERVER_BIN (prebuilt servers, else `cargo run`), G2G_HEADFUL=1.
// G2G_WIRE_PASSPHRASE runs the same check over wss: the receiver presents a
// throwaway openssl certificate and the browser sends the passphrase first.
import { createServer } from "node:http";
import { spawn, execFileSync } from "node:child_process";
import { readFile, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { existsSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join, extname, resolve } from "node:path";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, ".."); // tools/wasm-demo, served as the web root
const HTTP_PORT = 8192;
const WS_PORT = 8191;
const WIRE_PORT = 8190;
const FIXTURE = resolve(ROOT, "models/bus_640.h264");
const FIXTURE_FPS = "10";
/// Decoded frames the receiver waits for before it exits.
const FRAMES = 20;
const TIMEOUT_MS = 60000;
const PASSPHRASE = process.env.G2G_WIRE_PASSPHRASE;
const SCHEME = PASSPHRASE ? "wss" : "ws";

const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
  ".wasm": "application/wasm", ".json": "application/json", ".css": "text/css",
};

function log(...a) { console.log("[harness]", ...a); }
function fail(msg) { console.error("[harness] FAIL:", msg); shutdown(1); }

let http, wsProc, wireProc, browser;
function shutdown(code) {
  try { browser?.close(); } catch {}
  try { wsProc?.kill("SIGKILL"); } catch {}
  try { wireProc?.kill("SIGKILL"); } catch {}
  try { http?.close(); } catch {}
  process.exit(code);
}

// Static file server for tools/wasm-demo (pkg/, headless/).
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

async function credentials() {
  if (!PASSPHRASE) return [];
  const dir = await mkdtemp(join(tmpdir(), "g2g-wireoffload-"));
  const certificate = join(dir, "cert.pem");
  const key = join(dir, "key.pem");
  execFileSync("openssl", ["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
    "-nodes", "-keyout", key, "-out", certificate, "-days", "1", "-subj", "/CN=localhost",
    "-addext", "subjectAltName=IP:127.0.0.1"], { stdio: "ignore" });
  return [certificate, key, PASSPHRASE];
}

function startServer(name, envBin, manifest, args, readyText) {
  const bin = process.env[envBin];
  const [cmd, cmdArgs] = bin && existsSync(bin)
    ? [bin, args]
    : ["cargo", ["run", "--release", "--manifest-path", resolve(ROOT, manifest), "--", ...args]];
  log(`${name} server:`, cmd, cmdArgs.join(" "));
  const proc = spawn(cmd, cmdArgs, { stdio: ["ignore", "pipe", "pipe"] });
  proc.stdout.on("data", (d) => process.stdout.write(`[${name}] ` + d));
  proc.stderr.on("data", (d) => process.stderr.write(`[${name}] ` + d));
  // both servers bind before they accept, and the browser's connect does not retry
  const ready = new Promise((res) => {
    const seen = (d) => { if (d.toString().includes(readyText)) { proc.stdout.off("data", seen); setTimeout(res, 200); } };
    proc.stdout.on("data", seen);
    setTimeout(res, bin ? 1500 : 60000);
  });
  return { proc, ready };
}

async function main() {
  if (!existsSync(join(ROOT, "pkg/g2g_web.js"))) fail("pkg/g2g_web.js missing (run build.sh)");
  if (!existsSync(FIXTURE)) fail("models/bus_640.h264 missing (run get-detection-assets.sh)");
  await startHttp();
  const ws = startServer("ws", "G2G_WS_SERVER_BIN", "ws-fixture-server/Cargo.toml",
    [`127.0.0.1:${WS_PORT}`, FIXTURE, FIXTURE_FPS], "serving ws://");
  wsProc = ws.proc;
  const wire = startServer("wire", "G2G_WIRE_SERVER_BIN", "wire-serve-server/Cargo.toml",
    ["receive", `127.0.0.1:${WIRE_PORT}`, String(FRAMES), ...await credentials()],
    `receiving ${FRAMES} frames on ${SCHEME}://`);
  wireProc = wire.proc;
  let received = null;
  wireProc.stdout.on("data", (d) => {
    const m = d.toString().match(/received (\d+) frames/);
    if (m) received = Number(m[1]);
  });
  let wireExit = null;
  wireProc.on("exit", (code) => { wireExit = code; });
  await Promise.all([ws.ready, wire.ready]);

  const pw = process.env.G2G_PLAYWRIGHT
    ? await import(pathToFileURL(process.env.G2G_PLAYWRIGHT).href)
    : await import("playwright-core").catch(() => import("playwright"));
  const { chromium } = pw.default || pw;
  browser = await chromium.launch({
    headless: !process.env.G2G_HEADFUL,
    executablePath: process.env.G2G_CHROME || undefined,
    // the throwaway certificate has no root the browser trusts
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader",
      ...(PASSPHRASE ? ["--ignore-certificate-errors"] : [])],
  });
  const page = await browser.newPage();
  let pageError = null;
  page.on("console", (m) => {
    const t = m.text();
    if (t.startsWith("g2g[")) log("page:", t);
    if (t.includes("pipeline error") && received === null) pageError = t;
  });
  page.on("pageerror", (e) => { pageError = String(e); });

  const url = `http://127.0.0.1:${HTTP_PORT}/headless/wireoffload.html`
    + `?ws=${encodeURIComponent(`ws://127.0.0.1:${WS_PORT}`)}`
    + `&wire=${encodeURIComponent(`${SCHEME}://127.0.0.1:${WIRE_PORT}`)}`
    + (PASSPHRASE ? `&passphrase=${encodeURIComponent(PASSPHRASE)}` : "");
  log("navigating", url);
  await page.goto(url);

  const t0 = Date.now();
  while (Date.now() - t0 < TIMEOUT_MS) {
    if (pageError) fail("page error before the receiver finished: " + pageError);
    if (wireExit !== null) break;
    await page.waitForTimeout(200);
  }
  if (wireExit === null) fail("the receiver never finished");
  if (wireExit !== 0) fail(`the receiver exited with ${wireExit}`);
  if (received !== FRAMES) fail(`the receiver took ${received} of ${FRAMES} frames`);

  log(`PASS: ${received} decoded frames crossed from the browser over ${SCHEME}`);
  shutdown(0);
}

setTimeout(() => fail("overall timeout"), TIMEOUT_MS + 15000);
main().catch((e) => fail(String(e)));
