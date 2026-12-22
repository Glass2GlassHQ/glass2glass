#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Check mp4mux key rotation against Chromium's ClearKey CDM, for cenc and cbcs.
#
# mp4mux encrypts a 4 s clip with two keys and 2 s crypto periods. The tenc key
# id is zero, so only each fragment's seig sample group names the key. Headless
# Chromium plays each file through MSE and EME three times:
#
#   both keys                must play to the end and decode all 100 frames
#   first key only           must stop on waitingforkey before the 2 s switch
#   first key for both ids   must fail to decode the frame at the switch
#
# G2G_LAUNCH names a g2g-launch built with --features std,mp4-cenc.
# CHROMIUM names the browser (tested with Chromium 159).
set -euo pipefail

launch="${G2G_LAUNCH:-$(cd "$(dirname "$0")/.." && pwd)/target/debug/g2g-launch}"
chromium="${CHROMIUM:-chromium-browser}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

kid1=102132435465768798a9bacbdcedfe0f
key1=00112233445566778899aabbccddeeff
kid2=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
key2=5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a

ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=320x240:rate=25 -t 4 \
    -c:v libx264 -g 25 -pix_fmt yuv420p clear.mp4
for scheme in cenc cbcs; do
    "$launch" "filesrc location=clear.mp4 ! qtdemux name=d d.video_0 ! h264parse !" \
        "mp4mux cmaf=true fragment-duration=2000 crypto-period-duration=2000" \
        "encryption-scheme=$scheme encryption-keys=$kid1:$key1,$kid2:$key2 !" \
        "filesink location=$scheme.mp4" >/dev/null
done

cat >check.html <<EOF
<!doctype html><body><script>
const keys = [['$kid1', '$key1'], ['$kid2', '$key2']];
EOF
cat >>check.html <<'EOF'
const frameCount = 100, cryptoPeriod = 2, frameDuration = 0.04;
const cases = [
  {name: 'both keys', keys: [[0, 0], [1, 1]], outcome: 'ended'},
  {name: 'first key only', keys: [[0, 0]], outcome: 'waitingforkey'},
  {name: 'first key for both ids', keys: [[0, 0], [1, 0]], outcome: 'error'},
];
const post = (path, body) => fetch(path, {method: 'POST', body});
const base64url = (hex) => btoa(String.fromCharCode(...hex.match(/../g).map(h => parseInt(h, 16))))
  .replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const event = (target, name) => new Promise(resolve => target.addEventListener(name, () => resolve(name), {once: true}));
const timeout = (ms) => new Promise(resolve => setTimeout(() => resolve('timeout'), ms));

async function play(file, keyPairs) {
  const video = document.createElement('video');
  video.muted = true;
  const access = await navigator.requestMediaKeySystemAccess('org.w3.clearkey', [{
    initDataTypes: ['keyids'], videoCapabilities: [{contentType: 'video/mp4; codecs="avc1.64000d"'}]}]);
  const mediaKeys = await access.createMediaKeys();
  await video.setMediaKeys(mediaKeys);
  const session = mediaKeys.createSession();
  const licensed = event(session, 'message').then(() => session.update(new TextEncoder().encode(JSON.stringify({
    keys: keyPairs.map(([kid, key]) => ({kty: 'oct', kid: base64url(keys[kid][0]), k: base64url(keys[key][1])}))}))));
  await session.generateRequest('keyids', new TextEncoder().encode(JSON.stringify({kids: keys.map(k => base64url(k[0]))})));
  await licensed;

  const mediaSource = new MediaSource();
  video.src = URL.createObjectURL(mediaSource);
  await event(mediaSource, 'sourceopen');
  const buffer = mediaSource.addSourceBuffer('video/mp4; codecs="avc1.64000d"');
  buffer.appendBuffer(await (await fetch(file)).arrayBuffer());
  await event(buffer, 'updateend');
  mediaSource.endOfStream();
  const start = buffer.buffered.start(0);
  const outcome = Promise.race(['ended', 'waitingforkey', 'error'].map(name => event(video, name)).concat(timeout(15000)));
  video.play().catch(() => {});
  const result = {outcome: await outcome, time: video.currentTime - start,
    frames: video.getVideoPlaybackQuality().totalVideoFrames, error: video.error && video.error.message};
  video.pause();
  return result;
}

(async () => {
  let pass = true;
  for (const file of ['cenc.mp4', 'cbcs.mp4']) {
    for (const check of cases) {
      const result = await play(file, check.keys);
      const stoppedInFirstPeriod = result.time > cryptoPeriod / 2 && result.time < cryptoPeriod + frameDuration;
      const ok = result.outcome == check.outcome &&
        (check.outcome == 'ended' ? result.frames == frameCount && !result.error : stoppedInFirstPeriod);
      pass = pass && ok;
      await post('/line', `${ok ? 'ok  ' : 'FAIL'} ${file} ${check.name}: ${result.outcome} at ` +
        `${result.time.toFixed(2)} s, ${result.frames} frames decoded${result.error ? ', ' + result.error : ''}`);
    }
  }
  await post('/done', pass ? 'pass' : 'fail');
})().catch(e => post('/done', 'fail: ' + e));
</script></body>
EOF

timeout 120 python3 -I -c '
import functools, http.server, sys
class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        self.send_response(204)
        self.end_headers()
        print(body, flush=True)
        if self.path == "/done":
            sys.exit(0 if body == "pass" else 1)
handler = functools.partial(Handler, directory=sys.argv[2])
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), handler).serve_forever()
' 8931 "$work" &
server=$!
"$chromium" --headless=new --no-first-run --user-data-dir="$work/profile" \
    --autoplay-policy=no-user-gesture-required "http://127.0.0.1:8931/check.html" >/dev/null 2>&1 &
browser=$!
status=0
wait "$server" || status=$?
kill "$browser"
wait "$browser" 2>/dev/null || true
exit "$status"
