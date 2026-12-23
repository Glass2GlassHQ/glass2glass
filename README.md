# glass2glass (`g2g`)

[![CI](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml/badge.svg)](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml)

glass2glass is a Rust framework for low-latency multimedia pipelines on
Windows, Linux, macOS, WebAssembly (WASM), bare-metal microcontrollers, and
RTOS targets. Build typed, async pipelines in Rust, through the CLI, or with the
[Python, C, C++, C#, Kotlin, and Swift bindings](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/getting-started.md#other-languages).

[Run a pipeline in your browser](https://glass2glasshq.github.io/glass2glass/demo/):
YOLOv8 object detection on a video clip or your camera, compiled to WebAssembly.

## Quick start

Get `g2g-launch` and `g2g-inspect` from the
[release binaries](https://github.com/Glass2GlassHQ/glass2glass/releases/latest) or follow the
[Cargo and Rust quick start](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/getting-started.md#quick-start).
Run these examples in a directory with a short `clip.mp4` containing H.264
video and AAC audio. For the camera example, substitute your H.264 RTSP URL.

**Play the clip with audio**

```sh
g2g-launch 'playbin uri=file://clip.mp4'
```

**Extract audio to WAV for editing**

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux stream=aac ! aacparse
  ! ffmpegaudiodec ! audioconvert ! wavenc ! filesink location=audio.wav'
```

**Export 320×180 PNG thumbnails at 1 fps**

```sh
g2g-launch 'filesrc location=clip.mp4 ! decodebin ! videorate drop-only=true
  ! video/x-raw,framerate=1/1 ! videoconvertscale ! video/x-raw,width=320,height=180
  ! pngenc ! multifilesink location=thumb-%03d.png'
```

**Convert an AVIF photo to PNG and back**

```sh
g2g-launch 'filesrc location=photo.avif ! decodebin ! videoconvert ! pngenc ! filesink location=photo.png'
g2g-launch 'filesrc location=photo.png ! decodebin ! videoconvert ! av1enc ! heifmux ! filesink location=photo.avif'
```

**Record 120 frames from an RTSP camera to MP4**

```sh
g2g-launch 'rtspsrc location=rtsp://camera.example/stream num-buffers=120
  ! h264parse ! mp4mux ! filesink location=camera.mp4'
```

**Transcode both tracks to a 360p WebM preview**

```sh
g2g-launch 'uridecodebin uri=file://clip.mp4 name=d
  d.video_0 ! videoconvertscale ! video/x-raw,width=640,height=360
    ! vpxenc codec=vp9 ! m.video_0
  d.audio_0 ! audioresample ! audioconvert ! audio/x-raw,format=S16LE,rate=48000,channels=2
    ! opusenc ! m.audio_0
  webmmux name=m ! filesink location=preview.webm'
```

**Package both tracks as HLS for HTTP hosting**

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux name=d
  d.video_0 ! h264parse config-interval=-1 ! m.video_0
  d.audio_0 ! aacparse ! m.audio_0
  mpegtsmux name=m ! hlssink target-duration=2 playlist-length=0 max-files=0
    location=segment-%05d.ts playlist-location=clip.m3u8'
```

For low-latency HLS, feed `hlssink` from `mp4mux cmaf=true chunk-duration=400` and set `part-target=500 http-port=8080`: each chunk becomes a part, and the built-in server holds blocking playlist reloads.

**Package HLS with alternate audio and subtitles**

`hlsmultivariantsink` writes a multivariant playlist over one media playlist per input. Each CMAF track gets its own `mp4mux cmaf=true`, and subtitle cues go in as text and come out as WebVTT segments. The `sinkN-*` properties make input N a variant or a rendition. A variant can also be MPEG-TS from `mpegtsmux` (with `h264parse config-interval=-1`, so every segment carries the SPS), and `sinkN-i-frame-uri` adds an I-frame playlist for trick play.

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux name=d
  d.video_0 ! h264parse ! mp4mux cmaf=true fragment-duration=2000 ! h.
  d.audio_0 ! aacparse ! mp4mux cmaf=true ! h.
  filesrc location=clip.srt ! subparse ! h.
  hlsmultivariantsink name=h multivariant-playlist-location=out/clip.m3u8 target-duration=4
    sink0-audio-group=aud sink0-subtitles-group=subs
    sink1-rendition=audio sink1-group-id=aud sink1-name=English sink1-default=true
    sink2-rendition=subtitles sink2-group-id=subs sink2-name=English'
```

**Package both tracks as DASH**

`dashsink` takes one CMAF track per input, so each track gets its own `mp4mux cmaf=true`. Encodes of one codec with keyframes at the same positions share an AdaptationSet, so a player switches between them. `profile=on-demand` writes one indexed file per track instead of a file per segment.

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux name=d
  d.video_0 ! h264parse ! mp4mux cmaf=true fragment-duration=2000 ! s.
  d.audio_0 ! aacparse ! mp4mux cmaf=true ! s.
  dashsink name=s mpd-root-path=out target-duration=4'
```

For `.ts` segments, put `mpegtsmux` in place of each `mp4mux` and its properties, and set `config-interval=-1` on `h264parse` so every segment has the SPS and PPS.

**Low-latency DASH**

The build needs the `http-server` feature. `low-latency=true` serves each segment over HTTP while it is being written, one chunk at a time. The video needs a keyframe every `target-duration` seconds.

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux ! h264parse ! clocksync
  ! mp4mux cmaf=true fragment-duration=1000 chunk-duration=200
  ! dashsink mpd-root-path=out dynamic=true low-latency=true target-duration=1
    minimum-update-period=1000 suggested-presentation-delay=1000 http-port=8080'
```

`dashsrc location=http://localhost:8080/dash.mpd low-latency=true` plays it, and ffmpeg and GPAC read it too. The player's clock must match the server's, or set `utc-timing-url`. With `target-latency=1500` too, the MPD states the latency players aim for, as the DASH-IF low-latency profile asks. A keyframe that comes late starts a new Period. `dashsrc keep-target-latency=true` plays slightly faster or slower until it is at that latency, and its audio needs a `scaletempo` after the decoder. `decodebin` adds that one itself. `playbin` does all this for an MPD that states a target latency, and `uridecodebin` with `keep-target-latency=true`.

**Broadcast DASH over ROUTE (ATSC 3.0)**

The build needs the `route` feature. `dashsink route-address=<group> route-port=<port>` also sends its files as a ROUTE session, which GPAC receives with `gpac -i route://239.255.1.1:6000`. `routesrc address=<group> port=<port>` receives a session from g2g or GPAC's `routeout` and streams one representation to `fmp4demux`. With `name=r`, its pads `r.video_0` and `r.audio_0` play video and audio together. `route-protocol=dvb-mabr` on `dashsink` and `protocol=dvb-mabr` on `routesrc` use DVB-MABR instead, where `routesrc unicast-repair-hosts=<host>` fetches lost bytes over HTTP.

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux ! h264parse ! clocksync
  ! mp4mux cmaf=true fragment-duration=1000
  ! dashsink mpd-root-path=out dynamic=true target-duration=1 route-address=239.255.1.1 route-port=6000'
```

**Encrypt an MP4 with Common Encryption**

The build needs the `mp4-cenc` feature. This encrypts both tracks under one key.
`mp4mux sink1-encryption-kid=<kid> sink1-encryption-key=<key>` gives the second
input a different key. The section [Streaming and DRM](#streaming-and-drm) covers
Widevine, PlayReady, FairPlay and key servers.

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux name=d
  d.video_0 ! h264parse ! m.video_0
  d.audio_0 ! aacparse ! m.audio_0
  mp4mux name=m encryption-scheme=cbcs encryption-key=<32 hex digits> encryption-kid=<32 hex digits>
  ! filesink location=clip-cbcs.mp4'
```

Players decrypt the file with the same key, for example
`ffmpeg -decryption_key <key> -i clip-cbcs.mp4`, or in g2g:

```sh
g2g-launch 'playbin uri=file://clip-cbcs.mp4 decryption-key=<32 hex digits>'
```

For HLS SAMPLE-AES over MPEG-TS, build with the `sample-aes` feature and give `mpegtsmux` the key and IV. Pass `hlssink` the same IV, since the IV goes in the playlist and not in the segments. `hlssrc ! tsdemux` plays the result with the playlist's key, and `tsdemux decryption-key=<key> decryption-iv=<iv>` decrypts a file.

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux name=d
  d.video_0 ! h264parse config-interval=-1 ! m.video_0
  d.audio_0 ! aacparse ! m.audio_0
  mpegtsmux name=m encryption-key=<32 hex digits> encryption-iv=<32 hex digits>
  ! hlssink location=segment-%05d.ts playlist-location=clip.m3u8 key-uri=key.bin encryption-iv=<32 hex digits>'
```

**Store HEVC tiles as separate tracks**

`h265tilesplit` gives the tile base on its first pad and one stream per tile after it, in raster order, so link one branch per tile. `mp4mux` writes them as an `hvc2` base track and `hvt1` tile tracks, which GPAC decodes with `gpac -i tiles.mp4 tileagg @ ffdec @ -o tiles.yuv`. The stream has to be encoded with tiles, for example with kvazaar's `tiles=2x2,slices=tiles,mv-constraint=frametilemargin`.

```sh
g2g-launch 'filesrc location=tiled.hevc ! h265parse ! h265tilesplit name=s
  s.src_0 ! m.  s.src_1 ! m.  s.src_2 ! m.  s.src_3 ! m.  s.src_4 ! m.
  mp4mux name=m ! filesink location=tiles.mp4'
```

`qtdemux` rebuilds the picture from such a file. `tile-drop` leaves tiles out of it, and they decode as grey:

```sh
g2g-launch 'filesrc location=tiles.mp4 ! qtdemux tile-drop=0,3 ! h265parse ! decodebin ! autovideosink'
```

To stream the tiles over DASH, link the same `mp4mux` to `dashsink` instead. Each track gets its own segments and AdaptationSet, with the tile positions in the MPD, so a player can fetch only the tiles it shows.

```sh
g2g-launch 'filesrc location=tiled.hevc ! h265parse ! h265tilesplit name=s
  s.src_0 ! m.  s.src_1 ! m.  s.src_2 ! m.  s.src_3 ! m.  s.src_4 ! m.
  mp4mux name=m ! dashsink mpd-root-path=out target-duration=2'
```

`dashsrc` plays that MPD. `visible-region` is the part of the picture you show, as x, y, width and height, and only the tiles it touches are downloaded at full quality. The others come at their lowest quality, or grey if the MPD has one quality or you set `skip-hidden-tiles=true`. `tile-mode` picks the tiles that get the bandwidth first, such as `center` or `rows`.

```sh
g2g-launch 'dashsrc location=https://example.com/out/dash.mpd visible-region=0,0,960,540
  ! decodebin ! autovideosink'
```

### Detect objects with ONNX Runtime

Run from a checkout with `clip.mp4` and a YOLOv8 or YOLO11 detection export
named `detector.onnx`. Use a static float32 input of `[1, 3, 640, 640]` and
raw detection outputs. The build needs
[FFmpeg development libraries](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/build.md#system-dependencies).

```sh
cargo run --release -p g2g-ml --example ml_launch \
  --features ml-launch,ort,g2g-plugins/ffmpeg,g2g-plugins/analytics-json -- \
  'filesrc location=clip.mp4 ! decodebin ! videoconvertscale
    ! video/x-raw,format=RGBA,width=640,height=640
    ! ortinfer model=detector.onnx execution-provider=cpu attach-tensor=true
    ! detectionpostprocess conf-threshold=0.3
    ! metasink location=detections.jsonl'
```

`detections.jsonl` contains one record per frame with its timestamp, bounding
boxes in 640×640 image coordinates, class IDs, and confidence scores.

On Windows, `execution-provider=dml` runs the model on DirectML. On Windows 11
24H2 the `winml` feature loads ONNX Runtime from Windows ML, which downloads a
vendor execution provider on first use: `nvtensorrtrtx` on NVIDIA RTX GPUs,
`openvino` on Intel, `amdgpu` and `vitisai` on AMD, `qnn` on Qualcomm, and
`webgpu` on any GPU. The experimental `winmlcg` (Windows ML's compute graph
provider) ships in the Windows ML 2.9.42-experimental package. With `ort-winml-wgpu`,
`d3d12h264dec ! wgpupreprocess gpu-output=true ! ortinfer tensor-input=true execution-provider=nvtensorrtrtx`
keeps each frame on the GPU from decode through inference. The Windows ML DLLs
go next to the executable, as the
[validation recipe](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/validation.md#ml-inference)
shows.

### Read text with CRAFT and PP-OCR

`tools/ocr-fixture.sh` fetches a CRAFT text detector and the PP-OCRv5 English
recogniser into `g2g-ml/tests/fixtures/ocr`. The detector finds each word,
`videotensorpreproc` crops every word box into one batch, and the recogniser
reads them all in one run. Each string is attached to the box it came from, and
the overlay writes it above that box.

```sh
cd g2g-ml/tests/fixtures/ocr
cargo run --release -p g2g-ml --example ml_launch \
  --features ml-launch,ort,g2g-plugins/png -- \
  'filesrc location=sign.png ! pngdec ! videoconvert ! video/x-raw,format=RGBA
    ! videotensorpreproc width=640 height=352 mean="0.485,0.456,0.406"
        std="0.229,0.224,0.225" tensor-name=craft-input
    ! orttensorinfer model=craft.onnx input-tensor=craft-input tensor-name=craft
    ! crafttensordec tensor-name=craft.0
    ! videotensorpreproc label=0 width=320 height=48 keep-aspect=true
        mean=0.5 std=0.5 tensor-name=crops
    ! orttensorinfer model=rec.onnx input-tensor=crops tensor-name=ctc
    ! ctctexttensordec dictionary-file=dict.txt implicit-space=true tensor-name=ctc
    ! analyticsoverlay show-score=true ! videoconvert ! pngenc ! filesink location=out.png'
```

Replace `sign.png` with any picture.

When the frames come from a GPU, as an RGBA wgpu texture or RGBA in HIP memory,
`videotensorpreproc` crops on that GPU and `orttensorinfer` reads the crops
there, so the model input never passes through system memory.

## Streaming and DRM

g2g packages live and recorded streams as HLS and DASH, and plays both. A package
can have several bitrates, audio in several languages, subtitles, low-latency
delivery and DRM. The commands are in the [quick start](#quick-start).

**DRM.** `mp4mux` encrypts H.264, H.265, AV1, VP8, VP9, AAC, Opus and AC-3 with
Common Encryption, `cenc` or `cbcs`. With `mp4mux cmaf=true`, `dashsink` and
`hlssink` write the DRM systems and key ids into the MPD and the playlist.

- **Widevine and PlayReady:** pass the `pssh` boxes from your key server as
  `mp4mux encryption-pssh=<base64>`. `dashsink widevine-license-url=` and
  `playready-license-url=` name the license servers.
- **FairPlay:** `hlssink fairplay-key-uri=skd://...`
- **SPEKE v2 key servers:** with the `speke` feature,
  `mp4mux key-server-url=<url> content-id=<id> drm-system-ids=<uuid,...>` fetches
  the keys and the `pssh` boxes. `key-usage-rules=VIDEO:video,AUDIO:audio` requests
  a key per track type. `key-server-headers` adds an API key, `key-server-aws-region`
  signs requests for AWS, with credentials from the environment, or from an AWS
  profile or the EC2 instance role with `key-server-aws-credentials`.
  `key-server-pem` has the keys sent encrypted for your certificate.
- **Key rotation:** `crypto-period-duration=<ms>` changes the key every period,
  with keys from the key server or from `encryption-keys=<kid:key,...>`.
- **A plain key without a DRM system:** `hlssink key-uri=<url>` writes the key tag.
  Serve the key at that URL yourself.

**Playback of encrypted streams.** `playbin`, `decodebin`, `qtdemux` and `fmp4demux`
take `decryption-key` or `decryption-keys=<kid:key,...>`. `dashsrc` fetches ClearKey
licenses from the server the MPD names, also when the keys rotate. `hlssrc` fetches
the playlist's key. g2g has no Widevine, PlayReady or FairPlay client, so it cannot
play a stream whose keys only those systems deliver.

**Ad breaks.** SCTE-35 markers pass from an MPEG-TS input into the DASH package.
Video encoders place a keyframe at each splice time, and
`dashsink splice-periods=true` starts a new Period there. `dashsrc` sends the
markers of an MPD on to the elements behind it.

**Tiled and 360 degree video.** `dashsrc visible-region` downloads the H.265 tiles
the viewer looks at in full quality and the others in low quality.

[HLS and DASH design](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/containers.md#adaptive-streaming)

## Formats

- **Video:** H.264, H.265, AV1, VP8, VP9 and MPEG-2, H.266/VVC decoding through
  FFmpeg, AV2 encoding and decoding with SVT-AV2 and dav2d, and JPEG 2000 in pure Rust.
- **Dolby Vision:** the MP4, Matroska and MPEG-TS muxers and demuxers keep its
  configuration, and HLS and DASH packages signal it.
- **Audio:** MPEG-H 3D Audio decoding. AC-4 passes through MP4 and MPEG-TS without decoding.
- **MXF:** `mxfdemux` reads broadcast and camera files. `mxfmux` writes H.264, MPEG-2,
  ProRes, JPEG 2000, D-10 and VC-3 video with PCM audio.
- **Subtitles:** TTML and IMSC1 are read, written and drawn with their colours and
  positions, next to WebVTT, SRT, CEA-608/708, DVB, PGS and VobSub.

[Codecs and containers by build feature](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/build.md#feature-gated-elements)

## Remote desktop

`g2g-desktop` is a native remote desktop host and client for Linux and Windows.
H.264 video and optional Opus audio travel over WebTransport, with reliable
input and a TLS WebSocket fallback. With NVENC at 720p60, a frame goes from
screen capture on the host to the present call on the client in a median of
5 ms on one machine, or 10.5 ms with 5 ms of network delay each way. The
GameStream host mode accepts stock Moonlight clients.

[Remote desktop setup](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/guide.md#6-remote-desktop)

## Headless Wayland display

`waylanddisplaysrc`, in the `g2g-wayland-display` crate, runs a Wayland
compositor with no screen and makes its picture a video source. Apps started on
that display draw into the pipeline, on the GPU or in software, and X11 apps run
through Xwayland. The source accepts keyboard and pointer input and shares the
clipboard. On the GPU path, frames reach `waylandsink` as dma-bufs with no copy.
The crate is not on crates.io because it builds against smithay's git master.

[Design and properties](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/live.md#waylanddisplaysrc)

## Robot and machine control

Drive a robot over the same connection as its cameras. One WebTransport
connection carries several cameras, the operator's commands, sensor readings
stamped with the video's time, and messages that must arrive, such as a stop. A
lost command or reading is not resent, because a newer one follows. The video
bitrate follows the link. With the robot and operator on one machine, a 640x480
camera frame is encoded, sent, decoded and handed to the window 4 ms after g2g
receives it, using NVENC and NVDEC on the GPU, or 6 ms encoding and decoding on
the CPU. Zenoh elements pass commands and readings to and from ROS 2 nodes.

[Robot and operator launch lines](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/guide.md#10-distributed-pipelines)

## Split a pipeline across processes and machines

Cut a graph at any link and run the two halves on different machines over TCP,
WebSocket or WebTransport, with caps and timing carried across. A remote stage
can process frames and send results back, such as detections. On one machine,
part of a graph can run in another process, sandboxed with Landlock and seccomp
on Linux, and DMABUF or CUDA handles pass GPU frames between processes without a
copy. `unixfdsink` and `unixfdsrc` talk to GStreamer's unixfd elements.
`shmsink` and `shmsrc` pass video and audio between processes on Linux and
Windows.
Listeners bind to loopback unless given a passphrase.

[Distributed pipelines](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/guide.md#10-distributed-pipelines)

## Broadcast and pro AV

Send and receive SMPTE ST 2110 uncompressed video, PCM audio, captions and JPEG
XS over IP, timed by a PTP grandmaster. g2g can lock to PTP itself or follow a
ptp4l already running on the host. DeckLink cards capture and play out SDI on
Linux, and SAP announces RTP streams on the network.

Send DASH to many receivers at once by multicast, as ATSC 3.0 ROUTE or DVB-MABR.
`routesrc` receives both, and fetches lost DVB-MABR bytes over HTTP. For ATSC 1.0,
`atscmux` writes a transport stream with channel and time tables.

[ST 2110 design](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/transports.md#smpte-st-2110) ·
[PTP design](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/timing.md#ptp)

## Remote rendering with Bevy

The standalone `bevy-g2g` crate demonstrates how to stream an application's
rendered frames. `RemoteRenderPlugins` captures a headless or windowed Bevy
scene, encodes it as H.264, and publishes over WebRTC using WHIP or to a MoQ
Transport relay. An optional WebSocket returns viewer keyboard and mouse input
to the app.

The [remote-rendering guide](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/guide.md#61-remote-rendering-with-bevy)
shows how to record the demo locally and stream it to a browser. See the
[Bevy crate README](https://github.com/Glass2GlassHQ/glass2glass/blob/master/bevy-g2g/README.md)
for integration and build details.

## Developer tools

- **Watch a running pipeline.** `g2g-launch --tui` shows the graph, stage
  timings, queue fill, and frame drops. Use `--observe 8787` for a browser dashboard.
- **Complete commands in Bash.** Tab completes element names and properties in launch lines.
- **Fix errors at the right link.** Caps errors show which elements and fields
  conflict. Missing-element errors name the Cargo feature to enable when applicable.
- **Inspect a graph before it runs.** `g2g-inspect` lists properties and pad caps.
  `--dot` exports the negotiated graph and `--copy-plan` shows memory transfers.
- **Debug a slow or failing run.** `--trace run.json` saves per-frame timing for
  Perfetto. `--record-on-error dumps/` saves recent packets for replay.
- **Automate local checks.** In a checkout, `cargo xtask test --here` selects
  tests for your host. `g2g-mcp` lets an MCP client inspect and control pipelines.

[Developer tooling setup and examples](https://github.com/Glass2GlassHQ/glass2glass/blob/master/DEVTOOLS.md)

## Documentation

**[Read the chaptered g2g guide](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/guide.md)** for the design, codecs, streaming, GPU pipelines, and ML.

- [Pipeline examples](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/pipelines.md) and [element reference](https://glass2glasshq.github.io/glass2glass/elements.html)
- [libmpv-style embeddable player](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-player/README.md)
- [Build features and system dependencies](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/build.md) and [platform support](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/platforms.md)
- [Architecture](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/README.md)
- [Authoring elements](https://github.com/Glass2GlassHQ/glass2glass/blob/master/AUTHORING.md) and [porting from GStreamer](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTING.md)

## License

[MPL-2.0](https://github.com/Glass2GlassHQ/glass2glass/blob/master/LICENSE).
