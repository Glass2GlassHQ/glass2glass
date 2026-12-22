# Pipeline examples

See [getting started](getting-started.md) to install the tools and
[build features](build.md#feature-gated-elements) for platform requirements.

## Sample pipelines

The graph API is `run_source_transform_sink` / `run_linear_chain` /
`run_source_fanout` / `run_muxer_sink` over typed elements. The examples are
condensed. Full versions are in `g2g-plugins/tests/`.

### RTSP → ffmpeg decode → Wayland window

```rust
let mut src = RtspSrc::new("rtsp://localhost:8554/pattern");
let mut dec = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let mut sink = WaylandSink::new();

run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 2).await?;
```

Features: `rtsp ffmpeg wayland-sink`.

### RTSP → NVDEC (CUDA device memory) → CUDA-GL display

Zero-copy after decode: NV12 stays in CUDA device memory until the GL
fragment shader samples it.

```rust
let mut src = RtspSrc::new(url);
let mut dec = FfmpegH264Dec::new().with_backend(Backend::NvdecCuda);
let mut sink = CudaGlSink::new();

run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 2).await?;
```

Features: `rtsp ffmpeg cuda cuda-gl`. Linux + NVIDIA only. See
[design/decode.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/decode.md).

### Native NVDEC → NVENC transcode, GPU-resident, with domain auto-plug

`NvDec` / `NvEnc` drive NVCUVID / NVENC directly, without libavcodec, and the
decoded frames stay in `MemoryDomain::Cuda` into the encoder. Where no shared
domain exists (a CPU-side NV12 source feeding the CUDA-only `NvEnc`),
`splice_domain_converters` splices in a `CudaUpload`. A launch line gets this
step automatically, and a graph built in code calls it before `run_graph`.
Without it, a GPU element feeding a CPU-only one makes `run_graph` fail before
the first frame and log which two elements need a converter between them.

```rust
let mut g: Graph<GraphNode> = Graph::new();
let src = g.add_source(GraphNode::source(my_nv12_source));   // System NV12
let enc = g.add_transform(GraphNode::element(NvEnc::new())); // CUDA NV12 → H.264
let snk = g.add_sink(GraphNode::element(my_h264_sink));
g.link(src, enc).unwrap();
g.link(enc, snk).unwrap();

let g = default_registry().splice_domain_converters(g); // src → [CudaUpload] → enc → snk
run_graph(g, &clock, LatencyProfile::Live).await?;
```

Features: `nvenc` (`nvdec` for the decoder). Linux or Windows, NVIDIA only. `NvDec`
keeps frames on the GPU or downloads to System, driven by downstream demand.
It decodes H.264 / H.265 / AV1, emits P010 for 10-bit streams, reconfigures
in place on a mid-stream resolution change, and takes `max-display-delay`
(pictures held before display, 0 by default) and `cuda-device-id`. `NvEnc` encodes
P010 as HEVC Main 10 and takes `gop-size` / `repeat-sequence-header` for
periodic IDRs carrying their own SPS/PPS.

### RTSP → decode → KMS (tty / no compositor)

```rust
let mut src = RtspSrc::new(url);
let mut dec = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let mut sink = KmsSink::new().with_device("/dev/dri/card0");

run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 2).await?;
```

Features: `rtsp ffmpeg kms-sink`. Run from a tty after stopping the display
manager, since the KMS sink needs DRM master.

### RTSP → decode → ML preprocess → ORT inference → postprocess

```rust
let mut src = RtspSrc::new(url);
let mut dec = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let mut preproc = WgpuPreprocess::new(); // NV12 -> f32 NCHW on GPU
let mut inference = OrtInference::from_memory_with_cuda(model_bytes)?;
let mut post = TensorPostprocess::argmax();
let mut sink = FakeSink::new();

run_linear_chain(
    &mut src,
    vec![&mut dec, &mut preproc, &mut inference, &mut post],
    &mut sink,
    &clock,
    2,
).await?;
```

Features: `rtsp ffmpeg` (plugins) + `wgpu cuda` (g2g-ml). The CUDA execution
provider falls back to CPU when no CUDA runtime is present.

### Android: MediaCodec decode → GPU → ML preprocess (zero-copy)

```rust
// Decode on the NDK MediaCodec and keep the frame on the GPU as an RGBA wgpu
// texture (no CPU NV12 pack); WgpuPreprocess samples it straight into a tensor.
let dec     = MediaCodecDec::h264().with_gpu_output();   // MemoryDomain::WgpuTexture (RGBA)
let preproc = WgpuPreprocess::new();                     // samples the texture -> f32 NCHW
// dec -> preproc -> OrtInference / BurnInference, all on the GPU
```

Features: `mediacodec-wgpu` (plugins) + `mediacodec-wgpu` (g2g-ml). Android
only, validated on a Pixel 10a. The decoded `AHardwareBuffer` is imported into
Vulkan and converted to RGBA through an immutable `VkSamplerYcbcrConversion`
compute pass (a conversion wgpu's bind-group API cannot express), then handed
downstream as a `wgpu::Texture`. The frame never touches the CPU.

### File → H.264 parse → fMP4 record

```rust
let graph = parse_launch(
    &default_registry(),
    "filesrc location=in.h264 ! h264parse ! mp4mux ! filesink location=out.mp4",
)?;
run_graph(graph, &clock, LatencyProfile::Live).await?;
```

### MPEG-TS file → demux → H.264 parse → decode → Wayland

The container demuxers (`tsdemux`, `matroskademux`, `flvdemux`, `oggdemux`,
`fmp4demux`, `mpegpsdemux`) accept a `Caps::ByteStream` and split out
elementary streams. `mpegpsdemux` reads `.mpg` / `.vob` program streams,
including their DVD subpicture tracks. Every `playbin` video branch carries a
`deinterlace mode=auto` (yadif): the decoder marks interlaced streams in its
output caps (`interlace-mode=interleaved`) and the filter weaves only those,
so progressive content passes through untouched.

```rust
let mut src = FileSrc::new("clip.ts", Caps::ByteStream { encoding: ByteStreamEncoding::MpegTs });
let mut demux = TsDemux::new().with_stream(TsStream::H264);   // PAT/PMT/PES -> Annex-B
let mut parse = H264Parse::new();
let mut dec   = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let mut sink = WaylandSink::new();

run_linear_chain(&mut src, vec![&mut demux, &mut parse, &mut dec], &mut sink, &clock, 2).await?;
```

Features: `ffmpeg wayland-sink`.

### STANAG 4609 (drone / ISR): KLV telemetry alongside the video

`tsdemux stream=klv` splits the MISB metadata stream out of the multiplex
(private PES with the `KLVA` registration, or metadata-in-PES 0x15), and
`klvdecode` parses each ST 0601 UAS Datalink Local Set into a timed
`key=value` text line for `textoverlay` or an app sink. The tag table covers
the telemetry core, identity strings, target geometry, and the nested ST 0102
security local set, validated against the published MISMMS reference packet
with klvdata as the oracle. The mux direction takes `Caps::Klv` packets
(`UasDatalink::encode`) on a `mpegtsmux` input, and `rtpklv` carries KLV over
RTP (RFC 6597). Both directions are ffmpeg-validated bit-exact and checked
against a real UAS capture (the public "Day Flight" sample from
samples.ffmpeg.org, run locally by pointing `G2G_STANAG_SAMPLE` at it for the
`klv_stanag_sample` test).

The rest of the ISR stack sits on the same codec: `vmti` for ST 0903
moving-target reports with their nested mask / ontology / tracker / chip sets
(`vmti_from_analytics` turns an in-pipeline detector's output into VTargets),
ST 1204 MIIS identifiers, `misptimeinsert` / `misptimeextract` for ST 0604
timestamps in H.264 / H.265 SEI, `st2022fec` for SMPTE 2022-1 loss recovery
on a contribution link, and `cotsink` to put a drone track on a TAK / ATAK
network as Cursor-on-Target events, optionally with the ST 0805.1 sensor point
of interest. SRT carries it encrypted (`passphrase=` on `srtsink` / `srtsrc`).

```rust
let src   = FileSrc::new("uav.ts", Caps::ByteStream { encoding: ByteStreamEncoding::MpegTs });
let demux = TsDemux::new().with_stream(TsStream::Klv);
let dec   = KlvDecode::new();   // -> "ts=.. lat=.. lon=.. alt=.. heading=.." lines
```

### Adaptive streaming: HLS / DASH → decode → display

```rust
let mut src = HlsSrc::new("https://example.com/master.m3u8"); // MPEG-TS playlist
let mut demux = TsDemux::new().with_stream(TsStream::H264);
let mut parse = H264Parse::new();
let mut dec   = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let mut sink = WaylandSink::new();

run_linear_chain(&mut src, vec![&mut demux, &mut parse, &mut dec], &mut sink, &clock, 2).await?;
```

Features: `hls ffmpeg wayland-sink`. For fMP4 HLS or DASH, use an fMP4
demuxer with the corresponding source. `HlsSrc`
follows live playlist reloads and decrypts AES-128 / SAMPLE-AES segments. On a
low-latency playlist (`#EXT-X-PART` plus `CAN-BLOCK-RELOAD`) it blocks the
reload on the next partial segment and emits each part as it is published
(`low-latency=false` forces whole segments). `DashSrc` handles
`SegmentTemplate` / `SegmentTimeline` and live MPDs, and with
`low-latency=true` consumes a CMAF segment chunk by chunk. Both prebuffer by
duration (`prebuffer-ms`) and post `Buffering` bus levels while they fill,
like `HttpSrc`'s byte window (`prebuffer-bytes`).

### `gst-launch` text pipeline

`parse_launch` builds a runnable `Graph` from a GStreamer-style string against
the `default_registry`, including caps filters, `tee` branching, and muxer
fan-in. `Registry::inspect(name)` is the `gst-inspect` analog.

```rust
let graph = parse_launch(
    &default_registry(),
    "videotestsrc num-buffers=90 pattern=ball ! video/x-raw,format=nv12 \
     ! videoflip method=rotate-180 ! matroskamux ! filesink location=out.mkv",
)?;
run_graph(graph, &clock, LatencyProfile::Live).await?;
```

Feature-gated capture, decode, and display elements register their launch
factories when their feature is enabled. `autovideosink` / `autoaudiosink`
resolve to the first built sink that can run on the machine, skipping a display
sink with no reachable compositor and `wgpusink` with no usable GPU adapter, and
fall back to `fakevideosink` /
`fakeaudiosink` so a tutorial line runs headless. The fallback takes only raw video
/ raw audio, like the real sink, so audio into `autovideosink` still fails to
negotiate.

When the input's picture size is known, as for a raw `.h264` / `.hevc` file,
`decodebin` picks the decoder with the lowest measured per-frame cost, download
included, so 4K HEVC into a CPU sink takes `nvdec` and 1080p keeps `ffmpegdec`.
On Windows, `decodebin ! autovideosink` decodes H.264, H.265 and AV1 with
`d3d12h264dec`, `d3d12h265dec` and `d3d12av1dec`, and `wgpusink` presents the
decoded texture with no copy.

`G2G_PLUGIN_FEATURE_RANK` steers auto-plugging with the syntax of GStreamer's
`GST_PLUGIN_FEATURE_RANK`. `G2G_PLUGIN_FEATURE_RANK=vulkanvideodec:max` makes
`decodebin` pick the Vulkan decoder, and `ffmpegdec:none` removes `ffmpegdec`.
An unknown factory name panics when the registry is built. A pinned decoder is
used even when the next element cannot take its output, so put a `videoconvert`
after `decodebin` when pinning a GPU decoder.

The ML elements live in `g2g-ml`, so an app opts in after building the
registry: `g2g_ml::register(&mut reg)` (the `launch` feature) adds `ortinfer`,
`executorchinfer`, `ovxinference`, `wgpupreprocess`, `detectionpostprocess`, `ortsegment` (instance
segmentation), `whispertranscribe` and `llamachat`, so
`... ! ortinfer model=yolov8n.onnx ! detectionpostprocess conf-threshold=0.3 ! ...`
parses. `detectionpostprocess head=pose` or `head=obb` decodes a YOLO `-pose` or
`-obb` export into keypoints or rotated boxes, `head=ssd` decodes ST's SSD MobileNet, and `picture-width` /
`picture-height` map coordinates back through a letterboxed model input.
`analyticsjoin` puts the detections from a scaled, rate-reduced `tee` branch back
onto the full-resolution frames (`... ! tracker ! j.analytics  t. ! j.video`).
`trackcrop width=1080 height=1920` then cuts a portrait window that pans to
follow the frame's `Roi` nodes, the `vertical_reframe` example in `g2g-ml`.

### Test pattern → encode → RTP egress over UDP

```rust
let mut src = VideoTestSrc::new(1920, 1080, 30, 0);
let mut convert = VideoConvert::new(RawVideoFormat::Nv12);
let mut enc = MfEncode::new().with_hardware();
let mut pay = RtpPayloader::new(PayloadedCodec::H264); // payload type 96, random SSRC
let mut sink = UdpSink::new("239.0.0.1:5004".parse()?);

run_linear_chain(&mut src, vec![&mut convert, &mut enc, &mut pay], &mut sink, &clock, 2).await?;
```

Features: `udp-egress mf-encode` on Windows. `UdpSink` answers
receive-side NACK by retransmitting from a bounded send history
(`with_retransmit`).

### RTP ingress over UDP → ffmpeg decode → Wayland

The receive side, with a jitter buffer (reorder and bounded-latency loss
handling) and RTCP feedback (periodic receiver reports, NACK on gaps).

```rust
let mut src = UdpSrc::new("0.0.0.0:5004".parse()?)
    .with_jitter(50, 64)                                 // 50 ms hold, 64-packet depth
    .with_rtcp(1000, true);                              // 1 s reports, NACK enabled
let mut dec = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let mut sink = WaylandSink::new();

run_source_transform_sink(&mut src, &mut dec, &mut sink, &clock, 2).await?;
```

Features: `udp-ingress ffmpeg wayland-sink`.

### Opus over plain RTP

The plain RTP audio that SFU forwarders (Janus `rtp_forward`, mediasoup
`PlainTransport`) and SIP peers send. `rtpopuspay` payloads Opus at the 48 kHz
RTP clock (RFC 7587), and `udpsrc` depayloads it when given `encoding-name=OPUS`
or an SDP with an `opus/48000/2` rtpmap. `udpsrc caps="application/x-rtp,..." !
rtpopusdepay` also works, as in gst, without the jitter buffer. Both interoperate
with gst's `rtpopuspay` / `rtpopusdepay`.

```sh
# receiver
g2g-launch udpsrc port=5004 encoding-name=OPUS ! opusdec ! autoaudiosink
# sender
g2g-launch audiotestsrc ! clocksync ! opusenc ! rtpopuspay ! udpsink host=192.0.2.10 port=5004
```

Features: `udp-ingress` / `udp-egress` plus `opus`.

### Announcing an RTP stream with SAP

`sapsink` sends the RTP like `udpsink` and announces its SDP on the SAP group
of the destination's multicast scope, so VLC's or ffmpeg's `sap://` listener
finds the stream by name.

```sh
g2g-launch videotestsrc is-live=true ! openh264enc ! h264parse ! rtph264pay \
    ! sapsink host=239.1.2.1 port=5004 session-name=lobby
# receiver
ffplay sap://239.255.255.255
```

Feature: `udp-egress`.

`sapsrc` receives an announced session, one pad per media line. It ends when
the announcer deletes the session.

```sh
g2g-launch sapsrc name=s session-id=0 originating-source=192.0.2.10 \
    s.src_0 ! avdec_h264 ! autovideosink
```

Feature: `udp-ingress`.

### Per-frame loss and latency across an RTP hop

The sender writes each frame's capture time into an RTP header extension and
the receiver reads it back, so the receiving sink can tell which frames went
missing, which arrived twice, and how long each took from capture to screen.
Give both ends the same extension id, 1 to 255. `ntp-64-id` is RFC 6051's
extension, the one GStreamer's `rtphdrextntp64` reads and writes.
`abs-capture-time-id` is WebRTC's. Set either or both.

```sh
# receiver
g2g-launch -v udpsrc port=5004 ntp-64-id=5 ! ffmpegdec ! fakesink
# sender
g2g-launch videotestsrc ! clocksync ! x264enc ! rtph264pay ntp-64-id=5 ! udpsink host=192.0.2.10 port=5004
```

`rtspclientsink` takes the same two properties and announces them in its SDP,
so `rtspserversrc` reads the ids from the ANNOUNCE. The WebRTC elements carry
`abs-capture-time` with no property to set.

A `udpsrc` given an SDP (`sdp=stream.sdp`) takes the ids from its `a=extmap`
lines. Every sink of the receiving pipeline posts `BusMessage::FrameIdentity`
once a second and at end of stream, and `-v` prints it:

```text
frame identity: FakeSink0 frames=90 lost=0 duplicates=0 latency=1.3 ms (min 0.5 mean 1.7 max 2.8)
```

`frames` counts the distinct frames that reached the sink with a capture time.
`lost` counts the frames missing from gaps in the capture times, measured
against the median step between recent frames, so it assumes a steady frame
rate. `duplicates` counts frames whose capture time the sink had already seen.
`latency` is the sink's clock after it presented the frame minus the capture
time, for the latest frame and then the minimum, mean and maximum since the
last report. Across two hosts it is only as good as their clock sync (NTP or
PTP).

A frame that carries a `WallClockMeta` is stamped with it. Any other frame is
stamped on its own PTS, counted from when the first frame entered the sending
pipeline, so a source that is not paced to real time (`videotestsrc` without
`clocksync`) shows negative latency. Of the decoders, `ffmpegdec` carries the
capture time through.

### Picture-in-picture: webcam over a test pattern (compositor)

```rust
let bg   = VideoTestSrc::new(1280, 720, 30, 0).with_pattern(Pattern::MovingBar);
let cam  = V4l2Src::new("/dev/video0").with_size(640, 480); // -> VideoConvert(RGBA)
let comp = Compositor::new(1280, 720, vec![
    CompositorPad::at(0, 0),                              // background, timing driver
    CompositorPad::at(940, 460).with_zorder(1).with_size(320, 240), // webcam inset
]);
// bg -> comp.input(0); cam -> rgba -> comp.input(1); comp -> sink (see tests).
```

As a launch line, placement goes through the flattened pad properties:

```text
videotestsrc ! video/x-raw,width=1280,height=720 ! c.
v4l2src device=/dev/video0 ! videoconvert ! video/x-raw,format=RGBA ! c.
compositor name=c width=1280 height=720 sink1-xpos=940 sink1-ypos=460
  sink1-zorder=1 sink1-width=320 sink1-height=240 ! waylandsink
```

Features: `v4l2 wayland-sink`. Full graph in
[`g2g-plugins/tests/pip_smoke.rs`](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-plugins/tests/pip_smoke.rs).
`WgpuCompositor` is the bit-exact GPU sibling and composites `WgpuTexture`
frames in place. `with_timed_output()` (`timed-output=true`) holds the output
rate over a stalled input when the pipeline clock can sleep on a deadline.

### Camera → MoQ Transport → a browser

```text
libcamerasrc width=640 height=480 framerate=30 ! videoconvert ! x264enc ! mp4mux \
  ! moqtsink location=https://127.0.0.1:4443/ namespace=live
```

[`tools/moqt-demo/`](https://github.com/Glass2GlassHQ/glass2glass/tree/master/tools/moqt-demo) runs that end to end: `node
watch-live.mjs` starts a local `moq-relay-ietf`, publishes the camera into it,
and opens a browser that subscribes and plays. The page's MoQT client is the
third-party [MOQtail](https://github.com/moqtail/moqtail) draft-16
implementation, so the browser decodes the bytes with nothing shared from the
Rust side. `node headless/run-moqt-play.mjs` runs the same path in headless
Chromium with assertions on the decoded frames. Features:
`libcamera moqt ffmpeg`.

### Splitting a graph across two machines

```text
# receiver, started first
remotesrc address=0.0.0.0 port=9600 passphrase="pick ten or more characters" ! openh264dec ! autovideosink
# sender
videotestsrc ! openh264enc ! remotesink host=192.168.1.20 port=9600 passphrase="pick ten or more characters"
```

The remote sources listen on `127.0.0.1` unless `address` is set. With a
`passphrase` on both ends, `remotesrc` and `remotesink` run TLS and each side
proves it knows the passphrase, so nothing else can feed or read the stream.
The WebSocket and WebTransport elements take the same `passphrase`, and every
listener refuses to listen beyond loopback without one. A browser cannot run the
TLS proof, so a WebSocket listener that browsers dial needs a `certificate` and
`private-key`. It then serves `wss`, and `WsWireSrc`, `WsWireSink` and
`WsWireTransform` send their `passphrase` as the first message.

`remotesink` sends whatever reaches it, raw frames included, but raw 1080p
RGBA at 30 fps is about 2 Gbit/s. Encode before the cut and decode after it. In
a launch line, a frame in GPU memory gets a download inserted before
`remotesink`. Over Wi-Fi or the internet, use `remotewtsink video-mode=datagrams`
and `remotewtsrc` instead: lost frames are skipped and a keyframe is requested
rather than the stream stalling. To run one stage on another machine and get
its results back, put `remotewstransform` in the middle of the graph. With
`meta-only=true` only the metadata, such as detection boxes, comes back, and
`in-flight` sets how many frames are sent before the oldest reply is awaited.
Details are in [design/transports.md](../design/transports.md#distributed-graphs).
Features: `remote openh264` (`remote-ws` or `webtransport` for the other
carriers).

### Running part of a graph in another process

`ipcpipelinesink` and `ipcpipelinesrc` move the stages you trust least, such as
the demuxer and decoder for an uploaded file, into a child process. A crash
there fails the parent's run instead of taking the parent down. The parent
creates a socket pair and starts the child with one end:

```rust
let (parent_end, child_end) = std::os::unix::net::UnixStream::pair()?;
let fd = child_end.as_raw_fd();
// SAFETY: fcntl clears close-on-exec on a descriptor this process owns
unsafe { libc::fcntl(fd, libc::F_SETFD, 0) };
std::process::Command::new("g2g-launch")
    .arg("--ipc-follower")
    .arg(format!("filesrc location=upload.mp4 ! decodebin ! ipcpipelinesink fdin={fd} fdout={fd}"))
    .spawn()?;
drop(child_end);
let fd = parent_end.into_raw_fd();
// the parent graph starts with IpcPipelineSrc::new(fd, fd)
```

On Linux, `spawn_sandboxed_follower` starts the child with less access. It reads
only the system libraries, the program and the paths you list. It writes only
where you allow, cannot open network sockets, ptrace or mount, and with
`isolate_network` runs in its own network namespace:

```rust
use g2g_plugins::ipcsandbox::{spawn_sandboxed_follower, FollowerSandbox};

let (parent_end, child_end) = std::os::unix::net::UnixStream::pair()?;
let fd = child_end.as_raw_fd();
let mut command = std::process::Command::new("/usr/bin/g2g-launch");
command
    .arg("--ipc-follower")
    .arg(format!("filesrc location=/srv/upload.mp4 ! decodebin ! ipcpipelinesink fdin={fd} fdout={fd}"));
let sandbox = FollowerSandbox {
    readable: vec!["/srv/upload.mp4".into()],
    isolate_network: true,
    ..FollowerSandbox::default()
};
spawn_sandboxed_follower(&mut command, child_end.into(), &sandbox)?;
```

The child takes its state from the parent, and a seek in the parent repositions
the child's source. The child's bus messages, position and duration reach the
parent's bus and `PipelineProgress`. The parent checks everything the child sends against size
and rate limits, which are properties on both elements. Frames are copied over the socket, so send compressed video when the
child is downstream. Details are in
[design/transports.md](../design/transports.md#process-isolation). Feature:
`ipcpipeline`.
