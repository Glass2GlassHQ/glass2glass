# The g2g guide

glass2glass (g2g) is a Rust framework for building low-latency multimedia
pipelines, from camera capture and playback to live transport and inference.
Start with a headless pipeline, then follow the chapter for your use case.

[Design](#1-design-overview) · [Examples](#2-command-line-and-code-samples) · [Developer support](#21-developer-support) · [Containers](#3-muxers-and-demuxers) · [Encoders](#4-encoders) · [Decoders](#5-decoders) · [Player](#51-embeddable-player) · [Remote desktop](#6-remote-desktop) · [Remote rendering](#61-remote-rendering-with-bevy) · [wgpu](#7-wgpu) · [GPU and display](#8-gpu-support-and-display-sinks) · [Streaming](#9-streaming-formats-and-protocols) · [Distributed pipelines](#10-distributed-pipelines) · [Security](#11-security) · [ML](#12-machine-learning) · [Other targets](#13-embedded-web-and-integrations)

## 1. Design overview

A graph connects sources, transforms, and sinks over bounded async channels.
Each link negotiates typed *caps* describing media format and a memory domain
such as system RAM, DMA-BUF, CUDA, or a wgpu texture. Caps can change during a
run, for example when a camera changes resolution. Frames carry timestamps and
metadata so that playback, transport, and inference can share timing.

The portable core is sans-IO and supports `no_std` without an allocator. The
host supplies the executor, clock, and platform elements. Rust applications
can compose directly with element types. The launcher resolves element names
and properties through a registry. [Architecture](../design/README.md) ·
[Caps and auto-plugging](../design/caps.md) · [Clocks and latency](../design/timing.md)

## 2. Command line and code samples

Use the [release binaries or Cargo install instructions](getting-started.md#quick-start).
With a launcher installed, run 12 frames through a headless pipeline.

```sh
g2g-launch 'videotestsrc num-buffers=12 ! fakesink'
```

With the `png` feature, save one frame as an image.

```sh
g2g-launch 'videotestsrc num-buffers=1 pattern=ball ! videoconvert ! pngenc ! filesink location=ball.png'
```

For the typed Rust equivalent of the headless run, create a Cargo binary project
next to the `glass2glass` checkout and add these dependencies.

```toml
[dependencies]
g2g-core = { path = "../glass2glass/g2g-core", features = ["std", "runtime"] }
g2g-plugins = { path = "../glass2glass/g2g-plugins", features = ["std"] }
tokio = { version = "1", features = ["macros", "rt"] }
```

```rust
use g2g_core::runtime::run_simple_pipeline;
use g2g_plugins::{clock::WallClock, fakesink::FakeSink, videotestsrc::VideoTestSrc};

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mut source = VideoTestSrc::new(320, 240, 30, 12);
    let mut sink = FakeSink::new();
    run_simple_pipeline(&mut source, &mut sink, &WallClock::new(), 4)
        .await
        .expect("run pipeline");
    assert_eq!(sink.received(), 12);
}
```

The launcher also accepts JSON or YAML graphs and Rhai scripts in builds with
their corresponding features. [Launch syntax and properties](../design/launch.md) ·
[More sample pipelines](pipelines.md#sample-pipelines) ·
[Pipeline control and scripting](pipeline-control.md)

### 2.1 Developer support

| Task | Tool |
| --- | --- |
| Find elements, properties, and pad caps | `g2g-inspect` or `g2g-inspect mp4mux` |
| Diagnose a link that will not negotiate | `G2G_CAPS_TRACE=1 g2g-launch …`, or `--validate-json` with `tooling-json` |
| See the negotiated graph and memory transfers | `g2g-launch --dot …` or `g2g-launch --copy-plan …` |
| Investigate stalls, drops, and latency | `--observe`, `--tui`, `--trace`, and the end-of-run report |
| Reproduce a failure on recorded frames | `--record-on-error`, `recordsink`, and `replaysrc` |
| Check a local build or write an element | `cargo xtask test --here` and the element authoring guide |

`g2g-inspect` reflects your binary's Cargo features and platform. Conformance
records distinguish peer, quality, and device evidence. [Developer tooling](../DEVTOOLS.md) ·
[Element reference](elements.html) · [Authoring](../AUTHORING.md) ·
[Conformance](../design/tooling.md#conformance-and-derived-maturity)

## 3. Muxers and demuxers

A muxer packages tracks into a container. A demuxer extracts them. Choose a
container that accepts your codec and packet framing, then add a parser if the
muxer's input caps require it.

| Container | Write | Read |
| --- | --- | --- |
| MP4, fragmented MP4, 3GP | `mp4mux`, `3gppmux` | `qtdemux`, `fmp4demux` |
| MPEG-TS | `mpegtsmux`, `atscmux` | `tsdemux` |
| Matroska and WebM | `matroskamux` | `matroskademux` |
| Ogg / FLV / AVI | `oggmux` / `flvmux` / `avimux` | `oggdemux` / `flvdemux` / `avidemux` |
| MPEG-PS | `mpegpsmux` | `mpegpsdemux` |
| MXF | `mxfmux` | `mxfdemux` |
| WAV | `wavenc` | `wavparse` |

`mp4mux` defaults to fragmented output. With `fragmented=false`, it buffers the
movie and writes progressive MP4 at end of stream. This example makes a short
H.264 and Opus MP4 with `std,openh264,opus` on Linux.

```sh
g2g-launch 'videotestsrc num-buffers=30 ! videoconvert ! openh264enc ! h264parse ! m.video_0
  audiotestsrc num-buffers=47 ! audioconvert ! opusenc ! m.audio_0
  mp4mux name=m ! filesink location=sample.mp4'
```

A recording cut short by a crash keeps every fragment written before it. This
rebuilds an H.264 and AAC recording as progressive MP4:

```sh
g2g-launch 'filesrc location=cut.mp4 ! qtdemux name=d d.video_0 ! h264parse ! m.video_0
  d.audio_0 ! aacparse ! m.audio_0
  mp4mux name=m fragmented=false ! filesink location=rebuilt.mp4'
```

See the container track for codec compatibility, timestamps, seeking,
segmented recording, and additional demuxers such as MXF. [Containers and byte streams](../design/containers.md)

## 4. Encoders

The software paths include `openh264enc` (H.264 on Linux), `x264enc` (H.264
via libavcodec), `av1enc` (AV1 via rav1e), `svtav2enc` (AV2 via SVT-AV2), and `vp8enc` /
`vp9enc` (libvpx).
For audio, use `opusenc` or an AAC encoder such as `avenc_aac` or macOS
`atenc`. GPU and platform encoders are listed in chapter 8.

Check the encoder's raw input format, bitrate, and keyframe controls with
`g2g-inspect`. For segmented streaming, the muxer or packager needs suitable
keyframes at segment boundaries. [Feature and dependency table](build.md#feature-gated-elements) ·
[Encoding profiles](../design/containers.md#encoding-profiles)

## 5. Decoders

`decodebin` can insert a demuxer, parser, and decoder based on input and
downstream caps. You can also name the decoder directly, for example
`openh264dec` for H.264, `rav1ddec` for AV1, `dav2ddec` for AV2, or `ffmpegdec` for libavcodec
video. Audio options include `opusdec`, `aacdec`, and `ffmpegaudiodec`.
Decode the video track from chapter 3 with the same build.

```sh
g2g-launch 'filesrc location=sample.mp4 ! decodebin ! fakesink'
```

For URI playback with track selection, use `uridecodebin` or `playbin`.
[Decoder backends](../design/decode.md) ·
[Auto-plugging](../design/caps.md#auto-plug-and-the-element-registry)

### 5.1 Embeddable player

`g2g-player` is a libmpv-style library for adding playback to an application.
Load a URI or a launch line, play, pause, seek, and observe playback through
events and named properties. Render into the app's OpenGL framebuffer or,
with the `wgpu` feature, a wgpu texture. The C and C++ APIs support OpenGL
rendering. [Rust example](../g2g-player/README.md) ·
[C and C++ APIs](../g2g-player/README.md#c-and-c)

## 6. Remote desktop

`g2g-desktop` has a native Linux and Windows host and client. The session
carries H.264 and optional Opus audio with a reliable channel for input.
Native clients try QUIC and can fall back to WebSocket over TLS. Build from
the checkout with the required [system dependencies](build.md#system-dependencies).

```sh
cargo build -p g2g-desktop --features session
target/debug/g2g-desktop host --token "$G2G_DESKTOP_TOKEN"
target/debug/g2g-desktop client --host "$G2G_DESKTOP_HOST" \
  --cert-hash "$G2G_DESKTOP_CERT_HASH" --token "$G2G_DESKTOP_TOKEN"
```

Run the host and client in separate terminals. Set a shared bearer token, the
host address, and the certificate hash printed by the host. Linux can capture
through the desktop portal, X11, or a headless Wayland session. Windows uses
DXGI desktop capture. The `gamestream` feature adds a host mode for stock
Moonlight clients. A macOS host and client and a Chrome client are planned.
[Native session](../design/remote.md) · [Moonlight host](../design/gamestream.md)

### 6.1 Remote rendering with Bevy

The standalone `bevy-g2g` crate shows how an application can send its rendered
scene to remote viewers. Add `RemoteRenderPlugins` to a Bevy app with a camera.
The plugin renders to a stream texture in headless mode or mirrors that texture
in a local window in windowed mode. g2g encodes the frames as H.264 for WebRTC
via WHIP, MoQ Transport, or an Annex B file.

From the checkout root, run the headless cube demo with a wgpu-capable adapter
and FFmpeg development libraries built with libx264.

```sh
cd bevy-g2g
G2G_FRAMES=120 cargo run --release --example stream
ffplay bevy_g2g.h264
```

To stream the demo, start a WHIP/WHEP server such as MediaMTX and run the
following command from `bevy-g2g/`.
[MediaMTX setup](../bevy-g2g/README.md#launching-mediamtx)

```sh
G2G_WHIP_URL=http://127.0.0.1:8889/g2gbevy/whip G2G_FRAMES=0 \
  cargo run --release --example stream
```

Watch at `http://127.0.0.1:8889/g2gbevy` in your browser. To control the demo,
set `G2G_INPUT_PORT=8877` on the sender and open
`bevy-g2g/examples/remote-viewer.html` from the checkout. It connects to the
WHEP playback endpoint and sends keyboard and mouse input over WebSocket.
On Linux with a compatible NVIDIA GPU and driver, `--features nvenc`
can keep rendered pixels on the GPU through encode. The default path reads
frames back and encodes them with libx264.
[Bevy setup, windowed mode, and MoQ relay demo](../bevy-g2g/README.md#remote-rendering-remoterenderplugins) ·
[MediaMTX browser playback](https://mediamtx.org/docs/read/webrtc)

## 7. wgpu

Use wgpu for GPU transforms, compositing, overlays, and presentation.
`wgpuupload` and `wgpudownload` cross the system/GPU boundary.
`vulkandownload` does the same for the raw images of `vulkanvideodec`.
`wgpucolorconvert` and `wgpucompositor` process frames on the GPU. A texture
belongs to its creating device, so embedded renderers and texture producers
share a device to hand off frames in place.

`wgpusink` owns a Wayland or Win32 window. For an app-owned surface or
offscreen target, use the Rust `WgpuSink`. [Surface example](../g2g-plugins/examples/wgpu_overlay_on_screen.rs) ·
[Embedding with Vulkan Video](../g2g-plugins/examples/vulkan_video_engine_embed.rs) ·
[Bevy playback](../bevy-g2g/README.md#video-playback---features-decode-videoplayerplugins)

## 8. GPU support and display sinks

Hardware codec availability depends on the build, driver, and codec profile.
Pick the decoder, processing stages, and sink together to keep frames in a
compatible memory domain. Check the planned transitions with `--copy-plan`.

| Platform or backend | Codec and GPU paths |
| --- | --- |
| NVIDIA, Linux and Windows | Native `nvdec` and `nvenc`, CUDA memory and scaling |
| Linux | Vulkan Video H.264/H.265/AV1 decode on capable GPUs, VA-API through libavcodec, V4L2 stateless codecs on supported SoCs, HIP compute |
| Windows | Media Foundation, D3D12 H.264/H.265/AV1 decode, D3D11 texture conversion and presentation, HIP compute |
| macOS | VideoToolbox H.264/H.265, Core Video buffers, Metal presentation |
| Android | MediaCodec H.264/H.265, optional Vulkan/wgpu output |

**Display sinks.** Use `waylandsink` for a compositor or `kmssink` for direct
DRM scanout on Linux, `d3d11videosink` on Windows, and `metalvideosink` on
macOS. Linux OpenGL ES/EGL uses `glimagesink` with `gl-sink`.
`cudaglsink` presents CUDA frames via EGL/OpenGL ES without a host
round-trip.
For portable launch lines, `autovideosink` can fall back to a headless sink
when a display is unavailable. [Hardware codecs](../design/decode.md) ·
[Feature and platform requirements](build.md#feature-gated-elements) ·
[Player embedding](#51-embeddable-player)

## 9. Streaming formats and protocols

| Format or protocol | When to use it in g2g |
| --- | --- |
| HLS | HTTP playlist playback with `hlssrc` for MPEG-TS or fMP4, including low-latency parts. Publish segments and an M3U8 playlist with `hlssink`, or several bitrates, audio languages and subtitles with `hlsmultivariantsink`. Streams can be encrypted for DRM. |
| MPEG-DASH | HTTP MPD playback with `dashsrc`, including live manifests and low-latency CMAF chunks. Publish with `dashsink`, with DRM, low latency and SCTE-35 ad markers. |
| ROUTE and DVB-MABR | DASH by multicast to many receivers, for ATSC 3.0 and DVB, with `dashsink` and `routesrc`. |
| RTSP and RTP | Pull camera feeds with `rtspsrc`, serve players with `rtspserversink`, or publish to a server with `rtspclientsink`. For direct RTP/UDP, use the payloader and UDP elements. |
| SRT | Carry live media such as MPEG-TS over UDP with retransmission and optional encryption using `srtsrc` and `srtsink`. |
| RIST | Carry MPEG-TS over RTP with Simple Profile retransmission using `ristsrc` and `ristsink`. |
| WebRTC | Low-latency browser or media-server sessions, with WHIP publishing and WHEP playback. |
| RTMP / MoQ Transport | RTMP ingest and publishing, or MoQ distribution over WebTransport. |
| Zenoh and ROS 2 | Robot commands and telemetry with `zenohsrc` and `zenohsink`, which also speak rmw_zenoh so ROS 2 nodes exchange messages with a graph. |

[DRM setup](../README.md#streaming-and-drm) ·
[HLS and DASH](../design/containers.md#adaptive-streaming) · [RTSP](../design/live.md#rtsp-server) ·
[SRT](../design/live.md#srt) · [RIST](../design/transports.md#rist) ·
[WebRTC and MoQ](../design/transports.md) · [Zenoh and ROS 2](../design/transports.md#zenoh-and-ros-2)

## 10. Distributed pipelines

Split a graph at an edge with `remotesink` / `remotesrc` (TCP),
`remotewssink` / `remotewssrc` (WebSocket), or `remotewtsink` /
`remotewtsrc` (WebTransport/QUIC). The wire protocol carries caps, timing,
and frame metadata. Encode before a bandwidth-limited link and decode after
it. `remotewstransform` can run a stage remotely and return results such as
detection metadata.

To drive a robot over the same connection as its video, open these on both
`RemoteWtSink` and `RemoteWtSrc`: `open_operator_command_channel()` for commands
repeated at a fixed rate, `open_sensor_channel()` for readings, and
`open_data_channel()` for one-time messages that must arrive, such as a stop. A
lost command or reading is not resent, and each reading has a pts that matches
the video.

In a launch line, give `remotewtsink` or `remotewtsrc` a `connection-name` and
join it with `remotewtcommandsink` / `remotewtcommandsrc`, `remotewtsensorsink` /
`remotewtsensorsrc`, `remotewtdatasink` / `remotewtdatasrc`, and
`remotewttracksink` / `remotewttracksrc` for audio. `remotewtcamerasink` /
`remotewtcamerasrc` add more cameras, each with a `camera` number from 1. Set
`max-bitrate` on every camera and the link's bitrate is split between them. These
two lines send two cameras and bridge zenoh commands and IMU readings:

```sh
# robot
g2g-launch v4l2src ! videoconvert ! ffmpegenc \
    ! remotewtsink mode=listener location=quic://0.0.0.0:4433 certificate=cert.pem private-key=key.pem passphrase=SECRET max-bitrate=8000000 connection-name=robot \
  v4l2src device=/dev/video2 ! videoconvert ! ffmpegenc \
    ! remotewtcamerasink connection-name=robot camera=1 max-bitrate=2000000 \
  zenohsrc key-expr=robot/imu ! remotewtsensorsink connection-name=robot sensor=1 \
  remotewtcommandsrc connection-name=robot command-id=1 ! zenohsink key-expr=robot/cmd_vel

# operator
g2g-launch remotewtsrc mode=caller location=quic://ROBOT:4433 server-certificate-hashes=HASH passphrase=SECRET connection-name=operator \
    ! h264parse ! ffmpegdec ! autovideosink \
  remotewtcamerasrc connection-name=operator camera=1 ! h264parse ! ffmpegdec ! autovideosink \
  remotewtsensorsrc connection-name=operator sensor=1 ! zenohsink key-expr=operator/imu \
  zenohsrc key-expr=operator/cmd_vel ! remotewtcommandsink connection-name=operator command-id=1
```

[Channel design](../design/transports.md#webtransport-carrier)

On one machine, `ipcpipelinesink` / `ipcpipelinesrc` run part of a graph in a
child process. Local IPC also has shared-memory and device-handle paths.
[Two-machine example](pipelines.md#splitting-a-graph-across-two-machines) ·
[Distributed graph design](../design/transports.md#distributed-graphs) ·
[Local IPC](../design/transports.md#local-zero-copy-ipc)

## 11. Security

Distributed graph listeners default to loopback and require a passphrase for
non-loopback binds. The native desktop session uses a bearer token and
certificate pinning. SRT can encrypt with a passphrase, and WebRTC secures
media with DTLS-SRTP. Configure transport security on both peers.

Native plugins run inside the host process with its privileges. Builds with
`plugin-signing` can require a valid Ed25519 signature from a configured
trusted key. Report vulnerabilities privately through the repository's
Security tab. [Transport authentication](../design/transports.md#distributed-graphs) ·
[Plugin signing](../design/launch.md#detached-signatures) · [Reporting policy](../SECURITY.md)

## 12. Machine learning

A typical analytics graph decodes video, preprocesses frames into tensors,
runs inference, then attaches detections or masks to frames for tracking,
overlay, or export. `g2g-ml` includes ONNX Runtime, Burn, and ExecuTorch
paths. It supports multi-stream batching and GPU preprocessing with
`wgpupreprocess`. Keeping tensors on the device depends on the inference
provider and memory interop. [Inference and analytics design](../design/ml.md) ·
[ML crate](../g2g-ml/README.md) · [Object detection quick start](../README.md#detect-objects-with-onnx-runtime) ·
[RTSP inference example](pipelines.md#rtsp--decode--ml-preprocess--ort-inference--postprocess)

## 13. Embedded, web, and integrations

Use `g2g-mcu` and `g2g-mcugen` for static embedded graphs, or the browser
elements for WASM and WebCodecs. For an existing application, g2g also has
Python, C/C++, C#, Kotlin, and Swift bindings, plus a GStreamer bridge.
[Embedded design](../design/embedded.md) · [Board support](../MCU_BOARDS.md) ·
[Deployment targets](platforms.md) · [Bindings](getting-started.md#other-languages) ·
[GStreamer porting](../PORTING.md)
