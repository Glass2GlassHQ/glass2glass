# Getting started

Install g2g or build a Rust application with the published crates.

## Quick start

### Release binaries

Prebuilt `g2g-launch` and `g2g-inspect` for Linux, macOS (Intel and Apple
Silicon) and Windows (x64 and ARM64) are on each
[GitHub release](https://github.com/Glass2GlassHQ/glass2glass/releases/latest).
They need no codec libraries on the host. The Linux and macOS tarballs carry the
LGPL ffmpeg libraries in `lib/` next to the binaries, and the Windows release
carries the ffmpeg DLLs, so keep the folder together. The matching ffmpeg source
is a release asset. They leave out PipeWire and Pulse.

Each release also has `.deb` and `.rpm` packages for x86_64 and arm64, with the
same contents as the Linux tarballs. They install to `/opt/glass2glass`, put
`g2g-launch` and `g2g-inspect` in `/usr/bin` and install their bash completion.
The packages and tarballs need glibc 2.28 or newer, which includes RHEL 8.

```sh
sudo apt install ./glass2glass_*.deb
sudo dnf install ./glass2glass-*.rpm
```

On macOS, Homebrew installs the same binaries:

```sh
brew install Glass2GlassHQ/tap/glass2glass
```

On Windows, each release has an x64 and an ARM64 `.msi` that installs to
`Program Files` and adds the folder to `PATH`. It is unsigned, so SmartScreen warns when it starts.

The binaries are unsigned. macOS refuses to run one downloaded with a browser
until the quarantine flag is cleared:

```sh
xattr -dr com.apple.quarantine g2g-*-apple-darwin
```

On Windows, SmartScreen warns on the first run: pick More info, then Run anyway,
or run `Get-ChildItem -Recurse | Unblock-File` in the extracted folder.

### Install with Cargo

Install the launcher and element inspector. This Linux example uses the
[Wayland build dependencies](build.md#system-dependencies).

<!-- quickstart-check: tools -->
```sh
cargo install g2g-plugins --features std,wayland-sink,png --bin g2g-launch --bin g2g-inspect
g2g-launch "videotestsrc num-buffers=90 pattern=ball ! videoconvert ! autovideosink"
g2g-launch "videotestsrc num-buffers=1 pattern=ball ! videoconvert ! pngenc ! filesink location=ball.png"
```

The last line needs no display: it writes the first frame to `ball.png`.

To run the README's playback, editing, and streaming recipes with a
Cargo-installed launcher, enable `ffmpeg,vpx,opus,rtsp` in addition to the
features above. On Linux, enable `alsa-sink` for playback with audio. The
object detection recipe uses the separate `g2g-ml` example from a checkout.
[README quick start](../README.md#quick-start) ·
[Feature and dependency reference](build.md#feature-gated-elements)

### Rust quick start

A complete program:

<!-- quickstart-check: Cargo.toml -->
```toml
# Cargo.toml
[dependencies]
tokio       = { version = "1", features = ["macros", "rt-multi-thread"] }
g2g-core    = "0.20"
g2g-plugins = { version = "0.20", features = ["std", "wayland-sink"] }
```

`wayland-sink` links the Wayland and xkbcommon system libraries. Install the
packages in [System dependencies](build.md#system-dependencies) first.

<!-- quickstart-check: main.rs -->
```rust
// src/main.rs
use g2g_core::runtime::{parse_launch, run_graph, LatencyProfile};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

#[tokio::main]
async fn main() {
    // print warnings and errors, G2G_DEBUG=*:debug for more
    g2g_core::log::init_from_env();
    let registry = default_registry();
    let graph = parse_launch(
        &registry,
        "videotestsrc num-buffers=90 pattern=ball ! videoconvert ! autovideosink",
    )
    .expect("parse");
    run_graph(graph, &WallClock::new(), LatencyProfile::Live)
        .await
        .expect("run");
}
```

On a Wayland desktop this opens a window showing a bouncing ball. On macOS,
use the `metal-sink` feature instead of `wayland-sink`. With no display sink
feature, `autovideosink` becomes `fakevideosink` with a warning: the program runs to
the end and shows nothing.

### Other languages

The same pipelines run from Python, C, C++, C#, Kotlin and Swift. Each binding
takes a launch line and has the bus, `appsrc` and `appsink`.

- Python: `pip install glass2glass`, see [g2g-pyapi](../g2g-pyapi/README.md).
- Kotlin on Android: the AAR on each GitHub release. Kotlin on the JVM and
  Swift build from source, see [g2g-uniffi](../g2g-uniffi/README.md).
- C and C++: `cargo build --release -p g2g-capi` builds the library for
  `g2g.h` and `g2g.hpp`, see [g2g-capi](../g2g-capi/README.md).
- C#: [g2g-dotnet](../g2g-dotnet/README.md), on top of the C library.

## Migrating an existing pipeline?

Many `gst-launch-1.0` lines run unchanged through `g2g-launch` (installed in the
[quick start](#quick-start)):

<!-- quickstart-check: migrate -->
```sh
g2g-launch "videotestsrc num-buffers=30 ! videoconvert ! fakesink"
```

Element names mostly match, with aliases where they differ (`avdec_h264` to
`ffmpegdec`, `qtmux` to `mp4mux`, `autovideosink` to `waylandsink` / `kmssink` /
`d3d11videosink`,
`autovideosrc` to `v4l2src` / `libcamerasrc`, `autovideoconvert` to
`videoconvertscale`). Inline caps filters,
`tee name=t` fan-out, muxer fan-in, `decodebin` / `uridecodebin` / `playbin` /
`uriplaylistbin` / `fallbacksrc`, and `encodebin` / `transcodebin` / `uritranscodebin` all parse. An
`encodebin profile="video/x-matroska:video/x-vp8,width=1280,height=720,bitrate=2000000:audio/x-opus"`
expands into those encoders plus `matroskamux` and splices in the scaler a
pinned geometry needs. A line that does not port gets a hint:

```
$ g2g-launch videotestsrc ! theoraenc ! fakesink
parse error: unknown element: theoraenc
  hint: `theoraenc` has no g2g element: no Theora encoder; use `vpxenc` (VP8/VP9) or `av1enc`
```

- **`g2g-launch -t`** prints the tags the elements post on the bus, as `gst-launch-1.0 -t`
  does.
- **`g2g-launch -v`** prints each link's negotiated caps and memory domain,
  like `gst-launch -v`. `--dot` dumps a Graphviz graph. `--seek <seconds>`
  starts a file, HLS or DASH stream at that time, and `--seek-at` seeks once
  playback reaches a position. Live HLS and DASH take seeks inside their live
  window. `--trace run.json` writes each element's per-frame wait and work time
  for https://ui.perfetto.dev. `--profile gpus.json` (the `placement` feature)
  records each element's time, each GPU element's on its device, and the copy
  cost between GPUs. `--placement-profile gpus.json` then puts each element
  whose `device-id` is -1 on the GPU that minimizes per-frame latency, or with
  `--objective throughput` the load on the busiest GPU, copy link, element or
  runner thread.
- **`g2g-inspect`** is `gst-inspect-1.0`: list elements, dump one's properties
  and pads, or map a GStreamer name with `g2g-inspect --gst x264enc`.
  `--gst-scan app.c` scans an app's source for element names.
- **`g2g-discover clip.mkv`** is `gst-discoverer-1.0`: container, each stream's
  codec and shape, duration, and metadata, read from the demuxer's stream
  collection without decoding. `--json` for tooling. Local files only, any
  other URI scheme is refused. `--boxes` prints an MP4 file's box tree with
  each box's offset and size, like `MP4Box -diso`. `--units <track-id>` lists
  each sample's H.264 / H.265 NAL units or AV1 OBUs, like `MP4Box -dnal`.
  `g2g-discover master.m3u8 --mpd > master.mpd` writes a DASH manifest for the
  segments of an HLS playlist, a local file or an HTTP URL, like `MP4Box -mpd`.
- **`g2g-device-monitor`** is `gst-device-monitor-1.0`: cameras, audio
  devices, PipeWire nodes, and `Compute/GPU` devices, each with probed caps and
  the launch fragment that opens it. Filter by class
  (`g2g-device-monitor Video/Source`), `--json` for tooling, `--follow` for
  hotplug. Backends: V4L2 / ALSA / PipeWire / GPU on Linux, Media Foundation +
  WASAPI on Windows, AVFoundation + Core Audio on macOS. Each device id is
  what the element's selection property takes, so a saved launch line reopens
  the same hardware after a replug (`v4l2src device-id=`, since `/dev/videoN`
  is not stable). A V4L2 listing includes the controls and ranges
  `v4l2src extra-controls=` accepts.
- **`g2g-mcp`** (feature `mcp`) is a Model Context Protocol server over stdio,
  so an agent drives pipelines: inspect and validate a launch line, run one,
  keep one running and read its telemetry, bus events, logs and packet samples,
  set a property or splice a transform while it runs, read the records a
  `metasink` posts, snapshot a frame as PNG, cut a clip out of a file, and load
  the [sample pipelines](pipelines.md) as prompts. Captioning a frame with a VLM and
  searching an embedding index by text stay in gst-python-ml's `pyml-mcp`, which
  reads the same files. Install it with
  `cargo install g2g-plugins --features mcp --bin g2g-mcp`, then register it
  with `claude mcp add g2g -- g2g-mcp`.
- **`g2g-launch-py`** (crate `g2g-python`) is `g2g-launch` plus the hosted
  gst-python-ml elements. `--inspect`, `--docgen` and `--mcp` run the three
  tools above with `pyelement` / `pysrc` / `pyaggregator` included, and
  `--inspect pyelement module=m class=C` lists that class's own properties.
- **Incremental migration.** `g2g-bridge` embeds a g2g sub-graph in a
  GStreamer pipeline, and its `gst-analytics` feature carries GstAnalytics
  detections, classifications, tracking ids and masks across it both ways.
  `gstwrap` hosts an un-ported GStreamer element in a g2g graph. Both build
  on Linux and on Windows against the GStreamer MSVC install.

Full guide, with the equivalence cookbook and application / element porting:
[PORTING.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTING.md). Writing an element from scratch:
[AUTHORING.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/AUTHORING.md).
