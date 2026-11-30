# glass2glass (`g2g`)

[![CI](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml/badge.svg)](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml)

A pure-Rust multimedia graph framework. The core is `no_std`, `alloc`-optional,
sans-IO, and async, so one typed graph runs unchanged across
**MCU · RTOS · CPU · GPU · WASM**: a heap-free bare-metal Cortex-M at one end,
a GPU-resident server pipeline at the other. You write the graph once. The
deployment shell picks the executor and the hardware elements.

The name is the metric the project optimizes: **glass-to-glass latency**, from
photon capture to hardware presentation.

Architecture: [design/README.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/README.md). Developer tooling
(`cargo xtask`, the pipeline visualizer, the caps explainer, benchmarks):
[DEVTOOLS.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/DEVTOOLS.md).

Start here:

1. Run the [quick start](#quick-start).
2. Try pipelines with `g2g-launch` and look up elements with
   [`g2g-inspect`](https://github.com/Glass2GlassHQ/glass2glass/blob/master/DEVTOOLS.md#element-reference-g2g-inspect-and-the-web-page).
3. Write an element with [AUTHORING.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/AUTHORING.md).
4. Debug with [When a pipeline fails](https://github.com/Glass2GlassHQ/glass2glass/blob/master/DEVTOOLS.md#when-a-pipeline-fails).
5. Coming from GStreamer, read [PORTING.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTING.md).

Commands that start with `cargo run -p`, `cargo test -p`, `cargo xtask`, or a
`tools/` script run in a clone of this repository. The quick start below needs
only the published crates.

- [Quick start](#quick-start)
- [Portability: one pipeline, five targets](#portability-one-pipeline-five-targets)
- [Migrating an existing pipeline?](#migrating-an-existing-pipeline)
- [Changing a running pipeline](#changing-a-running-pipeline)
- [Scripting: config files and Rhai](#scripting-config-files-and-rhai)
- [Embedded: heap-free pipelines on a bare-metal MCU](#embedded-heap-free-pipelines-on-a-bare-metal-mcu)
- [The four pillars](#the-four-pillars)
- [Workspace](#workspace)
- [Build](#build)
- [Sample pipelines](#sample-pipelines)
- [Running smoke tests](#running-smoke-tests)
- [Android on-device testing](#android-on-device-testing)
- [Host validation](#host-validation)
- [System dependencies](#system-dependencies)
- [Layout](#layout)
- [License](#license)

## Quick start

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
packages in [System dependencies](#system-dependencies) first.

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

To run pipelines without writing a program, install the launcher and the
element inspector:

<!-- quickstart-check: tools -->
```sh
cargo install g2g-plugins --features std,wayland-sink,png --bin g2g-launch --bin g2g-inspect
g2g-launch "videotestsrc num-buffers=90 pattern=ball ! videoconvert ! autovideosink"
g2g-launch "videotestsrc num-buffers=1 pattern=ball ! videoconvert ! pngenc ! filesink location=ball.png"
```

The last line needs no display: it writes the first frame to `ball.png`.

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

### Other languages

The same pipelines run from Python, C, C++, C#, Kotlin and Swift. Each binding
takes a launch line and has the bus, `appsrc` and `appsink`.

- Python: `pip install glass2glass`, see [g2g-pyapi](g2g-pyapi/README.md).
- Kotlin on Android: the AAR on each GitHub release. Kotlin on the JVM and
  Swift build from source, see [g2g-uniffi](g2g-uniffi/README.md).
- C and C++: `cargo build --release -p g2g-capi` builds the library for
  `g2g.h` and `g2g.hpp`, see [g2g-capi](g2g-capi/README.md).
- C#: [g2g-dotnet](g2g-dotnet/README.md), on top of the C library.

## Portability: one pipeline, five targets

`g2g-core` is pure Rust, `no_std` with `alloc` optional, and sans-IO. The
graph, the element traits, `Caps` negotiation, and the runner are the same on
every target. Only the executor and the hardware elements change.

| Target | What runs | How |
| :--- | :--- | :--- |
| **MCU** | a heap-free static pipeline on bare-metal Cortex-M or RISC-V | no allocator linked, proven panic-free, KB-scale footprint budget. `g2g-mcu` supplies the peripheral elements. See [Embedded](#embedded-heap-free-pipelines-on-a-bare-metal-mcu). |
| **RTOS** | the same static pipeline under an RTOS task | bit-exact under bare-metal, Embassy, FreeRTOS, and Zephyr. `embassy-sync` stack channels via the `embassy` / `embassy-link` features. |
| **CPU** | the full media and protocol stack | Tokio, multi-thread on servers or current-thread on edge. |
| **GPU** | zero-copy hardware pipelines | frames stay in Vulkan / CUDA / wgpu / DMABUF domains: Vulkan Video decode to `wgpu::Texture`, NVDEC / NVENC, a CUDA to wgpu bridge. Embeds in an app's own wgpu device (`GpuContext::from_wgpu`, packaged for Bevy as `bevy-g2g`), or hands its device to the app, as `examples/g2g-egui-video` does for egui. `examples/g2g-gtk4-video` hands DMABUF frames to GTK4 as textures. |
| **WASM** | the same graph in the browser | `wasm32`, single-threaded, optionally in a Worker presenting to an `OffscreenCanvas`. WebCodecs H.264 / H.265 decode, WebGPU present, in-browser or server-offloaded ML. |

[PORTABILITY.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTABILITY.md) runs one detection-overlay pipeline, with its
processing stages defined once in `overlay_stages()`, on the native runner and
in the browser, and records the evidence for each target: Cortex-M footprint,
Embassy smoke, CPU render, GPU-resident wgpu, in-browser canvas.

OS-, GPU-, and device-coupled elements (camera, display, NVDEC / VA-API /
Vulkan Video, VideoToolbox, MediaCodec, ML device EPs) are **experimental**.
They compile and some have host tests, but their runtime is not a CI promise.
`g2g-inspect` prints `Stability      experimental` on those factories. See
[STABILITY.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/STABILITY.md).

### QNX

QNX is the POSIX microkernel used as the reference platform for ISO 26262 and
IEC 62304 certification. It runs on application processors, so it takes the
`std` path, not the MCU one. The current state is a compile-checked spike with
no QNX SDP (`cargo +nightly -Zbuild-std`): `g2g-core` (the no-alloc subset and
the full `alloc` + `runtime` layer), `g2g-mcu`, and the `g2g-plugins` `no_std`
baseline build for `aarch64-unknown-nto-qnx800` and `x86_64-pc-nto-qnx800`
with no code changes. Every OS element is gated on a specific `target_os`,
never `cfg(unix)`, so the Linux hardware paths stay out of the `nto` build.
The roadmap for `std` transports and a QNX Screen sink is in
[PORTABILITY.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTABILITY.md#spike-qnx-safety-certified-rtos).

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
`autovideosrc` to `v4l2src` / `libcamerasrc`). Inline caps filters,
`tee name=t` fan-out, muxer fan-in, `decodebin` / `uridecodebin` / `playbin` /
`fallbacksrc`, and `encodebin` / `transcodebin` all parse. An
`encodebin profile="video/x-matroska:video/x-vp8,width=1280,height=720,bitrate=2000000:audio/x-opus"`
expands into those encoders plus `matroskamux` and splices in the scaler a
pinned geometry needs. A line that does not port gets a hint:

```
$ g2g-launch videotestsrc ! theoraenc ! fakesink
parse error: unknown element: theoraenc
  hint: `theoraenc` has no g2g element: no Theora encoder; use `vpxenc` (VP8/VP9) or `av1enc`
```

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
  other URI scheme is refused.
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
  the README's sample pipelines as prompts. Captioning a frame with a VLM and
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

## Changing a running pipeline

You can add, remove and replace elements while a pipeline plays. Start the run
with `run_mutable` and you get a `GraphMutator` back along with the run future.
Keep polling the run, and make your edits from another task or from the other
side of a `join!`:

```rust
use std::time::Duration;

use g2g_core::property::PropValue;
use g2g_core::runtime::{parse_element, parse_launch, LatencyProfile, RunBuilder};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::{default_registry, mutator_with_defaults};

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let registry = default_registry();
    let graph = parse_launch(
        &registry,
        "videotestsrc name=src num-buffers=300 ! clocksync ! autovideosink",
    )
    .expect("parse");
    let clock = WallClock::new();
    let (mutator, run) = RunBuilder::new(graph, &clock, LatencyProfile::Live).run_mutable();
    let mutator = mutator_with_defaults(mutator);

    let edits = async {
        tokio::time::sleep(Duration::from_secs(2)).await;
        let flip = parse_element(&registry, "videoflip method=rotate-180").expect("parse");
        let flip_name = mutator.insert_after("src", flip).await.expect("insert");

        tokio::time::sleep(Duration::from_secs(2)).await;
        let mirror = PropValue::Str("horizontal-flip".into());
        mutator.set_property(&flip_name, "method", mirror).await.expect("set");

        tokio::time::sleep(Duration::from_secs(2)).await;
        mutator.remove(&flip_name).await.expect("remove");
    };
    let (result, ()) = tokio::join!(run, edits);
    result.expect("run");
}
```

After two seconds the picture turns upside down. Two seconds later it switches
to a mirror image, and after two more it goes back to normal. The stream never
stops and no frame is dropped. `clocksync` plays the test pattern at its frame
rate. Without it all 300 frames would be done before the first edit.

You refer to elements by name. Give them one with `name=` in the launch line.
Anything unnamed gets the element type plus a number, like `VideoFlip0`. Every
insert returns the name of the element it added, and that's what you pass to
`remove` or `set_property` later.

An edit happens between two frames, the next time the element just upstream of
it sends something. If that element is stuck, say a network source that lost
its feed, the edit waits for it. `mutator_with_defaults` caps that wait at 5 s
and then fails with `TimedOut`. It also adds a `videoconvert` or
`audioconvert` after an inserted element whose output format the rest of the
pipeline can't take. A bare `GraphMutator` waits as long as it takes and
refuses the format change instead.

Every edit is checked against the format flowing on that link before anything
moves. If the check fails you get a `MutationError`, and the pipeline keeps
running exactly as before. A remove lets the element finish the frames it is
already holding before its neighbours are joined up. If the element was
changing the format and the next one can't take the original, the remove is
refused and the element stays in.

| Method | What it does |
| :--- | :--- |
| `insert_after(node, element)` | Adds `element` on the link leaving `node` and returns its name. |
| `insert_before(node, element)` | Adds `element` on the link coming into `node`. A tee or demux branch is reached this way, by naming the element at the far end of the branch. |
| `insert_chain_after` / `insert_chain_before` | The same for several elements, all or none. `parse_chain(&registry, "identity ! valve")` builds the list. |
| `validate_insert_after` / `validate_insert_before` | Runs an insert's checks without changing anything. |
| `remove(node)` | Takes a transform out and hands it back to you. |
| `replace_source(node, source)` / `replace_sink(node, sink)` | Swaps out the element at either end and hands the old one back. The old sink gets its queued frames and an end of stream first, so a file sink finishes its file. |
| `add_branch(tee, chain)` / `remove_branch(sink)` | Adds a branch under a tee, ending in its own sink, or drops one. |
| `add_input(muxer, source)` | Connects a new source to a free input of a muxer. |
| `set_property(node, name, value)` / `get_property(node, name)` | Reads or writes a property on a running transform or sink. |

The errors you'll see most are `UnknownNode` (no element has that name),
`NotMutable` (that spot can't be edited) and `DownstreamRefused` (the elements
below won't accept the new format). `GraphEnded` means the run is already over.
A tee, demux or muxer has several links on one side, so naming it there
doesn't say which link you mean, and you get `NotMutable`. Name the element at
the other end of the link instead.

To replace a transform with a different one, `remove` it and `insert_after`
its upstream neighbour. If you know when you build the graph that one element
will be swapped often, wrap it in an `ElementSlot` and call `swap` through its
`SwapHandle`. That switch is immediate and doesn't wait for a frame, but
nothing checks the format for you: call `configure_pipeline` on the new element
with the link's current caps before you swap it in.

The thread-per-arm runner works the same way through `run_threaded_mutable`.
The Python, C, C++, C#, Kotlin and Swift bindings have the same operations minus the validate calls,
and take launch-line text for the elements ([g2g-pyapi](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-pyapi/README.md),
[g2g-capi](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-capi/README.md),
[g2g-dotnet](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-dotnet/README.md),
[g2g-uniffi](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-uniffi/README.md)). The `g2g-mcp` server can edit a running
pipeline too.
[examples/g2g-mutate-demo](https://github.com/Glass2GlassHQ/glass2glass/tree/master/examples/g2g-mutate-demo) does this to a live RTSP
feed in a window. If you're coming from GStreamer pad probes, PORTING.md §5.2
maps each recipe to its call here.

## Scripting: config files and Rhai

A launch string is the one-liner. Three more surfaces build on the same
registry and negotiation, so any element, caps, or policy works in each:

- **Declarative graphs (JSON / YAML), `--graph`.** `nodes` and `edges`, a
  `{ id, caps }` capsfilter shorthand, and a top-level `pipeline:` escape
  hatch. Roles follow link degree (source, sink, muxer, auto-tee), and property
  values are typed by the target element as in a launch string.

  ```sh
  cargo install g2g-plugins --features declarative-yaml --bin g2g-launch
  g2g-launch --graph pipe.yaml
  ```
  ```yaml
  # pipe.yaml
  nodes:
    - { id: src,  element: videotestsrc, props: { num-buffers: 30 } }
    - { id: cf,   caps: "video/x-raw,format=NV12" }   # a capsfilter shorthand
    - { id: sink, element: autovideosink }
  edges:
    - { from: src, to: cf }
    - { from: cf,  to: sink }
  ```

- **Rhai builder scripts, `--script`.** A document is a fixed graph. A script
  computes one, with loops, parameters, and conditionals, through a builder
  API (`add` / `caps` / `set` / `link` / `link_leaky`) that emits the same
  graph model. Rhai is pure Rust, so this runs on the same wasm and embedded
  targets as the core (`--features script-rhai`).

  ```rhai
  // Fan N cameras into one funnel, sized at runtime.
  add("funnel", "mix");
  for i in 0..num_cams { let id = "cam" + i; add("rtspsrc", id); set(id, "location", cams[i]); link(id, "mix"); }
  add("autovideosink", "screen"); link("mix", "screen");
  ```

- **`scriptelement`: per-frame logic in Rhai.** A raw-video transform whose
  `process(frame)` runs on every frame, the pure-Rust cousin of `pyelement`.
  `frame` is a zero-copy handle to the live buffer.

  ```
  g2g-launch videotestsrc ! scriptelement script="fn process(f){ f.invert(); }" ! autovideosink
  ```
  ```rhai
  fn process(frame) {
      // frame.width / .height / .format / .pts / .sequence / .len
      frame[3] = 128;          // per-pixel edit in place (interpreted)
      frame.invert();          // whole-frame native ops: fill(v) / invert() / apply_lut(lut)
  }
  ```

  The script is the control plane and native code is the data plane, as in
  NumPy. A per-pixel Rhai loop over an HD frame takes seconds, so use the
  script for logic, metadata, and small regions. Whole-frame work goes through
  the native ops (`invert()` is about 1 ms per frame), and a per-value
  transform (brightness, gamma, threshold) is a 256-entry `apply_lut(lut)`.
  Heavy per-pixel math needs a compiled element.

- **`scriptrouter`: script-decided routing to N outputs.** A 1-to-N demux
  whose `route(frame)` returns the output port for each buffer: an index, a
  negative number to drop it, or an array like `[0, 1]` to multicast one buffer
  to several ports. With an `appsink channel=...` on each branch, every channel
  is pulled live from Python, C, or Rust like a GStreamer `appsink`. It is
  media-agnostic. `route` reads `frame.pts` / `.sequence` / `.keyframe` / `.len`
  and can peek bytes with `frame[i]`.

  ```
  # Split an audio stream to two consumers by parity; pull each from your app.
  g2g-launch whepsrc uri=... ! opusdec ! audioconvert ! \
    scriptrouter name=r script="fn route(f){ f.sequence % 2 }" \
    r.0 ! appsink channel=even   r.1 ! appsink channel=odd
  ```
  ```python
  even, odd = g2g.AppSink("even"), g2g.AppSink("odd")   # pull() each, feed anywhere
  ```

  End-to-end demo with two pull channels drained live, in a clone:
  `cargo run -p g2g-plugins --features script-rhai --example scriptrouter_appsink_egress`

## Embedded: heap-free pipelines on a bare-metal MCU

The MCU build is the same graph with a hard guarantee: `alloc` is an optional
feature and the default build links no allocator. That fits safety-critical,
no-heap targets (MISRA, certification processes).

- **Static element model.** A heap-free pipeline is a compile-time-static
  graph of concrete typed elements (`g2g_core::staticelem`: `StaticSource` /
  `StaticTransform` / `StaticSink` with `async fn` in trait, const-arity
  runners, a `Chain` combinator). Every stage's future is unboxed, with no
  `dyn`, no `Box`, and no allocation. Buffers are lent zero-copy from a
  const-generic `StaticLendRing` sized at compile time. The dynamic runner
  keeps the same steady-state contract on the host: `run_graph` processes 100k
  frames without a per-frame heap allocation (counting-allocator test).
- **CI-checked guarantees.** The linked archive carries zero allocator
  symbols and zero panic symbols (`tools/noalloc-check.sh`). A gc-sectioned
  ELF is measured for ROM, static RAM, and worst-case stack against a budget
  (`tools/footprint-report.sh`). The pipeline then runs on emulated Cortex-M
  (`tools/qemu-check.sh`) with a per-frame timing and jitter report under
  deterministic QEMU `-icount` (`tools/timing-report.sh`). App code on this
  surface needs no `unsafe`.
- **One graph, four executors.** The same static pipeline runs bit-exact under
  a bare poll loop, Embassy, FreeRTOS (C-ABI staticlib), and Zephyr (a module
  the app lists in its west manifest).
- **C integration in both directions.** A C or RTOS app links the pipeline as
  a static library and calls in. Or existing C drivers are the peripheral:
  `g2g-mcu::cffi`'s `CFrameGrabber` / `CPacketSender` wrap C capture and send
  function pointers, and `step_source_sink` returns to the superloop after
  each frame. Proven from a real C caller in `examples/g2g-cffi`, heap-free
  and panic-free.
- **`g2g-mcu` peripheral elements.** Written against `embedded-hal` traits
  rather than chip registers, so the driver logic is host-tested with mock
  peripherals and a board port is the vendor HAL's trait impls:
  `SpiDisplaySink` (ST7789 / ILI9341, whole-frame or banded for panels too
  large to ring-buffer), `GrabberSrc` (DCMI/CSI camera), `PcmSink` (I2S/SAI),
  fixed-point G.711 and IMA ADPCM codecs (bit-exact vs ffmpeg), the
  `HwJpegDec` / `HwH264Enc` hardware codec seams, `YuyvToI420`, and `RtpSink`.
- **Interrupt/DMA capture.** `SpscFrameRing` is a lock-free, heap-free
  single-producer/single-consumer FIFO that a DMA-completion ISR fills while
  the pipeline drains it (`SpscCaptureSrc`, sleeping on `wfi` between frames).
  A full ring drops and counts, never stalls the interrupt. Atomic load/store
  only, so it works on cores without CAS (`thumbv6m`).
- **Fault recovery.** `g2g_core::supervise` turns a peripheral fault into a
  bounded action: a `FaultPolicy` picks retry, skip, reset, or escalate, a
  `Recover` seam re-initializes the stage, and a `Watchdog` is petted only on
  real forward progress, so an escalated pipeline lets the hardware watchdog
  reset the chip. A `SupervisorReport` accounts every fault for the safety
  case.
- **RTP ingress and jitter buffer.** `RtpSrc` parses RTP with the
  bounds-checked header parser shared with the std depayloader, a heap-free
  `JitterBuffer<N, BYTES>` reorders by sequence number and counts reorder /
  duplicate / late / loss, and `G711Dec` decodes.
- **I2C sensors and UART.** `Sht3xSrc` is an SHT3x temperature/humidity
  driver over `embedded-hal` I2C (single-shot command, CRC-8 checked against
  the datasheet vector, fixed-point conversion). `UartSink` / `UartSrc` carry
  byte streams over serial.
- **Safety case.** [`docs/safety/`](https://github.com/Glass2GlassHQ/glass2glass/tree/master/docs/safety) holds a requirements
  traceability matrix (15 requirements, each linked to the proof script, test,
  or CI job that verifies it) and a safety manual (conditions of use,
  assumptions, the `unsafe` inventory). `tools/traceability-check.sh` fails CI
  if cited evidence goes missing. `tools/qualification-kit.sh` runs the whole
  proof set into one report. Pre-1.0 and emulated, so this is a down payment
  on a functional-safety case, not a certificate.
- **ARM, RISC-V and Xtensa.** The no-alloc core and `g2g-mcu` build unchanged for
  `riscv32imafc` (ESP32-P4 class). The symbol proofs and the footprint report
  run on both `thumbv7em` and RISC-V, and the heap-free, panic-free proof also
  runs on the ESP32-S3 (Xtensa). `examples/g2g-esp32s3` runs those graphs on a
  XIAO ESP32S3 Sense with checksums matching the host.
  `examples/g2g-stm32mp2-m0plus` runs the heap-free display pipeline on the
  STM32MP257's Cortex-M0+ (`thumbv6m`), loaded from Linux on the same chip.
  [MCU_BOARDS.md](MCU_BOARDS.md) lists each board g2g has run on and what it
  could do next. The `alloc` core builds for targets without 64-bit atomics.
- **TinyML inference.** `TensorInference` runs a model on each `Caps::Tensor`
  frame through a `TensorModel` backend seam, output into a static ring slot.
  A C runtime links in through `CTensorModel`. On the ESP32-S3 that is TFLite
  Micro with Espressif's ESP-NN kernels, built outside ESP-IDF. `MicroFrontend`
  (the TFLite Micro audio frontend, bit-exact with TensorFlow's),
  `LogMelSpectrogram`, `ImageResize` and `Int8Quantize` are the heap-free audio
  and vision front ends. A keyword graph (spoken clip -> `MicroFrontend` -> int8
  features) gives the same features on the host and on emulated Cortex-M4. On a
  XIAO ESP32S3 Sense the micro_speech model detects spoken yes and no live from
  the microphone, and person_detect runs on the OV3660 camera while the frames
  stream over WiFi as RFC 4175 RTP to a host window.
- **Reference deterministic-audio graph.** `capture -> convert -> resample ->
  mix -> encode -> RTP` as one static heap-free pipeline, fully fixed-point,
  so its RTP wire bytes are bit-exact on every target. Pinned by a host test
  against an independent float reference and re-verified on all four
  executors.

The capture, fault-recovery, RTP ingress, and sensor pipelines each run on
emulated Cortex-M in CI, checked bit-exact against a synchronous or in-order
reference.

**`g2g-mcugen`, the host graph compiler.** A declarative graph document
compiles to the monomorphized static pipeline, with every ring sized from the
graph's frame geometry and the total ring memory reported. It covers an audio
catalog and a video / display one:

```yaml
# camera -> SPI panel, one static pipeline. `g2g-mcugen display.yaml -o graph.rs`
name: display
frame_ns: 33333333   # ~30 fps
frames: 64
nodes:
  - { id: cam,  element: grabbersrc,     props: { width-px: 4, height-px: 4, format: rgba8888 } }
  - { id: disp, element: spidisplaysink, props: { driver: st7789, width-px: 4, height-px: 4 } }
edges:
  - { from: cam, to: disp }
```

A mis-wired graph (an encoder fed the wrong sample width, a mixer whose inputs
disagree, a display fed the wrong pixel format) is rejected before any Rust is
emitted. The generated pipeline reproduces the hand-written reference's wire
output byte-for-byte, checked in CI for both catalogs by
`tools/mcugen-check.sh`.

## The four pillars

1. **Async execution.** Every element is a cooperative `Future`. The
   framework is runtime-agnostic: Tokio on servers, Embassy on RTOS,
   `wasm-bindgen-futures` in the browser.
2. **Hardware-first, zero-copy.** Buffers live in DMABUF / Vulkan / CUDA /
   D3D11 / WebGPU memory domains. Negotiation settles a zero-copy path per
   link where one exists and auto-plugs a converter where none does, so every
   remaining copy is explicit (`g2g-launch -v` shows each link's domain).
3. **`no_std`, `alloc`-optional, sans-IO core.** The same pipeline shape runs
   on a bare-metal Cortex-M with no heap, an RTOS (Embassy / FreeRTOS /
   Zephyr), a multi-threaded server, a GPU-resident pipeline, or `wasm32`
   (see [Portability](#portability-one-pipeline-five-targets)).
4. **First-class ML.** Tensor allocation, reshaping, and pipeline batching are
   part of graph orchestration.

## Workspace

| Crate | Role | Profile |
| :--- | :--- | :--- |
| `g2g-core` | Traits, `Frame` / `PipelinePacket`, caps algebra, clock, runner, static element model. | `no_std`, `alloc` optional |
| `g2g-mcu` | Heap-free MCU peripheral elements (SPI display, camera / PCM capture, I2C sensor, UART, G.711 / ADPCM codecs, hardware JPEG / H.264 seams, RTP egress + ingress, jitter buffer, fault-recovery watchdog, TinyML inference with log-mel / resize / int8 preprocessing) over `embedded-hal` and C-callback seams. | `no_std`, no alloc |
| `g2g-mcugen` | Host graph compiler: a declarative MCU graph (YAML / JSON) to a monomorphized heap-free static pipeline. | `std` (host tool) |
| `g2g-plugin` | SDK for dynamically loadable plugins: same-toolchain (`declare_plugin!` + ABI tag) and the frozen C ABI v2 for cross-toolchain Rust and plain-C plugins. | `no_std + alloc` |
| `g2g-plugins` | Sources, sinks, and transforms (RTSP, RTP, HTTP / HLS / DASH / RTMP, V4L2 / PipeWire / MF capture, ffmpeg, VAAPI, MF, VideoToolbox, MediaCodec, Wayland, KMS, WASAPI, ALSA / PulseAudio / PipeWire audio, compositor, Embassy, web), container mux / demux, codec parsers and encoders, the tag system, and the `gst-launch` text DSL. | mixed |
| `g2g-ml` | ORT, Burn, `WgpuPreprocess`, `TensorPostprocess`, multi-stream tensor batcher. | `std` |
| `g2g-bridge` | GStreamer C-FFI bridge. | `std` |
| `g2g-python` | Hosts gst-python-ml elements in-process (embedded CPython via pyo3). | `std` |
| `g2g-capi` | C ABI (cdylib / staticlib + `g2g.h`): pipelines, bus, appsrc / appsink from any language. | `std` |
| `g2g-pyapi` | Python (pyo3) bindings: pipelines, bus, appsrc / appsink. | `std` |
| `g2g-player` | Embeddable player in the style of libmpv: load a URI or launch line, play, pause, seek, observe properties, draw video into the host's OpenGL framebuffer or wgpu texture. | `std` |
| `g2g-uniffi` | Kotlin and Swift bindings (UniFFI): pipelines, bus, appsrc / appsink, and Android display through `surfacesink`. | `std` |

## Build

Stable Rust, `resolver = "2"`. MSRV 1.95, except `g2g-core`, `g2g-mcu`,
`g2g-mcugen`, and `g2g-plugin`, which build on 1.86 so a vendor-pinned
toolchain can consume the portable core (see `STABILITY.md`). In a clone:

```sh
cargo check --workspace          # no_std baseline
cargo test  --workspace          # default test suite (no platform features)
cargo clippy --workspace --all-targets
```

### Feature-gated elements

| Element | Feature | Platform / system dep |
| :--- | :--- | :--- |
| `RtspSrc` (video) / `RtspSrcN` (video + audio, plus the ONVIF analytics metadata track under `onvif-metadata=true`) | `rtsp` | retina |
| `RtspClientSink` (`rtspclientsink`: publishes H.264 / H.265 + AAC / Opus to an RTSP server with ANNOUNCE / RECORD, TCP-interleaved or UDP, Basic / Digest auth, RTCP sender reports, keepalive, reconnect) | `rtsp-client-sink` | none |
| `RtspServerSink` (serves the pipeline's H.264, and an ONVIF metadata track on a second pad, to RTSP players) / `RtspServerSrc` (`rtspserversrc`: records a publisher's H.264 / H.265, plus its AAC on a second pad in sync by RTCP sender reports, over UDP or TCP-interleaved) / `RtspServerSrcN` (one video publisher per pad, concurrently) | `rtsp-server` | none |
| `OnvifSrc` (camera discovery + stream-URI resolution) / `OnvifMetadataParse` / `OnvifMetadataCombiner` / `RelationMeta2OnvifMeta` / `OnvifMetadataExtractor` | `onvif` | reqwest + roxmltree |
| `H264Parse` | (default) | none |
| `FfmpegH264Dec` (sw / `NvdecCuvid` / `NvdecCuda` / `Vaapi`) | `ffmpeg` | Linux + libavcodec, or Windows + a shared ffmpeg named by `FFMPEG_DIR` |
| `FfmpegVideoEnc` (`x264enc`, `ffmpegenc`), and `vah264enc` / `vah265enc` / `vaav1enc` on VA-API GPUs | `ffmpeg` | Linux + libavcodec (+ the GPU's VA-API driver), or Windows + a shared ffmpeg named by `FFMPEG_DIR` |
| `OpenH264Dec` / `OpenH264Enc` (`openh264dec` / `openh264enc`, `num-slices` encodes the slices on separate threads) | `openh264` | Linux, OpenH264 built from source |
| `AacDec` / `MpegAudioDec` (`aacdec` / `mpegaudiodec`, AAC-LC and MP2 / MP3 in pure Rust via symphonia) | `aac-decode`, `mpeg-audio-decode` | none |
| `MpeghDec` / `MpeghUiManager` (`mpeghdec` / `mpeghuimanager`: MPEG-H 3D Audio from MP4 `mha1` / `mhm1` or MPEG-TS, decoded to a CICP speaker layout with loudness and DRC control, and user interactivity through ActionEvent XML) | `mpegh` | Linux + Fraunhofer's mpeghdec built from source (see [MPEG-H](#mpeg-h)) |
| AVI / QuickTime / Matroska streams g2g has no caps type for (Cinepak, Indeo, Ut Video, QuickTime RLE, ADPCM, MACE, ...), demuxed under their container tag and decoded by `ffmpegdec` / `ffmpegaudiodec` | `ffmpeg-long-tail` | Linux + libavcodec + libavformat |
| `MfDecode` / `MfEncode` / `MfAacEncode` / `MfAacDecode` | `mf-decode`, `mf-encode`, `mf-aac` | Windows + Media Foundation |
| `D3D12H264Dec` (`d3d12h264dec`: 8-bit 4:2:0 H.264 on the D3D12 video decode API, zero-copy NV12 wgpu textures or system memory) | `d3d12-decode` | Windows + a GPU with D3D12 video decode |
| `V4l2SlH264Dec` (`v4l2slh264dec`: 8-bit 4:2:0 H.264 on a V4L2 stateless decoder such as Hantro, zero-copy NV12 dma-bufs or system memory) | `v4l2` | Linux + a stateless decoder with a media controller |
| `V4l2SlH264Enc` / `V4l2SlVp8Enc` (`v4l2slh264enc` / `v4l2slvp8enc`: NV12 or YUY2 to H.264 or VP8 at a constant quantizer or bitrate on a V4L2 stateless encoder such as Hantro H1, dma-bufs imported with no copy) | `v4l2` | Linux + a stateless encoder with ST's downstream encode controls |
| `VtDecode` / `VtEncode` (H.264 / H.265, H.265 with alpha from BGRA, zero-copy `CVPixelBuffer` output via `cv-output`) | `vtdecode`, `vtencode` | macOS + VideoToolbox |
| `AtEnc` (`atenc`: PCM to ADTS AAC-LC, mono or stereo) | `audiotoolbox-aac` | macOS + AudioToolbox |
| `MediaCodecDec` (H.264 / H.265, zero-copy GPU output via `with_gpu_output`) | `mediacodec`, `mediacodec-wgpu` | Android + NDK MediaCodec (+ wgpu / Vulkan for GPU output) |
| `WaylandSink` (the compositor's `wl_shm` formats from system memory, its linear dma-buf formats zero-copy) | `wayland-sink` | Linux + Wayland |
| `KmsSink` | `kms-sink` | Linux + libdrm, needs DRM master / tty |
| `D3D11Sink` (`d3d11videosink`: owns its window, any raw format from system memory or zero-copy NV12 from D3D11 textures) | `d3d11-sink` | Windows |
| `MetalVideoSink` (zero-copy from `CVPixelBuffer`) | `metal-sink` | macOS + Metal |
| `WgpuPresentSink` (`wgpusink`: owns its Wayland or Win32 window, presents GPU-resident frames with no upload) | `wgpu-present` | Linux + Wayland, or Windows |
| `NvDec` (native NVDEC H.264 / H.265 / VP9 / AV1 to CUDA NV12 or 10-bit P010) | `nvdec` | Linux or Windows + NVIDIA driver (libnvcuvid / nvcuvid.dll) |
| `NvEnc` (native NVENC CUDA NV12 / P010 to H.264 / H.265, incl. HEVC Main 10) | `nvenc` | Linux or Windows + NVIDIA driver (libnvidia-encode / nvEncodeAPI64.dll) |
| `CudaDownload` (CUDA to System), `CudaUpload` (System to CUDA, offering pinned host buffers upstream) | `cuda` | Linux or Windows + NVIDIA driver (libcuda / nvcuda.dll) |
| `HipUpload` (System, CUDA or a dma-buf to HIP, offering pinned host buffers upstream and importing linear dma-bufs on AMD), `HipDownload` (HIP to System or CUDA) | `hip` | Linux + ROCm (libamdhip64) or the NVIDIA driver (libcuda) |
| `HipConvertScale` (`hipconvertscale`: format conversion, scaling and `video-direction` rotation on HIP, including planar and float RGB for model input; `hipconvert` and `hipscale` do one of the two) | `hip` | Linux + ROCm (libamdhip64, libhiprtc) or NVIDIA (libcuda, libnvrtc) |
| `HipCompositor` (`hipcompositor`: picture-in-picture and grids of Hip inputs in any `hipconvertscale` format, on the GPU) | `hip` | Linux + ROCm (libamdhip64, libhiprtc) or NVIDIA (libcuda, libnvrtc) |
| `WgpuDownload` (`wgpudownload`: wgpu texture or buffer to System), `WgpuUpload` (`wgpuupload`: System to wgpu buffer) | `wgpu-sink` | wgpu adapter |
| `WgpuBayer2Rgb` (`wgpubayer2rgb`: system-memory Bayer to an RGBA wgpu texture, the same output as `bayer2rgb`) | `wgpu-sink` | wgpu adapter |
| `CudaGlSink` (CUDA-GL present), `CudaKmsSink` (CUDA-GL on KMS) | `cuda-gl`, `cuda-kms` | Linux + NVIDIA + EGL + GL (+ libdrm for KMS) |
| `CudaToWgpu` / `WgpuToCuda` (zero-copy bridge) | `cuda-wgpu` | Linux + NVIDIA + Vulkan |
| `UdpSink` + H.264 / Opus RTP packetizer, or raw datagrams (`multiudpsink` `clients=`) | `udp-egress` | none |
| `UdpSrc` (`udpsrc2` alias: H.264 / H.265 / Opus / AAC (RFC 3640 or RFC 6416 MP4A-LATM, from an SDP) RTP ingest + jitter buffer + RTCP / NACK, or raw MPEG-TS datagrams; batched reads, GRO, kernel timestamps, source-specific multicast on several interfaces, a `ReceiveTimeout` bus message after `timeout` with no data) | `udp-ingress` | none |
| `SrtpEnc` / `SrtpDec` (RFC 3711 / RFC 7714 SRTP and SRTCP, per-SSRC receive contexts) | `srtp` | none |
| `DtlsSrtpEnc` / `DtlsSrtpDec` (DTLS-SRTP handshake over the media socket keys SRTP) | `dtls-srtp` | none |
| `SrtSrc` / `SrtSink` (SRT caller, listener and rendezvous, AES-128 / 192 / 256 via `passphrase` and `pbkeylen`, gst's `uri`, a listener that accepts callers by `streamid`) | `srt` | none |
| `RistSink` / `RistSrc` (RIST Simple Profile: MPEG-TS over RTP with NACK retransmission) | `rist` | none |
| `TcpServerSrc` / `TcpClientSrc` / `TcpServerSink` / `TcpClientSink` | `tcp` | none |
| `HttpServerSink` (`httpserversink`: streams MPEG-TS, fMP4 or Matroska to HTTP clients, a late client starting at the next keyframe) | `http-server` | none |
| `IcecastSink` (`icecastsink`: MP3, AAC, FLAC or Ogg audio to an Icecast mount over `ice+http` or `ice+https`, reconnecting with the stream headers resent) | `icecast` | url, rustls |
| `ShmSink` / `ShmSrc` (GStreamer's `shm` protocol: shared-memory frames + unix control socket) | `shm` | Linux |
| `UnixFdSink` / `UnixFdSrc` (GStreamer's `unixfd` protocol: memfd / dma-buf descriptors over a unix socket) | `unixfd` | Linux |
| `IpcPipelineSink` / `IpcPipelineSrc` (run part of a graph in a child process over a socket descriptor, the child following the parent's state, everything it sends validated) | `ipcpipeline` | unix |
| `RtmpSrc` (RTMP publisher ingest) | `rtmp` | none |
| `WebRtcSink` (WHIP egress) / `WebRtcWhepSrc` (WHEP ingest), H.264 / VP8 / VP9 / H.265 / AV1 + Opus: ICE / DTLS / SRTP, trickle ICE + ICE restart, WHIP reconnect, NACK / RTX, live stats handle | `webrtc` | str0m (rust-crypto) + reqwest |
| `WhipServerSrc` (WHIP server ingest: a browser or `webrtcsink` publishes into the graph, CORS, trickle ICE, ICE restart, HTTPS, a pad pair per publisher, live stats handles) | `webrtc` | str0m |
| `WebRtcDataSrc` / `WebRtcDataSink` (P2P data channels on SCTP) | `webrtc` | str0m |
| `MoqtSink` (MoQ Transport draft-16/18 publisher: fMP4 to groups / objects over WebTransport, subgroup streams or datagrams) | `moqt` | web-transport-quinn |
| `MoqtSrc` (MoQ Transport draft-16/18 subscriber: catalog read, stream + datagram reassembly to fMP4, or a moq.dev `.hang` broadcast's H.264 / H.265 video) | `moqt` | web-transport-quinn, serde_json |
| `LiveKitSink` (publish into a LiveKit room: JWT + protobuf signalling) | `webrtc-livekit` | + tokio-tungstenite |
| `LiveKitDataSink` / `LiveKitDataSrc` (LiveKit user data packets as a data-only room participant: topic, reliable or lossy, destination identities) | `webrtc-livekit` | + tokio-tungstenite |
| `KvsWebRtcSink` / `KvsWebRtcSrc` (Amazon Kinesis Video Streams WebRTC signalling: SigV4-signed WebSocket, master answers a viewer's offer, TURN from the service) | `webrtc-kvs` | + tokio-tungstenite + serde_json + base64 |
| `JanusVrSink` / `JanusVrSrc` (publish into or subscribe from a Janus VideoRoom: JSON WebSocket signalling, keepalive, unpublish + leave on EOS) | `webrtc-janus` | + tokio-tungstenite + serde_json |
| `HttpSrc` (HTTP(S) byte-stream source) | `http-src` | reqwest |
| `HlsSrc` (TS + fMP4 / CMAF, live, LL-HLS parts + blocking reload, AES-128 / SAMPLE-AES, a warning when a live playlist stops updating) | `hls` | reqwest + aes |
| `DashSrc` (`SegmentTemplate` / `SegmentTimeline`, live, CMAF chunked low latency) | `dash` | reqwest + roxmltree |
| `V4l2Src` | `v4l2` | Linux + V4L2 (`/dev/videoN`) |
| `WasapiSink` / `WasapiSrc` | `wasapi-sink`, `wasapi-src` | Windows |
| `AlsaSink` | `alsa-sink` | Linux + libasound at run time |
| `PulseSink` | `pulse-sink` | Linux + libpulse |
| `PipeWireSink` / `PipeWireSrc` (audio) | `pipewire` | Linux + libpipewire |
| `PipeWireVideoSrc` (video capture, `io-mode=mmap` or `dmabuf`) | `pipewire` | Linux + libpipewire |
| `PipeWireVideoSink` (`pipewirevideosink`: publishes video as a PipeWire camera node that other applications capture from) | `pipewire` | Linux + libpipewire |
| `PipeWireVideoSrc portal=true` (screen capture via xdg-desktop-portal) | `portal` | Linux + libpipewire + a desktop portal |
| `XImageSrc` (`ximagesrc`: X11 screen, region or window capture over MIT-SHM, with the pointer drawn in) | `x11` | Linux + an X server |
| `WaylandDisplaySrc` (`waylanddisplaysrc`: a headless Wayland compositor that apps connect to, producing its picture as RGBA frames, a dma-buf from a GPU render node or system memory, and taking keyboard and pointer input) | `display` (in `g2g-wayland-display`, unpublished) | Linux + libpixman + libgbm |
| `DeckLinkVideoSink` / `DeckLinkAudioSink` / `DeckLinkVideoSrc` / `DeckLinkAudioSrc` (SDI output and synchronized video and PCM capture for Blackmagic Design DeckLink) | `decklink` | Linux + a C++ compiler at build, the Desktop Video driver at run time |
| `MfVideoSrc` (camera) | `mf-video-src` | Windows + Media Foundation |
| `Av1Enc` (pure-Rust `rav1e`) | `av1-encode` | none |
| `VpxEnc` (VP8 / VP9 via libvpx, in the Linux, macOS and Windows release binaries) | `vpx` | libvpx, libclang at build |
| `MjpegDec` / `MjpegEnc` (pure Rust) | `mjpeg`, `mjpeg-encode` | none |
| `PngDec` / `PngEnc` (pure Rust) | `png` | none |
| `WebPDec` (lossy + lossless, pure Rust) | `webp` | none |
| `AnalyticsOverlay` (CPU) / `VelloAnalyticsOverlay` (GPU) (detection boxes, segmentation masks, ROIs) / `WgpuSink` | `analytics`, `vello-overlay`, `wgpu-sink` | wgpu (GPU variants) |
| `H264SeiInserter` / `H265SeiInserter` (write a frame's SEI user data metadata into its access unit) | `metadata` | none |
| `Tracker` (ByteTrack: a persistent track id on each detection) | `analytics` | none |
| `MetaSink` / `MetaReplay` (one JSON line per frame: detections, blobs, text; replay onto frames) / `AnalyticsAlert` (rules, cooldown, `alert` blob, webhook) / `AlertRecorder` (a clip around each alert) | `analytics-json` | none |
| `MqttSink` (the same record per frame, published to an MQTT topic) / `MqttSrc` (each message on a topic filter as a text frame) | `mqtt` | none |
| `EmbeddingSink` (sqlite index of embedding vectors, searchable from `pyml-mcp`) | `embedding-index` | none (sqlite bundled) |
| `VelloTextOverlay` (subtitle cues drawn on the GPU, `WgpuTexture` out) | `vello-text-overlay` | wgpu |
| `OrtInference` (+ CUDA / TensorRT / DirectML / OpenVINO / ROCm / MIGraphX EPs, `execution-provider=` on the launch line; a GPU tensor from `wgpupreprocess` or `RGBP_F32LE` from `hipconvertscale` on CUDA or MIGraphX) | `ort`, `cuda`, `tensorrt`, `directml`, `openvino`, `rocm`, `migraphx`, `ort-cuda-wgpu`, `ort-hip-wgpu`, `ort-hip` (in `g2g-ml`) | onnxruntime (`openvino` / `rocm` / `migraphx` register only on an ONNX Runtime built with them) |
| `ExecutorchInference` (a `.pte` model on ExecuTorch's portable CPU kernels) | `executorch` (in `g2g-ml`) | ExecuTorch 1.5.1 static libs (`tools/executorch-build.sh`, `EXECUTORCH_RS_EXECUTORCH_LIB_DIR`) |
| `OvxInference` (a network binary graph `.nb` on a VeriSilicon NPU, such as the STM32MP257's) | `openvx` (in `g2g-ml`, Linux) | the board's `libOpenVX.so.1`, loaded at run time |
| `BurnInference` (linear layer, or an ONNX topology imported by `burn-onnx` codegen) | `burn` (in `g2g-ml`) | wgpu (Vulkan / Metal / DX12) |
| `WhisperTranscribe` (16 kHz mono f32 in, timed text segments out, whisper.cpp) | `whisper`, `whisper-cuda`, `whisper-vulkan` (in `g2g-ml`) | whisper.cpp built from source (cmake, libclang), plus nvcc or the Vulkan headers and `glslc` for the GPU features |
| `LlamaChat` (one chat turn per text frame on a GGUF model, llama.cpp; `history-turns` keeps a conversation, `reset` clears it) | `llama`, `llama-cuda`, `llama-vulkan` (in `g2g-ml`) | llama.cpp built from source (cmake, libclang), plus nvcc, or the Vulkan headers, `glslc` and SPIRV-Headers, for the GPU features |
| `WgpuPreprocess` (NV12 / YUYV system bytes, a dma-buf, or a GPU texture in, NCHW tensor out) | `wgpu`, `dmabuf-wgpu`, `mediacodec-wgpu` (in `g2g-ml`) | wgpu (Vulkan for the dma-buf import) |
| Embassy / RTOS pool + clock | `embassy`, `embassy-link` | none |
| Browser elements | `web`, `web-codecs` | `wasm32-unknown-unknown` |

`alsasink`, `pulsesink` and `pipewiresink` (with `slave-method=skew`), and
`wasapisink`, `coreaudiosink` and the AAudio sink, follow a pipeline clock they
do not provide by skipping or inserting samples. The last three also offer their
own playout clock. `alsasink`, `pulsesink`, `pipewiresink` and `wasapisink`
switch device while playing and take `continue-on-error`.

### In the default `no_std + alloc` build

`g2g-inspect` lists every registered element. By group:

| Group | Elements |
| :--- | :--- |
| Container demuxers and muxers | `qtdemux` / `mp4mux`, `tsdemux` / `mpegtsmux` (188, 192 and 204-byte packets in, constant bitrate out), `matroskademux` / `matroskamux`, `flvdemux` / `flvmux` / `eflvmux` (Enhanced RTMP multitrack audio), `oggdemux` / `oggmux`, `avidemux` / `avimux`, `mxfdemux`, `fmp4demux`, `mpegpsdemux`, `multipartdemux` / `multipartmux`, `y4mdec` / `y4menc`, `aiffparse` / `aiffmux`, `auparse` / `avmux_au` |
| Bitstream parsers | `h264parse`, `h265parse`, `aacparse`, `mpegaudioparse` + `id3demux` / `apedemux`, `ac3parse`, `amrparse`, `opusparse`, `vp8parse`, `vp9parse`, `av1parse`, `jpegparse`, `pngparse` |
| Headerless framers | `rawvideoparse` / `rawaudioparse`: a `.yuv` / `.pcm` dump cut into buffers from declared properties |
| Bayer sensors | `bayer2rgb` / `rgb2bayer` (byte for byte as in GStreamer); `v4l2src` and `rawvideoparse` carry `video/x-bayer` |
| GStreamer Data Protocol | `gdppay` / `gdpdepay`: buffers, caps and segments in a byte stream that GStreamer's `gdppay` / `gdpdepay` read and write; `filesrc` types a GDP file by the caps in its first packets, and `tcpclientsrc` / `tcpserversrc` take it from their `caps` property |
| Lossless compression | `zlibcompress` / `zlibdecompress`, `deflatecompress` / `deflatedecompress`, `brotlicompress` / `brotlidecompress`: any stream compressed buffer by buffer, its caps kept as `original-caps`; `decodebin` plugs the decompressor. `mp4mux` / `qtdemux` store raw, Bayer and compressed video as ISO/IEC 23001-17 `uncv` |
| Audio codecs | G.711 `mulawenc` / `mulawdec`, `alawenc` / `alawdec`, IMA ADPCM `adpcmenc` / `adpcmdec` |
| Video transforms | `videoscale`, `videorate`, `imagefreeze`, `videocrop`, `videoflip`, `videobalance`, `videobox`, `colorspace`, `alpha`, `gamma`, `deinterlace`, `timeoverlay`, `aspectratiocrop`, `gaussianblur`, `videomedian`, `smooth`, `coloreffects`, `chromahold`, `zebrastripe`, `videodiff`, `solarize`, `chromium`, `dilate`, `dodge`, `exclusion`, `burn` |
| Audio transforms | `audioconvert` (`dithering` and `noise-shaping` on bit-depth reduction), `audioresample` (windowed sinc, `quality` 0 to 10), `audiorate`, `audiomixer`, `interleave`, `deinterleave`, `scaletempo`, `volume`, `audiopanorama`, `audioamplify`, `audioecho`, `audiodynamic`, `audiowsinclimit`, `audiocheblimit`, `audiochannelmix`, `audiomixmatrix`, `stereo`, `audiofirfilter`, `audioiirfilter`, `removesilence`, `audiobuffersplit`, `speed`, `audioreverse`, `equalizer-3bands` |
| Audio analysis | `level`, `ebur128`, `cutter`, `spectrum` |
| Telemetry | `klvdecode` (MISB ST 0601 / STANAG 4609) |
| Ad markers | SCTE-35 splice sections pass from `tsdemux` to `mpegtsmux scte-35-pid` |
| Broadcast ancillary data | SMPTE ST 2038 (`meta/x-st-2038`) passes from `tsdemux stream=st2038` to `mpegtsmux` |
| HLS timed metadata | ID3 tags (`meta/x-id3`) pass from `tsdemux stream=id3` to `mpegtsmux` |
| JPEG XS in MPEG-TS | `mpegtsmux` writes and `tsdemux stream=jpegxs` reads the `JXS_video_descriptor` carriage gst uses |
| Live MPEG-TS clock | `mpegtslivesrc` paces a live TS pipeline on the sender's PCR (`udpsrc ... ! mpegtslivesrc ! tsdemux`, or gst's `mpegtslivesrc source="udpsrc ..."`) |
| Subtitles and captions | bitmap decoders `vobsubdec` (alias `dvdsubdec`), `dvbsubdec`, `pgsdec` with `subpictureoverlay` to blend their cues onto video, `teletextdec`, `subparse`, `srtenc`, `webvttenc`, `ccextract` / `cccombiner`, `ccconverter` (between cc_data, CDP, S334-1A, and raw CEA-608), `cctost2038anc` / `st2038anctocc` (captions in SMPTE ST 2038), `st2038ancdemux` / `st2038ancmux`, `st2038combiner` / `st2038extractor` (ST 2038 on video frames) |
| Flow control and debug | `concat`, `input-selector`, `output-selector`, `framesplit` / `framemerge` (one stream split across branches by which has room, then put back in order), `valve`, `fakesrc`, `fdsrc`, `fdsink`, `watchdog`, `capssetter`, `taginject`, `rndbuffersize`, `errorignore`, `breakmydata`, `chopmydata`, `checksumsink`, `fakevideosink`, `fakeaudiosink`, `progressreport` |
| Composition and DSL | `compositor` (pad `operator` and `sizing-policy`, as on every compositor), the tag system, `parse_launch` / `gst-inspect` |

### Added by the `std` build

| Element | What it does |
| :--- | :--- |
| `clockoverlay`, `fpsdisplaysink` | |
| `multifilesink` / `multifilesrc` | image sequences (`imagesequencesrc` when it stamps a framerate) |
| `splitfilesrc` | the parts of a cut recording read as one byte stream |
| `dataurisrc` | a `data:` URI's payload |
| `vobsubsrc` | a DVD subtitle `.idx` / `.sub` sidecar pair |
| `splitmuxsink` | segmented recording, `muxer=mp4\|matroska\|mpegts` |
| `splitmuxsrc` | plays a `splitmuxsink` recording's parts as one stream |
| `edlsrc uri="edl://..." stream=0 media=video` | plays the video or audio of one stream of an mpv EDL timeline, its segments decoded back to back |
| `togglerecord` | starts and stops several streams together on the main stream's keyframes: one element per stream joined by `group=`, `main=true` on the one that decides |
| `hlssink` | HLS packaging, segment files plus an `.m3u8` playlist, fed by `mpegtsmux` or `mp4mux`. `single-media-file` writes one file addressed by byte range. With the `http-server` feature, `http-port` also serves them over HTTP |
| `fallbackswitch` | forwards the highest-priority input still delivering, input 0 being primary |
| `fallbacksrc uri=X` | wraps `fallbackswitch` around a URI's decode chain, rebuilds the source when it dies, and reports each restart on the bus. On its own it carries every stream kind in the container through a switch and a sink of its own |
| `livesync` | keeps a stalling live input's output going by repeating the last video frame or filling audio silence |

## Sample pipelines

The graph API is `run_source_transform_sink` / `run_linear_chain` /
`run_source_fanout` / `run_muxer_sink` over typed elements. The examples are
condensed. Full versions are in `g2g-plugins/tests/`.

### RTSP → ffmpeg decode → Wayland window

```rust
let src  = RtspSrc::new("rtsp://localhost:8554/pattern");
let dec  = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let sink = WaylandSink::new();

run_source_transform_sink(src, dec, sink, &clock, LatencyProfile::Live).await?;
```

Features: `rtsp ffmpeg wayland-sink`.

### RTSP → NVDEC (CUDA device memory) → CUDA-GL display

Zero-copy after decode: NV12 stays in CUDA device memory until the GL
fragment shader samples it.

```rust
let src  = RtspSrc::new(url);
let dec  = FfmpegH264Dec::with_backend(Backend::NvdecCuda);   // MemoryDomain::Cuda
let sink = CudaGlSink::new();                                  // EGL on Wayland, NV12 shader

run_source_transform_sink(src, dec, sink, &clock, LatencyProfile::Live).await?;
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
(latency vs decode/display pipelining) and `cuda-device-id`. `NvEnc` encodes
P010 as HEVC Main 10 and takes `gop-size` / `repeat-sequence-header` for
periodic IDRs carrying their own SPS/PPS.

### RTSP → decode → KMS (tty / no compositor)

```rust
let src  = RtspSrc::new(url);
let dec  = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let sink = KmsSink::new().with_device("/dev/dri/card0");

run_source_transform_sink(src, dec, sink, &clock, LatencyProfile::Live).await?;
```

Features: `rtsp ffmpeg kms-sink`. Run from a tty after stopping the display
manager, since the KMS sink needs DRM master.

### RTSP → decode → ML preprocess → ORT inference → postprocess

```rust
let src           = RtspSrc::new(url);
let mut dec       = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let mut preproc   = WgpuPreprocess::new(w, h);             // NV12 -> f32 NCHW on GPU
let mut inference = OrtInference::from_memory_with_cuda(model_bytes)?;
let mut post      = TensorPostprocess::topk_classification(5);

run_linear_chain(src, vec![&mut dec, &mut preproc, &mut inference, &mut post],
                 FakeSink::new(), &clock, LatencyProfile::Live).await?;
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
let src       = FileSrc::new("clip.ts", Caps::ByteStream { encoding: ByteStreamEncoding::MpegTs });
let mut demux = TsDemux::new().with_stream(TsStream::H264);   // PAT/PMT/PES -> Annex-B
let mut parse = H264Parse::new();
let mut dec   = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let sink      = WaylandSink::new();

run_linear_chain(src, vec![&mut demux, &mut parse, &mut dec], sink,
                 &clock, LatencyProfile::Live).await?;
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
let src       = HlsSrc::new("https://example.com/master.m3u8");  // or DashSrc::new(mpd_url)
let mut demux = TsDemux::new().with_stream(TsStream::H264);
let mut parse = H264Parse::new();
let mut dec   = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let sink      = WaylandSink::new();

run_linear_chain(src, vec![&mut demux, &mut parse, &mut dec], sink,
                 &clock, LatencyProfile::Live).await?;
```

Features: `hls ffmpeg wayland-sink` (`dash` for the DASH front end). `HlsSrc`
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
On Windows, `decodebin ! autovideosink` decodes H.264 with `d3d12h264dec` and
`wgpusink` presents the decoded texture with no copy.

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

### Camera → encode → RTP egress over UDP

```rust
let src  = VideoTestSrc::new(1920, 1080, 30, 0);         // RGBA test pattern, unbounded
let enc  = MfEncode::new().with_hardware();              // Windows; on Linux use NvEnc / ffmpeg
let sink = UdpSink::new("239.0.0.1:5004".parse()?)
    .with_rtp(96, 0x1234_5678);                          // payload type, SSRC

run_source_transform_sink(src, enc, sink, &clock, LatencyProfile::Live).await?;
```

Features: `udp-egress` plus the platform encoder feature. `UdpSink` answers
receive-side NACK by retransmitting from a bounded send history
(`with_retransmit`).

### RTP ingress over UDP → ffmpeg decode → Wayland

The receive side, with a jitter buffer (reorder and bounded-latency loss
handling) and RTCP feedback (periodic receiver reports, NACK on gaps).

```rust
let src  = UdpSrc::new("0.0.0.0:5004".parse()?)
    .with_jitter(50, 64)                                 // 50 ms hold, 64-packet depth
    .with_rtcp(1000, true);                              // 1 s reports, NACK enabled
let dec  = FfmpegH264Dec::new().with_output_format(OutputFormat::Nv12);
let sink = WaylandSink::new();

run_source_transform_sink(src, dec, sink, &clock, LatencyProfile::Live).await?;
```

Features: `udp-ingress ffmpeg wayland-sink`.

### Opus over plain RTP

The plain RTP audio that SFU forwarders (Janus `rtp_forward`, mediasoup
`PlainTransport`) and SIP peers send. `udpsink` payloads Opus input at the 48 kHz
RTP clock (RFC 7587), and `udpsrc` depayloads it when given `encoding-name=OPUS`
or an SDP with an `opus/48000/2` rtpmap. Both interoperate with gst's
`rtpopuspay` / `rtpopusdepay`.

```sh
# receiver
g2g-launch udpsrc port=5004 encoding-name=OPUS ! opusdec ! autoaudiosink
# sender
g2g-launch audiotestsrc ! clocksync ! opusenc ! udpsink host=192.0.2.10 port=5004
```

Features: `udp-ingress` / `udp-egress` plus `opus`.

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
g2g-launch videotestsrc ! clocksync ! x264enc ! udpsink host=192.0.2.10 port=5004 ntp-64-id=5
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
let cam  = V4l2Src::new("/dev/video0").with_size(640, 480);   // -> VideoConvert(RGBA) -> VideoScale
let comp = Compositor::new(1280, 720, vec![
    CompositorPad::at(0, 0),                              // background, timing driver
    CompositorPad::at(940, 460).with_zorder(1),          // webcam inset
]);
// bg -> comp.input(0); cam -> rgba -> scale -> comp.input(1); comp -> sink (see tests).
```

As a launch line, placement goes through the flattened pad properties:

```text
videotestsrc ! c.  v4l2src device=/dev/video0 ! videoconvert ! videoscale ! c. \
  compositor name=c width=1280 height=720 sink1-xpos=940 sink1-ypos=460 sink1-zorder=1 ! waylandsink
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
Details are in [design/transports.md](design/transports.md#distributed-graphs).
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
[design/transports.md](design/transports.md#process-isolation). Feature:
`ipcpipeline`.

## Running smoke tests

These recipes run in a clone. Most integration tests are `#[ignore]` because
they need a live RTSP feed or a display. The pattern is the same across recipes:

```sh
cargo test -p g2g-plugins \
  --features "<comma-separated feature list>" \
  --test <test_name> -- --ignored --nocapture
```

### A standing RTSP feed

A loopback setup uses [mediamtx](https://github.com/bluenviron/mediamtx) as
the relay and `ffmpeg` as the publisher. The quickest relay is the docker
image on the host network, which listens on 8554/tcp:

```sh
docker run --rm -it --network=host bluenviron/mediamtx
```

Where host networking is unavailable (Windows, macOS), map the port and pin
RTSP to TCP, since UDP needs the real source address and docker's network
stack rewrites it:

```sh
docker run --rm -it -e MTX_RTSPTRANSPORTS=tcp -p 8554:8554 bluenviron/mediamtx
```

A native `mediamtx` binary from the
[releases page](https://github.com/bluenviron/mediamtx/releases) works the
same with no arguments. In a second terminal, push a synthetic H.264 feed
into it:

```sh
ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 \
       -c:v libx264 -pix_fmt yuv420p -preset ultrafast -tune zerolatency -g 30 \
       -f rtsp -rtsp_transport tcp rtsp://localhost:8554/pattern
```

Any RTSP feed works, including a public demo stream or an IP camera on the
LAN.

The multi-track tests need audio in the same stream, so add an AAC track:

```sh
ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 -f lavfi -i sine=frequency=440 \
       -c:v libx264 -pix_fmt yuv420p -preset ultrafast -tune zerolatency -g 30 \
       -c:a aac -ar 48000 -ac 1 \
       -f rtsp -rtsp_transport tcp rtsp://localhost:8554/avpattern
```

```sh
G2G_RTSP_AV_TEST_URL=rtsp://localhost:8554/avpattern \
  cargo test -p g2g-plugins --features "rtsp ffmpeg" \
  --test m1122_rtsp_audio_track -- --ignored --nocapture
```

### Software decode + Wayland

```sh
G2G_RTSP_TEST_URL=rtsp://localhost:8554/pattern \
  cargo test -p g2g-plugins \
  --features "rtsp ffmpeg wayland-sink" \
  --test wayland_smoke -- --ignored --nocapture
```

A window titled "glass2glass" shows the feed.

### Splicing an element into the running pipeline

```sh
cd examples/g2g-mutate-demo && cargo run --release
```

The RTSP feed plays in a window while a `videoflip` is spliced onto the
decoded-video edge every few seconds, held, and removed again. The stream
keeps running with no gap and no restart, and removing the flip first drains
the frames it still holds, so none is lost or reordered. `cargo run --release
-- tee` runs the structural variant: the decoder feeds a `tee` with a window
on each branch, and the splice lands on one branch, named by the sink at its
far end (`insert_before`), while the sibling window plays on untouched.

The calls it makes are covered in
[Changing a running pipeline](#changing-a-running-pipeline). The demo is a
standalone crate outside the workspace because it needs the `rtsp` + `ffmpeg` +
`wayland-sink` feature set. `G2G_RTSP_URL` picks the feed, `G2G_DEMO_SECONDS`
bounds the run, ctrl-c ends it.

### NVIDIA NVDEC (system memory) + Wayland

```sh
G2G_DECODER=nvdec \
G2G_RTSP_TEST_URL=rtsp://localhost:8554/pattern \
G2G_TARGET_FRAMES=300 \
  cargo test -p g2g-plugins \
  --features "rtsp ffmpeg wayland-sink" \
  --test wayland_smoke -- --ignored --nocapture
```

`G2G_TARGET_FRAMES >= 300` amortizes cuvid startup (libnvcuvid load, CUDA
context, surface pool) so the p50 / p95 latency numbers mean something.
Compare against `G2G_DECODER=software` on the same feed.

### NVIDIA NVDEC → CUDA → CUDA-GL zero-copy display

```sh
G2G_RTSP_TEST_URL=rtsp://localhost:8554/pattern \
  cargo test -p g2g-plugins \
  --features "rtsp ffmpeg cuda cuda-gl" \
  --test cuda_gl_smoke -- --ignored --nocapture
```

### KMS scanout (no compositor)

Drop to a tty, stop the display manager, then:

```sh
G2G_RTSP_TEST_URL=rtsp://localhost:8554/pattern \
  cargo test -p g2g-plugins \
  --features "rtsp ffmpeg kms-sink" \
  --test kms_smoke -- --ignored --nocapture
```

### ML inference

```sh
# ORT with the CUDA execution provider (silently falls back to CPU):
cargo test -p g2g-ml --features cuda --test ort_inference -- --nocapture

# ORT with MIGraphX on an AMD GPU, fed wgpupreprocess's GPU tensor. On Fedora 45:
#   sudo dnf swap onnxruntime onnxruntime-migraphx
#   sudo dnf install onnxruntime-devel
# ONNX Runtime 1.26 fails every MIGraphX model load without a cache directory.
mkdir -p ~/.cache/g2g-migraphx
ORT_LIB_LOCATION=/usr/lib64 ORT_PREFER_DYNAMIC_LINK=1 \
  ORT_MIGRAPHX_MODEL_CACHE_PATH=~/.cache/g2g-migraphx \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json \
  cargo test -p g2g-ml --features ort-hip-wgpu --test ort_wgpu_tensor

# ortinfer reading hipconvertscale's output in place. The CUDA provider needs
# cuDNN 9 for CUDA 13 on the library path (e.g. the nvidia-cudnn-cu13 wheel).
LD_LIBRARY_PATH=<dir with libcudnn.so.9> \
  cargo test -p g2g-ml --features ort-hip,cuda,launch,g2g-plugins/nvdec --test m2106_hip_ortinfer
ORT_LIB_LOCATION=/usr/lib64 ORT_PREFER_DYNAMIC_LINK=1 \
  ORT_MIGRAPHX_MODEL_CACHE_PATH=~/.cache/g2g-migraphx \
  cargo test -p g2g-ml --features ort-hip,migraphx,launch --test m2106_hip_ortinfer

# Pure-Rust Burn over wgpu (any Vulkan/Metal/DX12 adapter):
cargo test -p g2g-ml --features burn --test burn_inference -- --nocapture

# An ONNX topology imported into that element by build-time codegen. Standalone
# (workspace-excluded): keeps burn's codegen tree out of the workspace lockfile.
cd examples/g2g-onnx-import && cargo test
```

### UDP egress (loopback, no network)

```sh
cargo test -p g2g-plugins --features udp-egress --test m47_udp_egress -- --nocapture
```

Binds a UDP receiver on localhost, drives the H.264 RTP packetizer, and
asserts the datagrams parse back byte-exactly, with sequence numbers, marker
bit, and FU-A reassembly correct.

### UDP ingress + resilience (loopback, no network)

```sh
cargo test -p g2g-plugins --features "udp-ingress udp-egress" --test udp_loopback -- --nocapture
```

End-to-end over localhost: depayload round-trip, the jitter buffer reordering
out-of-order packets, and NACK-driven recovery. A lossy relay drops chosen
sequences, the receiver NACKs, the sender retransmits, and every access unit
arrives in order.

### Benchmarks against GStreamer

`tools/latency-bench-e2e.sh` measures receive latency on both stacks with the
same code over the same span. A g2g publisher burns the current
`CLOCK_MONOTONIC` into each frame's luma plane (`timestampburn`) before the
encoder and serves it over RTSP. A g2g consumer and a `gst-launch-1.0`
consumer each decode to raw I420 and pipe it into `g2g-latency-reader`, which
subtracts the burned value from its own clock and prints n / p50 / p95 / p99 /
max. No display server is involved. `DECODER=software|nvdec` picks the decode
path, `PARSE=0` drops `h264parse` from both lines, and
`NETEM="delay 20ms loss 1%"` reruns everything inside an unprivileged network
namespace with that qdisc on `lo`. The older `tools/latency-bench.sh` covers
arrival to present, which the two stacks cannot report over one span.

`timestampburn` takes I420, NV12, Y42B, Y444, A420, GRAY8, YUY2 and UYVY, and on
Linux it writes into a dma-buf frame in place, so a camera to encoder path stays
zero-copy. `g2g-latency-reader --format` reads the same formats, I420 by default.

`tools/throughput-bench.sh` races the two offline on a cached ffmpeg fixture:
1800 frames of 1080p H.264 decoded to I420 with libavcodec on both sides,
reporting wall, CPU seconds, peak RSS, and fps from `/usr/bin/time -v`.

## Android on-device testing

The Android elements (`mediacodec` decode/encode, `mediacodec-wgpu` zero-copy
decode to GPU, `aaudio` audio, `camera2` capture) are cross-compiled in CI and
validated on a real device. Each has an on-device probe and a smoke script
that builds that test binary, pushes it to `/data/local/tmp` with `adb`, runs
it, and checks the libtest summary.

**Prerequisites:**

- `adb` on `PATH` with a phone attached and USB debugging authorised
  (`adb devices` lists it as `device`).
- `cargo-ndk` (`cargo install cargo-ndk`).
- The rustup target: `rustup target add aarch64-linux-android`.
- The Android NDK, with `ANDROID_NDK_HOME` pointing at it, e.g.
  `export ANDROID_NDK_HOME=$HOME/android-ndk-r27c`.

**Run a probe:**

```sh
export ANDROID_NDK_HOME=$HOME/android-ndk-r27c

tools/android-mediacodec-smoke.sh        # decode  (H.264 + HEVC -> NV12)
tools/android-mediacodec-enc-smoke.sh    # encode  (NV12 -> Annex-B H.264)
tools/android-aaudio-smoke.sh            # audio   (render; mic capture best-effort)
tools/android-camera2-smoke.sh           # camera  (caps + FFI; capture best-effort)
tools/android-surface-present-smoke.sh   # decode -> GPU -> present (headless ImageReader window)
tools/android-apk-present-smoke.sh       # decode -> GPU -> on-screen present (NativeActivity APK)
tools/android-nnapi-smoke.sh             # ML inference (NNAPI + XNNPACK ORT EPs)
tools/android-nnapi-conv-smoke.sh        # ML on the Edge TPU (int8 conv, NNAPI placement + DarwiNN logcat)
tools/android-camera-tpu-smoke.sh        # live camera -> quantize -> Edge TPU inference, end to end
```

Each takes an optional ABI argument (default `arm64-v8a`, also `x86_64` and
`armeabi-v7a`). To drive an element by hand, build the test the same way and
push the binary yourself:

```sh
cargo ndk --platform 26 -t arm64-v8a build --release \
  -p g2g-plugins --features camera2 --test android_camera2_probe
adb push target/aarch64-linux-android/release/deps/android_camera2_probe-<hash> /data/local/tmp/probe
adb shell /data/local/tmp/probe --nocapture --test-threads=1
```

`--platform` is 24 for `AImageReader`, 26 for `AHardwareBuffer` / AAudio.

The APK harness (`examples/g2g-android-present`) is the one probe that is a
real app: a `NativeActivity` whose window `WgpuSink` presents to. It is built
without gradle, from aapt2 + zipalign + apksigner in the SDK build-tools plus
`keytool` for the one-time debug keystore. Point `ANDROID_SDK_ROOT` at an SDK
with `build-tools/` and `platforms/`. The device must be unlocked while it
runs. Its manifest declares `RECORD_AUDIO` / `CAMERA`, granted by the script
via `pm grant`, so permission-gated capture can run in-app.

**Permission caveats.** A bare `/data/local/tmp` binary has no app manifest,
so mic capture (`RECORD_AUDIO`) and camera capture (`CAMERA`) cannot run
there. Those probes assert what they can check headlessly (device open, caps,
FFI linkage, encode/render) and report the denial rather than failing. Full
capture and an on-screen `SurfaceView` present need the APK harness. If `adb`
reports "insufficient permissions", run `adb kill-server && adb start-server`
and re-accept the prompt on the phone.

## Host validation

The GPU and bench suites need hardware CI cannot reach, on hosts that are
powered off most of the day. There is no self-hosted runner. A systemd user
timer runs `tools/host-validation.sh`, which fast-forwards the host's checkout
to `master`, runs one suite, and posts a commit status on the SHA it tested.
Nothing on GitHub can start a process on the host, and an offline host queues
nothing.

Two suites, one per host:

| Suite | Host | Steps |
| :--- | :--- | :--- |
| `desktop-gpu` | RTX 3060 desktop | the `vulkan-video` test files, the CUDA / NVDEC / `cuda-wgpu` tests, `g2g-ml`'s `cuda_wgpu_e2e`, and the A/V lip-sync soak |
| `bench` | headless bench box | `tools/throughput-bench.sh`, with the g2g and GStreamer fps in the status description |

A step whose hardware or feed is absent reports SKIP (no Vulkan ICD, no NVIDIA
driver, no Wayland session, no HLS feed). A `cargo test` that passes with zero
tests is a FAIL, since that is what a feature-gated test file does when its
feature is missing.

The `desktop-gpu` suite first runs `tools/vulkan-refs.sh` to decode each Vulkan
fixture with ffmpeg and points `G2G_VULKAN_REF_DIR` at the dumps, so the decode
tests compare their hardware output bit for bit instead of checking geometry
alone; without ffmpeg that step reports SKIP and the decode steps still run.

It then runs the same Vulkan test files again under the Khronos validation layer
with synchronization validation on, once per driver, and fails on any validation
error or sync hazard. A test file that opens no Vulkan instance is counted
separately, and a log without the layer's startup line fails, so a layer that
never loaded cannot pass as clean.

**Create the token.** GitHub → Settings → Developer settings → Personal
access tokens → Fine-grained tokens → Generate new token. Resource owner: the
account that owns the repository. Repository access: Only select repositories
→ `Glass2GlassHQ/glass2glass`. Repository permissions: **Commit statuses →
Read and write**, nothing else. Generate, copy, then on the host:

```sh
install -d -m 700 ~/.config/glass2glass-validation
touch ~/.config/glass2glass-validation/token
chmod 600 ~/.config/glass2glass-validation/token
cat > ~/.config/glass2glass-validation/token   # paste the token, then Ctrl-D
```

The script refuses to run unless that file is mode 0600 and owned by the
caller. `$G2G_VALIDATION_TOKEN_FILE` overrides the path.

**Install the timer.** With the checkout at `~/src/glass2glass` (anywhere
else, override `ExecStart` with `systemctl --user edit`):

```sh
install -d -m 755 ~/.config/systemd/user
install -m 644 tools/systemd/glass2glass-validation@.service \
               tools/systemd/glass2glass-validation@.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now glass2glass-validation@desktop-gpu.timer  # 3060 desktop
systemctl --user enable --now glass2glass-validation@bench.timer        # bench box
loginctl enable-linger "$USER"   # headless host: start the user manager at boot
```

The timer fires 10 minutes after the user manager starts and once a day after
that, so a boot-and-work session gets one run.

**Read the results.** The statuses appear on the commit in the GitHub UI, or:

```sh
gh api repos/Glass2GlassHQ/glass2glass/commits/master/status \
  --jq '.statuses[] | "\(.context)\t\(.state)\t\(.description)"'
journalctl --user -u glass2glass-validation@desktop-gpu.service -n 200
```

`tools/host-validation.sh <suite> --dry-run` prints the status payload instead
of posting it, and needs no token.

The timer runs whatever is on `master`, so this is exactly as safe as push
access to `master`.

## System dependencies

The cargo features pull pure Rust crates. OS-level dependencies must be on the
host. TLS uses rustls, so no build links OpenSSL.

| Distro | Decoder (`ffmpeg`) | Wayland sink | KMS sink |
| :--- | :--- | :--- | :--- |
| Fedora | `ffmpeg-devel` (RPM Fusion) or `ffmpeg-free-devel` | `wayland-devel libxkbcommon-devel` | `libdrm-devel` |
| Debian / Ubuntu | `libavcodec-dev libavformat-dev libavutil-dev libswscale-dev` | `libwayland-dev libxkbcommon-dev` | `libdrm-dev` |
| Arch | `ffmpeg` | `wayland libxkbcommon` | `libdrm` |

Each of these features also needs `pkg-config` and a C compiler to build:
`pkgconf-pkg-config gcc` on Fedora, `pkg-config build-essential` on Debian /
Ubuntu, `pkgconf base-devel` on Arch.

`opus` builds libopus from source with cmake, and `openh264` builds OpenH264
with the C++ compiler. Both add their x86 assembly when `nasm` is installed.

USAC (xHE-AAC) decode needs libavcodec 62 (ffmpeg 8) or later.

`ffmpegvaapidec` also needs the GPU's VA-API driver at runtime.

`cuda`, `nvdec` and `nvenc` need no NVIDIA libraries at build time. They load
`libcuda`, `libnvcuvid` and `libnvidia-encode` (`nvcuda.dll`, `nvcuvid.dll`,
`nvEncodeAPI64.dll` on Windows) when the element starts, and an element whose
library is missing reports which one. `Backend::NvdecCuvid` /
`Backend::NvdecCuda` need an `ffmpeg` build with cuvid support.

The loopback RTSP relay is `mediamtx`, run from docker or as a single binary
(see [A standing RTSP feed](#a-standing-rtsp-feed)).

### MPEG-H

Distros do not package Fraunhofer's mpeghdec, so build it from source. The
`mpegh` feature needs 3.0.2 or later, and the tests pass against r4.0.1. The
build also produces the `mpeghDecoder` program that decodes the reference WAVs.

```sh
git clone --branch r4.0.1 https://github.com/Fraunhofer-IIS/mpeghdec ~/opt/mpeghdec-src
cmake -S ~/opt/mpeghdec-src -B ~/opt/mpeghdec-src/build -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX=$HOME/opt/mpeghdec
cmake --build ~/opt/mpeghdec-src/build --target install
export PKG_CONFIG_PATH=$HOME/opt/mpeghdec/share/pkgconfig LD_LIBRARY_PATH=$HOME/opt/mpeghdec/lib
tools/mpegh-fixtures.sh
cargo test -p g2g-plugins --features std,mpegh --test m2620_mpegh_demux --test m2621_mpeghdec --test m2622_mpeghuimanager
```

The test streams are CC BY-NC-ND, so `tools/mpegh-fixtures.sh` downloads them
into the gitignored `g2g-plugins/tests/fixtures/mpegh` and the tests skip
without them. `MPEGH_SOURCE` points the script at another source checkout.

## Layout

```
g2g-core/        # traits, runner, solver, frame, caps, clock, static element model
g2g-mcu/         # heap-free MCU peripheral elements over embedded-hal seams
g2g-mcugen/      # host graph compiler: a declarative MCU graph -> a static pipeline (heap-free Rust)
g2g-plugin/      # dynamic-plugin SDK (declare_plugin! + ABI tag)
g2g-plugins/     # all source/sink/transform elements
g2g-ml/          # ORT, Burn, WgpuPreprocess, batcher
g2g-bridge/      # GStreamer C-FFI bridge (libgstglass2glass.so, gstglass2glass.dll)
g2g-python/      # gst-python-ml element host (embedded CPython)
g2g-capi/        # C ABI (cdylib/staticlib + include/g2g.h, C++ wrapper include/g2g.hpp)
g2g-pyapi/       # Python (pyo3) bindings
g2g-uniffi/      # Kotlin and Swift bindings (UniFFI) + Android Surface attach
g2g-dotnet/      # C# bindings over g2g-capi (not a cargo crate)
xtask/           # dev-command crate (cargo xtask ci | test --here | size | wasm | bench | ffi-probe)
g2g-bench/       # criterion benchmarks (excluded from the workspace)
design/          # architecture overview, track documents and open work
DEVTOOLS.md      # developer tooling reference
docs/            # GitHub Pages site
```

## License

The whole repository is MPL-2.0: every crate, including the examples, tools,
and test fixtures. See [LICENSE](https://github.com/Glass2GlassHQ/glass2glass/blob/master/LICENSE).
