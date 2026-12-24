# glass2glass design

## Summary and design philosophy

`glass2glass` (`g2g`) is a multimedia graph framework written in 100% pure Rust.
It is built around one idea: a pure-Rust core, so the same typed pipeline runs
unchanged across the whole hardware spectrum, MCU, RTOS, CPU, GPU, and WASM. A
`no_std + alloc`, sans-IO core means the graph, the element traits, the caps
negotiation, and the runner are identical on a bare-metal microcontroller, a
real-time (Embassy) target, a CPU server, a GPU-resident zero-copy pipeline, and
the web browser. Only the deployment shell changes: which executor, which
hardware elements.

The metric the project optimizes is glass-to-glass latency, the time elapsed
between physical photon or audio capture and hardware presentation.

### The four pillars

1. Asynchronous execution. Every element is a cooperative async task
   (`Future`). The framework manages no OS threads of its own and is
   runtime-agnostic.
2. Hardware-first and zero-copy. Data stays in VRAM or unified memory domains
   via hardware handles (`DMABUF`, Vulkan textures). A CPU memory copy is
   treated as a system fault.
3. Modular predictability. A `no_std + alloc` core lets the same pipelines
   execute on bare-metal microcontrollers, multi-threaded servers, or
   WebAssembly targets. Network and protocol parsers use a sans-IO design that
   keeps I/O out of the logic layer.
4. First-class machine learning. Tensor allocation, reshaping, and pipeline
   batching are part of the graph orchestration layer and execute in-flight on
   GPU memory.

### Architecture at a glance

A `g2g` pipeline is a graph of typed elements joined by bounded async channels.
A source produces packets, transforms rewrite them, and sinks consume them:

```
  Source ─────▶ Transform ─────▶ … ─────▶ Sink
 (RtspSrc,     (H264Parse,               (WaylandSink,
  V4l2Src,      decoder,                  WgpuSink,
  Mp4Src)       ML preprocess)            UdpSink)

  on each link:  CapsChanged · DataFrame(Frame) · Segment · Flush · Eos
```

Before any frame flows, the runner runs one caps-negotiation pass over the whole
graph ([caps.md](caps.md)): every link is assigned a concrete
`Caps`, every element allocates its buffers, and the memory domain each link
carries (System / DMABUF / CUDA / Vulkan / WebGPU texture) is settled, so a
zero-copy link stays zero-copy. Each element then runs as its own cooperative
async task, paced by channel backpressure rather than an internal thread.

The types you meet everywhere are all in `g2g-core`:

| Type | Role |
| :--- | :--- |
| `Frame` | one media buffer: a `MemoryDomain` payload + `FrameTiming` + a sequence number + optional metadata. Caps live on the *link*, not the frame. |
| `PipelinePacket` | what crosses a link: `CapsChanged` / `DataFrame` / `Segment` / `Flush` / `Eos` / `Overwrite` / `SpliceInfo` / `Gap` / `Tags`, plus the arm-local `Tick`. |
| `Caps` | the typed capability algebra (`RawVideo` / `CompressedVideo` / `Audio` / `Tensor` / `Text` / `ByteStream`), negotiated per link. |
| `AsyncElement` / `SourceLoop` | the two element traits, transform-or-sink and source. Pads are implicit in the trait shape, not a runtime object. |
| `MemoryDomain` | where a frame's bytes live: System, DMABUF, CUDA, Vulkan / WebGPU texture, the basis for zero-copy. |
| the runner (`run_graph`) | drives negotiation and then one async task per node over the channels. |

### Reading guide

This file is the architecture overview: the frame and memory model, caps and the
element traits, backpressure, and the deployment profiles. Each track has its own
document.

| Where | What |
| :--- | :--- |
| [caps.md](caps.md) | the caps CSP solver, allocation cascade, auto-plug, `decodebin` / `playbin`, bins. |
| [runtime.md](runtime.md) | dynamic graph reconfiguration, the state machine, preroll and seek, the bus, logging. |
| [timing.md](timing.md) | clock election, the audio master, PTP, presentation anchoring, latency, QoS. |
| [decode.md](decode.md) | hardware decoders and encoders, and the end-to-end RTSP pipeline. |
| [live.md](live.md) | capture, device discovery, SDI output, RTP / RTMP / RTSP / SRT in both directions, fallback switching. |
| [containers.md](containers.md) | containers and byte streams, mux and demux, HLS and DASH, still images. |
| [text.md](text.md) | subtitles, closed captions, bitmap subtitles, teletext, the overlay elements. |
| [transports.md](transports.md) | WebRTC, distributed graphs, MoQ, ST 2110, in-process graph links, local zero-copy IPC, RIST. |
| [launch.md](launch.md) | properties, introspection, the `gst-launch` DSL, plugins, hosted Python and Rhai. |
| [ml.md](ml.md) | GPU tensor preprocess, inference backends, batching, detection metadata. |
| [tooling.md](tooling.md) | DOT dumps, the negotiation explainer, `xtask`, telemetry, conformance. |
| [embedded.md](embedded.md) | the heap-free core, MCU elements, RTOS executors, footprint proofs. |

Open work is in [TODO.md](TODO.md). Shipped milestones are logged
in [CHANGELOG.md](../CHANGELOG.md). The Linux and Windows remote-desktop host
and client are covered in [remote.md](remote.md). The GameStream mode for stock
Moonlight clients is covered in [gamestream.md](gamestream.md).

---

## Workspace structure and licensing

The project is a Cargo workspace, which enforces boundaries between interfaces,
standard elements, ML backends, and platform bindings.

| Crate | Purpose | Target profile | Licensing |
| :--- | :--- | :--- | :--- |
| `g2g-core` | Core traits, `Frame` definitions, buffer pool allocators, clock model. | `no_std + alloc` | MPL-2.0 |
| `g2g-mcu` | Heap-free MCU peripheral, codec and transport elements over `embedded-hal` seams ([embedded.md](embedded.md)). | `no_std`, no `alloc` | MPL-2.0 |
| `g2g-mcugen` | Host compiler turning a declarative graph document into a monomorphized static MCU pipeline. | `std` | MPL-2.0 |
| `g2g-plugin` | SDK for dynamically loadable plugins (the `declare_plugin!` macro + ABI tag, [launch.md](launch.md)). | `no_std + alloc` | MPL-2.0 |
| `g2g-plugins` | Standard collection of source/sink/transform elements (`rtsp`, `wgpu`, `v4l2`). | `no_std + alloc` / `std` mixed | MPL-2.0 |
| `g2g-ml` | ML inference elements built on `burn` (Wasm/embedded) and `ort` (server), plus the multi-stream tensor batcher. | `std` | MPL-2.0 |
| `g2g-bridge` | C-FFI dynamic library to embed `g2g` sub-graphs inside GStreamer pipelines. | `std` (`cdylib`) | MPL-2.0 |
| `g2g-desktop` | Native remote desktop sessions and GameStream host ([remote.md](remote.md)). | Linux and Windows | MPL-2.0 |
| `g2g-wayland-display` | Headless Wayland compositor for desktop capture. | Linux | MPL-2.0 |
| `g2g-python` | Hosts gst-python-ml elements as first-class `g2g` elements (embedded CPython via pyo3). | `std` | MPL-2.0 |
| `g2g-capi` | C ABI (cdylib/staticlib + `g2g.h`) to drive pipelines from any language: `parse_launch` + run + bus + appsrc/appsink. | `std` (`cdylib`) | MPL-2.0 |
| `g2g-pyapi` | Python (pyo3) bindings to drive pipelines: `parse_launch` + run + bus + appsrc/appsink, the inverse of `g2g-python`. | `std` | MPL-2.0 |
| `g2g-player` | libmpv-style embeddable player: load, play, pause, seek, properties and events, video drawn into the host's GL framebuffer or wgpu texture ([runtime.md](runtime.md)). | `std` | MPL-2.0 |
| `g2g-uniffi` | Kotlin and Swift bindings generated with UniFFI: pipelines, edits, bus, appsrc/appsink, and an Android `Surface` for `surfacesink`. | `std` (`cdylib`) | MPL-2.0 |

The standalone `bevy-g2g` crate demonstrates remote rendering and shared-device
video playback. [Bevy integration](../bevy-g2g/README.md)

The `no_std + alloc` baseline is deliberate: it admits cooperative async
executors, which need a heap for futures, and `Arc` reference counting, while
still excluding the OS-dependent surface of `std`. Targets requiring strict
no-heap allocation use the static `BufferPool` and avoid the `dyn`-safe
element wrappers.



Pointers to the heap-free build of `g2g-core`, the static element model, and the
MCU element crates are in [embedded.md](embedded.md).

---

## Data representation and memory

### The Frame carrier

Media components flow through lock-free async channels as structured variants
representing data packets, lifecycle signals, or negotiation hooks, rather than
heavy C-style objects.

```rust
pub enum PipelinePacket {
    CapsChanged(Caps),
    DataFrame(Frame),
    Eos,
    /// Seek flush: discard in-flight and buffered data and reset position
    /// state. Unlike `Eos`, the stream resumes after a flush.
    Flush,
    /// Deadline tick: a fan-in element declaring `tick_interval_ns` gets one
    /// per period even while its inputs stall, so it can emit on its own
    /// cadence (the compositors' zero-order-hold). May fire spuriously, and
    /// never crosses a link: the runner's arm originates and consumes it.
    Tick,
    /// Bytes for a byte-stream sink to write over its output from `offset`,
    /// sent by a muxer that fills in a header field at the end of the stream.
    /// `filesink` seeks back to apply it, a sink that cannot seek ignores it.
    /// The offset counts the bytes of one stream, so the runner hands it only to
    /// an element that passes its input stream on: a transform whose output caps
    /// are its input caps, or the followed input of a fan-in. A tag writer moves
    /// the offset by the bytes it adds, and `aesenc` and `aesdec` drop the packet.
    /// `valve` and `trim` drop it once they have dropped bytes.
    Overwrite { offset: u64, frame: Frame },
    /// One SCTE-35 `splice_info_section`, its splice times on the pipeline's
    /// 90 kHz clock. It travels with the video like gst's SCTE-35 event: an
    /// element that does not handle it passes it on, and `mpegtsmux` writes it.
    SpliceInfo(Frame),
    /// No data on this stream from `pts_ns` for `duration_ns`, gst's GAP
    /// event. A fan-in waiting on the stream stops waiting for that span, and
    /// an element that does not handle it passes it on.
    Gap { pts_ns: u64, duration_ns: u64 },
    /// The stream's metadata, gst's TAG event. Built only with `alloc`.
    Tags { tags: TagList, scope: TagScope },
}

pub struct Frame {
    pub domain: MemoryDomain,
    pub timing: FrameTiming,
    /// Monotonically increasing per-source sequence number assigned at
    /// capture time and preserved unchanged across the pipeline. Used
    /// for drop detection and tracing, never for AV sync.
    pub sequence: u64,
    /// Per-frame attachable metadata (the GstMeta analog). Empty on
    /// construction.
    pub meta: FrameMetaSet,
}
```

Both runners derive the ticker from the pipeline clock, `as_ticker` for the
cooperative one and `shared_ticker` for thread-per-arm, and a clock with
interior state reaches the arms via `run_graph_threaded_ticked`.

`Frame` carries a `meta` side-channel for typed blobs that travel with the
buffer: ML detection, classification and tracking results, regions of interest,
reference timestamps. It is gated behind the `metadata` cargo feature, off by
default: when off it is a zero-sized unit, so the `no_std` and RTOS baseline pays
nothing per frame, and when on it is a list of `Arc<dyn FrameMeta>`. The full
attach, propagate and demand contract is in [ml.md](ml.md).
Construct frames via `Frame::new(domain, timing, sequence)` so future field
additions do not break call sites.

Caps live on the link, not on the frame. The current caps of a link are
established by the most recent `PipelinePacket::CapsChanged(Caps)` packet to
arrive, and every subsequent `DataFrame` on that link is implicitly under those
caps until the next `CapsChanged` arrives. The runner guarantees `CapsChanged` is
ordered in the stream, sitting between the last old-caps `DataFrame` and the
first new-caps `DataFrame`, which is the load-bearing correctness property for
mid-stream format changes ([caps.md](caps.md)).

### Tags in the stream

`PipelinePacket::Tags` takes a `TagList` from the demuxer or parser that read it to
the elements downstream, behind the caps and ahead of the first frame it describes. `TagScope::Global`
is the metadata of a whole file, sent on every port of a demuxer, and
`TagScope::Stream` that of the one stream it travels in. FLAC, Ogg, ID3, APE, WAV
and SHOUTcast tags are `Stream`, as in gst, and the file tags of Matroska, MP4, AVI
and FLV and the service name of an MPEG-TS program are `Global`.

- An element that does not use tags passes the packet on in order. A tee, a router
  and every fan-out element send it to each branch.
- A list adds to the ones before it, and replaces the keys it sets again. A `Flush`
  or a new `Segment` changes nothing about the tags in force, as with gst's sticky
  TAG events.
- A fan-in element that makes a new stream (a mixer, a compositor, a muxer) consumes
  the tags. One whose output is one of its inputs, changed (`smpte`, `textoverlay`,
  `cccombiner`), passes on the tags of that input. `input-selector` and
  `fallbackswitch` send an input's `Segment` and tags again when they switch to it.
- A muxer writes a stream's tags on its track and the global ones on the file. A tag
  set on the element wins, then the first input that has the key.
- `rgvolume` takes its gain from the ReplayGain tags, and takes those out of the list
  it passes on, so nothing downstream applies the gain again. It forgets them at the
  end of the stream. Its `tags` property replaces the stream's.

The bus message is separate: the element that reads the tags posts it, once, and no
element posts on receiving the packet, so the application gets each list once.
`remotesink`, `ipcpipelinesink` and the other senders of the wire format send the
packet to the far side, where no bus message is posted for it.

### Memory domains

g2g treats system RAM as a fallback. Buffers track hardware descriptors to allow
cross-process and cross-hardware zero-copy manipulation.

```rust
pub enum MemoryDomain {
    System(SystemSlice),
    DmaBuf(OwnedDmaBuf),
    VulkanTexture(OwnedVulkanTexture),
    WebGPUBuffer(OwnedWebGPUBuffer), // For Wasm targets
}

/// RAII wrapper that closes the underlying DMABUF on drop.
/// On `no_std` targets without libc, the owning `BufferPool` registers
/// a custom close hook via `BufferPool::with_close_fn`.
pub struct OwnedDmaBuf {
    fd: i32,
    pub stride: u32,
    pub offset: u32,
    modifier: u64,
}
```

`modifier` is the buffer's DRM format modifier, `DRM_FORMAT_MOD_LINEAR` unless
the producer sets another with `with_modifier`. `waylandsink` and `kmssink`
import a buffer with its modifier. `unixfdsink` writes it into the
`drm-format` of its caps and `unixfdsrc` sets it on each received buffer, the
`localdmabuf` record carries it, and the bridge sets the modifier of its input
caps on each pushed dma-buf. Every consumer that reads linear rows calls
`require_linear` and fails on any other modifier: the CPU mappings in
`dmabufmap`, `dmabuftowgpu`, `wgpupreprocess`, `hipupload`, the V4L2 stateless encoders
and `gstwrap`. `unixfdsrc` maps only a linear dma-buf into system memory, so with
a tiled one it offers the `DmaBuf` domain alone.

Every hardware handle is reference-counted, an `Arc`-held keep-alive owner or an
`Arc`-shared fd for DMABUF, so the underlying file descriptor or GPU allocation
is released on the last drop. Vulkan and WebGPU handles follow the same RAII
pattern, parameterised over a backend-specific allocator handle so the design
does not bake in a single binding crate.

`MemoryDomain::share()` produces a second handle for a fan-out branch: a
zero-copy refcount bump for the GPU domains and the shared-CPU `SystemView`, and
a deep copy only for owned-CPU `System` bytes. So a tee broadcasts a GPU-resident
frame to several consumers, decode-on-GPU into inference and display, with no
device-to-host copy. Branches treat the shared memory as read-only, and a
mutating branch copies first, as the per-frame metadata does copy-on-write.

`MemoryDomain::Hip` is linear HIP device memory on an AMD GPU, or on an NVIDIA
GPU through HIP's CUDA backend (`GpuVendor`). `g2g_plugins::hip` loads
`libamdhip64` or `libcuda` at run time, and on NVIDIA it uses the device's
primary context, the one ONNX Runtime's CUDA provider uses. Each buffer carries a
ready event recorded after the producer's last write. A consumer's stream waits
on it on the GPU (`HipStream::wait_for`), so HIP stages never block the CPU
between them. Dropping the last clone hands the allocation to a release thread
that frees it once that event completes.

`HipKernelModule::compile` builds C++ kernel source at run time, with hiprtc on
AMD and nvrtc on NVIDIA for the device's `sm_` architecture, so one source runs
on both when its kernels are `extern "C" __global__` and use only the builtins
both share. `HipStream::launch` takes `KernelArgument`s: a `Read` buffer makes the
kernel wait on the GPU for that buffer's ready event, and a `Write` goes into
`HipMemory` that the caller turns into a buffer after recording an event. The
launch holds its `Read` buffers until an event recorded after the kernel, since
`cuMemFree` may free a dropped input while the kernel still reads it.
libhiprtc and libnvrtc ship with the HIP and CUDA toolkits, not the drivers, so a
host with only the drivers returns `LibraryNotFound` from `compile`.

On Windows the same code loads `amdhip64_7.dll` or `amdhip64_6.dll`, which the
AMD display driver installs, or `nvcuda.dll`. The HIP SDK names hiprtc by its
version (`hiprtc0702.dll`, `hiprtc0701.dll`) and its installer leaves its `bin`
folder off `PATH`. nvrtc is `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll`.
External memory import (`HipExternalBuffer`, the dma-buf path of `hipupload`) is
Linux only.

`hipupload` offers upstream pinned host buffers from a pool
(`hipHostMalloc` / `cuMemAllocHost`) through `AllocationParams::host_allocator`,
so `v4l2src` and `libcamerasrc` copy captures straight into them. A frame in
one of those buffers goes to device memory from a pool on `hipupload`'s own
stream, and its buffer returns to the pinned pool once the copy finishes, so
the element returns before the GPU copy does. Any other system frame is first
copied into a buffer leased from the same pool. On NVIDIA it wraps a CUDA frame as a Hip frame with the
CUDA pitches as its plane layout, with its stream waiting on the CUDA frame's
ready event, and `hipdownload` hands a Hip frame back as CUDA on the primary
context when the consumer takes only CUDA, with the Hip frame's event, a
CUevent on NVIDIA, as the CUDA frame's ready event. A kernel in
the primary context reads memory allocated in another context on the same
device, which CUDA does not document, and `m2104_hip_upload_download` checks
it on every run. Otherwise `hipdownload` copies to a pinned buffer on its own
stream and waits for the copy on tokio's blocking pool, then packs padded rows
tight. Both are domain converters, so a Hip consumer after a
system or CUDA producer gets `hipupload` spliced in.

A GPU element names the device it runs on through `gpu_device()`, a
`GpuDevice` of vendor and ordinal. NVIDIA ordinals are CUDA's, which HIP on
NVIDIA shares, so a CUDA frame and a Hip frame on the same card compare equal.
`nvdec` reports its `cuda-device-id`, and the HIP elements report their
`vendor` and `device-id` once `vendor` is set, as GStreamer's HIP elements
spell them. An element that names no device runs on whichever device its frames
arrive from. The domain-converter splice traces the device a frame sits on back
through such elements, and when a consumer names another GPU it asks the
converter factory for a copy onto that device, even where the two ends share a
domain kind. The factory receives the consumer's device, so a spliced
`hipupload` or `cudaupload` targets it. A graph built in code gets the same
splice from `Registry::splice_domain_converters` before `run_graph`. After the
allocation cascade, `run_graph` fails with `UnsupportedDomain` before the first
frame when a transform that emits only GPU domains feeds a consumer whose
`input_domains` include none of them, logging both elements. A transform whose
`output_domains` include System is skipped, because System is the default that
undeclared pass-throughs such as `identity` report while forwarding GPU frames.
So a System producer feeding a GPU-only consumer still fails at the first frame.
Sources are checked by the cascade, and muxers are skipped.
`hipupload` moves a Hip or CUDA frame from another GPU with `CrossDeviceCopier`,
a download into host memory and an upload on tokio's blocking pool, the only path between the two
vendors, since ROCm imports only memory amdgpu exported. `hipcompositor` runs on
the device it names, or else the one its first frame arrives on, and copies a
frame from any other GPU onto it the same way. `hipconvertscale` refuses a frame
from a device other than the one it names. The device stays out of `DomainSet` and the
caps, as GStreamer keeps it in the element and its context rather than the
caps.

`framesplit` spreads one stream over branches on different devices for
throughput. It sends each frame to the first output whose link has room, trying
outputs in port order, so the faster device's branch goes first, and it asks
through `MultiOutputSink::poll_port_ready`, which polls the link without sending.
`framemerge` emits frames in the order `framesplit` sent them, from a log of
output ports the two share by their `dispatch-log` name, as `intersink` and
`intersrc` share a `producer-name`. The merge waits only for the branch holding
the next frame, so a branch the split has not used does not hold the others back,
which a merge by PTS cannot avoid. A `Segment` and a `Gap` reach it on every branch,
and the first copy goes out in its place among the frames. After a `Flush` it drops
what the branches still send from before it. `roundrobin` sends each frame to the next
output in turn and waits when that output is full, as gst's does. GStreamer has
`funnel`, which merges in arrival order, but no merge that restores the split
order. Every branch must emit one frame for each frame it receives:
a dropped frame leaves the merge waiting until that branch ends.

`g2g-launch --profile <file>` and `g2g-launch-py --profile <file>` measure the
costs the placement planner reads. The profile run uses one thread per element,
because on the shared thread an element that awaits work is polled again only
after the others' host work, which turned a 0.04 ms convert into the 2.7 ms frame
period. `placement::ProfileRun::prepare` times every element. A GPU element, one
with a `device-id` or `cuda-device-id` property that declares a device, writes
GPU frames or takes only GPU frames, is timed on its device: the declared one,
the device its Hip frames carry, or for `hipdownload` the device of the GPU
element upstream. A `HipSync` goes after each element whose output is a Hip
frame and waits on the frame's ready event on tokio's blocking pool, because HIP
elements return once their kernels are queued. An entry has three medians over
the frames after the first ten, from the run's `VisitRecorder`: host time, the
`StageVisit::poll_ns` the element spent running on its thread, wait time, the
rest of its `process()` call, and GPU time, the wait in its sync. The runner
times each arm's polls (`PollTimed`) only when visits are recorded. The runner's
latency histograms have power-of-two buckets, too coarse to rank two devices. An
entry is keyed by the element's Rust type name (`type_name` on every dyn element
trait), its writable properties other than the device and backend ones, its
`execution-provider`, the caps on each input, and the device with its product
name, or no device for an element timed on the CPU. A run merges into the file and replaces the
entries it measured again, so one run per device setup builds up the
candidates. After the elements, every ordered pair of devices in the file gets a
copy timing, a fixed overhead and a bandwidth fitted from the median of 21 copies
of 4 KiB and of 16 MiB through `CrossDeviceCopier`'s staging path. `ortinfer`
passes its `device-id` to the CUDA, TensorRT, ROCm and MIGraphX providers and
reports it as its device, with the vendor set by the provider.

`g2g-launch --placement-profile <file>` (and `g2g-launch-py`) places the line on
the GPUs before it runs. An element is placeable when its device property is -1,
plus `vendor=unknown` on HIP elements, which is GStreamer's HIP `device-id -1`
meaning any device. `ortinfer` takes -1 as its default and then runs on the
provider's device 0. `nvdec` takes `cuda-device-id=-1` with a default of 0, as
`nvh264dec` defaults to 0, and opens device 0 when nothing places it.
`hipdownload` has `device-id` and `vendor` like the other HIP elements. `placement::place_launch_graph` parses the line a second
time and negotiates that copy with `negotiate_graph` to get each edge's caps,
which index the profile alongside each element's properties, as `--profile`
recorded them. Each placeable element's candidates are the devices with a
matching entry, and an element on a fixed device must have an entry for that
device. A missing entry, a missing copy timing for a device pair the search
tries, or a device whose product name differs from the profile's fails the
launch. Candidates keep the element's `execution-provider`, so a line that names
`migraphx` runs on an AMD GPU only. `plan_placement` tries every combination of candidates, up to a million,
and keeps the cheapest. Under `--objective latency` (the default) the cost is
the longest source-to-sink path through element times, each the sum of its
three, and the copies placed between devices. Under `throughput` it is the
largest per-frame load on any resource: each GPU, charged its elements' wait and
GPU time, each device-pair link, charged its copies, each element, charged its
host and wait time, and each copy, charged the copy plus the GPU time its
producer leaves queued, since a cross-GPU copy waits for that work inside the
same visit. Without `--threads` one thread runs every element, so it is charged
every element's host time. On the 1080p `videotestsrc ! hipupload ! hipconvertscale`
line that thread is the bottleneck (2.68 ms predicted, 359 fps measured), and
moving the convert to the 680M adds a copy that waits for the upload. A placed
element gets its device property, then `vendor`. `parse_launch`
has already spliced converters for the devices the line named, so
`place_launch_graph` runs `splice_domain_converters` again to add the copies
the placed devices need. The placement goes into the graph before `run_graph`,
and the launcher prints one line per placed element. The search does not insert
`framesplit`.

On AMD, `hipupload` imports a linear dma-buf frame with
`hipImportExternalMemory`, as GStreamer's `hipupload` does, and keeps each import
in a cache keyed by the dma-buf's inode, the same `DmaBufImportCache` the wgpu
importer uses. The Hip frame holds a share of the dma-buf, so `v4l2src` does not
requeue the buffer until the Hip frame drops. ROCm imports only memory amdgpu exported, such
as a Vulkan or VA-API export, and returns `hipErrorOutOfMemory` for a CPU-backed
dma-buf (a udmabuf, a UVC webcam's buffer). Then, and always on NVIDIA,
`hipupload` maps the dma-buf and copies it through the CPU in its plane layout,
after one warning.
`hipupload` waits for a frame's sync_file (see "Cross-device synchronisation"
in `transports.md`) before it reads the dma-buf, and refuses a frame that
carries only the timeline semaphore, which reaches it only across a process
boundary. ROCm 7.2 cannot import a semaphore at all on Linux
(`hipImportExternalSemaphore` returns not-supported), so the wait is on the CPU,
on tokio's blocking pool. ROCm never closes an imported fd, so `HipExternalBuffer` holds
it until the import is destroyed.

`waylandsink` shows a frame in the format it arrives in. Before its first
negotiation it opens a short Wayland connection and reads the compositor's
`wl_shm` formats and the linux-dmabuf format table, bound at version 3, the last
version that sends the table as modifier events. It accepts each of those formats
that `DRM_FOURCC_FORMATS` names, NV12 first, and a dma-buf format only when the
table lists it with the linear modifier. A dma-buf frame is imported with its own
modifier and fails with an error when the table does not list that format and
modifier pair. With no compositor it accepts nothing. A system-memory frame is copied into a
`wl_shm` buffer and a dma-buf frame is imported, so a system-memory frame in a
format the compositor takes only as a dma-buf (UYVY and ARGB on Weston 13 and
mutter 51) fails with an error that suggests `videoconvert`. The compositor
converts YUV to RGB. When it offers `wp_color_representation_v1` (mutter 51 does,
Weston 13 does not) the sink sets the matrix and range from the caps colorimetry
through `Colorimetry::yuv_conversion`, otherwise the compositor's default applies.

`hipconvertscale` converts and scales Hip frames between NV12, I420, YUY2,
P010, RGBA, BGRA, RGB, the planar `RGBP` and `BGRP`, and the float `RGBA_F16LE`,
`RGBA_F32LE`, `RGB_F16LE`, `RGB_F32LE`, `RGBP_F16LE` and `RGBP_F32LE`, whose
samples run 0.0 to 1.0 as in GStreamer 1.30. `HipConverter` holds one kernel
compiled for the input and output format pair, with the formats, each side's
`Kr` / `Kb`, range and bit depth passed as `-D` defines, so YUV math decodes
10-bit P010 at its own depth. Scaling is bilinear, chroma included, and
`add-borders` letterboxes the picture inside the output, on even rows and
columns for a 4:2:0 output. `video-direction` takes GStreamer's eight
orientation nicknames, passed to the kernel as the source-point expressions for
the turn. A turn that swaps width and height swaps them in the derived output
caps too, so a bare `hipconvertscale video-direction=90r` emits the transposed
size. `hipconvert` and `hipscale` are the same element limited to a format
change or a size change.

`cudascale` resizes NV12, RGBA and BGRA frames in CUDA memory to the size a
downstream caps filter sets, stretching the picture with bilinear filtering,
chroma included. A frame already at that size passes through. It runs on the
primary context of the device its frames arrive from. Its kernel is PTX checked
in next to the element, which `tools/cudascale-ptx.sh` builds from
`cudascale.cu` with CUDA 12.8's NVRTC for `compute_52`. NVIDIA drivers load PTX
only up to the ISA of their own CUDA release, and 12.8 matches driver 570, the
oldest driver NVENC API 13.0 runs on, so release hosts need no CUDA toolkit.

`hipcompositor` composites Hip frames of any format `hipconvertscale` reads.
Each output frame fills an RGBA f32 canvas with the background, then blends
every pad in paint order with `blend_into_canvas`, a kernel in the same source
as `HipConverter`. That kernel samples the pad with the converter's bilinear YUV
or RGB reads, and blends straight alpha the way the CPU compositor does. A
`HipConverter` then writes the canvas in the output `format`. The pads use the
CPU compositor's `sinkN-*` properties.

### The copy plan

Because negotiation resolves the memory domain of every link before a frame
flows, whether a pipeline is zero-copy is answerable at construction time, not
only measurable after. `copyplan`, pure like `dot`, turns the negotiated per-edge
domains and fixated caps into a `CopyPlan`: the sequence of memory hops, the
domain a frame occupies on each edge, and the transfers between differing
domains.

A transfer is recorded at any node whose output domain differs from the domain it
consumed. `classify` sorts it into `None`, `Interop` (a dma-buf import or export
or a device-to-device bridge), `DeviceHost` (a GPU download or upload over the
bus), or `CrossDevice`, and it counts as a real frame copy only when a raw heavy
buffer (`Caps::is_raw_media`, so raw video, PCM audio or a tensor) crosses on both
sides. A decode from `CompressedVideo` to `RawVideo`, or an off-GPU encode, is
shown in the trace but not miscounted.

`CopyPlan::check(CopyPolicy)`, over `Allow`, `AtMost(n)` and `DenyAll`, enforces a
copy budget as a graph-level contract: a pipeline meant to stay resident on the
GPU fails the check the moment an accidental host round-trip appears, rather than
silently paying for it at runtime. `g2g-launch --copy-plan` prints the report and
`runtime::copy_plan(vg, caps, memory)` builds it from a negotiated graph. The
runner enforces it directly: `run_graph_with_copy_policy` runs the plan after
negotiation and, before any frame flows, refuses to start a graph that exceeds
the budget (`G2gError::CopyBudget`). This is what GStreamer cannot state: not
that zero-copy is possible, but that this graph is proven zero-copy or it will
not start.

The check is scoped precisely, to memory-domain transfers of a raw frame, a
device-to-host or cross-device copy. An intra-domain algorithmic copy, a
`videoconvert` allocating a new System buffer, stays within one domain and is not
a domain transfer, and the plan trusts each element's declared `output_memory`
and `input_domains`. So zero-copy here means no raw frame crosses a memory-domain
boundary, the property that governs GPU-resident and DMA pipelines.

### Buffer pools

Inside real-time or `no_std` loops, dynamic allocation during steady-state
streaming is prohibited. Elements acquire pre-allocated slots from a bounded
`BufferPool` and dropping the resulting handle returns the buffer.

```rust
let pool = BufferPool::new_byte_pool(count, bytes);
let buf = pool.acquire().await;  // awaits if exhausted; backpressure-friendly
let mut frame = SystemSlice::from_pool(buf, frame_len);  // valid payload length
```

On `no_std + alloc` and `std`, `BufferPool<T>` wraps `Arc<Mutex<Vec<T>>>` plus a
`VecDeque<Waker>` of acquire waiters, `acquire().await` resolves the moment a
`PooledBuffer` elsewhere is dropped, and `try_acquire()` is the sync fast path for
non-blocking contexts. The strict no-heap pools and the `StaticLendRing` zero-copy
lend are in [embedded.md](embedded.md).

The `SystemSlice` carrier supports three ownership models transparently:
`SystemSlice::from_boxed(Box<[u8]>)` for one-off frames,
`SystemSlice::from_pool(PooledBuffer<Box<[u8]>>, len)` for recycled frames, where
the buffer may exceed the frame so the valid length is carried, and
`SystemSlice::from_foreign(ptr, len, free, user)` for a zero-copy lend of borrowed
bytes, a `StaticLendRing` slot or an application buffer through the C ABI.
Downstream elements treat them identically.

The control plane carries the same no-allocation contract. `OutputSink` is
poll-based, its required method being `poll_push` with `push` wrapping it in a
stack `PushFuture`, so a push through `&mut dyn OutputSink` costs no heap either,
pinned at zero by `m616_dyn_push_allocates`. The element's own `ProcessFuture` is
opt-in: an element that declares a boxed one pays one box per `process` call, and
one that declares a concrete future type runs heap-free through the whole dyn
runner, with `m1000_dyn_graph_noalloc` proving a 3-stage `run_graph` steady state
at zero allocations.

---

## Graph orchestration

### Typed caps

Traditional architectures rely on runtime string lookups for stream capabilities,
such as `"video/x-raw, format=NV12"`. g2g enforces strongly typed structures.

```rust
#[derive(Clone, Debug, PartialEq)]
pub enum Caps {
    RawVideo { format: VideoFormat, width: Dim, height: Dim, framerate: Rate, .. },
    CompressedVideo { codec: VideoCodec, .. },
    Audio { format: AudioFormat, channels: u8, sample_rate: u32 },
    Tensor { dtype: TensorDType, shape: TensorShape, layout: TensorLayout },
    Text { format: TextFormat },
    ByteStream { encoding: ByteStreamEncoding },
    ..
}

/// `Fixed` after Phase 2; `Range`/`Any` only legal during Phase 1.
pub enum Dim { Any, Range { min: u32, max: u32 }, Fixed(u32) }
pub enum Rate { Any, Range { min_q16: u32, max_q16: u32 }, Fixed(u32) }
```

The `Tensor` variant is first-class because ML elements negotiate caps the same
way video elements do, rather than sitting outside the graph model. The video
kinds split into `CompressedVideo` and `RawVideo` so a codec-to-raw mismatch is
caught at `intersect`, and `ByteStream` types a not-yet-demuxed container link.

`Text` is likewise a first-class media kind, `Caps::Text { format: TextFormat }`,
rather than a bolted-on subtitle path. A `Text` link carries any text payload, a
subtitle cue, a caption, a transcription, an OCR result or an overlay string,
with `TextFormat` naming the syntax (`Utf8`, `PangoMarkup`, and the structured
`Srt`, `WebVtt`, `Ssa` and `Ttml`). Subtitle is not a separate variant: it is
timed `Text`, the cue's on-screen window carried as the frame's PTS and duration,
so one caps kind serves overlay rendering, captioning and text analytics. A
subtitle parser (`SubParse`) is the text-domain analog of a codec decoder, taking
a structured format on its sink pad and emitting plain `Utf8` cues via the same
`DerivedOutput` negotiation a decoder uses.

### Colorimetry

Both video variants carry a `colorimetry: Colorimetry` field: four enums for the
CICP vocabulary (`MatrixCoefficients`, `TransferCharacteristics`,
`ColorPrimaries`, `ColorRange`), each with an `Unknown` wildcard, plus presets
matching GStreamer's named colorimetries (`Colorimetry::BT601`, `BT709`,
`BT2020`, `BT2100_PQ`, `BT2100_HLG`, `SRGB`).

In `intersect`, `Unknown` is the per-field identity and two different concrete
values are an empty overlap, so an untagged link never blocks a tagged peer while
a wrong tag fails the link instead of silently converting with the wrong matrix.
Like `Interlace`, `Unknown` survives `fixate` and counts as fixed: negotiation
solves as before, and the concrete value arrives at runtime via `CapsChanged` when
a bitstream parser refines it, `h264parse` and `h265parse` reading the VUI colour
description and `vulkanvideodec` reading the VUI or the AV1 `color_config`.
Codepoints are validated at the parse boundary by `Colorimetry::from_cicp`, where
anything unmodeled maps to `Unknown` and never a guess.

Decoders copy the input caps' colorimetry onto their raw output caps. Where
`ffmpegdec` converts a monochrome picture to YUV, libswscale writes BT.601 limited
range, and the output caps have that instead. Transforms
that change the picture (`videoscale`, `videocrop`, `videoflip`, `videobox`,
`videoconvert`) build theirs from a `videofx::RawStream`, a copy of the input with
the changed fields replaced, so colorimetry, pixel aspect ratio and scan structure
are kept unless the element changes them. The encode
side is the inverse: each field's `to_cicp` gives the codepoint the caps value
names, with `Unknown` writing 2 for unspecified, and `ffmpegenc` puts those on the
libavcodec context before it opens the encoder, which is where libx264 and NVENC
both read the SPS VUI colour description from. `mfencode` rewrites the VUI of each
SPS the encoder MFT emits (`vui::sps_with_vui_head`), since the MFTs drop or
miswrite colour attributes set on their media types. `openh264enc` and
`mediacodecenc` rewrite theirs the same way. `vpxenc` sets VP9's colour space and
range, and VP8 has neither, so its colorimetry is on the caps and in the container only. `vtencode` rewrites the SPS of
each keyframe the same way, and a caps change that alters the description makes the
next picture a keyframe. VideoToolbox converts the BGRA input of `vtenc_h265a` with the
BT.709 matrix to limited range, and the stream is tagged with those. With `cv-output`
`vtdecode` tags full range streams as limited, because VideoToolbox scales the samples
to the video range buffers that mode asks for. The same colorimetry rides the
compressed output caps, so an untagged input encodes to an untagged stream and a
tagged one survives a re-encode. The caps string form is GStreamer's
`colorimetry=` value, a preset name or the numeric
`range:matrix:transfer:primaries` 4-part form, printed by `to_gst_string` and read
by the launch caps-filter parser.

Converters and sinks consume the field, matrix and range only.
`Colorimetry::yuv_conversion` resolves the pair a stage converts with, mapping an
`Unknown` matrix or range, and `Identity` which names GBR planes, to BT.601
limited, so an untagged stream converts exactly as it did before the field
existed. That is the single place the fallback lives, and a better guess would
change that function alone. `GRAY8` is the exception: `pixel::sample_colorimetry` makes its
unknown range full, as in GStreamer and ffmpeg. `videoconvert` copies the luma between `GRAY8` and
another YUV format and states the range on its output caps. The weights come from one `LumaCoefficients` table
beside `MatrixCoefficients`, the BT.601, BT.709 and BT.2020 NCL `(Kr, Kb)` pairs.
`g2g-plugins`' `yuvmatrix` derives from them both the 8-bit fixed-point tables the
CPU paths use (`videoconvert`, `videoconvertscale`, the
`compositor` background fill) and the normalized weights compiled into the GL and
WGSL convert shaders (`glsink`, `cudaglsink` and `cudakmssink` through `glnv12`,
and `wgpusink`), so no coefficient is written out twice. `g2g-ml`'s
`WgpuPreprocess` reads the same weights: they reach its compute shader in the dims
uniform rather than being spliced into the shader text, so a caps change rewrites
48 bytes instead of rebuilding the pipeline, and the host mirror the GPU tests
compare against is built from the same struct.

Converting the colorimetry itself is the `colorspace` element, the complement of
`videoconvert`: it changes what the samples mean and leaves the pixel format
alone, over 8-bit I420 and NV12 plus packed RGBA, BGRA and RGB. Matrix and range
go through an 8-bit RGB intermediate, decoding with the input's `YuvRgbMatrix` and
encoding with the output's, which makes it exactly a `videoconvert` to RGBA and
back and is how its tests derive their expected pixels. Transfer and primaries go
through linear light: the source curve linearizes, a source-to-target primaries
matrix built from the two chromaticity sets applies, every set modelled being D65
so no chromatic adaptation is needed, and the target curve re-encodes. Both curves
are folded into 256-entry tables at negotiation, and the whole element stays
`no_std` on `mathf`.

PQ and HLG convert too. Linear 1.0 is the 203 cd/m2 HDR reference white of BT.2408,
which is what the SDR curves already put at code 255, so both halves of a
conversion meet on one scale. An HDR source headed for an SDR transfer is tone
mapped with the BT.2390 EETF, applied to the pixel's brightest channel in the PQ
domain and scaled onto all three so the hue holds, from the `hdr-peak-nits` source
peak, where an HLG source peaks at the 1000 cd/m2 display its OOTF is defined
against, down to reference white. The other direction encodes the light it has and
expands no highlights, and a source that peaks at reference white needs no tone map
at all, which is what makes an SDR round trip through PQ exact. Only the two steps
whose value is per pixel rather than per code, the HLG OOTF and the tone map, cost
a `powf`.

An untagged transfer or primaries cannot be converted away from, so the output
stays untagged on those two fields instead of being relabelled, while matrix and
range do convert from an untagged input since `yuv_conversion` resolves those. The
target comes from the negotiated output caps, or from the `colorimetry` property
when set, and a pin the property contradicts fails negotiation. An RGB layout
carries no matrix and no range, so those never reach its output caps.

A mid-stream refinement reaches these stages as the runner's `configure_pipeline`
call under the new `CapsChanged`: the CPU stages re-derive their table, `wgpusink`
rebuilds its NV12 blit pipeline, and the GL sinks respawn their worker, whose
program has the weights compiled in. `VideoConvert` takes the matrix from
whichever side carries YUV, the input, or the negotiated output caps for an RGB
input, and declares on its output caps what it wrote: a YUV target carries the
matrix and range of the YUV side, an RGB target neither, and the input's transfer
and primaries ride through. The `Compositor` mixes in input 0's colorimetry, fills
its background through that same conversion, limited-range black by default,
and announces the refined output caps when they firm up after negotiation.
`WgpuCompositor` mixes `Rgba8` textures only, planar YUV mixes stay on the CPU
`Compositor`. All three compositors (`Compositor`, `WgpuCompositor`,
`HipCompositor`) keep their canvas, pads, input-0 cadence, colorimetry and
segment in one `CompositorCanvas` and run every packet through
`process_compositor_packet`. The pad geometry is shared too:
`CompositorPad::dest_rect` applies `sizing-policy`, where `keep-aspect-ratio`
fits and centres the input in its pad rectangle as `gst_video_center_rect`
does. The `source` operator copies the pad's colour and scales its alpha by the
pad alpha, and on planar YUV it copies the samples, as GStreamer's compositor
does. Each element supplies only the `CompositorBackend`
pieces: what it caches per input frame, how it composites one output frame, and
which input caps it takes.

Raw frames of any size share one tight layout, `RawVideoFormat::plane_stride` and
`plane_rows`, which every byte-size helper derives from. Subsampled chroma rounds
up, so a `w x h` 4:2:0 frame carries `ceil(w/2) x ceil(h/2)` chroma samples, and a
YUYV row holds whole Y0 U Y1 V groups, `4 * ceil(w/2)` bytes, as ffmpeg's
`yuyv422` and GStreamer's `YUY2` do. A v210 row is the 10-bit sample stream
U Y V Y, three samples to each little-endian 32-bit word, padded to whole 128-byte
blocks of 48 pixels, and an r210 pixel is one big-endian 32-bit word with red in
bits 29 to 20, green in 19 to 10 and blue in 9 to 0, rows unpadded. Both follow
GStreamer: ffmpeg's r210 codec pads each row to 64 pixels instead, and its v210
encoder clips samples to 4..1019 and refuses an odd width. `videoconvert` unpacks
v210 to `I422p10` and packs it from there, byte for byte as ffmpeg's v210 codec
does on the samples both accept. `GBR_10LE` holds G, B and R as three
full-resolution planes of 10-bit little-endian samples, ffmpeg's `gbrp10le`.
`videoconvert` repacks r210 to and from it without loss, and converts it to and
from every other format through 8-bit RGBA. The CPU paths take odd sizes on that
layout.
Between bit depths `videoconvert` shifts limited range luma and all chroma, as ffmpeg
does, and stretches RGB and full range luma to the target's highest code.
`videoconvert` and `colorspace` average an edge chroma sample over the pixels
inside the picture and give the last luma column or row the last chroma sample on
the way back. `videoscale` and `videoconvertscale` map chroma positions through
the luma scale rather than the chroma plane's own, so the rounded-up sample count
does not shift the chroma grid. `videocrop` and `aspectratiocrop` keep their even
insets and crop an odd frame plane by plane. `videoflip` remaps each plane at its
own size, the chroma plane at its rounded-up size with no resample, as GStreamer's
`videoflip` and ffmpeg's `hflip` / `vflip` / `transpose` do, and matches ffmpeg
byte for byte.

### Active picture

With `metadata`, `h264parse` and `h265parse` attach `afd::AfdBarMeta` to
the access unit from registered T.35 SEI. They combine its DTG1 active-format
code and GA94 bar data. DeckLink capture produces the same metadata from
ST 2016 ancillary packets. Decoders carry it with the corresponding picture.

`videocrop use-afd=true` uses the metadata when no explicit inset or clean
aperture is set. It derives the active picture from the frame dimensions and
sample aspect ratio, or uses the signalled bars for bar-only, unknown, and
wider-than-16:9 formats. It handles letterbox and pillarbox boundaries,
including asymmetric bars. Top and bottom bars use broadcast line numbers
and are applied to recognized SD and HD rasters. New output dimensions go
downstream before the affected frame, with the input pixel aspect preserved.
An aspect-preserving video sink then fits the cropped picture to its window.

### Pixel aspect ratio

Both video variants carry `pixel_aspect: PixelAspect`, GStreamer's
`pixel-aspect-ratio`: `Any`, or `Exact(AspectRatio)`, a pixel's width over its
height as a reduced nonzero fraction. `Any` is the absent gst field. It intersects
with any value and survives `fixate`, and a consumer reads it as 1/1, as gst does.
Two different exact values fail to intersect, so a caps filter asking for a ratio a
source cannot produce fails the link. Sources whose pixels are square
(`videotestsrc`, `patternsrc`, the v4l2, libcamera, PipeWire and platform camera
and screen sources) advertise 1/1. A transform that passes the picture size
through couples the ratio across the link, and `videoconvert` and `colorspace`
carry the input's ratio to their output. The parsers (`h264parse`, `h265parse`,
`mpegvideoparse`, `mpeg4videoparse`, `vc1parse`) put the bitstream's sample aspect
in their refined caps, and a ratio declared by upstream caps overrides it, as in
gst. `av1parse`, `vp8parse` and `vp9parse` pass the upstream ratio through, since their
streams code none. The
containers declare it too: Matroska `DisplayWidth` / `DisplayHeight` (gst's formula,
the same for display units 0 to 3, a missing side taking the pixel side), the MP4
`pasp` box, the y4m `A` parameter (`A0:0` is unknown) and the MPEG sequence header
`psdemux` reads. Decoders copy the ratio from their compressed input to their raw
output, as they do the colorimetry. `videoscale`, `videoconvertscale`, `cudascale`,
`d3d11convert` and the HIP converter and scalers derive an output pixel aspect
ratio that keeps the picture's display aspect. When downstream pins a ratio,
these scalers use the nearest allowed width that preserves display aspect
at the negotiated height. An explicit width takes precedence.
The solver makes that choice at startup and again when input caps change.
The HIP scalers account for rotation, and `add-borders` fits the picture into
the output when downstream pins a ratio. `wgpusink` opens its window at the
display size (gst's rule: keep the stored height when the display aspect
divides it, else the width) and, with `force-aspect-ratio` on (the default),
letterboxes the picture through the render pass viewport when the window takes
another shape. `glsink` and `cudaglsink` use the same display sizing and
`force-aspect-ratio` property. Their EGL window follows the compositor size
and the GL viewport places the picture within it. `d3d11videosink` opens at the
display size and fits the DXGI swapchain's child window within a black Win32
client area. `metalvideosink` opens an AppKit window at the display size and
fits the Metal viewport to the drawable, including app-supplied drawables.
Both expose `force-aspect-ratio`. `waylandsink` opens at the
display size and follows the compositor size. Its window surface is a black
buffer scaled to that size and the picture is a subsurface letterboxed inside
it, both through `wp_viewporter`. A caps change to a new size in the same format resizes that
window rather than opening another. Encoders carry the input ratio to their output caps.
`x264enc` and `ffmpegenc` set libavcodec's `sample_aspect_ratio`, which its encoders
write as the VUI sample aspect, and `nvenc` sets NVENC's display aspect, from which
the driver derives it. `mfencode`, `vtencode`, `openh264enc` and `mediacodecenc` write it
in the same SPS rewrite as the colorimetry. `vpxenc`, `av1enc` and `svtav2enc` carry it on
the caps only. `mp4mux` writes a `pasp` box for an exact ratio and widens the `tkhd` width
by it, as qtmux and ffmpeg do. `matroskamux` writes nothing for square pixels, else
the reduced display aspect under `DisplayUnit` 3, or in a WebM file, which allows
only pixels, a display size with one side stretched and rounded (gst's formula).
`y4menc` writes `A` for an exact ratio. The caps string field is
`pixel-aspect-ratio=n/d`, printed only for an exact value. The wire format carries
it from version 5.

### The negotiation lifecycle

Because g2g enforces a sans-IO and asynchronous execution model, capability
negotiation happens in a deterministic handshake before any data frame
processing begins. This replaces GStreamer's query and event system with a
state-machine-driven future matrix.

```
                   Phase 1: Downstream Query (Caps Filter)
           Element A ───────────────────────────────────► Element B
                     "Here is what I can produce.
                      What can you handle?"

                   Phase 2: Upstream Selection (Fixate)
           Element A ◄─────────────────────────────────── Element B
                     "I choose NV12 at 1080p.
                      Allocate your buffers."

                   Phase 3 (rare): Re-fixation
           Element A ◄─────────────────────────────────── Element B
                     "Allocation failed at 1080p;
                      counter-propose 720p."
```

In Phase 1 the runner invokes `intercept_caps()` on the source, passing initial
configuration or upstream hardware constraints. Each element returns a `Caps`
value containing ranges or `Any` where parameters are flexible, and the
downstream peer intersects against its own internal capabilities and returns a
narrowed set.

In Phase 2 the final caps are fixated, so every `Dim` and `Rate` becomes `Fixed`,
and the fixated `Caps` travel back upstream via `configure_pipeline()`. Each
element allocates exact byte arrays or VRAM texture sizes, ensuring zero dynamic
allocations during steady-state streaming.

In Phase 3, if an element's allocation fails on a VRAM budget or a driver limit,
`configure_pipeline()` returns `ConfigureOutcome::ReFixate(Caps)` with a
counter-proposal and the runner restarts Phase 2 from that element. This bounded
backtrack avoids the GStreamer pattern of failing the entire pipeline on
allocation pressure.

The solver that runs this over a whole DAG, rather than one link at a time, is in
[caps.md](caps.md).

### The element traits

Transform and sink elements implement `AsyncElement`: packet in, 0 to N packets
out. Source elements have no input pad and instead implement `SourceLoop`, which
is called once and iterates internally until EOS. The two traits share the
`intercept_caps` and `configure_pipeline` semantics.

```rust
pub trait AsyncElement: ElementBound {
    type ProcessFuture<'a>: Future<Output = Result<(), G2gError>> + 'a
    where Self: 'a;

    /// Phase 1: Intersect proposed caps with internal capabilities.
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError>;

    /// Phase 2/3: Fixate the agreed caps and initialize hardware buffer pools.
    /// Returns `ReFixate(caps)` to trigger Phase 3 with a counter-proposal.
    fn configure_pipeline(
        &mut self,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError>;

    /// Execution: process one input packet, pushing 0..N outputs into `out`.
    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a>;
}

pub trait SourceLoop: ElementBound {
    type RunFuture<'a>: Future<Output = Result<u64, G2gError>> + 'a
    where Self: 'a;

    fn intercept_caps(&self) -> Result<Caps, G2gError>;
    fn configure_pipeline(&mut self, absolute_caps: &Caps)
        -> Result<ConfigureOutcome, G2gError>;

    /// Runs until EOS or error. Implementation MUST emit a final
    /// `PipelinePacket::Eos` before returning. Returns the count of
    /// `DataFrame` packets pushed (excluding `Eos`).
    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a>;
}
```

`process` takes `&mut self` to accommodate stateful codecs, demuxers and parsers,
and the sink argument accommodates fan-out (demuxers), fan-in (batchers), and
elements that emit nothing until enough input has accumulated. Push is async so
elements await downstream capacity rather than failing fast on a full bounded
link.

The runner calls a transform's or sink's `configure_pipeline` at startup and
again on every mid-stream `CapsChanged`, the way a GStreamer element gets
`set_caps` again on a new CAPS event. A reconfigure rebuilds only what the caps
determine, such as a scaler sized to the input or an encoder's geometry. Stream
state is created once and survives it: packet sequence numbers, frame counters,
timestamps that must stay monotonic, cipher nonce and IV counters, open sockets
and retransmit histories. Moonlight drops frames numbered below the last one it
received, and a restarted GCM nonce counter reuses nonces under the same key.

The `ElementBound` marker is `Send` on multi-threaded targets and empty on
single-core ones, gated by the `multi-thread` cargo feature, because Embassy and
the WebGPU main-thread wasm executor do not require `Send` and many
hardware-handle types cannot satisfy it. `Sync` is intentionally not required:
`process` takes `&mut self` so concurrent calls are statically prevented, and
cross-task sharing happens through channels rather than shared references.

The GAT-based `AsyncElement` is not `dyn`-safe, so for plugin registries on `std`
targets `g2g-core` provides `DynAsyncElement`, a boxed adapter with a blanket
impl over every `AsyncElement`.

The graph runner does not pay that box per frame. `DynAsyncElement` carries
`drive_transform_arm` and `drive_sink_arm` hooks whose blanket impls monomorphize
the arm loop over the concrete element type, so `run_graph` awaits each element's
own `ProcessFuture` unboxed, one boxed arm future per run and none per frame. The
erased `process` remains for callers that drive an element directly through the
trait object, and an element opting into the zero-alloc steady state declares a
concrete non-boxed `ProcessFuture`.

The same treatment applies to the fan-in and fan-out arms:
`DynMultiOutputElement::drive_demux_arm` and `DynMultiInputElement`'s
`drive_muxer_arm`, `drive_muxer_arm_owned_tick` and `drive_fanin_sink_arm`
monomorphize the demux, muxer (arrival-order and PTS-ordered) and terminal fan-in
arms over their element, so a demux or muxer node also runs with no per-packet
box. A graph node built from a `&mut dyn` element keeps a boxed per-packet future,
since the concrete type is already erased, and the arm drives it through a private
`AsyncElement`, `MultiInputElement` or `MultiOutputElement` face over the trait
object. `no_std` graphs use concrete element types composed via a typed graph
builder, with no boxing and no virtual dispatch.

### The pad model

Pads are not a first-class type. An element's input and output endpoints are
encoded by which trait it implements and by the `&mut dyn OutputSink` parameter
shape. There is no `pub struct Pad`, no per-pad metadata, and no runtime
introspection.

| Topology | Trait | Input pad | Output pad |
| :--- | :--- | :--- | :--- |
| Source (0 to 1) | `SourceLoop` | none | `&mut dyn OutputSink` arg to `run()` |
| Transform / sink (1 to 0..N) | `AsyncElement` | `PipelinePacket` arg to `process()` | `&mut dyn OutputSink` arg to `process()` |
| Terminal sink | `AsyncElement` whose `process()` ignores `out` | as above | `NullSink` sentinel |

This is deliberate. GStreamer's `GstPad` is a runtime object because GStreamer
composes graphs from string-keyed plugin factories loaded at runtime, while g2g
composes typed graphs at compile time, so pad metadata lives in the trait
signatures. The cost is that fan-out (tee), fan-in (muxer) and demuxer-style
dynamic pads require additional trait variants rather than runtime pad-list
mutation, which [runtime.md](runtime.md) covers.

### Backpressure and scheduling

Every link between elements has an explicit `LinkPolicy`, configured at graph
construction time. The choice is per-link because a single pipeline may have
lossy preview branches and lossless recording branches sharing an upstream
source.

```rust
pub enum LinkPolicy {
    /// Block the upstream future until the channel has capacity.
    /// Lossless; raises latency under load.
    Block,
    /// Drop the oldest queued frame on downstream stall.
    /// Default for live camera sources.
    DropOldest,
    /// Drop the newest (incoming) frame on downstream stall.
    /// Use when temporal coherence matters more than freshness.
    DropNewest,
}
```

The leaky variants are implemented in the per-edge data-plane sink: under a full
channel, `DropNewest` discards the incoming frame and `DropOldest` evicts the
oldest queued frame to make room. Only `DataFrame`s are ever dropped, and control
packets (`CapsChanged`, `Segment`, `Flush`, `Eos`) always block, so a leaky link
never corrupts the stream. If a full queue holds only control packets,
`DropOldest` falls back to blocking.

Drops are pipeline-observable, never silent: `RunStats::frames_dropped` reports
the total, and `run_graph` applies each edge's policy set via `graph.link_with`.
This per-edge policy replaces GStreamer's explicit `queue` element, since every
link is already a bounded channel and every node already its own scheduling arm.

### The `G2gError` type

Errors are a single closed enum so element authors handle the full set
exhaustively. Hardware-specific failures carry a backend-tagged payload rather
than collapsing to a `String`.

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum G2gError {
    /// Phase 1 failure: no non-empty intersection between proposed
    /// upstream caps and this element's supported caps.
    CapsMismatch,
    /// Element received a DataFrame before configure_pipeline succeeded.
    NotConfigured,
    /// Phase 2 failure: caller should retry Phase 1 with the proposal
    /// returned in `ConfigureOutcome::ReFixate`.
    FixationFailed,
    /// Buffer pool exhausted; transient, retry after upstream drain.
    PoolExhausted,
    /// Memory domain handed to an element that cannot consume it
    /// (e.g. a CPU-only filter receiving a VulkanTexture).
    UnsupportedDomain,
    /// Backend-specific hardware/driver failure.
    Hardware(HardwareError),
    /// Pipeline is shutting down; element should drain and propagate Eos.
    Shutdown,
}
```

---

## Clock and timing

All timestamps in g2g are `u64` nanoseconds relative to a single pipeline
reference clock. Source elements map their hardware capture clock onto the
reference clock during `configure_pipeline`, and downstream elements treat
presentation timestamps as monotonic.

```rust
pub struct FrameTiming {
    /// Presentation timestamp, ns relative to the pipeline reference clock.
    pub pts_ns: u64,
    /// Decode timestamp. Differs from PTS for B-frames; equals PTS otherwise.
    /// `FrameTiming::DTS_NONE` when the producer does not time decode order.
    pub dts_ns: u64,
    /// Nominal frame duration. 0 means "until next frame arrives".
    pub duration_ns: u64,
    /// Hardware capture timestamp in the source's native clock, preserved
    /// unchanged across the pipeline for end-to-end latency measurement.
    pub capture_ns: u64,
}

pub trait PipelineClock {
    fn now_ns(&self) -> u64;
}

/// Pipeline clock with async sleep. Sync sinks, paced sources, and jitter
/// buffers take `AsyncClock` so they can both observe and schedule against
/// time. `sleep_until_ns(d)` resolves immediately if `d <= now_ns()`.
pub trait AsyncClock: PipelineClock {
    type SleepFuture<'a>: Future<Output = ()> + 'a where Self: 'a;
    fn sleep_until_ns<'a>(&'a self, deadline_ns: u64) -> Self::SleepFuture<'a>;
}
```

A `pts_ns` of `FrameTiming::PTS_NONE` (`u64::MAX`, the value GStreamer spells
`GST_CLOCK_TIME_NONE`) marks a frame with no presentation time.
`FrameTiming::pts()` reads it as `None`, and `PresentationPacer` answers
`Pace::Now` for it without latching its anchor, so a sink presents the frame as it
arrives rather than holding it to a deadline or counting it a late drop.

A `dts_ns` of `FrameTiming::DTS_NONE` (also `u64::MAX`) marks a frame whose
producer does not time decode order, and is what `FrameTiming::default()` sets.
`FrameTiming::dts()` reads it as `None`, a muxer writes such a frame as decoding
when it presents, and `map_dts` shifts a decode time only when one is set. A
`dts_ns` of 0 is a real decode time, the first one of a reordered stream that
starts at 0.

Sink elements compare `pts_ns` against `now_ns()` to schedule presentation, and
`capture_ns` against `now_ns()` to report true glass-to-glass latency without
ambiguity about which clock domain a timestamp lives in. Backends provide
concrete implementations: a `WallClock` over `std::time::Instant` and
`tokio::time::sleep` for std targets, `embassy-time` for RTOS, and
`performance.now()` for wasm.

A free-running source feeding a sync sink is paced automatically by upstream
backpressure: the sink only consumes after `sleep_until_ns(pts)` resolves, which
throttles the channel, which throttles the source. No explicit source-side pacing
is required for sync playback.

Clock election, the audio master clock, PTP, presentation anchoring, the latency
fold and the QoS report are in [timing.md](timing.md).

---

## Target deployment environments

Because the core processing loop requires only `core` and `alloc`, deployment
profiles vary purely based on the top-level orchestration binary.

### Enterprise server node

- Runtime driver: Tokio multi-threaded runtime.
- Inter-element channels: bounded MPMC async channels (`flume`).
- Hardware interop: VAAPI decode through libavcodec, and V4L2 drivers producing
  `OwnedDmaBuf` handles.
- Cargo features: `multi-thread`, `std`.

### Deep embedded and bare-metal RTOS

- Target hardware: RTOS targets such as FreeRTOS, Zephyr, or microkernels.
- Runtime driver: the Embassy async executor, a single-threaded cooperative
  hardware timer loop.
- Inter-element channels: zero-allocation stack channels (`embassy-sync`).
- Hardware interop: fixed-memory DMA rings mapped to microcontroller video capture
  peripherals.
- Cargo features: none, the default `no_std + alloc`, or strict no-heap via
  `StaticBufferPool<_, N>` only.

The `no_std + alloc` core runs here directly: runner futures are executor-agnostic
and `ElementBound` is empty without `multi-thread`. The embedded surface is:

- `StaticBufferPool<T, N>` in `g2g-core`, pure `core` with no feature gate, a
  compile-time-sized zero-allocation pool yielding bounded mutable references
  checked via compile-time lifetimes. This is the strict no-heap pool the
  `Arc<Mutex<Vec<T>>>` `BufferPool` cannot serve.
- `EmbassyClock` (`embassy` feature) over `embassy-time`, the `no_std` analog of
  `WallClock`. The tick rate is selected at the feature and a HAL provides the time
  driver at link.
- `PacketChannel` and `EmbassySink` (`embassy-link` feature) over `embassy-sync`, a
  zero-allocation inter-task packet link. `SinglePacketChannel` (`NoopRawMutex`) is
  the single-executor default, and `SharedPacketChannel` (`CriticalSectionRawMutex`,
  hence `Sync`) is the variant that can live in a `static`, so spawned tasks reach
  it by `&'static`, since an executor's tasks take `'static` arguments.
- Two executor models over the same runner and element futures.
  `embassy-futures::block_on` drives a whole pipeline as one joined task, the
  bare-metal `fn main` entry the host tests use, and a real `embassy-executor` runs
  each element as an independently spawned task wired by static stack channels,
  with the scheduler interleaving them. The latter is host-verified via the std
  platform's `Executor::run_until`, which polls then returns on a completion flag
  instead of the diverging `run()` an embedded app's `fn main() -> !` calls, and a
  three-task source-transform-sink pipeline runs there with no HAL time driver.

`portable-atomic` backs the `metrics::LatencyHistogram` `AtomicU64` so `thumbv7em`
(Cortex-M) and `riscv32`, which lack 64-bit atomics, compile, and
`critical-section` makes the lock-based fallback interrupt-safe. The heap-free
build and the MCU element crates are in
[embedded.md](embedded.md).

### Browser sandbox

- Runtime driver: Web Workers spawned via `wasm-bindgen-futures`.
- Hardware interop: packets ingested via WebSockets or WebRTC data channels, parsed
  by browser hardware via the native WebCodecs JS API, and injected into WebGPU
  textures.
- Cargo features: `std`, since `wasm32-unknown-unknown` provides a usable `std`
  shim.

The browser target is `cfg(target_arch = "wasm32")` elements in `g2g-plugins`
behind the `web` feature, which implies `std`. The wasm bindings
(`wasm-bindgen`, `js-sys`, `web-sys`, `wasm-bindgen-futures`) are target-gated so
native builds never resolve them. No core change is needed: the runner future is
executor-agnostic, so `wasm_bindgen_futures::spawn_local` drives it on the browser
event loop, and wasm builds without `multi-thread`, so the `!Send` JS handle types
satisfy the empty `ElementBound`.

- `WasmClock`: `performance.now()` plus `setTimeout` sleep, the wasm analog of
  `WallClock`.
- `WebSocketSrc`: ingest over a browser `WebSocket`, parallel to `FileSrc` and
  `RtspSrc`.
- `WebHttpSrc`: a `fetch` response body as a byte stream in the caller's caps, the
  browser analog of `HttpSrc`, so `WebHttpSrc -> Mp4Demux -> WebCodecsDecode`
  plays an MP4 served next to the page.
- `WebCameraSrc` (`web-codecs` feature): `getUserMedia` frames through a
  `MediaStreamTrackProcessor` as `System` RGBA. A `VideoFrame` timestamp counts
  from the browser's capture origin, so the source stamps PTS on running time
  through a `CaptureAnchor`, as the native capture sources do.
- `WebRtcSrc` (`web` feature): ingest over a provided `RtcDataChannel`.
- `WebCodecsDecode` (`web-codecs` feature): wraps the browser `VideoDecoder`, with
  H.264 or H.265 Annex-B access units in and a `VideoFrame` copied to `System` RGBA
  out. The codec comes from the negotiated caps and picks the WebCodecs codec
  string built from the in-band SPS (`avc1.` or `hev1.`, ISO/IEC 14496-15 Annex
  E.3), and chunks stay Annex-B, which is what a config without a `description`
  means. The build needs `--cfg=web_sys_unstable_apis`.
- `WebCodecsEncode` (`web-codecs` feature): wraps the browser `VideoEncoder`, with RGBA in
  and H.264 Annex-B out. The browser picks the matrix, and its caps colorimetry is the
  `colorSpace` in the metadata of the first chunk, which arrives before the caps go out.
- `CanvasSink`: presents decoded RGBA to an HTML canvas via a 2D context created
  with `willReadFrequently`, which keeps the canvas in CPU memory: Chrome's
  GPU-accelerated 2D canvas draws nothing on some Linux Vulkan setups. It
  sizes the canvas to the video and offers a `WasmClock` candidate, so a browser
  graph with no other clock provider paces presentation on PTS like a native video
  sink. A browser repaints only between tasks, so a frame judged due now still
  yields to the event loop before it is drawn.
  `WebGpuCanvasSink` (`web-gpu` feature) is the zero-copy variant, importing the
  decoded `VideoFrame` as a `GPUExternalTexture` and sampling it in a render pass
  with no readback into wasm memory.

A complete in-browser glass-to-glass pipeline is
`WebSocketSrc -> H264Parse -> WebCodecsDecode -> CanvasSink`. The local gate for
the wasm build is
`cargo check --target wasm32-unknown-unknown -p g2g-plugins --features web`.

A whole graph can run inside a dedicated module worker: one wasm instance per
worker, the same single-threaded executor, no SharedArrayBuffer and no cross-origin
isolation. The page hands the worker an `OffscreenCanvas` from
`canvas.transferControlToOffscreen()`, which the sinks take through
`CanvasSink::from_offscreen_canvas` and
`WebGpuCanvasSink::from_offscreen_canvas` instead of looking an element id up in
`document`. A worker has neither `window` nor `document`, so `WasmClock` and the
WebGPU sink resolve `performance`, `setTimeout` and `navigator.gpu` off
`js_sys::global()`, cast to `Window` or `WorkerGlobalScope`. A transferred canvas
belongs to the worker for good, so a page switches graphs by reloading.

The chain
`WebSocketSrc -> WebCodecsDecode -> WebOrtDetect -> AnalyticsOverlay -> CanvasSink`
runs a real `.onnx` model over each decoded frame in the browser with CPU tensors.
`WebOrtDetect` lives in the `g2g-web` wasm leaf crate, not `g2g-plugins` which
cannot depend on `g2g-ml`, and splits the work so the pipeline stays one typed
graph: g2g owns preprocess, RGBA to `[1,3,640,640]` NCHW f32 with a whole-to-whole
resize, and postprocess, the same `g2g-ml` `DetectionPostprocess` channel-major
YOLOv8 decode and NMS the native chain uses, while a small `ort-shim.js`, a
wasm-bindgen module bundled into the pkg, owns only `session.run` over
onnxruntime-web.

onnxruntime-web runs single-threaded (`numThreads = 1`), so it needs no
SharedArrayBuffer and the demo serves from plain static HTTP with no COOP or COEP
headers. The shim picks the WebGPU execution provider when the browser offers a
hardware adapter, and the wasm CPU provider otherwise: Chrome's software adapter
(SwiftShader, `isFallbackAdapter`) runs YOLOv8n far slower than the CPU provider.
The `.onnx` is the same model format the native ORT path loads. The chain
runs on the single browser thread via `run_linear_chain`. It is validated headless
by `tools/wasm-demo/headless/run-ortdetect.mjs`, a WebCodecs-capable Chromium,
against a committed deterministic fixture
(`tools/wasm-demo/fixtures/tiny-detect.onnx`, generated by `gen-tiny-detect.py`)
that plants two detections per frame: the model loads, each frame yields exactly
two decoded detections, and the overlay boxes render to the canvas. Finite and
unbounded sources both run clean end to end, `WebSocketSrc` detaches its callback
on every exit, and `tools/wasm-demo/headless/repro-unbounded.mjs` checks the
unbounded case.

`docs/demo/` on the project site runs YOLOv8n from the browser with no server
behind it: `run_clip_detect_to_canvas` plays a committed MP4 through
`WebHttpSrc -> Mp4Demux -> WebCodecsDecode -> WebOrtDetect -> AnalyticsOverlay -> CanvasSink`,
and `run_camera_detect_to_canvas` runs
`WebCameraSrc -> WebOrtDetect -> AnalyticsOverlay -> CanvasSink`. The clip sink
never drops late frames, so a detector slower than the clip plays it in slow
motion rather than freezing on the last on-time frame. The camera graph links
the source to the detector with `LinkPolicy::DropOldest` at capacity 1, so the
detector always takes the newest frame, and its sink runs with `sync=false`. Both
graphs run under a `StateController` the page holds as a `PipelineControl`, so
the page pauses, resumes and stops them, and starting one demo stops the other.
The page calls `load_detector` on start, so the model downloads while the source
opens, and `ort-shim.js` fetches the model and the ONNX Runtime binary itself to
report download progress to the page as `g2g-progress` events. The pages workflow
builds `g2g-web` with wasm-pack into `docs/demo/pkg`.

### QNX

- Target hardware: QNX 8 on Cortex-A and x86-64 application processors, the
  reference platform for ISO 26262 and IEC 62304 automotive and medical systems.
- Portable surface: the pure-Rust core (`g2g-core` no-alloc and `alloc` /
  `runtime`, `g2g-mcu`, the `g2g-plugins` `no_std` baseline) compiles for
  `aarch64-` and `x86_64-unknown-nto-qnx800` with zero source changes, and Linux
  hardware elements are excluded by `target_os` gating. The spike and its build
  recipe are in `PORTABILITY.md`.

---

## The GStreamer bridge

To drive early adoption without forcing full system redesigns, g2g provides the
`g2g-bridge` wrapper library, compiled as a compliant C dynamic library
(`libgstglass2glass.so`), so an isolated g2g processing sub-graph executes inside a
legacy GStreamer pipeline.

```
┌────────────────────────────────────────────────────────┐
│               Legacy C GStreamer Pipeline              │
├────────────────────────────────────────────────────────┤
│  gst-rtsp-src ──► [ gst-glass2glass-bridge ] ──► qtmux │
│                          │                             │
│                          ▼                             │
│             ┌───────────────────────────┐              │
│             │   g2g Async Safe Core     │              │
│             │  (Wgpu Filter / Burn ML)  │              │
│             └───────────────────────────┘              │
└────────────────────────────────────────────────────────┘
```

The bridge intercepts the GStreamer pipeline's internal `GstBuffer`, extracts the
underlying OS hardware file descriptor (`GstDmaBufMemory`), wraps it as a
`g2g::OwnedDmaBuf` with a no-op close hook since GStreamer retains ownership of the
fd, and forwards execution to the Rust async engine. For the sync and async
impedance it runs a dedicated Tokio current-thread runtime on its own OS thread,
communicating with the synchronous GStreamer `chain` function via bounded channels,
which isolates GStreamer's threading model from the async future matrix without
blocking either side.

The implementation splits into a transport-agnostic core and a GStreamer-facing FFI
shell, so the hard part, the sync and async match and the lifecycle, is testable on
any host without a GStreamer dependency.

`BridgeGraph` (`g2g-bridge`) is the impedance core. It embeds a g2g sub-graph by
wrapping a user launch fragment as `appsrc ! <fragment> ! appsink`, parsing it
against the standard registry, and running it on a dedicated OS thread with its own
current-thread runtime. It exposes a synchronous API: `push(bytes, pts)` feeds the
embedded `appsrc`, `try_pull()` and `pull_blocking()` drain the `appsink`, and
`end_of_stream()`, `finish()` and `Drop` tear down. The `appsrc` and `appsink`
elements are the boundary this needs, synchronous external code feeding and
draining a running async graph with bounded-channel backpressure, so the bridge
reuses them rather than reinventing the channel plumbing. Per-instance channel
names are made collision-free with an atomic counter, since the named-feed
registries are process-global. On shutdown the drain handle is released before EOS
is signalled, so an un-drained graph cannot deadlock the join. It requires the
`multi-thread` feature, since the boxed graph must be `Send` to move to the run
thread, as in `g2g-capi`.

The GObject `GstBaseTransform` shell (`libgstglass2glass.so`, the `gstreamer`
feature) is a thin C shim (`csrc/gstglass2glass.c`, built by `build.rs` via
pkg-config and `cc`) that registers `glass2glass` as a real GStreamer element and
includes the actual GStreamer headers, so the GObject struct layouts are correct by
construction rather than hand-transcribed. It delegates to the C-ABI functions in
`src/ffi.rs`, which drive one `BridgeGraph` per instance: `set_caps` builds it from
the `fragment` property and the serialized sink and src caps, normalized so the
`(type)` annotations and whitespace GStreamer emits are stripped and g2g's caps
reader and launch DSL accept them, and `stop` destroys it.

The element handles both caps-preserving and caps- or size-changing fragments. A
preserving fragment, a wgpu effect, `videoflip`, or an ML preprocessor keeping the
pixel format, runs in place via `transform_ip`, the fast path. A fragment that
rescales or reformats declares its result through an `output-caps` property, and
the shell then advertises it via `transform_caps`, sizes the output buffer via
`get_unit_size` (`gst_video_info_from_caps`), and runs the out-of-place `transform`
from `inbuf` to `outbuf`. GstBaseTransform dispatches between the two by whether the
negotiated caps differ. `BridgeGraph` pins the sub-graph's `appsink` to the output
caps, equal to the input when preserving, which both enforces the contract and
gives a caps-driven transform a fixate target. The same `appsink` accepts only
`dmabuf` and `system` memory, so the launch auto-plug splices `wgpudownload` or
`cudadownload` after a fragment that ends on the GPU, and a dma-buf output passes
through untouched. With the `dmabuf-wgpu` feature a fragment that ends in a
`WgpuBuffer` gets `wgputodmabuf` instead, exporting on the producer's device.
The embedded `appsrc` declares its domains through `output-domains`: input caps
carrying the `memory:DMABuf` feature make it `dmabuf` only, so a fragment that
starts with `dmabuftowgpu` negotiates, and plain caps make it `system,dmabuf`,
since GStreamer may still hand a plain-caps element dma-buf memory. `memory:DMABuf`
output caps narrow the `appsink` to `dmabuf` the same way. GStreamer 1.24+ dma-buf
caps name the pixels as `format=DMA_DRM, drm-format=<fourcc>`. `BridgeGraph` maps the
fourcc of each format `dmabuftowgpu` imports back to the plain format, and fails
construction on any other fourcc. `read_memory_feature` splits a `<fourcc>:0x<modifier>`
value and reports the modifier, and `dmabuf_gst_caps` writes one back for any
modifier but linear, as gst does. A dma-buf frame the bridge hands back must carry
the modifier of the output caps, since the shell describes the buffer by those caps
alone, so `g2g_bridge_pull_buf` returns -2 for any other. The shell reads such caps through `gst_video_info_dma_drm_*`.
The wgpu elements, `wgpucompositor`, `wgpuupload` and `wgpudownload`, are in the
registry only with the crate's `wgpu` feature, which also brings in `dmabuftowgpu`
and `wgputodmabuf` on Linux, so a plugin built with `--features gstreamer,wgpu` runs a
GPU fragment inside `gst-launch-1.0` (`tools/gst-bridge-smoke.sh`).

Zero-copy DMABUF import exists at the ingest side: `appsrc` accepts a
`MemoryDomain::DmaBuf` frame through `AppSrcFeed::push_dmabuf`,
`BridgeGraph::push_dmabuf` feeds it, and the C-ABI `g2g_bridge_push_dmabuf` `dup`s
a GStreamer buffer's dma-buf fd, so GStreamer keeps the original and g2g's
`OwnedDmaBuf` closes only the dup, and no pixel bytes are copied at the boundary.

The dma-buf-consuming element is `dmabuftowgpu` (`g2g-plugins`, the `dmabuf-wgpu`
feature), which imports a `MemoryDomain::DmaBuf` frame into a GPU-resident
`wgpu::Buffer` via `VK_EXT_external_memory_dma_buf` (Vulkan `from_raw_managed` into
`create_buffer_from_hal`), so a bridge fragment like
`dmabuftowgpu ! <wgpu compute>` runs the imported buffer on the GPU with no CPU
copy. It is validated on an RTX 3060 by exporting GPU memory as a dma-buf fd and
re-importing it: a discrete GPU binds a GPU-visible dma-buf, and a CPU or
vmalloc-backed one, a USB webcam or udmabuf, it cannot, where the element returns
`UnsupportedDomain` rather than a wrong result.

The shell's dma-buf round-trip is wired on both sides. The data path is a single
`generate_output` override rather than `transform` or `transform_ip`, so the output
buffer may differ from the input in size and memory kind. On input it checks
`gst_is_dmabuf_memory` and imports the fd via `g2g_bridge_push_dmabuf`, else maps
and copies bytes, and on output the pull returns either system bytes or a dma-buf,
the FFI `G2gOut` carrying a `kind` discriminant, and the shell wraps a dma-buf frame
back into a `GstBuffer` via `gst_dmabuf_allocator_alloc` with the fd dup'ed. The
memory spans the whole dma-buf, and `G2gOut` carries where each plane sits in it, so
the buffer gets a `GstVideoMeta` whenever that layout differs from the caps' own, and the pulled g2g frame rides as qdata on the read-only
`GstMemory` until GStreamer frees it, so a recycling producer upstream cannot reuse
the buffer while downstream still reads it. A full
`dma-buf in -> glass2glass(identity) -> dma-buf out` round-trip is validated with a
memfd-backed dma-buf (`tools/gst-bridge-dmabuf-smoke.sh`), and the system-memory
path is unchanged (`tools/gst-bridge-smoke.sh`). The same script chains two
`glass2glass` elements on `memory:DMABuf` caps, a linear GBM buffer through
`dmabuftowgpu ! wgputodmabuf` and then `dmabuftowgpu ! wgpudownload`, and compares
the bytes that come out with the ones that went in. A system frame makes the same
trip with a first fragment of `wgpuupload ! wgputodmabuf` and `memory:DMABuf`
output caps. A tiled `gldownload` dma-buf must fail negotiation there.

A raw video system frame is laid out differently on the two sides: GStreamer pads
each row to 4 bytes by default, and a g2g frame is tightly packed. At `set_caps` the
shell asks `g2g_bridge_tight_planes` for the tight plane offsets and strides of the
input and output caps, computed in Rust by `g2g_plugins::gstplanes`, the same code
`gstwrap` uses. An input buffer whose layout (its `GstVideoMeta`, else the caps'
default) already matches is pushed as mapped. Otherwise `gst_video_frame_copy`
repacks it into tight rows first. A pulled system frame is copied into a zeroed
default-layout buffer the same way, unless the two layouts match. The C side of the
copy is repeated in `gstwrap_host.c`, since the two crates build their C
separately. `tools/gst-bridge-smoke.sh` compares the shell's output with GStreamer's
own element at 37- and 38-pixel rows and at aligned sizes.

With the `gst-analytics` feature the element carries analytics metadata across in
both directions, following the GStreamer relation conventions
(`machine-learning-analytics.md` in gst-docs). On the way in the C shell walks the
buffer's `GstAnalyticsRelationMeta` and hands each mtd and relation to Rust as a flat
record. `src/analytics.rs` builds an `AnalyticsMeta`, and the next pushed frame
carries it. On the way out Rust flattens the pulled frame's `AnalyticsMeta` into
records and the shell writes them as a new `GstAnalyticsRelationMeta`. The input
buffer's own meta is not copied to the output, so the output carries what the
sub-graph's frame carries.

- An `ODMtd` is a `Detection`. Its pixel box is divided by the negotiated frame size,
  and multiplied by it on the way out. An oriented box arrives as its axis-aligned
  bounding box.
- Labels go through `class_names`. Incoming quark strings are added to the table in
  the order first seen. Outgoing labels use `class_names[label]`, or the decimal
  label when there is no table or the label is past its end. An unlabelled mtd gets
  the empty name, which goes back out as quark 0.
- A `ClsMtd` becomes one `Classification` per class it lists, and a `Classification`
  goes out as a one-class `ClsMtd`. `Classifies` and `Contains` are written as
  `CONTAIN` plus the inverse `IS_PART_OF`. Only `CONTAIN` is read, as `Classifies`
  from an `ODMtd` to a `ClsMtd` and as `Contains` otherwise.
- A `TrackingMtd` keeps only its id. `Tracks` is `RELATE_TO` from the `ODMtd` to the
  `TrackingMtd`. The first-seen time is written as `GST_CLOCK_TIME_NONE`, and
  last-seen and lost are dropped.
- A `SegmentationMtd` becomes one `Segmentation` per region. Its mask is 255 where
  the region-id image (GRAY8 or GRAY16_LE) holds the region's id, its box is the
  mask location, and its label and confidence come from the class at the same index
  of the `ClsMtd` related by `N_TO_N` (or `RELATE_TO`, as in the library's own
  example). That `ClsMtd` is not also read as a `Classification`. A `Segmentation`
  goes out as a GRAY8 one-region mask, covered where its coverage is at least 128,
  plus a one-class `ClsMtd` related by `N_TO_N`.
- A `Roi` is not written, since GStreamer's counterpart is
  `GstVideoRegionOfInterestMeta`. g2g has no keypoint type, so keypoint mtds are
  skipped in both directions, as are other relations and mtd types.

Counts and mask geometry come from whichever element wrote the meta, so a frame
reads at most 4096 nodes, 16384 relations and 64 MiB of masks, and a mask whose stride or rows run past its buffer
is dropped. `tests/gst_analytics.rs` pushes a buffer with all four mtd kinds through
`appsrc ! glass2glass fragment=identity ! appsink` and checks every mtd and relation
on the buffer that comes out.

The plugin entry points are subtle. rustc exports only its own `#[no_mangle]`
symbols from a cdylib and localizes anything pulled from a statically-linked C
archive, so a C `GST_PLUGIN_DEFINE` descriptor is invisible to GStreamer's loader.
The `GstPluginDesc` and the `gst_plugin_<name>_get_desc` and `_register` entry
points the loader resolves, by the `libgst<name>.so` filename, are therefore
authored in Rust (`src/ffi.rs`), pointing at the C `plugin_init` that does the
actual element registration. This is the same split `gst-plugins-rs` uses. Because
the feature links the system GStreamer, the shell is built and smoke-tested locally
(`tools/gst-bridge-smoke.sh`) rather than in CI.

### gstwrap, the reverse direction

The two layers above put a g2g stage inside a GStreamer app. `gstwrap`
(`g2g-plugins`, the `gstreamer` feature) does the opposite, hosting an unported
GStreamer element inside a g2g graph. This is the incremental-migration path in the
g2g-as-top-framework direction: adopt g2g now and keep the stages you have not
ported yet running as real GStreamer elements.

It is a normal g2g `AsyncElement` whose `element` property is a GStreamer element
description, such as `x264enc bitrate=4000` or `videoflip method=horizontal-flip`.
Internally it drives `appsrc ! <element> ! appsink` in a real GStreamer pipeline on
GStreamer's own streaming threads. `process` copies each `System` input frame into a
`GstBuffer` with `gst_app_src_push_buffer`, drains ready output non-blockingly with
`gst_app_sink_try_pull_sample` at 0 timeout, and on EOS flushes the element's
buffered frames. A sample the helper cannot map or copy out fails `process` with
`HardwareError::Other`, logged on the element's category.

The C interop mirrors the shell's: a small helper (`csrc/gstwrap_host.c`, built by
the crate's `build.rs` via pkg-config and `cc`) over the gstreamer-1.0 and
gstreamer-app-1.0 C API, driven from `src/gstwrap.rs` over a C ABI. Caps translate
with `Caps::to_gst_string()`, g2g caps into the appsrc's caps, and `parse_caps()`,
an `output-caps` property into the caps a reformatting element like an encoder or
`videoscale` produces, and a caps-preserving element declares nothing and couples
input to output.

The pipeline handle is `Send` because the appsrc and appsink APIs are MT-safe, the
element driving them from one runner task at a time. A system frame is copied in
and out, a dma-buf frame passes in without a copy, and `output-memory=dmabuf`
hands the hosted element's dma-buf output on.

A raw video system frame crosses in GStreamer's default `GstVideoInfo` layout,
whose rows are padded to 4 bytes, while a g2g frame is tightly packed. The Rust
side computes each plane's offset and stride from the g2g-core plane functions
(or the frame's `PlaneLayout`) in `gstplanes` and passes them through the C ABI. The helper
wraps the bytes in a buffer carrying that `GstVideoMeta` and
`gst_video_frame_copy`s it into a default-layout buffer. Output goes the other way
into the tight layout of the announced caps, reading the sample's own
`GstVideoMeta` when it has one. The push already copied, so this adds no copy, and
an element that ignores `GstVideoMeta` still reads its frames correctly, with no
allocation query needed. Zero-copy push was not taken: a latent element such as
`x264enc` holds dozens of input buffers, which would drain a pooled upstream.

It is validated locally by
`cargo test -p g2g-plugins --features gstreamer --test gstwrap`, not in CI, hosting
a real `videoflip` and asserting the pixels come back flipped, and by running
`videotestsrc ! gstwrap element="videoflip method=horizontal-flip" ! fakesink`
through `parse_launch`. A multi-word element description reaches `gstwrap` from a
`gst-launch` line because the launch tokenizer is quote-aware, treating a `"..."`
region as one token so spaces and `!` inside a value are literal.
