# Developer tooling

Graph visualization, the negotiation explainer, `cargo xtask`, benchmarks, the
run telemetry and live dashboard, the JSON introspection surface, and the
conformance batteries that derive an element's maturity. Part of the design in
[README.md](README.md).

## DOT visualization

`g2g_core::dot` renders a pipeline graph as Graphviz DOT, the
`GST_DEBUG_DUMP_DOT_DIR` analog. `Graph::to_dot` before validation and
`ValidatedGraph::to_dot` after `finish` emit a `digraph { .. }` a developer
renders with `dot -Tsvg`. It is pure `no_std + alloc` string formatting with no
I/O, so it builds on every target the core does, embedded included.

The graph carries an opaque element payload `E`, so node display names come from
a caller-supplied `Fn(NodeId) -> Option<String>`, and returning `None` falls back
to the node's structural kind, the right answer for a `tee` or `mux` that carries
no element. Nodes are role-coded by shape and fill, boxes for source, sink and
transform, a diamond for `tee` and a trapezium for a muxer.

Edges are annotated from a `DotAnnotations { edge_caps, edge_memory }`, both
indexed by edge id, the same index `solve_graph` returns its `Vec<Caps>` solution
under and `ValidatedGraph::edge` uses. An edge shows its negotiated caps through
`Caps::to_gst_string`, a non-`System` memory domain drawn bold since a GPU or
zero-copy link is the interesting one, its non-default `LinkPolicy`, and fan-out
and fan-in pad indices.

`g2g-launch --dot` is the user-facing entry. It parses a pipeline against the
registry, dumps the DOT to stdout, and exits without running, labelling each node
by its element's `log_category`, the short type name such as `VideoTestSrc`, via
`GraphNodeRef::log_category`. To show the chosen caps it first calls
`negotiate_graph`, the explainer's seam of a Phase 1 source-caps probe plus a
Phase 2 solve without running the pipeline, which returns the per-edge fixated
caps and each edge's memory domain, the producing node's `output_memory`, that
the dump renders on the edges, marking GPU and zero-copy links bold. A
negotiation failure falls back to a topology-only dump.

It also runs the allocation cascade ([caps.md](caps.md)) before
reading those domains, since that is what settles a multi-domain producer on the
one its consumer asked for. Without it a decoder feeding a CPU sink still
reported its `Cuda` default and the dump called a downloading link a GPU link.
Because negotiation probes sources, a `--dot` of a live-ingress pipeline does
that source's `intercept_caps`, typically a connect, just as a run would.

Memory domain is a per-element declaration, `AsyncElement::output_memory` and
`SourceLoop::output_memory`, defaulting to `System` and overridden by GPU
producers like `NvDec`, and it is the runtime peer of the auto-plug
`ElementDesc::output_memory`. It is not part of `Caps`.

## Caps-negotiation explainer

Caps negotiation is the hardest code in the system, and a bare `CapsMismatch`
gives no hint why. The explainer makes the solver narrate itself. `solve_graph`
emits under a reserved `caps` log category, which is not an element type so it
filters independently: a setup dump of each node's constraint, then per edge the
surviving `CapsSet` and its fixated `Caps`. On failure it narrates at ERROR,
naming the two conflicting nodes and dumping the set on every edge incident to
them, so the log answers which two cannot agree and what each wanted. A
transform whose derived output is empty for its input (an encoder fed a format it
does not take) is named alone with that input, `X produces no output for <caps>`,
since the element below it is not part of the failure. The launch parser records
each element's sink pad template on its graph node, so the narration then prints
`X accepts <caps>`, and when the input and those caps are both raw video or both
raw audio with no alternative in common, a hint names `videoconvert` or
`audioconvert`. After the two names the
narration prints what each side still allowed (`X offers`, `Y wants`), then one
line per field (media type, format, width, height, framerate, channels, rate)
that the two sides compare on and never agree on, with each side's values. A set
past four alternatives elides unless the `caps` category is at trace, and a link
the solver had not reached prints `(not narrowed yet)`. An edge that survives
narrowing but cannot reduce to one `Caps` logs `cannot fixate`. A caps filter
from a launch line prints as the line wrote it, with the number of alternatives
it parses to, unless the `caps` category is at trace.

Node labels come from the caller via `solve_graph_labeled`. The runner passes
each element's `log_category`, so the narration reads `h264parse -> nvdec`, while
`solve_graph` defaults to `n{id}:{kind}`. The narration is gated by the logging
framework: all formatting is skipped unless the `caps` category is enabled, which
costs one atomic load when off, so it is free in production. It is turned on with
`G2G_CAPS_TRACE=1`, a boolean shortcut or a level name or number to tune
verbosity, or the general `G2G_DEBUG=caps:debug`. Both install the stderr sink
through `log::init_from_env`, which the launch and inspect binaries already call
at startup.

## cargo xtask

`cargo xtask <command>`, a `.cargo/config.toml` alias onto the `xtask` workspace
member, is the home for the build and test invocations that would otherwise be
shell-history knowledge. It is dependency-free, orchestrating only `cargo` and
toolchain tools.

- `ci` runs locally what the GitHub workflow runs: workspace check, test and
  clippy, the Linux feature build, the embassy no-alloc tests and the wasm core
  check, `--locked` like CI, so a red CI is reproducible offline.
- `test --here` probes the host, `nvidia-smi`, `pkg-config` for the syslib-backed
  features, and the `/dev/video*` and `/dev/dri` device nodes, and runs exactly
  the feature-gated tests this machine supports. `--dry-run` prints the detected
  plan only.
- `size` builds the `examples/g2g-size` Cortex-M harness and reports the
  gc-sectioned `.text` footprint, locating `rust-lld` in the toolchain sysroot
  for the final link.
- `wasm` builds the wasm32 targets.
- `bench` runs the criterion benchmarks by manifest path, passing criterion args
  through, such as `--save-baseline`.
- `new-element <name> --kind source|transform|sink` stamps the boilerplate every
  new element repeats.

The cross-compiling commands, `size` and `wasm`, prepend `~/.cargo/bin` to `PATH`
so cargo selects the rustup toolchain over a distro `rustc` that lacks the target
std, and `wasm` passes `--cfg=web_sys_unstable_apis` for the `web-codecs` build.

`ffi-probe <header> <struct> [--field f]...` automates the hand-rolled-FFI ritual
the `cuda.rs` and `nvenc.rs` convention follows. It generates a C program that
includes the header and prints `sizeof` of the struct plus `offsetof` of each
field, compiles and runs it, and emits the
`const _: () = assert!(size_of::<Struct>() == N)` to paste alongside the
`#[repr(C)]` transcription. Layout is locked down before it is trusted, and an
SDK version bump that resizes a struct fails the build rather than the GPU.

`new-element` writes the `g2g-plugins` source file with the correct
`AsyncElement` or `SourceLoop` skeleton for the kind (`intercept_caps`,
`configure_pipeline`, `process` or `run`, with TODOs), a scaffold test, and the
`pub mod` wiring inserted into `lib.rs` alongside the unconditional module block.
It prints the `registry.rs` registration line to paste, since the registration
function is context-dependent. The generated element compiles as is.

## Packet flow logging

The runner logs every packet it hands to an element's `process` and every packet
a source pushes, under the element's category and instance name: buffers at LOG,
control packets at DEBUG, the split gst makes between `GST_SCHEDULING` and
`GST_EVENT`. The name travels on the arm's `ElementProbe` as an
`ElementLogName`, so each arm makes one `log_received` call and no element needs
code for it. Source pushes are logged by the source's `SenderSink`. With the
category off a packet costs one atomic level check and no allocation, which the
zero-allocation runner tests cover. Helpers shared by many elements log their
drops under their own category: `pacing` for a synchronizing sink's late-drop
runs and segment clips, `demuxseek` for demuxer seeks, `audiodecoder` for PCM
segment clipping, `rtpjitterbuffer` for declared losses, and `aggregator`.

## Quick-start check

The `readme-quickstart` CI job runs `tools/readme-quickstart-check.sh` in a
`rust:1` container. It installs the Debian packages the [system dependencies
table](../docs/build.md#system-dependencies) lists for the Wayland sink. It then
runs the blocks marked `<!-- quickstart-check: NAME -->` and the `g2g-mcp`
install line from [Getting started](../docs/getting-started.md), built from
the checkout. The quick-start program builds through `[patch.crates-io]`,
with its g2g version requirements moved to the workspace version by
`tools/set-doc-dependency-version.sh`, the same script `tools/release.sh` uses.
An unused patch fails the job, so the program cannot silently build from
crates.io.

## Benchmarks

The criterion benchmarks live in a standalone `g2g-bench` crate, excluded from
the workspace like `examples/g2g-size`, because criterion pulls plotters and
rayon that a `--all-targets` CI job would otherwise build on every push, and
Cargo's `required-features` does not gate a dev-dependency under `--all-targets`.

They guard the latency moat's hot paths: the caps algebra plus the linear and DAG
solvers (`benches/caps.rs`), the per-pixel software frame conversion
(`benches/convert.rs`), and the runner loop's bounded per-edge channel
(`benches/runner.rs`, the transport every frame crosses, since the full
`run_graph` paces to PTS and so is unsuitable for a microbench).

`tools/pushtax-bench.sh` prices the push model against GStreamer's pull on batch
demux: the same `filesrc ! tsdemux ! h264parse ! fakesink` line through
`g2g-launch` in release and `gst-launch-1.0` over an ffmpeg-authored 60 s 1080p30
TS, five interleaved timed runs each, results appended per iteration. Measured on
the dev host: 176 versus 1175 MB/s, a factor of 6.7. The script prints the g2g
per-element attribution under the ratio because the gap is element CPU rather
than transport. `TsDemux` at 0.26 ms p50 over 1414 chunks and `NalParse` at
0.13 ms p50 over 1800 access units account for essentially the whole wall clock
on the single-thread executor, so the per-chunk channel, wakeup and boxed-future
residual is small and a pull mode would not close the gap. Demux and parse
throughput would. `benches/runner.rs` already prices the bare channel.

A dedicated `bench` workflow, separate from the main CI so criterion never slows
the check, test and clippy jobs, runs on PRs that touch the benched crates. It
benches the PR head and its base and fails if any benchmark's mean regressed more
than 50%, a loose threshold tuned to shared-runner noise, catching a lost fast
path rather than drift.

## Run telemetry

`RunStats::report()` formats the end-of-run telemetry the runner already gathers:
frame counts and drop rate, the aggregated declared latency window from the
per-element `latency()` fold, the elected clock, and the head allocation, which
`g2g-launch` prints at end alongside the measured wall-clock throughput.

### Per-element measurement

Alongside the declared fold, the runner collects measured per-element telemetry
in `RunStats::per_element`, one `ElementLatency` row per interior element in
topological order. Each transform and sink arm holds an `Arc<ElementProbe>`
(`runtime/instrument.rs`). On every `DataFrame` it samples its input link's fill
through `LinkReceiver::fill_percent` and times the `process()` call wall-clock
with `metrics::monotonic_ns` around the `await`, recording into the lock-free
log-linear `LatencyHistogram`, so the hot-path cost is a handful of relaxed atomics and
no allocation.

Once every arm has joined, the runner snapshots each probe into the report, and
`report()` prints a per-element `proc p50 / p99 (n) + in-fill avg/max` table, the
by-hand glass-to-glass analyses, the NVDEC-to-system-memory floor and
`link_capacity` dominance, turned into a number the runner emits.

The graph runner and the two linear runners, `run_simple_pipeline` and
`run_source_transform_sink`, collect it, and the dynamic fan-out, fan-in and
muxer-sink runners do too, since the `_observed` entry points register each arm's
node and edge on the observer incrementally as it attaches, so a late arm reports
like an initial one. The static session runners leave it empty, like their
declared latency.

It is `std`-gated where it needs a clock: the histogram is `no_std`, but with no
`monotonic_ns` the timing compiles out and the table is then empty, so the
`no_std` baseline pays nothing. Sources have no `process()` and so do not appear,
and their cost surfaces as the downstream element's input fill.

A paced display sink also reports what it actually put on screen. The element
overrides `presentation_stats()`, giving frames presented, frames overwritten
before paint under `DropOldest`, and frames shed by QoS late-drop, the graph
runner's sink arm stores it on the probe as the arm ends, and `report()` prints
one `present:` line per presenting sink. `frames_consumed` alone cannot
distinguish a healthy display from one silently shedding or stalling, and
`g2g-launch` divides the presented count by wall time into a presented-fps figure
next to the pipeline throughput.

The `process()` timing is the work half of a stage's latency. The wait half is
queue residency, added as measured per-link transit. When an observer or a visit
recorder is attached, the graph runner builds `Block` edges into transform, sink,
muxer, fan-in sink and demux arms with a per-link transit ring
(`link_with_transit`): the producer's
`SenderSink` stamps a monotonic send time as each `DataFrame` is queued, and the
consuming arm pops the stamp when it pulls the frame
(`LinkReceiver::pop_transit_ns`), recording the elapsed queue time into
`ElementProbe::transit`. The ring stays aligned with the data channel because
`Block` links never drop, leaky edges being left plain so their transit is
simply not measured, and it is `Option`-gated so an uninstrumented run carries
no stamp and pays nothing. `RunStats::report()` prints `wait p50/p99` beside
`proc`, and the dashboard stacks the two per stage into a latency waterfall.

Frame age locates a queue that sits inside an element or across a network. A
source stamps `FrameTiming::arrival_ns` when the frame enters the pipeline, and
each element row reports `age-in`, the frame's age when `process()` starts on
it, and `age-out`, its age at the output push. A sink's `age-in` is the
end-to-end figure, and the first element whose `age-in` jumps holds the queue.
`ElementLatency::report_line` prints one row, so a caller can print a live
`Observer` snapshot the same way `report()` prints the final one. The wire codec
sends a frame's age rather than the sender's `arrival_ns`, because each
process's monotonic clock starts at its own epoch, and the decoder restamps
`arrival_ns` on its own clock, so ages keep counting across the `remote*`
carriers. The TCP and WebSocket carriers leave the network transit out of
that age. `remotewtsrc` adds half of quinn's smoothed round trip, and the time
a frame waits in the sender's QUIC send buffer is still left out.

### Edge probes

Every link also carries a per-edge content-inspection slot, `LinkSender::probe`,
a `ProbeSlot` the wrapping `SenderSink` shares, so a tool can install a
`LinkInterceptor` to sample the packets crossing any edge without touching the
arms. It is empty, pass-through and zero cost, unless a subscriber installs one.

The dashboard uses it for edge previews. Clicking an edge sends a `subscribe`
over the WebSocket, the server installs a rate-limited `PreviewTap` on that
edge's slot via `Observer::edge_probe` and `edge_caps`, and streams back a
`preview` message: a downscaled thumbnail for RGBA, BGRA and planar NV12 and I420
video, and MJPEG keyframes under the `mjpeg` feature reusing `videoconvert` and
`mjpegdec` rather than duplicating the conversion, a codec card for other
compressed edges carrying codec, resolution, header-parsed frame type and size
with no decode, PCM S16 waveform buckets, or a bounded hexdump
(`g2g-plugins::preview`). It is sampled a few times a second on a copy, never
blocking the data path.

### Live dashboard

The same probes drive a live view, not just the end-of-run table. An `Observer`
(`runtime/observe.rs`) captures the graph topology and holds clones of the arms'
probe `Arc`s, and `run_graph_observed` registers them during the prepare phase,
before any frame flows. Because the probes are the same lock-free atomics the
report reads, `Observer::snapshot` mid-run is a handful of relaxed loads and never
stalls an arm.

The transport lives in `g2g-plugins::dashboard` under the `observe` feature.
`g2g-launch --observe <port>` serves one TCP port that answers a plain `GET /`
with a self-contained dashboard page (`g2g-plugins/src/dashboard.html`) and a WebSocket upgrade
with a JSON `telemetry` snapshot every 250 ms plus one `event` per `BusMessage`,
fanned out to all clients via a broadcast channel drained off the `Bus`.
When the run ends the server stops accepting, and each client gets the
events still queued (the run's `eos` among them), a last snapshot and a close
frame before `g2g-launch` exits.

Each telemetry edge carries its negotiated caps, from the `Observer`'s per-edge
solution, and live counters, packets, CPU-payload bytes, drops, and `blocked_ns`,
the time producers spent awaiting link capacity, from a wait-free `EdgeCounters`
block the data-plane sink writes, which the page labels on the link. The page
pans and zooms so a large graph stays navigable.

Beside the aggregate per-stage waterfall the page assembles a single frame's
journey. Observed probes keep a bounded ring of `{sequence, wait, enter, exit}`
visits, joined at snapshot time along the linear prefix on the newest sequence id
consistent with one frame moving downstream, where restamping elements fail the
join rather than fabricate one and fan nodes truncate it, shown as stacked wait,
work and blocked bars with the end-to-end total against the
`2 * capacity * frame_period` floor. A journey stage's `work_ns` is compute and
`blocked_ns` is downstream backpressure, both drawn from the same push-wait bank
as the aggregate `push_wait` percentiles.

It binds loopback by default. `--observe-host <addr>`, such as `0.0.0.0`, exposes
it to other hosts, gated behind a no-auth warning since telemetry and edge
previews carry frame content. The JSON is built in the transport, so `g2g-core`
stays serde-free, consistent with the portability-core principle.

The observer rides the cooperative graph runner and, via
`run_graph_threaded_observed`, the threaded runner, and both cover the muxer and
demux fan nodes. The standalone hand-built fan-in, fan-out and session runners
(`fanin.rs`, `runner.rs`) have their own `*_observed` entry points, name and probe
their nodes like the graph runner, and fill `RunStats::per_element` even
unobserved. The dynamic runners, whose arms attach at runtime, still report no
per-element rows.

### Per-frame trace

`g2g-launch --trace <file>` and `g2g-launch-py --trace <file>` write every frame
visit of the run to a Chrome trace event JSON file that ui.perfetto.dev opens.
It is the g2g counterpart of `GST_TRACERS`. `RunBuilder::with_visit_recorder`
gives each probe an `Arc<dyn VisitRecorder>` that receives every `StageVisit` as
the arm records it, and turns on transit measurement like an observer does.
`g2g-plugins::perfetto_trace::PerfettoTrace` streams the visits to the file
through a `BufWriter`, so a long run holds nothing in memory.

Each element is one Perfetto process named after its instance. Its `work` thread
has one complete event per `process()` call, with the frame's `sequence` and the
call's `push_wait_ns` in the args. Its `wait` track has async events for the
frame's queue residency on the input link, because waits overlap each other and
the previous frame's work. A `frame age ms` counter per element plots each
frame's `age-in` over the run, where a queue that builds and drains shows as a
ramp.

Every arm of the cooperative and threaded graph runners records visits, and so do
the elements a `GraphMutator` adds. Transforms, sinks, demuxers, muxers and
fan-in sinks record one per input `DataFrame`. A PTS-ordered muxer's wait runs
from the frame's send to its `process()`, so it includes the time the frame sat in
the aggregator for the other pads. A source has no `process()`, so its runner
wraps the source's output in `SourceFrameSpans`, which records a work span per
pushed frame from the end of the previous push to the end of this one, with no
wait. A live source's span therefore includes its wait for the next capture. An
element a mutator splices in records no wait, because the link it adds carries no
transit ring. Source probes exist only for the trace and stay out of
`RunStats::per_element`.

The standalone runners in `fanin.rs` and `runner.rs` take their recorder from the
observer: `Observer::with_visit_recorder` sets one, and every `_observed` entry
point passes it to the probes it mints. Their sources, sinks, muxers and fan-in
sessions record like the graph runner's. A duplex session drives itself through
`run`, so its outputs are wrapped like a source's. The links these runners build
carry no transit ring, so their spans have no wait. `run_simple_pipeline`,
`run_linear_chain`, `run_source_transform_sink` and `run_muxer_sink` have no
observed entry point and record nothing. A graph run takes its recorder from
`RunBuilder::with_visit_recorder` or from its observer, and fails with
`G2gError::VisitRecorderConflict` when both are set.

## JSON introspection and the builder

`g2g-inspect --json [element]` (the `tooling-json` feature) emits the registry as
JSON, the machine-readable sibling of the text dump: per element the identity,
role, output caps or pad templates, and each property's machine type, range,
default and read/write flags, from the same `ElementDoc` and `PropertyDoc`
introspection the text path uses. Like the dashboard it is serialized in
`g2g-plugins` with serde_json, not in `g2g-core`.

The `g2g-inspect` and `g2g-docgen` bodies are `g2g-plugins` functions that take
the registry (`inspect_cli::run`, `docgen::run`), as `McpServer::with_registry`
does for the server. g2g-plugins cannot depend on g2g-python, so `g2g-launch-py`
passes its own registry, the standard one plus `g2g_python::register`, to all
three behind `--inspect`, `--docgen` and `--mcp`. The committed
`docs/elements.html` is generated through that path.

The catalog includes fan-out sources such as `rtspsrcn` and `rtspserversrcn`
with the property tables their launch factories expose. `uridecodebin` has a
source-bin entry with its `uri` property because the parser expands it into a
graph whose outputs depend on the URI and linked pads.

`g2g-discover` reads the MP4 movie box by seeking over media data. It reports
movie and track tags for audio-only files as well as video files. Native FLAC
and MP3 use their elementary parsers for caps and tags. If MP3 has no leading
ID3 tags, discovery checks the last 128 bytes for ID3v1.

`g2g-discover --boxes` prints the ISOBMFF box tree of an MP4, CMAF segment or
QuickTime file (`mp4dump::box_tree`), the analog of `MP4Box -diso`. Each line has
the box type, its absolute file offset and its size, plus the decoded fields of
the boxes used to debug packaging: `ftyp`/`styp`, `mvhd`/`tkhd`/`mdhd`/`hdlr`,
`stsd` with its sample entries and `avcC`/`hvcC`/`av1C`/`esds`, the protection
boxes (`frma`, `schm`, `tenc`, `pssh`, `senc`, `saiz`, `saio`, `sbgp`, `sgpd`),
the fragment boxes (`mfhd`, `tfhd`, `tfdt`, `trun`), and `sidx`, `emsg` and `prft`.
Under an `sgpd` of `seig` groups it prints one line per entry with the KID, IV size
and pattern, and under a `trun` one line per sample with the fields the `trun`
states: size, duration, flags and composition offset. A sample's other values are
the defaults on the `tfhd` line.
Other boxes print type, offset and size only. The walk reuses `mp4box::box_spans`
and the demuxers' field readers. Nesting stops at 32 levels, a box that fails
to decode is marked `malformed`, and a box cut short by the end of its parent or
the file is reported as truncated with its declared size.

`g2g-discover --units <track-id>` lists every sample of an H.264, H.265 or AV1
track (`mp4dump::track_units`), the analog of `MP4Box -dnald`: the parameter sets
of the `avcC`/`hvcC`, then per sample its size, sync flag, and each NAL unit's type
and size (the slice type for a slice) or each OBU's type and size. Samples come
from the stored bytes, without de-framing or decryption, through the sample
tables (`progressive_track_indexes`) and then the fragments from the first `moof`
(`moof_samples`). A unit that overlaps a range common encryption protects is
marked `encrypted` and gets no slice type, as MP4Box does. H.265 slice types are
read from a picture's first slice segment only, after the SPS and PPS seen so far.

`g2g-discover --mpd` prints a DASH MPD for the segments of an HLS playlist, see
[containers.md](containers.md#an-mpd-from-an-hls-playlist).

It feeds two consumers. The visual pipeline builder (`tools/builder/`) is a React
Flow app (Vite plus pnpm) that loads a `registry.json` snapshot, offers a typed
drag-drop canvas with pan and zoom and either-direction linking, and imports and
live-exports a `gst-launch` line, the `!` form for linear chains and named
definitions plus `elem.` references for branched graphs, and declarative JSON and
YAML on the `declarative.rs` schema, all of which load back into g2g. The other
consumer is the MCP server.

Links are validated live. With `g2g-validate-wasm` built, which is g2g's real
caps solver wrapping `toolingjson::validate_json`, compiled to wasm and loaded
client-side, each edge shows its negotiated caps and a failing link is flagged.
Without the blob it falls back to a coarse caps-family heuristic. A Vite plugin
embeds the wasm as base64 and instantiates it from bytes, so the solver runs in
`pnpm dev`, the static bundle, and the self-contained single-file artifact alike,
with no fetch and CSP-safe.

The builder is the one tool with a JS build step, source under `tools/builder/`
with `node_modules`, `dist` and `src/wasm` gitignored. Every other dev tool is a
Rust binary or a zero-build page.

## recordsink and replaysrc

`recordsink` and `replaysrc` (`std`-gated, in `g2g-plugins::record`) turn a live
stream into a file and back, for deterministic repro. `recordsink` writes the
negotiated caps from `configure_pipeline` then every `DataFrame` as
length-prefixed `g2g_core::wire` records. `replaysrc` reads the leading record as
its `intercept_caps` result and re-emits the caps and frames as a source,
optionally paced to the recorded PTS with `sync=true` or as fast as possible, the
default, for deterministic tests.

They are ordinary launch-line elements, `... ! recordsink location=x` and
`replaysrc location=x ! ...`, with no convenience flag, and the wire codec is
shared with the distributed-graph transports so there is one packet
serialization. A truncated trailing record, a recording cut off mid-write, is
dropped on replay rather than failing.

## g2g-mcp

`g2g-mcp` (the `observe` and `multi-thread` features) is a Model Context
Protocol server so an agent can drive g2g development. It speaks
newline-delimited JSON-RPC 2.0 over stdio with no MCP framework dependency, the
envelope hand-rolled with serde_json, and exposes these one-shot tools:

- `list_elements`
- `inspect(element)`
- `validate(pipeline)`, parse and negotiate with no run
- `launch(pipeline, duration_secs)`, run with a deadline and report `RunStats`
- `run_graph`, a declarative JSON or YAML document by path or inline, advertised
  only in `declarative` builds, with the same run conventions
- `clip_at(source, pts, seconds?, location?, decoder?, encoder?)` cuts the
  seconds around a pts out of a video file through
  `filesrc ! decoder ! trim ! videoconvert ! encoder ! filesink`, and reports the
  path, the range and the frames the trim kept
- `load_metadata(path)` loads the JSON lines a `metasink` wrote as the current
  records, so a finished run reads back with nothing running

It can also keep one launch-line pipeline running on a background thread:

- `start_pipeline(pipeline)` starts the managed run, refusing a line whose
  `metasink` carries no `location`, since those lines would land in the stdout
  the protocol rides on
- `pipeline_status()` returns its state, revision, live `Observer` snapshot and
  the transforms inserted through MCP
- `set_log_level(level, category?)` changes the process default or one category
  immediately and reports the previous threshold
- `tail_events(limit?, clear?)` reads the bus messages posted since the pipeline
  started, from the sources' stream-start to the run's EOS, from a 1024-entry buffer, each with a sequence number and the time it
  was observed, in the dashboard's event JSON shape (the large tag, chapter and
  stream-collection payloads are skipped, as on the dashboard)
- `tail_logs(limit?, clear?)` reads structured records from a 1024-record
  `RingSink`, including its overwrite count
- `sample_edge(edge, count?, timeout_ms?)` installs a temporary pass-through
  probe and returns packet type, timing, memory domain and a bounded content
  preview
- `validate_insertion(target, position, element, properties, expected_revision)`
  runs the mutator's current-caps and downstream checks without changing the graph
- `insert_transform(...)` applies the same checked insertion and increments the
  revision
- `remove_transform(node, expected_revision)` removes an MCP-inserted transform
- `get_property(element, property)` / `set_property(element, property, value)`
  read and write one live element's knob through the mutator, the write applied
  between packets and reported by reading it back
- `latest_metadata(count?)` returns the newest `metasink` records, oldest first
- `wait_for_records(count?, key?, timeout_ms?)` blocks until that many records
  carrying `key` have been posted since the call, or the run ends or the timeout
  passes, and returns them with the pipeline status
- `snapshot_frame(element?, edge?)` returns the newest frame reaching an element
  as a PNG image content block, advertised only in `mcp` builds
- `stop_pipeline()` ends and releases the run

The server is the `g2g_plugins::mcp::McpServer` type and the binary is a thin
`serve_stdio` call over it. A host application that already runs a pipeline
embeds the same server in-process: it hands `register_pipeline` its live
`Observer`, `GraphMutator` and `Bus`, then feeds JSON-RPC methods to `dispatch`
from whatever transport it has. The host keeps the run's lifecycle:
`stop_pipeline` refuses a registered pipeline, the host reports the run's end
through the returned `RegisteredPipelineHandle`, and `unregister_pipeline`
releases the handles without touching the run. The bus becomes the server's,
drained on its own thread into the event buffer, since a bus has one consumer.
The server's log ring is subscribed beside the host's sink with
`g2g_core::log::add_sink`, not installed in its place, and unsubscribed on drop.
One pipeline at a time, started or registered.

Every write names the revision it inspected. A stale write is refused with the
current revision, so two agent decisions cannot silently apply to different graph
shapes. Inserted elements are built from the registry and take the same typed
property values as a launch line. The server refuses to remove a transform it did
not insert. An edge sample never changes packet delivery. It removes its probe
after collecting the requested packets or reaching the timeout.

A run's results come back without reading its output file. A `metasink` posts
every JSON line it writes as a `BusMessage::MetadataRecord`, and the event
collector parses each one into a 1000-record store on the server, which
`start_pipeline` resets and the run's EOS closes. That store is what
`latest_metadata` and `wait_for_records` read, and `load_metadata` fills it from
a file instead, so the record tools work with no pipeline at all. A waiter blocks
on a condition variable and rechecks the run state on a timer, since a failed run
wakes no one. `snapshot_frame` installs a one-shot interceptor on the edge into
the element, converts the frame to RGBA when it is neither RGB nor RGBA, and
PNG-encodes it. With no `element` it takes the `metasink`, or the pipeline's only
sink. Caps that are not raw video, or a frame outside system memory, come back
naming the element to insert. `clip_at` names the converter it puts after the
`trim`, since the muxer hands the sink one byte stream and only that element's
processed count is the clip's frame count. `describe_frame` and `search_video`
are not ported: they need the models `pyml_mcp` hosts in Python.

`prompts/list` and `prompts/get` serve one prompt per `###` heading in the
[sample pipelines](../docs/pipelines.md#sample-pipelines), each carrying that
section's code blocks. The server reads the file at call time, and
`G2G_README` overrides its path for a standalone installation. A missing
file yields an empty prompt list.

Both run tools stream live telemetry while running when the client supplies a
`progressToken`, with periodic `notifications/progress` carrying the dashboard's
snapshot shape from `toolingjson::telemetry_json`, the single serializer both
consumers share. The tool bodies live in `g2g-plugins::toolingjson`, shared with
`g2g-inspect --json` so the registry-dump and run shapes have one definition, and
the async tools drive a current-thread tokio runtime via `block_on` while the
stdio loop stays synchronous.

The `validate` path returns a structured negotiation report, not just pass or
fail. `negotiate_graph` flattens a solve conflict to an opaque `CapsMismatch`,
while `negotiate_graph_explained`, its inner, returns `NegotiateError`, which
splits a setup failure (`Setup(G2gError)`, such as a source caps-probe I/O error)
from a solve conflict (`Solve(NegotiationFailure)`, the structured detail naming
the offending link).

`toolingjson::validate_json` reports, on success, the negotiated caps per edge
with the edge's endpoint node indices, and on a solve conflict the failure kind
(`empty-link`, `unfixable`, and the rest) plus those indices, so a caller can
highlight the failing link. On an `empty-link` the solver also captures both
candidate sets at the failing intersection (`CapsConflict`, upstream produce
against downstream accept, optional since some sites hold only one side), and
`validate_json` renders them as gst caps strings, `upstream_caps` and
`downstream_caps`.

`toolingjson::observed_graph_json` (`g2g-launch --run-json`) reports the same
graph after running it instead of before. Every link's `SenderSink` records the
last `CapsChanged` that entered it on the edge's `EdgeCounters`, so an `Observer`
snapshot carries both the solved caps and the observed ones
(`EdgeInfo::observed_caps`). The dump prefers the observed reading and tags each
edge `caps_source` as `runtime` or `negotiated`, which is what makes a
placeholder-then-refine stream, a demuxed file, comparable against an engine that
only reports post-run caps.

## Conformance and derived maturity

Because g2g grows fast under agent-driven development, "how validated is this
element?" has to be answerable without trusting a hand-written label, which under
fast iteration drifts into an overclaim, a maturity bumped in the same change
that adds the feature.

`conformance` (`g2g-core`, pure) makes maturity a derived value. An element's
`MaturityRecord` is a bag of `Evidence`, each tagging one `ConformanceDimension`
(`Instantiate`, `Properties`, `RoundTrip`, `LossResilience`, `ZeroCopy`,
`Latency`, `Oracle`, `Hardware`) that a check actually verified, plus the
platform, codec or peer it verified against. `MaturityRecord::level()` derives a
`MaturityLevel` (`Unverified` below `Instantiated` below `UnitTested` below
`InteropTested` below `HardwareValidated`) from that bag with no setter, and with
honesty guards: `Oracle` reaches `InteropTested` only with a named peer, and
`Hardware` reaches `HardwareValidated` only with a named platform.

So the absence of evidence is the signal. A loopback-only element carries no
`Oracle` evidence and stays `UnitTested`, which is the not-interop-validated
caveat expressed as data rather than prose.

The conformance batteries (`g2g-plugins::conformance`) exercise a real element,
never a mock, with cheap in-process checks and add evidence only on a pass, so
the level is computed from behaviour observed this run rather than asserted, and
a regression that breaks a round-trip drops the level. They cover the sans-IO
cores several transports share: the ST 2110-20 and -30 packetizer pairs including
the -7 seamless merge through per-path loss, the RFC 6184 H.264 payload core
(`rtph264`, FU-A fragmentation reassembled byte-exact, and a dropped fragment
costing only its own access unit rather than welding two together), and the RTP
jitter buffer (`rtpjitter`, reordered arrival released in sequence order, a hole
reported for NACK then skipped rather than stalling). `g2g-inspect --maturity`
runs the battery live and renders the matrix.

`Oracle` and `Hardware` evidence, which the in-process battery cannot produce
since it has no ffmpeg or GPU, comes from the resource-owning integration tests.
They append it to a tab-separated evidence log (`persist::record_evidence`, path
`$G2G_CONFORMANCE_LOG`) when a check passes, and `full_report` folds that log into
the in-process report so `--maturity` shows the `InteropTested` and
`HardwareValidated` rows too.

The native-muxer oracles mux an `Mp4MuxN` fMP4 or a `TsMux` transport stream and
have `ffprobe` demux them back, recording peer-tagged `Oracle` evidence deriving
`mp4mux` and `mpegtsmux` as `InteropTested`. The ffmpeg-interop transports carry
this further: `udpsrc` over RTP, `rtmpsrc`, `srtsrc` and `srtsink` over libsrt
including the AES variants, and both RTSP directions, `rtspserversink` played by
ffmpeg and `rtspserversrc` published into by ffmpeg over UDP and
TCP-interleaved, each derive `InteropTested` against a named reference peer.

The Vulkan Video decode tests persist GPU-tagged `Hardware` evidence via
`VulkanVideoDevice::device_name`, so `vulkanvideo` derives `HardwareValidated`
across H.264, H.265 and AV1. The rest of the GPU stack persists the same tier from
the tests that own the device: the native NVIDIA codecs, `nvenc` encoding a
CUDA-resident surface and `nvdec` decoding into one and downloading for a
System-only sink, and the `cudawgpu` bridge tag their evidence with the CUDA
device the driver names (`persist::cuda_platform_tag`, sourced from the GPU device
provider rather than hardcoded), while the dma-buf export pair, `wgputodmabuf` and
`dmabuftowgpu`, tags the subsystem, since each element opens its own
high-performance Vulkan adapter and so cannot honestly name which card ran it.

A CI `conformance` job runs the deterministic ffprobe oracles plus the
best-effort transport interop against a real ffmpeg, aggregating into one
`$G2G_CONFORMANCE_LOG`, where the muxer oracles honour an externally-set log so
they append rather than truncate, and publishing `--maturity` to the job summary.
The GPU `Hardware` rows come from a self-hosted GPU runner.

Together with the copy plan in [README.md](README.md), this is the
validation-first posture: the framework states hard, checkable properties, that
this graph is zero-copy or that this element is unit-tested but not
interop-validated, rather than leaving them to prose and trust.

## Codec goldens and PSNR

The conformance dimensions above say whether data survived an element. For a
codec that is not enough: a decoder that starts producing different pixels after
a dependency bump, or an encoder that quietly stops applying its bitrate, still
round-trips frames of the right size and shape.

`ConformanceDimension::Quality` is the dimension for the pixels and samples
themselves, and it counts as behavioural evidence, so a `Quality`-only element
derives `UnitTested`, and with a peer-tagged `Oracle` alongside it,
`InteropTested`. Its measurement helpers live next to the batteries in
`g2g-plugins::conformance`, dependency-free like the rest: `fnv1a_64`, a stable
digest for a committed golden, `i420_planes`, and `psnr_db` and `pooled_psnr_db`,
per-plane and sample-count-pooled peak signal-to-noise ratio, infinite for
identical input and `std`-gated only because `no_std` has no `log10`.

Three battery kinds produce that evidence, in `g2g-plugins/tests/m1001_*`.

The decoder goldens decode a committed fixture with the in-repo decoder and hash
the raw output against a value recorded in the test: `rav1ddec` over
`av1_640x480.obu`, `mjpegdec` over the two 16x16 JPEGs, `opusdec` and `vorbisdec`
over their Ogg fixtures, and behind the `ffmpeg` feature `ffmpegdec` over
`h264_640x480.h264`. Each of those codecs decodes bit-exactly by its
specification, so a mismatch means g2g changed rather than the reference moving.
AAC is the exception, since libavcodec decodes it in float and is not bit-exact
across versions, so its leg checks determinism and frame alignment instead of a
digest.

The encode and decode PSNR batteries encode a synthetic source generated in-test,
a gradient with a checkerboard and a walking bar so there is both smooth and
hard-edged content, and decode it back with the matching in-repo decoder,
requiring the pooled PSNR and the worst single plane to clear a per-codec floor
set a few dB under the figure observed when the battery was written. They cover
AV1 (`av1enc` and `rav1ddec`), MJPEG (`mjpegenc` and `mjpegdec`, measured in
packed RGBA because through I420 the pair converts colorspace twice and the score
stops tracking encode quality), and H.264 (`ffmpegenc` and `ffmpegdec` at a
bitrate that keeps libx264 off its quality ceiling).

The reference-decoder oracle closes the loop the goldens cannot. It has the
ffmpeg CLI decode the same fixture and measures g2g's decode against it, so a
pass is evidence about correctness rather than stability, and it persists a
peer-tagged `Oracle` row next to the `Quality` one. AV1 must agree sample for
sample there, and JPEG agrees to within each decoder's own IDCT and colorspace
rounding. It self-skips where ffmpeg is absent, like the muxer oracles.

The batteries are codec-feature-gated, so unlike the always-on ST 2110 and RTP
batteries they cannot run inside `g2g-inspect --maturity`. They persist their rows
to `$G2G_CONFORMANCE_LOG` and `full_report` folds them in, the same path the
`Hardware` rows take. CI runs the goldens and the PSNR floors in the Linux feature
job and the ffmpeg oracle in the conformance job.

## Stream events test

`m3147_stream_events_through_transforms`, `m3148_stream_events_through_fan_ins` and
`m3149_stream_events_through_fan_outs` run every registered element through a graph with
generated or fixture input. Each scenario is compared with a plain run of the same input: a
caps change, a flushing seek, a `Segment` that goes back without a `Flush`, a second pass
after `Eos`, a `Gap`, a `Segment` that only lowers its start, and the `Gap` plus `Flush` a
restarted byte source sends. A fan-in gets each event on either input first. New elements
are covered once they are registered, unless none of the streams in `stream_events/media.rs`
fits them. The tests print the names of those.

`KNOWN` in each file lists the element and scenario pairs that fail, with the review finding,
`NewBug`, or the reason for a deliberate difference. The test fails for a pair that is not
listed and for a listed pair that passes. GPU elements and elements with a network peer are
left out.
