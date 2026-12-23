# Caps negotiation

The capability-negotiation subsystem: the constraint model, the CSP solver, the
DAG runner it feeds, mid-stream re-solve, the allocation cascade, fan-out and
fan-in, bins, and auto-plug. Part of the design in [README.md](README.md).

## The constraint model

The handshake sketched in [README.md](README.md) is the interface contract. The underlying
mechanism is a **distributed constraint-satisfaction problem (CSP)**: each
element declares a constraint over `(input, output)` caps; a solver finds an
assignment over every link in the graph that satisfies all constraints,
ranked by preferences; the assignment becomes the per-link `Caps` the runner
hands each element via `configure_pipeline`.

This subsumes GStreamer's pad-by-pad negotiation: the solver runs once over
the whole graph (or over an affected subgraph on a mid-stream change),
returns structured failure when no assignment exists, and trades pad-query
round-trips for direct function calls.

## CapsSet and the constraint enum

```rust
/// A set of acceptable caps descriptions, ordered by preference.
pub struct CapsSet { alternatives: Vec<Caps> }
impl CapsSet {
    pub fn one(caps: Caps) -> Self;
    pub fn intersect(&self, other: &Self) -> Self;
    pub fn fixate(&self) -> Option<Caps>;
}

pub enum CapsConstraint {
    Accepts(CapsSet),                             // sink-shape
    AcceptsAny,                                   // wildcard sink (probes, fakes)
    Produces(CapsSet),                            // source-shape
    Identity(CapsSet),                            // pass-through transform
    IdentityAny,                                  // wildcard pass-through
    Mapping(Vec<(CapsSet, CapsSet)>),             // explicit (in, out) pairs
    DerivedOutput(Box<dyn Fn(&Caps) -> CapsSet>), // output as function of input
    DerivedCoupled {                              // like DerivedOutput, plus a
        derive: Box<dyn Fn(&Caps) -> CapsSet>,    //   declared passthrough-field
        passthrough: PassthroughFields,           //   mask for bidirectional
    },                                            //   field-level coupling
}
```

Every element answers with one of these. One that declares nothing passes caps
through: a transform defaults to `IdentityAny`, a sink, demux input or muxer
input pad to `AcceptsAny`, and a source or muxer output to `Produces` of the one
caps its `intercept_caps` / `output_caps` returns. An element that narrows or
changes caps declares its own constraint, since the solver never calls
`intercept_caps`.

`DerivedOutput` is opaque: the solver can only invert it by *dropping whole
input alternatives* whose forward image can't reach the constrained output, so
a downstream pin on a field a transform passes through (e.g. a `160x120`
geometry pin behind a format-only `videoconvert`) can't narrow a ranged input
field. `DerivedCoupled` fixes that for the caps-driven transforms (videoscale /
videoconvert / audioresample): the `passthrough` mask names the fields where
output == input, and the backward sweep (`backward_field_narrow`) intersects a
downstream pin *into* those input fields (`Range ∩ Fixed = Fixed`). The closure
stays the source of truth for the retargeted fields.

The mask and the closure are two sources of truth for one fact (which fields
couple backward), so they can drift: a mask claiming a field the closure actually
retargets is unsound (the solver would narrow the input on a field the transform
rewrites). A full *closure-free* forward-derivation descriptor would remove the
duplication, but it is a deliberate non-goal: forward derivation is genuinely
imperative (a scaler branches on format membership and enforces 4:2:0 even-dims,
the cross-field validity the declarative constraint leaves out),
so it
cannot be a `Copy` descriptor without re-importing exactly what was excluded.
Instead the drift is caught directly: the solver's forward step runs a
`debug_assert!` (`verify_passthrough_sound`) that every field the mask declares
passthrough is in fact repeated unchanged across *all* of the closure's output
alternatives for the concrete input. Unlike `discover_passthrough` it stays valid
for the multi-valued closures `DerivedCoupled` exists for (it checks the declared
fields, not a single output), and it flags only the unsound direction
(declared-but-not-honoured); a field the closure passes through but the mask omits
is merely a missed coupling, which is sound.

A plain `DerivedOutput` (a decoder that declares no mask) recovers the same
backward coupling automatically: `discover_passthrough` probes the closure
with the sample and two distinct concrete inputs per field and marks a field
passthrough when every output alternative tracks it in all three, so the solver
narrows those input fields via
the same `backward_field_narrow` path. A `couple_passthrough_derived` extends the
coupling across the variant change a decoder/encoder makes (`CompressedVideo <->
RawVideo`), coupling the geometry / framerate both carry (`format` is retargeted
across a codec boundary, so probing never marks it passthrough). Discovery is
conservative, a field that the closure fixes or that fails either probe stays
non-passthrough, so a genuinely non-invertible closure falls back to the
alternative-drop walk unchanged. A multi-valued closure couples only the fields
all its alternatives keep: a decoder offering `Nv12 | P010` couples geometry and
rate, while a converter offering `{passthrough, retargeted}` on the sample's own
format never marks `format` passthrough. The mid-stream `backward_feasible` snapshot now
recovers the same coupling: the per-edge sweep is threaded the
element's startup-fixated input caps (from the solved edge set), which supplies the
concrete probe a `DerivedOutput` needs and the input variant / scalar identity. The
passthrough fields take the downstream pin's value, but every *non-passthrough*
(re-derived) field widens to `Any` (`project_passthrough_derived`): the
transform re-derives that field from whatever input it gets mid-stream, so the
input edge stays unconstrained on it. Freezing it to the startup value
made the snapshot reject a legitimately re-derived mid-stream geometry, the Caps-β
forward gap; with widening, a `DerivedOutput` stacked below another
format-changing transform re-derives its output on a mid-stream input change and
the runner cascades it downstream. A decoder below a geometry pin still exposes a
constrained input edge; an empty discovered mask or a missing sample imposes none.

`Caps` is the *fixed* description used at runtime (carried by
`PipelinePacket::CapsChanged`, handed to `configure_pipeline`); `CapsSet`
is the negotiation-time vocabulary.
`Caps` is split into compressed and raw at the type level:

```rust
pub enum Caps {
    CompressedVideo { codec: VideoCodec, extras: CodecExtras },
    RawVideo { format: RawVideoFormat, width: Dim, height: Dim, framerate: Rate },
    Audio { .. },
    Tensor { .. },
}
```

so a raw-only sink simply cannot match compressed caps, and the impossibility
becomes a type-level error rather than a runtime `not-negotiated`.

## Bayer video

`RawVideoFormat::Bayer(BayerFormat)` is one plane of colour filter array
samples. `BayerPattern` names the colours of the top-left 2x2 block, and
`BayerSampleFormat` is 8 bits, or 10 to 16 bits in the low bits of a little- or
big-endian 16-bit word. The gst caps string is `video/x-bayer,format=rggb12le`,
and the parser rejects a Bayer name under `video/x-raw` and a non-Bayer name
under `video/x-bayer`. A `video/x-bayer` with no `format` expands to all 36
formats. Rows are stored at the width rounded up to four pixels, as GStreamer lays them
out. `v4l2src` carries the unpacked V4L2 Bayer fourccs (`BA81` to `RG16`) and
advertises them after MJPEG, and drops frames whose driver row stride is under
the rounded width. `rawvideoparse` frames a Bayer dump by its gst
format name.

`bayer2rgb` demosaics into RGBA, BGRA, BGRx, ARGB or RGBA64_LE. Each row is
split into the colours of its even and odd columns, averaged horizontally, then
each pixel averages the rows above and below it. Edges mirror, except that the
second to last column copies its left neighbour and the row below the last row
is four rows up (two rows up in frames under four rows), both as GStreamer does.
For 8-bit outputs, samples above 8 bits shift down to 8. RGBA64_LE multiplies
8-bit samples by 257 and scales wider ones by 65535 over two to the depth,
alpha included. Any frame of at least 2x2 works.

`rgb2bayer` takes ARGB and keeps the one colour each sensor site sees, widening
8-bit values by repeating their top bits. Both elements match GStreamer's
elements byte for byte on the fixtures from `tools/bayer-fixtures.sh`.

`wgpubayer2rgb` runs the same demosaic in a compute shader. It takes
system-memory Bayer, uploads the plane as a storage buffer and writes an
`Rgba8Unorm` texture, matching the same fixtures. It opens its device at
configure, or takes the one a producer already published, and publishes it so a
display sink presents the texture without a copy.

## Lossless compression

`Caps::LosslesslyCompressed { compression, original }` is a stream that a
general-purpose lossless compressor wrapped buffer by buffer.
`LosslessCompression` is zlib (`application/x-zlib-compressed`), raw deflate
(`application/x-deflate-compressed`) or brotli
(`application/x-brotli-compressed`). `original` holds the caps the stream had
before compression, printed as GStreamer's `original-caps=(caps)[...]`, and is
`None` in a template or a filter that leaves it open. Wire messages reject
compressed caps nested directly in compressed caps or in a batch, so a crafted
message cannot recurse.

`zlibcompress` / `deflatecompress` (`zlib-rs`, `level` 0 to 9, default 6) and
`brotlicompress` (the `brotli` crate, `level` 0 to 11, default 6) write each
input buffer as one complete stream. The decompressors keep one decoder state
across input buffers, so a stream may span buffers and one buffer may end a
stream and start the next. A raw video original fixes the decompressed size
exactly, and any other original caps it at 256 MiB, so a crafted stream fails
instead of exhausting memory. The output buffer has one byte of room past that
bound, which shows an over-long stream, and the decoder runs again while its
output is full, because brotli takes all of its input before it writes all of
its output. `brotlidecompress` refuses large-window streams, whose window
reaches 1 GiB. A partial stream at
end-of-stream is an error. The decompressor's autoplug descriptor derives its
output from the input's `original`, so `decodebin` plugs it, and
`is_raw_video` excludes Bayer, so `decodebin` plugs `bayer2rgb` after it.
`decodebin` takes its input caps from the element before it with that
element's properties applied: a capsfilter's caps, or the output a
`DerivedOutput` element derives from its own predecessor.

## RTP

`Caps::Rtp { format, payload_type, clock_rate, fmtp, media }` is one RTP packet
per frame (`application/x-rtp`). `format` is the payload format an SDP rtpmap
names (`RtpPayloadFormat`), `fmtp` the SDP `a=fmtp` parameters, and `media` the
caps of the stream inside. Each field is `None` until stated, and a `None`
intersects with anything, so `Caps::ANY_RTP` accepts every RTP stream. The gst
string carries `media`, `encoding-name`, `payload` and `clock-rate`, and drops
`fmtp` and the inner caps. SRTP decryption and `bytestream-format=rtp` produce
`Caps::ANY_RTP`.

## JSON

`Caps::Json { format }` is one JSON value per frame (`application/x-json`), or a stream
of JSON lines. `format` names the schema of the values, as in `format=cea608`.

## GStreamer Data Protocol

`Caps::Gdp { original }` is a GDP 1.0 byte stream (`application/x-gdp`)
carrying a stream of `original` caps, printed as `original-caps=(caps)[...]`
like the compressed caps. GStreamer's own `application/x-gdp` caps keep the
stream's header packets in `streamheader` instead, and g2g ignores that field.
`gdppay` writes one packet per buffer: a 62-byte header (version 1.0, payload
type and length, PTS, duration, offsets, buffer flags, DTS, then two CRC-16
fields over polynomial 0x1021) and the payload. A stream opens with a
stream-start event, the caps as GStreamer's caps string, and a segment event,
in the order GStreamer writes them, and a caps change writes a new caps
packet. A keyframe has no `DELTA_UNIT` flag, an unknown duration is
`GST_CLOCK_TIME_NONE`, and `crc-header` (default on) and `crc-payload` (default
off) match GStreamer's properties. Segments with a negative `time` cannot be
written, since GStreamer's segment times are unsigned.

`gdpdepay` reads the packets across input buffers, checks the CRCs a header
sets, and rejects payloads over 256 MiB and a partial packet at end-of-stream.
Caps packets set the output caps, time-format segment events become
`PipelinePacket::Segment`, and other events are skipped. `ts-offset` shifts the
timestamps, stopping at zero as GStreamer's does. Negotiation needs the payload
caps before the first packet is read, so `typefind::sniff_caps` reads them from
the first caps packet in a file's head, and `filesrc location=x.gdp ! gdpdepay`
negotiates without a filter. Socket sources cannot read ahead, so
`tcpclientsrc`, `tcpserversrc` and `shmsrc` take GStreamer's `caps` property,
which replaces the container `bytestream-format` declares, as in
`tcpclientsrc caps=application/x-gdp,original-caps=(caps)[...]`. The three
share that state as `bytestream::DeclaredSourceCaps`. `CapsSet::from_gst_string` strips GStreamer's `(type)` casts,
so caps strings that `gst_caps_to_string` wrote parse, and
`Caps::to_gst_string` adds `layout=interleaved` to raw audio, which GStreamer
requires. `tools/gdp-gst-check.sh` checks both directions against the local
GStreamer.

## The solver

`solver::solve_linear` runs arc consistency on a chain: forward sweep
(`Produces ∩ Accepts ∩ Identity ∩ Mapping ∩ DerivedOutput`), backward sweep
to propagate narrowing, fixate each link to its highest-preference concrete
`Caps`, then call `configure_pipeline` per element with its side of the link.
`CapsPreferences` (M965) refines the fixation: an element may declare a cost
per advertised alternative (`AsyncElement::caps_preferences`), buying what set
order cannot say, equal cost (indifference, a neighbour decides) or a large
gap (a mild neighbour preference must not pull the chain onto a bad fallback).
When some element on a linear chain declares costs, `solve_linear_preferred` /
`solve_graph_preferred` pick the consistent assignment of least total cost by
a per-link DP, ties breaking to the greedy first-fixable pick; undeclared
chains and non-linear graphs fixate exactly as before.

A range that survives to fixation takes the value nearest a per-edge target,
clamped into the range, as gst's per-element fixate does with
`gst_structure_fixate_field_nearest_int`. A producer whose first alternative is
fully fixed sets the target on its output edges. An identity transform, a
broadcast tee or a following muxer passes on its input edge's first fixation,
and a derived transform passes on its derived output for that input. The range
minimum stays a later candidate, so backtracking reaches every assignment it
reached before. An edge with no target fixates a range to its minimum, which is
what gst's default `gst_value_fixate` does too.

```rust
pub enum NegotiationFailure {
    EmptyLink { upstream: ElementId, downstream: ElementId, missed: CapsSet },
    EndpointShapeMismatch { .. },
    Unfixable { .. },
    Cyclic { .. },
}
```

Failures name the responsible pair and what they couldn't agree on, and are
posted to the pipeline `Bus` via `BusMessage::NegotiationFailed`.

`solver::downstream_feasibility(constraints) -> Vec<Option<CapsSet>>` is a
backward fold from the sink that computes, per link, the set the downstream
tail can still fixate **ignoring the upstream**. It's source-independent and
serves as a snapshot for the mid-stream re-solve below.

## The DAG runner

`run_graph(Graph<GraphNodeRef>, clock, link_capacity)` is the single runner.
A `Graph` is built from `GraphNode { Source | Element | Muxer }` payloads and
edges (each carrying a `LinkPolicy`); `finish()` validates topology (topo
sort, cycle / orphan / pad-count checks) before the run. `run_graph` owns
whole-graph `solve_graph` negotiation, per-node configure, the latency /
clock / allocation folds, one data arm per node over the edge channels, the
β allocation re-cascade and the Caps-α mid-stream re-solve. It covers the
full topology space: linear, fan-out (tee), fan-in (muxer), and diamonds.

`run_linear_chain`, `run_source_transform_sink`, `run_simple_pipeline`,
`run_source_fanout`, and `run_muxer_sink` are **thin builders**: each
constructs the corresponding borrowing `Graph` and delegates to `run_graph`,
so the four historical runner shapes share one negotiation + data plane. A
node's mid-stream rejection policy is topology-derived: a node on a
single-producer chain forwards a feasible re-solve and keeps flowing, but a
genuinely infeasible one (the refined caps have no solution against the
downstream chain) fails the run loud (posting the structured failure to the
bus), since no runtime producer renegotiates its output caps and there is
nothing to reverse-reconfigure into. A node behind a tee likewise cannot
reverse-reconfigure (a shared upstream can't honour a per-branch reconfigure).
What a behind-a-tee rejection
then does is the tee's [`FanOutPolicy`](crate::graph::FanOutPolicy): `FailLoud`
(the `add_tee` default) fails the whole run, and `AllowBranchDrop`
(`add_tee_with_policy`) drops just that branch (its arm ends, the tee removes its
now-closed sender via `broadcast_drop_closed` and keeps broadcasting to the rest)
so an optional branch (a preview that can't follow a format switch) does not kill
the essential ones. A genuine downstream error still surfaces through that branch
arm's own result, so swallowing the closed channel at the tee is safe.

Negotiation phase 1 asks each source for its **produce set**
(`DynSourceLoop::produced_caps`, the erased view of `SourceLoop::caps_constraint`),
not its preferred caps alone, so a source that offers alternatives (`v4l2src`'s
pixel formats, [live.md](live.md)) has the choice settled by the
solve like any other element:
arc consistency drops the alternatives downstream cannot take, the fixation picks
the highest-preference survivor, and the source reads the outcome in
`configure_pipeline`. A source that declares no set produces the one caps its
`intercept_caps` returns.

The fan-in and duplex runners read the same produce set (M955). Their branches do
not form a chain to solve, so each is narrowed on its own: `select_branch_caps`
walks the set in preference order and takes the first alternative the pad that
branch feeds accepts (`ACCEPT_CAPS`, below), the merged sink for
`run_fanin_sink`, the per-input pad for a fan-in session, the send side of
`run_duplex_session_dynamic`, or a runtime-attached input. Per-pad accept sets therefore let one run carry a
different format per branch out of identical sources. When a pad accepts none of
the alternatives the preferred one is passed anyway, so that pad's
`configure_pipeline` raises the rejection, where it was raised before a source had
a set to choose from.

`run_graph` consumes the elements it runs (it `take()`s the boxed payloads), so a
graph runs only once. Re-running (seek-and-replay after a flushing seek, retry,
A/B benchmarking) needs *fresh* elements, because real ones carry state a rewind
cannot undo (a decoder's reference frames, a source's file offset). A
[`GraphTemplate`](crate::runtime::GraphTemplate) wraps a builder closure and hands
back a fresh `Graph<GraphNode>` per `instantiate()`, which is cleaner than making
`Graph` itself reusable: that would force every element to be `Clone` or
re-initialisable in place, a contract the element traits deliberately avoid.

**Opt-in multicore (thread-per-arm).** `run_graph` drives every arm cooperatively
on the caller's one executor thread, so a CPU-bound stage (software decode/encode)
blocks the whole graph while it runs. `run_graph_threaded(graph, clock, cap,
spawner)` is the opt-in multicore sibling: it negotiates identically (the
`prepare_graph` / `build_channels` / `fold_run_stats` helpers are shared verbatim,
so the two drivers cannot diverge in how they solve or aggregate), then hands each
arm to a [`GraphSpawner`](crate::runtime::GraphSpawner) to run on its **own OS
thread** instead of `JoinAll`-multiplexing them. This is the GStreamer
streaming-thread model, one thread per element, so CPU-bound stages overlap across
cores. Crucially it needs no `Send` *futures*: the spawner receives a `Send`
*builder closure* and constructs + drives the arm's (`!Send`) future entirely on
the worker thread, so only the element and its channels (both `Send` under the
`multi-thread` feature) cross the thread boundary. An element whose future holds a
raw hardware context (a decoder) therefore runs unchanged, exactly as under the
cooperative runner. Two spawners ship: core's dependency-free
[`ThreadSpawner`](crate::runtime::ThreadSpawner) (std threads + the park-based
`block_on`, for pure-core graphs) and `g2g-plugins`' `TokioThreadSpawner` (a
per-arm current-thread tokio runtime with `enable_all`, so network / timer
elements get a reactor). It stays opt-in (`g2g-launch --threads`) because a
per-stage thread handoff adds wakeup latency: cooperative single-thread is the
lower-latency default, and it is the only path for the `no_std` / wasm / embassy
executors, which the `run_graph_threaded` gate (`std + multi-thread`) excludes.
`run_graph_threaded` requires an owning `Graph<GraphNode>` (`'static`) so each arm
can move its element onto a worker thread. The same rule shapes the fan-in
deadline tick ([README.md](README.md)): the cooperative arms borrow their clock,
but a builder
closure owns everything it carries, so `run_graph_threaded_ticked` takes the clock
as an `Arc<dyn DynAsyncClock + Send + Sync>` and each muxer arm is wrapped in a
future that owns its handle and lends it to the shared arm code.

**A fan-in learns its solved output caps.** After configuring every input pad,
the graph runner calls `MultiInputElement::configure_output` with the caps solved
on the output edge, as it does for a transform. A muxer that produces several
alternatives (`st2038ancmux`'s alignments) reads the one a downstream capsfilter
picked there, and from then on answers `caps_constraint_for_output` with that one,
since the runner re-derives the output from it when an input's caps change
mid-stream.

**The fan-in deadline tick comes from the pipeline clock.** A fan-in element that
declares a `tick_interval_ns` receives `PipelinePacket::Tick` on that period even
while its inputs are silent, which is how a compositor holds its output rate
over a stalled pad. The timer is not a separate runner input: `PipelineClock::as_ticker`
returns the clock itself when it can sleep on a deadline (every `AsyncClock`
overrides it; the default is `None`), and every cooperative entry point derives the
arm's timer from the clock it was already given. So a `parse_launch` line with
`compositor timed-output=true` ticks under `g2g-launch` with no ticked entry point,
and a pipeline whose clock only tells time runs untimed. Only the thread-per-arm
runner keeps a separate entry, because its arms need an owned clock handle rather
than the borrow `as_ticker` yields.

**Animated properties ride the arms.** A node can carry a `ControlProgram`
(the animated properties in [launch.md](launch.md)): keyframed
curves bound to its property names, which the arm
that owns the element samples at each `DataFrame`'s PTS and applies before handing
that frame over, so a frame is processed under the values its own timestamp calls
for. The program is resolved against the element's declared properties before
negotiation, so a bad binding fails the run before any device opens. The arms that
carry one are the ones the runner feeds packet by packet (transform, sink, both
fan-in arms); a source drives itself and a tee holds no element, so attaching there
is a startup error, not a no-op. Both runners take the same path: a resolved
controller is owned data, so unlike the borrowed deadline ticker it crosses onto a
worker thread with the element.

**Element-level cooperative offload.** A separate, opt-in path lets the
cooperative default runner overlap one heavy synchronous stage without a
per-arm thread. `run_graph` polls every arm inside one `JoinAll` future on a
single task, so a runner-level `block_in_place` would park all arms, not just
the heavy one: the offload has to be at the element. `g2g_core::offload::run_blocking`
(behind the `offload` feature of g2g-core, which g2g-plugins and g2g-ml forward
as their own `offload` feature) moves a pure-compute closure
onto `tokio::task::spawn_blocking` when a runtime handle exists (inline fallback
otherwise) and awaits the `JoinHandle`. Only the calling element's arm suspends
at that `await`; the `JoinAll` keeps polling the siblings, so the sink renders
while the stage runs, and the blocking pool is separate from the runtime workers
so this pipelines even on a `current_thread` runtime. The closure must be `Send`,
so an element owns the input bytes before offloading (`videoconvert`'s pixel
convert). `ffmpegdec` moves its `!Send`
libavcodec decoder + pts map into the closure by value and takes them back via an
`OffloadDecode` bundle (`unsafe Send`, sound because the bundle is owned by the
one blocking-pool thread until `run_blocking` hands it back, never aliased),
holding the element's one-thread-at-a-time contract. `ortinfer`, `executorchinfer`
and `ortsegment` move the loaded model and the frame into the closure by value
the same way (both are `Send`), so the input conversion, the session run and
the mask decode all leave the arm. Off-tokio executors
(`no_std` / embassy / the park-based `block_on`) hit the inline fallback, so the
path is transparent there. This is the lower-effort complement to
`run_graph_threaded`: no thread-per-arm, just the one CPU-bound stage overlapped.

## Mid-stream re-solve

A mid-stream `PipelinePacket::CapsChanged` triggers a re-fixation that stays
correctly downstream-aware:

1. At startup, each interior arm receives its `downstream_feasible:
   Option<CapsSet>` from the backward sweep.
2. Mid-stream, arm *i* on `CapsChanged(in)`:
   - intersect `in` with the element's input constraint; empty → fail the run
     loud (`CapsMismatch`) with a structured `EmptyLink` on the bus (M749: no
     runtime producer renegotiates its output, so the chain does not run on with
     stale caps);
   - derive output candidates from `in` via the constraint;
   - intersect candidates with `downstream_feasible[i]`;
   - fixate; `configure_pipeline(in)`; element-local realloc; forward
     `CapsChanged(fixated_output)`.

Before an arm hands a transform caps that differ from its last input caps, or a
`Segment` that does more than lower the start of the current one, `TimelineTracker`
calls `finish_timeline` and then `reset_timeline`. The element sends what it holds
under the old caps and segment, then forgets its earlier frames. A `Flush` calls
`reset_timeline` alone. `Eos` and `Gap` call neither: an element that has to send what
it holds ahead of a `Gap` does so in `process`, since `audiobuffersplit gapless=true` fills
the gap from its samples. Both methods do nothing by
default. `audiobuffersplit`, `scaletempo`, `audioresample`, `audioreverse`,
`audiofirfilter`, `audiowsinclimit`, `audiowsincband`, `deinterlace`, `ivtc`, the
audio encoders `flacenc`, `adpcmenc`, `opusenc`, `avenc_aac`, `mfaacenc` and
`lamemp3enc`, and the video encoders `ffmpegenc`, `vpxenc`, `av1enc`, `svtav2enc` and
`openh264enc` implement them. Each of those five codes the next stream with a new
encoder. `teletextdec` implements both, `mfaacdec` only `finish_timeline`, and `adpcmdec`,
`gifdec`, `dvbsubdec`, `pgsdec` and `vobsubdec` only `reset_timeline`. `videorate` has neither: whether its held picture still
has a slot depends on the start of the new `Segment`, which `finish_timeline` does
not get.
`ElementSlot` forwards both, as any element that wraps another must. A test that
calls `process` directly has to call `TimelineTracker::before` with each packet
first. Sinks, fan-in and fan-out elements get neither call.

The backward sweep crosses a `DerivedFields` transform by keeping its
passthrough fields from the downstream set and widening its retargeted geometry
/ rate to `Any`. A retargeted format has no wildcard, so the sweep enumerates
the transform's `accept` formats instead, keeping each one some shape derives
into the downstream set. That is what lets a geometry pin below a caps-driven
`videoconvert` reach a `videoscale` above it mid-stream. A pinned pixel aspect
ratio travels through the same geometry-passthrough chain. When a scaler
declares an aspect-preserving width preference, the solver uses the input
display aspect and the selected output height and pixel aspect ratio to choose
the nearest permitted width. This is a fixation preference inside the
negotiated range and applies at startup and during the forward re-solve.
A transform with an
empty `accept` list or a retargeted channel count imposes no feasibility.

When `downstream_feasible[i]` is `None` (no backward snapshot reached this edge,
e.g. a strict `DerivedOutput` downstream whose input the backward sweep cannot
invert, or a retargeting converter below whose input set cannot be
enumerated), the arm still forwards the element's output
**when the constraint pins it to a single producible caps** (a property-driven
`videoconvert`, an identity passthrough). An ambiguous producible set (a
caps-driven converter with several formats) is resolved by preferring the
**output shape the element already produces**: the startup-solved (then
arm-tracked) output with geometry / rate widened, intersected with the
candidates, so a mid-stream geometry refinement keeps the negotiated format and
only the geometry changes. The same preference orders the fixation when a
snapshot *is* present. Only when the previous shape is no longer producible
(a real format change) does the arm defer to the element's own `process`. This
keeps the "`c` is the output" contract below intact for the common
`... ! avdec ! videoconvert ! textoverlay ! ...` shape: the decoder's
mid-stream `CapsChanged` (its 16x16 `Range` placeholders settling to the real
geometry) would otherwise make the converter forward its *input* (I420) to the
strict overlay, which rejects it. The kept shape applies only through
alternatives that pin its scalars: an alternative that leaves channels or rate
open would take the startup placeholder, so `audioconvert` with "any channels"
would upmix a mono stream to the placeholder's stereo. That arm defers, and
`audioconvert` then announces what it produces itself: the negotiated format, and
the input's channel count unless the negotiated output had a different one.

The **runner**, not `process(CapsChanged)`, owns the forwarded output. A
format-changing element moves its derivation into the declared constraint
(`Mapping` / `DerivedOutput`) as the single source of truth; the solver
already consumes it at startup and at re-solve.

This fixes the element-side contract for `process(CapsChanged(c))`. The arm
calls `configure_pipeline(in)` (the element's new *input*) and then
`process(CapsChanged(fixated_output))` (its pre-fixed *output*). So `c` is the
element's **output** caps, not its input: the element forwards `c` downstream
(letting a strict sink reconfigure before the first frame) and records it as
`last_caps` to suppress the duplicate emit from its data path; the input is
already set by `configure_pipeline`. A format-changing transform must **not**
re-derive its input from `c` (e.g. `videoconvert` calling `accept_input`):
when its input and output are the same `Caps` variant (raw->raw), adopting the
output as the input silently turns the next frame into an unconverted
`X->X` passthrough. This only bites when an upstream transform emits a
`CapsChanged` mid-stream (the first of two stacked auto `videoconvert`s does so
on its first frame); a lone convert right after a source never receives one,
which is why the single-convert case was always correct. A decoder, whose
input (`CompressedVideo`) and output (`RawVideo`) are distinct variants, can
safely disambiguate the two callers by inspecting `c` (see `ffmpegdec`).

The **CapsChanged ordering invariant** is the load-bearing correctness
property. `Caps` are not stamped on each frame; they live on the link as
the most recently received `CapsChanged` packet. Correctness across a
mid-stream change therefore depends on `CapsChanged` sitting **between**
the last old-caps `DataFrame` and the first new-caps `DataFrame` in the
forward stream, not before and not after. For a format-changing element
that buffers (decoder B-frame reorder, encoder lookahead), this means
the element emits its output `CapsChanged` at the **decode/encode
boundary** in its `process` output, not at the moment it received the
input `CapsChanged`. The runner cascades that ordered event downstream;
sinks reconfigure their pools when they see it, and the next data frame
they process is unambiguously under the new caps.

## Allocation cascade

Allocation negotiation is part of the same orchestration. A coordinator task
owns refs to source / transforms / sink and orchestrates events the spawned
arms can't reach from each other:

- **Element-local realloc:** `coordinator::realloc_local` re-derives an
  element's own pool from new caps (`propose_allocation` +
  `configure_allocation`) at each mid-stream apply site.
- **N-hop re-cascade:** the `select2` combinator + per-arm control channel
  makes each transform arm interruptible at its `recv().await`, so a
  sink-side allocation proposal walks upstream one hop at a time via
  `CoordinatorEvent::ArmProposal` until it reaches the source.
- **Real resizable consumer:** `PoolStage` (`g2g-plugins`) is the element that
  acts on a mid-stream β proposal rather than only recording it (decoders fix
  their pool at codec open): each `configure_allocation` rebuilds its
  `BufferPool` to the proposal's `min_buffers` x `size_bytes`, and frames stage
  through it, so a mid-stream geometry change visibly resizes a live pool
  (`poolstage_recascade` asserts the rebuild end to end).

This is the same machinery a future mid-stream clock change or latency
adjustment uses: cross-element mid-stream coordination becomes a coordinator
event instead of an ad-hoc back-channel.

The startup cascade runs once in reverse topological order: each element
absorbs the proposal on its output edge and re-proposes onto its input edge.
Two fan structures have non-trivial joins:

- **Diamond join (tee).** A tee's single input must satisfy *both* branches at
  once, so the branch proposals are joined by a most-restrictive intersection
  (`AllocationParams::join`): the larger size, count, and alignment win, and the
  memory domain is the most-preferred member of the two branches' *accepted
  domain sets* intersected (`AllocationParams::accepts`, a `DomainSet` bitmask;
  the preference order favours GPU-resident domains over `System`). A
  single-domain branch is just `only(domain)`, so two matching single domains
  reduce to that domain and two disjoint ones to an empty set; a branch that can
  take more than one domain (a sink that reads GPU textures *or* falls back to
  System) widens its set so the join can find a domain both branches share. An
  empty intersection (a CUDA-only branch and a D3D11-only branch) is a real
  conflict, no single producer pool serves both, and fails the whole negotiation
  loud with `G2gError::AllocationConflict` rather than silently honouring one and
  copying for the other. This is distinct from `AllocationParams::merge`, the
  asymmetric fold the linear upstream walk uses where the consumer-most proposal
  legitimately dictates the domain.
- **Producer reconciliation.** Domain choice is two-sided: a producer
  advertises the set of domains it can *emit* (`output_domains`, default
  `only(output_memory())`), and at the buffer-pool origin (the source) the
  joined downstream proposal is reconciled against it
  (`AllocationParams::resolve_for_producer`): intersect the accepted set with the
  producer's capability and settle on the most-preferred survivor, so a graph
  keeps the frame copy-free when both ends can and falls back to System when the
  producer cannot reach the consumer's preferred domain. No shared domain is an
  `AllocationConflict` (a genuine case for an auto-plugged domain converter, a
  later track). Reconciliation runs at the source, not at every hop: a plain
  transform is a memory-domain pass-through (it forwards whatever domain it
  receives), so enforcing its `System` default mid-cascade would wrongly reject a
  GPU proposal merely passing through. A transform that *is* a genuine domain
  producer (a hardware decoder allocating its own output surfaces) consumes the
  same contract from inside the element: its `configure_allocation` calls
  `resolve_for_producer` against its own `output_domains` to settle its output
  domain. `NvDec` does exactly this: it advertises `{Cuda, System}` and
  either keeps the decoded NV12 surface device-resident (zero-copy) or downloads
  it, chosen by the negotiated proposal alone, validated end-to-end on an RTX
  3060.
- **The declaration feeds the cascade.** A consumer names its domains in
  `input_domains`, and that declaration is folded into the proposal it hands
  upstream (`narrow_to_input_domains`, intersected with whatever the element
  proposed for itself), so an element does not also have to write a
  `propose_allocation` restating it. Without this the two halves disagreed: the
  declaration reached only the auto-plug, the cascade read `propose_allocation`
  alone, and a CPU sink that declared `System` but proposed nothing left a GPU
  producer free to hand it a device pointer, failing with `UnsupportedDomain` on
  the first frame instead of at negotiation. The `DomainSet::ALL` default (what
  an element that never considered memory reports) narrows nothing, so a graph of
  such elements cascades unchanged.
- **Host buffers offered upstream.** A consumer that reads system frames faster
  from its own memory sets `AllocationParams::host_allocator`, and a source
  that copies captures into system memory (`v4l2src`, `libcamerasrc`) writes
  each frame into a `SystemSlice` from it, falling back to the heap through
  `host_allocator_or_heap`. `resolve_for_producer` drops the allocator unless
  the producer settles on System, and the cascade carries it only through
  elements that forward their input untouched, as it does the rest of the
  proposal. `hipupload` uses it to hand out pinned host memory.
- **Converter auto-plug.** When no shared domain exists (the negotiation
  would otherwise fail loud), `auto_plug_domain_converters` splices a memory-domain
  converter instead. A pre-solve graph pass: for each edge it traces the producer
  domain through structural tee/demux nodes (`output_domains`) and, if disjoint
  from the consumer's declared `input_domains` (caps-free, default
  `DomainSet::ALL`), splices a caps-`Identity` converter from a registered factory
  (`Graph::insert_on_edge`, so the caps solve is undisturbed). `g2g-plugins`
  provides the CUDA factory (`Cuda->System` = `CudaDownload`, `System->Cuda` =
  `CudaUpload`), so e.g. a System NV12 source feeding `NvEnc` (CUDA-only) gains a
  `CudaUpload` with no hand-wiring. Negotiation settles a shared domain when one
  exists; the auto-plug bridges when one does not; an unconvertible pair still
  fails loud.
- **Looking through a caps filter.** An element whose frames leave in the memory
  they arrived in declares `output_domain_follows_input` (`CapsFilter` does), and
  the producer-domain trace walks through it as it walks through a tee. So
  `<gpu producer> ! capsfilter ! capsfilter ! <system sink>` gets its download on
  the edge into the sink, after the last filter: the converter always sits on the
  edge into the consumer that needs it, which is also the only placement that
  works when a filter feeds a tee whose branches want different domains. The
  converter is caps-`Identity`, so the filters' caps still pin the link. The
  allocation cascade carries the downstream proposal past such an element when it
  proposes nothing itself, so a producer that can download on its own (`NvDec`,
  `{Cuda, System}`) settles on `System` behind a filter and no converter is
  spliced. A consumer that shares a device-resident domain with its producer (any
  `DomainSet::ALL` consumer does) never gets a converter. The GPU-to-GPU bridge
  is reserved for ends whose best shared domain is system memory.
  The elements that pass frames through without reading their bytes declare it
  too: `identity`, `valve`, `clocksync`, `watchdog`, `trim`, `taginject`,
  `togglerecord`, `errorignore`, `capssetter`, `avoffset`, `metareplay`,
  `progressreport` and `imagefreeze`, as do `videorate`, `deinterlace`,
  `tracker` and the overlay and timestamp elements. An element that reports its default
  System output while forwarding GPU frames hides them from the trace, so the
  splice misses the download behind it. `gopreverse` is left out because it holds
  a whole GOP, and forwarding the downstream proposal past it could exhaust a
  decoder's GPU surface pool.
- **Muxer boundary.** A muxer states its per-pad demand through
  `MultiInputElement::propose_allocation_for_input(pad, caps)` (default `None`,
  so a plain container muxer imposes nothing). The declaration half holds here
  too: `MultiInputElement` / `MultiOutputElement` carry the same `input_domains`
  hook (default `DomainSet::ALL`), the graph node delegates to it instead of
  hardcoding accept-everything, and the fan-in/fan-out elements that read host
  memory declare `System`, so a GPU producer feeding a muxer gets its download
  planned at negotiation. At startup the runner stores it on
  each input edge so the demand crosses the boundary and re-cascades up that
  branch independently (a device-resident interleave muxer asking each video pad
  for GPU buffers). A muxer whose output frames are one pad's frames passed
  through in the same memory (`onvifmetadatacombiner`'s video pad) names that
  pad in `output_domain_follows_input`, and the output link's proposal reaches
  that pad when the muxer proposes nothing for it, so a decoder behind it
  settles on the sink's dma-buf. Mid-stream that pad keeps forwarding the latest
  consumer demand, the startup one until a consumer re-cascades, whenever the
  muxer proposes nothing for it. Mid-stream the same crossing holds: a `CapsChanged` on one
  pad re-derives that pad's proposal and re-cascades it up *that pad's branch
  alone* via the `RecascadeRoute::Pad` override (the node-keyed walk would hit
  every input).
- **Crossing a tee mid-stream.** A tee on the walk keeps each branch's latest
  proposal, seeded from the startup cascade, and passes their join upstream, so
  one branch's demand cannot drop what a sibling needs: a muxer pad accepting any
  domain beside a system-only `videoscale` branch leaves the decoder on system
  memory. Transform and sink re-proposals fold in their `input_domains` as they
  do at startup.
- **Walking through the muxer.** A change on one pad does not stop there. The
  merged-output pool is re-derived from every pad
  (`propose_allocation_for_output`, default `None` so a container muxer imposes
  nothing), pushed to the arms reading that output as an
  `ArmDirective::ProducerAllocation` (absorbed, never re-proposed, so it cannot
  bounce back), and absorbed by the element itself
  (`configure_allocation_for_output`); the pads are then re-queried and only
  those whose demand actually moved re-cascade up their own branch. A consumer's
  own demand crosses the same boundary the other way: the muxer is an
  interruptible arm, so the node-keyed walk continues into it and out onto every
  input pad instead of terminating. The walk runs to a fixed point of
  `configure_allocation_for_output` composed with `propose_allocation_for_output`,
  bounded per stimulus by `MAX_RECASCADE_ROUNDS`: a mutually-constraining pair of
  pads that keeps flipping the output fails loud with `AllocationConflict` rather
  than re-cascading forever. Startup is unchanged: the muxer's output-edge
  proposal is not absorbed there, since a container muxer's byte output has no
  memory-domain tie to its inputs.

## Fan-out and fan-in

`run_source_fanout` per-branch re-solves a mid-stream `CapsChanged` via
`re_solve_downstream_dyn_sink`. Branches run in independent arms, so the
re-solves are concurrent (max of single-branch cost, not sum). The default
failure policy is strict: a branch whose constraint rejects the new caps
fails the fan-out loud (`CapsMismatch`); a future `FanOutPolicy::AllowBranchDrop`
opt-in is anticipated for graceful degradation.

A tee broadcast is **zero-copy**. Before fanning out, the runner
calls `MemoryDomain::make_shareable` once, which turns the frame's memory into a
refcounted handle; each branch then gets a second handle via `MemoryDomain::share`,
a refcount bump rather than a copy. The GPU domains and the shared-CPU
`SystemView` are handle-shared by construction; owned-CPU `System` bytes are made
shareable by *moving* the `Box<[u8]>` into an `Arc<Box<[u8]>>` (a move, not a
re-copy, which `Arc<[u8]>` would force), and a pooled buffer into an
`Arc<PooledBuffer>` that returns to its pool once the last branch drops. The
share is read-only: a branch that mutates pays copy-on-write
(`SystemSlice::as_mut_slice` reclaims a uniquely-held `Arc` without a copy, else
deep-copies), so siblings never alias a mutation. So a decoded frame, on CPU or
GPU, fans out to several consumers (e.g. inference + display) with no per-branch
copy, where `System` previously deep-copied per branch and a GPU frame failed loud.

`run_muxer_sink` solves each `source ↔ muxer-input` pair at startup,
per-input re-solves on mid-stream change, and eagerly re-emits the muxer's
output `CapsChanged` downstream when the merged output caps change as a
function of an input change. `MultiInputElement` exposes
`caps_constraint_as_input(idx)` and `caps_constraint_for_output()` for the
solver to consult per-input.

A muxer whose merged output *is* one of its inputs (an identity-passthrough
mix: a `TextOverlayN` painting a subtitle stream onto video, a watermark, an
alpha mixer) returns `output_follows_input() = Some(pad)` instead of declaring
output caps. The solver then derives the output edge by coupling it to that
input pad's edge (`NodeConstraint::Muxer { follows }`), so the element negotiates
without knowing its output geometry up front; the fixpoint solve makes the
coupling order-independent. The default `None` is the independent-output case (a
container interleave, a fixed-size compositor) declared by
`caps_constraint_for_output`. On a mid-stream change the followed pad's caps
become the output as they arrived, unfixated, so a decoder's first caps with an
unknown framerate pass through.

A muxer that holds frames back (`analyticsjoin` waiting for its detector
branch) returns `forwards_caps_changes() = true`. The runner still re-solves and
reconfigures the pad, but hands the new output `CapsChanged` to the element's
`process` instead of pushing it downstream, so the element sends it after the
frames it held from before the change. This is `GstAggregator`'s rule, where
serialized events wait in the sink pad's queue with the buffers. Without the
flag, the runner pushes the change at once.

A fan-in muxer interleaves its inputs by **presentation timestamp**, not
arrival order: `InterleaveMux` buffers frames per input in an `InputAggregator`
and releases the globally earliest-PTS frame only once every still-contributing
input has one queued (`InputAggregator::take_earliest_by`), the `GstAggregator`
collect-and-pick-earliest rule. Because each input's PTS is monotonic, holding
output until every contributor has a head guarantees the released frame is
globally earliest, so a slow input never delivers a frame that should have
preceded an already-emitted one; an input that ends drops out of the merge (its
buffered tail flushed in order). Frames carry their own caps, so reordering is
format-safe. Ordering is by PTS; a container muxer needing decode-order (DTS)
interleaving keys on that instead. This is distinct from the synchronized-*round*
collection (`take_earliest_by`'s sibling `take_round`) a compositor / audio mixer
uses, where every input contributes one item per output.

In a live pipeline the muxers that merge this way (`InterleaveMux`, `flvmux`,
`mpegtsmux`, `mpegpsmux`, `mp4mux`, `matroskamux`, `oggmux`, `avimux`, `mxfmux`) stop waiting on an input
that stalls without Eos, as `GstAggregator` does on its live timeout. They ask for
a 40 ms deadline tick, gst's step when no frame rate is known, and drain with
`take_earliest_or_due_by`. It releases the earliest queued frame past the empty
inputs once that frame is due. `LiveMuxDeadline` (`livemux.rs`) decides due: the
wall clock has passed the frame's end plus the largest amount by which any
input's frames have arrived behind their PTS, plus the muxer's `latency`
property. A frame that arrives after later frames were written is still written,
as gst's muxers do by default. `flvmux`, `mp4mux`, `matroskamux` and `oggmux`
keep waiting on a track with no codec config, because their headers name every
track. The wall clock needs `std`, so a no_std build keeps waiting.

The same PTS merge is also available **at the runner level**: a
`MultiInputElement` returning `input_pts_ordered() == true` is driven by
`muxer_arm_pts` instead of the default arrival-order `muxer_arm`. That arm owns an
`InputAggregator<Frame>` and calls `process(pad, DataFrame(..))` in global PTS
order (the same collect-and-pick-earliest rule). An input with nothing queued does not
hold back frames ahead of the end of its last `Gap`, and of frames with one PTS that of
the `output_follows_input` pad comes last, so a cue reaches an overlay before the
picture it starts at. The other pads' timestamps are shifted onto that pad's timeline
where the two `Segment`s place running time 0 differently, as the video and text tracks of
an MP4 with an edit list or a subtitle file next to a container do. A `Segment`
waits for the frames that came before it on its input, so each frame is placed and sent on
under its own segment, and a `Flush` drops the frames its input has queued. A `Segment` that only
lowers the start corrects the one before it. `CapsChanged`, `Gap`, `Tags`, `SpliceInfo` and
`Eos` wait the same way (`m3061_packets_behind_queued_frames`), and a `Gap` is shifted as the
frames are. A frame of another pad with a duration that is over before the followed pad's
segment begins is left out, and one that is partly over is shortened: a cue behind the last
picture of a loop. After a `Flush` no frame leaves until the other pads have flushed too, or
one pad has sent more than 32 frames since (`JointRestart`). An element wanting time-aligned
input, a multi-camera grid or PTS-synchronized compositor, gets it without
hand-rolling its own aggregator. Per-input `Eos` (flush + the merged-EOS
aggregation) and `CapsChanged` (MX-1 / MX-2 re-solve) are otherwise handled as in
`muxer_arm`. The default stays arrival-order
round-robin, so the existing element-level mergers (`InterleaveMux`, `tsmuxn`,
`mp4muxn`) are unchanged; the runner arm is the alternative for elements that would
rather not carry the buffering themselves.

**An input can be paused.** Before each read the arms ask
`MultiInputElement::may_read_input(input)`. While it is `false` the input's link fills
and its source waits, so an element that queues one input until the others arrive
bounds its memory. `muxer_arm`, `muxer_arm_pts` and the terminal `fanin_sink_arm` ask,
in the cooperative and the threaded runner. `run_fanin_session`,
`run_aggregator_dynamic` and `run_muxer_sink_dynamic` do not, because their inputs share
one queue. The PTS-ordered arm always reads an input with nothing queued, since the
merge waits for it. If every open input is paused, only a deadline tick can change the
answer, so without a ticking clock the arm reads them all.

Two branches of one demuxer or tee can be further apart than an element's limit, for
example when a file has one audio track seconds behind the other. Pausing the branch
that is ahead would block the demuxer, which then never sends what the other branch
waits for. So the runner groups the inputs of a node by common upstream node
(`source_groups`) and pauses a group only when the element pauses all of its open
inputs. Memory then grows by the distance of the branches in the file, and playback
does not stop. gst-launch 1.28 with a `queue` per branch stops on such a file once the
tracks are 2 s apart.

Two fan-ins can also stop each other. Two files with two tracks each are mixed track by track,
and in each file another track is ahead: the first mixer pauses file A until B sends, the second
one pauses B until A sends. So the fan-ins of a graph share `PausedSources`, which has the paused
groups of each and the groups it waits for. A pause that would close such a circle is not made, and
that input is read on until the circle is gone (`m3235_mixers_share_sources`). A source that is
ahead in both mixers is paused as before. A risk remains where the graph
does not show that two sources depend on each other: one application thread that feeds two
`appsrc`s with `push_blocking`. If it sends one of them more than the limit, the links and
the 16 feed slots ahead of the other, the call blocks and the other is never fed. Feed them
from two threads, or keep them within a second of each other (`m3183_appsrc_feeds`). For
video beside text a second is `MOST_PICTURES_AHEAD` pictures.

`audiomixer`, `interleave` and `audiointerleave` pause an input more than one second ahead
of the slowest open one (`at_most_a_second_ahead`). An ended input does not count, and one
that has sent nothing counts as standing where the output starts. In `audiomixer` and
`audiointerleave` a `Gap` moves its input to the end of the gap (`m3183_queued_inputs`).
`livesync sync=true` pauses its input while it holds a buffer.

Fan-ins that queue pictures take at most `MOST_PICTURES_AHEAD` (32) for one input, about a
second of them (`m3234_picture_limits`). `smpte`, `streammux`, `shapewipe`, `alphacombine` and the
batchers count them in `may_read_input`. The PTS-ordered arm counts them itself for every input
with raw or compressed video caps, so `videocompare`, `textoverlay`, `subpictureoverlay`,
`ccinsert`, `cccombiner` and `onvifmetadatacombiner` need no code for it. `concat` does not read an
input before its turn, except after a `Flush` until that input has flushed too.

A subtitle, caption or metadata input can be silent for minutes without a `Gap`.
`input_is_sparse` is true for such an input. When a video input is paused and a sparse one has sent
nothing for a second, the arm goes on without the sparse one until its next `Gap` or `Flush`. A cue
that comes later than that is drawn from the next picture on. The second is measured on the graph's
clock, so without a clock that can sleep the video waits. Text from the source of the video is
waited for as long as it takes, since that group is never paused. gst's `textoverlay` waits for ever
by default (`wait-text=true`).

**A seek flushes the inputs one after another.** `audiomixer`, `interleave`,
`audiointerleave`, `smpte` and `streammux` pass every packet through `JointFlush`
(`jointflush.rs`), which counts with `JointRestart` as the PTS-ordered arm does. From the first `Flush` on it holds all packets and pauses the inputs that
have flushed. Once the other open inputs have flushed too, what they sent before their
`Flush` is dropped, one `Flush` goes out, and the rest follows. An input that sends more than
32 frames or `Gap`s without a `Flush` has none coming: another source restarted alone. Then nothing
held is lost, a mixer plays on without a `Flush`, and `smpte` and `streammux` send one only
for the input their output follows. `interleave` outputs the timestamps of its inputs, so it
also sends the first new `Segment`. `audiomixer` places its inputs by running time
(`padtimeline.rs`, shared with `audiointerleave`) and sends a segment with the start and the
stream time of the first new one, on which its output starts again (`m3232_audiomixer_running_time`).

The compositors do not hold packets, because one camera that restarts must not stop the
others. Input 0's `Flush` goes out at once. Its frames then wait for the first new canvas of
each overlay that has not flushed yet, at most 8 frames as at the start. An overlay that
flushed before input 0 keeps its canvases until input 0 has flushed, so the first ones are
shown. An overlay that ended keeps its last canvas (`m3212_fan_in_flushes`).

`funnel` does not hold packets either. It drops what it has queued for an input that flushes, and
sends the first `Flush` of a seek only. Until the other inputs have flushed it sends no frame, except
in a live pipeline when one is due (`m3237_funnel_flush`).

`smpte` and `streammux` queue each picture with its caps. New caps go out ahead of the first output
picture that has them, so a change of size works when it comes on both inputs at the same picture
(`m3236_smpte_new_caps`).

`cea608mux` treats a new segment the same way: it finishes the pass that is ending with what
the other field still sends, and only then starts its output timeline over. `ccinsert` sends
the pictures it still holds at a new video segment, moves its cues to the new timeline, and
erases a caption that is over there instead of sending the rest of it.

An overlay picture is due when its running time is, by the rule `muxer_arm_pts` uses
(`OpenedSegment::shift_onto`). So pictures of the next pass of a loop wait until input 0 has
looped, and an overlay goes on when input 0 loops alone. The first input-0 frame of a new
segment waits until each overlay has a picture in it, again for at most 8 frames. Each picture
is drawn at the size of the caps it came under. An overlay picture that arrives before the
input-0 frame of the same time is on it, one that arrives after it is on the next.

Over the DAG, a node-keyed `GraphCoordinator` walks a sink's re-derived
allocation proposal upstream through tees via `in_edges` (sources and muxers
terminate the walk), and a per-edge `graph_downstream_feasibility` snapshot
steers each transform's Caps-α output on a mid-stream change.

Two flavours of fan-in element exist. `InterleaveMux` (`mux.rs`) is a
*multiplexer*: it forwards every input's frames straight through (each frame
carries its own caps), combining encoded tracks into one stream. `Compositor`
(`compositor.rs`) is a *pixel mixer*: it overlays N raw RGBA8 inputs onto one
output canvas at configurable position, z-order, and per-pad alpha (the
`videomixer` and `compositor` analog: picture-in-picture, camera grids, sub-window
UIs). It is CPU and `no_std`-baseline like the other raw-video transforms, with
straight source-over alpha blending and left/top clipping. Because a mixer must
combine simultaneous inputs rather than interleave, it caches the latest frame
per input and uses input 0 as the timing driver: one composited output frame is
emitted per input-0 frame,
overlaying whatever the other inputs have most recently delivered. At startup it
briefly buffers input-0 frames (bounded) until every overlay has produced once,
so a late-starting overlay (camera warm-up) still appears; on buffer overflow the
oldest is emitted overlay-less rather than dropped, so a free-running background
never stalls or latches the overlay on one stale frame. The output canvas size
and framerate are fixed at construction; per-input geometry is whatever each
input negotiates (`Accepts(RGBA8)` per pad, `Produces` the fixed canvas). A pad
may also scale its input as it composites (`CompositorPad::with_size`, integer
bilinear), so a downscaled camera inset needs no upstream `VideoScale`.

**Runtime request pads.** Both fan directions can grow their pad count *while the
pipeline runs*, the GStreamer request-pad analog, without an executor `spawn`: the
no-spawn `DynamicJoin` primitive (`runtime/join.rs`) is a `join_all` that also
polls a control channel and folds newly-arrived arms into the running poll set,
completing once the channel closes and every arm resolves. On the **fan-out**
side, `run_source_router_dynamic` returns a `DynamicFanoutHandle` whose
`add_branch` attaches an output branch mid-run; the branch configures from the
fan-out's *sticky caps* (the source's fixated output caps, replayed into each
branch the moment it attaches) and then receives its share of frames.
`run_source_tee_dynamic` is the *broadcast* variant: each `DataFrame` is
shared to every branch via the zero-copy path (`make_shareable` once, then a
refcount handle per branch), so an inference branch and a display branch both see
the whole stream with no byte copies; round-robin (`Router` model) and broadcast
(`tee` model) share one driver, differing only in `DataFrame` distribution.
`run_aggregator_dynamic` is the **fan-in** dual: a `DynamicFaninHandle`
whose `add_input` attaches a source to a running terminal aggregator. The
aggregator declares a fixed pad capacity (`input_count`); the handle reserves the
next pad index atomically (rejecting past capacity, the dark-slot bound), the
single aggregator arm owns `&mut` and fixates + configures each new pad inline
(no aliasing), and per-pad-tagged frames merge as in `run_fanin_session`. The run
ends once the handle is dropped *and* every attached input has reached EOS (the
`DynamicJoin` completion rule). In all three the pending-pad set is drained before
each blocking select, so a pad requested before a frame is never missed.
`run_muxer_sink_dynamic` adds the trailing **sink**: the muxer's merged output is
written to a sink arm rather than discarded, with the output caps coupled without
a global re-solve. Because inputs attach one at a time, the merged output firms up
as pads configure, so the muxer arm emits a `CapsChanged` to the sink whenever the
derived `output_caps` changes (the dynamic analog of the static `run_muxer_sink`
MX-2 coupling) and the sink configures against it before the first merged frame;
when every input has ended the muxer arm closes the merged link with `Eos`, ending
the sink arm. This is the `run_muxer_sink` shape extended to runtime-added inputs
(attach a late audio track to a running `muxer ! filesink`).

## Bins and ghost pads

GStreamer's `GstBin` is a runtime container: a node in the pipeline that holds
child elements, manages their state, and exposes interior pads as *ghost pads*.
g2g implements the same user-facing capability (reusable named subgraphs +
ghost pads) but as **construction-time flattening**, not a runtime container.
The reason is the same one behind the dark-slot trade-off in
[runtime.md](runtime.md): g2g composes typed graphs ahead of the
run, so grouping for reuse and pad exposure can happen before validation, and
the runtime never needs a hierarchy to manage.

The whole mechanism is one primitive: `Graph::merge(inner) -> NodeIdOffset`
appends another graph's nodes and edges, re-basing the merged-in `NodeId`s by
the host's current node count. Because nodes are a flat `Vec` indexed by
`NodeId` and edges carry only pad indices, the merge is a pure index shift; the
returned `NodeIdOffset` translates the inner graph's ids (`apply` / `apply_pad`)
into the host's space. A `Bin<E>` is a `Graph<E>` plus a list of interior pads
designated as ghost inputs / outputs (1:1 with one internal pad, as in
GStreamer). `Graph::add_bin` merges the bin and returns a `BinInstance` whose
`input(i)` / `output(i)` are host-graph pad ids, linked like any other pad. A
bin is never validated alone: its ghost pads are intentionally unlinked inside
the bin and acquire their peer when the host links the `BinInstance`, so the
host's `finish()` is the single validation point.

Crucially this adds **no `NodeKind` variant**: a bin's interior nodes become
first-class host nodes on flattening, so the solver and runner drive them with
zero awareness bins ever existed, and none of the
exhaustive `NodeKind` match sites change. The decode-chain splices
(`Registry::decodebin`, the `uridecodebin` / `decodebin` launch macros) already
flatten subgraphs ad hoc at the element-vector / parse-item layer; they predate
this primitive and are left as-is rather than rerouted through it.

Out of scope (a later milestone, only if needed): a runtime `NodeKind::Bin` with
recursive solve/run, per-bin state transitions, and bus-message bubbling, i.e.
GStreamer's full hierarchical `GstBin`. None of that is required for reuse,
ghost pads, or a nestable decodebin.

## Pad templates

Static metadata for tools that need to query pad compatibility without
constructing the element. `PadTemplate` + the `PadTemplates` trait expose
`pad_templates()` as an associated function; `pad_link` and `types_can_link`
run the solver against two element types' static templates for pre-
instantiation compatibility checks. The runtime `caps_constraint_as_*`
remains the instance-level (possibly narrower) view.

## ACCEPT_CAPS and CapsFilter

Fall out of the constraint surface:

- **ACCEPT_CAPS query** is `constraint.accepts(&caps)`, a pure check against
  the constraint's set. No runtime round-trip; the element's constraint
  already describes everything it would accept.
- **`CapsFilter`** is an `Identity(specific_set)` pass-through. Inserted
  anywhere in a pipeline to force a narrowing.

## Auto-plug and the element registry

`decodebin`-equivalent, built on the pad-template metadata and the
solver. `g2g-core::runtime::autoplug` is two layers split by what they need:

- **Search** (`runtime`, `no_std`). `ElementDesc` is a name plus an element
  type's static pad templates. `find_chain(descs, input, target, max_depth)`
  is a breadth-first search over caps states: each edge is an element whose
  sink accepts the current caps (acceptance reuses `pad_link`, so an
  `Unfixable` link counts as compatible, exactly as `types_can_link`), and the
  search advances along that element's source-pad caps until one satisfies the
  `target` shape predicate (`is_raw_video` is the canonical `decodebin`
  target). The shortest chain wins; an element is never reused on a path, so a
  same-media-type parser (H.264 → H.264) cannot loop. The result is an ordered
  `Vec<ChainLink { index, output }>`: the search picks element *types* and the
  source-pad caps each was matched to produce, leaving geometry / framerate to
  fixate later at instance negotiation.

- **Registry** (`std`). `Registry` pairs each `ElementDesc` with an
  `ElementFactory` whose constructor is `fn(&Caps) -> Box<dyn DynAsyncElement>`,
  receiving the per-hop chosen output caps so a format-flexible element (a
  converter, a multi-format decoder) configures itself correctly.
  `Registry::autoplug` runs the search and instantiates the chain;
  `Registry::decodebin(graph, from, to, input, target, max_depth)` splices it
  into a `Graph<GraphNode>` between two existing pads (an empty chain links
  `from → to` directly), returning a sub-graph onto `run_graph`. Real element
  types publish templates via the `PadTemplates` trait (`FfmpegH264Dec`:
  H.264 → NV12 / I420), so a real decoder is registered and auto-plugged, not
  just synthetic descriptors. The `*_with_params` variants (`autoplug` /
  `decodebin` / `build_playbin` / `build_playbin_graph`) take `AutoplugParams`,
  property assignments keyed by factory name applied right after construction
  (M964): geometry, a device index, or a file path reaches an auto-plugged
  element as the property it already exposes, an assignment a selected element
  rejects is an `AutoplugError::Property`, and one addressing an unselected
  factory goes unused.

Source-side `typefind` is not needed: a g2g source declares its output caps via
its source pad template / `caps_constraint`, so the caps feeding `decodebin` are
known without sniffing the byte stream.

A single-stream demuxer is the one place the *demux output* is content-ambiguous:
it fixes its output pad before parsing any byte, so `TsDemux` defaults to a video
port and a bare `filesrc location=X.ts ! decodebin` on an audio-only stream would
auto-plug a video decoder and fail negotiation. `expand_decodebin` resolves this
with a `PrimaryStreamHook` (`register_primary_stream`, a `Default`-friendly
fn-pointer slot, cross-crate like the playbin hooks): for a file-backed container
it sniffs a bounded prefix (`ts_primary_stream` reads the PMT via
`forwardable_streams`) and lists, video first, the single-stream demux plus a
stream-selection property (`tsdemux stream=aac`) and the elementary caps for each
stream. `expand_decodebin` takes the first stream with a decode chain to caps the
element after the `decodebin` accepts, so `decodebin ! audioconvert` on an A/V
file builds `filesrc ! tsdemux stream=aac ! <audio decoder> ! …` and a consumer
that takes anything gets the video. A hook also lists the container codec id of
each audio or video stream its demuxer cannot forward (an AVI fourcc, a Matroska
`CodecID`, an MP4 sample entry), and when no listed stream fits the consumer the
expansion fails `NoStreamDecoder` naming them instead of plugging the demuxer's
default port. The probes also read content the stream type leaves ambiguous:
the first TS PES payload (DTS in a bare private
PES), the first PS video payload (AVS), a WAV `fmt ` chunk's format tag, an
undoable Matroska `ContentEncoding`, an encrypted or unframable-AAC MP4 track, a
compressed `cmov` or a HEIF file whose primary item `qtdemux` cannot read. An `unsupported_codec_primary_stream`
hook runs first and names content `typefind::unsupported_codec` recognizes but
nothing decodes (JPEG-LS, MxPEG, a raw AVS stream) whatever caps the extension
gave it. Separately, when the element after the `decodebin` takes only raw video
or only raw audio (its constraint names one kind) and the input decodes only to
the other, the expansion fails `NoStreamOfKind`, so `decodebin ! videoconvert` on
a FLAC file with cover art reports the missing video stream at launch.

A demuxer the line names before `decodebin`, with no properties set, is treated
like the one `decodebin` would plug. When the element before it is a local file,
the hook lists that file's streams. If it would plug the same demuxer, the chosen
stream's selection properties go onto the named demuxer and the decode chain
plugs from that stream's caps. `fmp4demux` also accepts the whole-file
`ByteStream{Mp4}` filesrc gives every ISO-BMFF file, but its pad template stays on
`IsoBmff`, so auto-plugging still picks `qtdemux` for files.

`dashsrc` and `hlssrc` have a `ManifestSource` hook in place of a file's. The URI
handlers declare MPEG-TS for every playlist and ISO-BMFF for every MPD, so
`uridecodebin`, the single-stream forms of `playbin` and `fallbacksrc`,
`gapless_playbin`, `uriplaylistbin` and `uritranscodebin` take the demuxer and the codec from this hook. It fetches the
init segment or the first MPEG-TS segment under the element's properties and lists its
streams. For a playlist the selection has the codec and no PID or track ID, since
another variant or an ad can carry the codec under another one. Encrypted streams are
listed as clear ones are, because the source gives the demuxer the keys its manifest
names (`m3225_playlist_container_caps`).
A `wav_primary_stream` hook plugs `wavparse` from the `fmt ` chunk's real format,
so an IMA ADPCM WAV gets `adpcmdec`. A `mp4_primary_stream` sibling does the
same for MP4, sniffing the `moov` and naming `qtdemux stream=aac` so an audio-only
`.m4a` / `.mp4` plugs an audio decoder too. The TS selection also covers MPEG
audio (`stream=mp2`, PMT types 0x03/0x04), Opus (`stream=opus`, a private
0x06 PES marked by an 'Opus' registration descriptor, its control-header AUs
unwrapped to raw packets by the demux), AC-3 (`stream=ac3`, ATSC 0x81 or a
DVB 0x06 with an AC-3 descriptor) and E-AC-3 (`stream=eac3`, ATSC 0x87 or a DVB
0x06 with an enhanced AC-3 descriptor). AC-4 (`stream=ac4`) has no decoder. DTS is
`stream=dts`. An `mkv_primary_stream` sibling covers
audio-only Matroska (AAC / Opus / AC-3 / E-AC-3 / FLAC / MP2 / MP3; FLAC's `CodecPrivate` is
forwarded in-band ahead of the first frame as decoder extradata). An
`flv_primary_stream` sibling lists a `flvdemux stream=` selection for each codec
the FLV's tags carry, so a VP6 or Sorenson FLV does not plug the default H.264
port.

`decodebin` takes gst `playbin`'s `current-video` and `current-audio` (-1, the
default, leaves the choice to it). An index narrows the listed streams to the Nth
of that kind in the hook's order, which is container order, the order `ffprobe`
and `ffmpeg -map 0:a:N` count. Setting only one of the two also limits decodebin
to that kind. An index past the last stream fails `StreamIndexOutOfRange` with the
count. The expansion refuses to guess, with `StreamIndexUnsupported`, when the
container has streams the demuxer drops (they still count in the order), when the
chosen stream's demux selection is the same as an earlier one's (a demux that
selects only by codec emits the first), when the input is no container a hook
lists, and on a `decodebin name=d` fan-out. The mp4, Matroska and TS hooks pin
each selection to the container's track id (`qtdemux track-id`, `matroskademux
track-number`, `tsdemux pid`, `mpegpsdemux stream-id`, each 0 for the first track of
the `stream=` codec),
so a second track of the same codec is reachable. A pin naming no track of that
codec fails the run.

`parsebin` is decodebin's expansion stopped before the decoder. Inline it takes the
same stream lists, stream choice and `current-video` / `current-audio` indexes,
then plugs a demuxer while the input is still a container and the stream's parser
(`Registry::parser_name`, the map decodebin uses) once it is elementary. As a fan-out
(`parsebin name=p`) it builds the multi-output demuxer a decodebin fan-out builds
and puts each port through its parser instead of a decode chain. An inline
`parsebin` ahead of a container muxer links one stream, as gst does, and logs a warning
that names the streams left out, unless `current-video` or `current-audio` chose the one. The muxers take the
parsed streams in the framing the demuxers already emit. A remux keeps the AAC
priming and tail an MP4 edit list cuts whenever the target container has no edit
list (mkv, ts, flv), as `ffmpeg -c copy` does.

A decodebin or parsebin fan-out tries the container fan-out hooks with the
container caps its source sniffed, so a hook only takes its own container. A file
no hook claims splits through a tee: each port starts with the single-stream
demuxer and stream selection the inline decodebin plugs for that stream
(`Registry::container_streams`), and an elementary file has one port.

A `NoDecodeChain` or `NoParseChain` error quotes the unplugged input through
`Caps::to_gst_string`, gst caps syntax with wildcard and range fields left out, so
the message names the codec and any fixed size, rate or channel count. Parsing
goes the other way: a raw-audio caps string with no `rate` or `channels` gives
`ANY_SAMPLE_RATE` / `ANY_CHANNELS`, as gst leaves them open, and so does a
compressed-audio one. A present field whose
value does not parse (`rate=abc`, `width=abc`, a field with no `=`) fails the parse,
and a trailing comma is accepted, as gst accepts it.

`Caps::CompressedVideo` carries gst's `alignment` (`BitstreamAlignment`:
Unspecified, AccessUnit, Nal). Unspecified is the wildcard, and AccessUnit against
Nal does not intersect. The MP4 and Matroska demuxers declare AccessUnit for
H.264/H.265, since a sample is one access unit, and `NalParse` passes such a buffer
on whole instead of splitting it on first-slice flags. A re-framing h264parse or
h265parse refines its output to AccessUnit, as gst's parsers default to. So do
`ffmpegenc` for H.264/H.265, `nvenc`, `mfh264enc` and `openh264enc`, which emit one
picture per buffer. The remote wire format carries the field, so a receiving
parser passes on the first pictures as they arrive too. Without it the parser holds
each picture until the next one starts, until two buffers in a row have opened on an
access unit, so a still screen that sends one frame never shows it.

A codec with no typed `VideoCodec` / `AudioFormat` still decodes when libavcodec
has a decoder for it, behind the `ffmpeg-long-tail` feature. `avidemux`, the mp4
demuxers, `matroskademux` and `wavparse` forward a stream they would otherwise drop as
`VideoCodec::Tagged(CodecTag)` / `AudioFormat::Tagged(CodecTag)`: the tag its
container stores in one of libavformat's namespaces, `Riff` (an AVI
BITMAPINFOHEADER `biCompression` or WAVEFORMATEX `wFormatTag`, and Matroska's
`V_MS/VFW/FOURCC` / `A_MS/ACM`) or `Mov` (a QuickTime sample entry fourcc, and
Matroska's `V_QUICKTIME`). Matroska's `V_FFV1` rides the `Riff` namespace as
`FFV1`, its `CodecPrivate` extradata behind a BITMAPINFOHEADER built from the
track's size, so an FFV1 track in AVI and in Matroska carries the same caps.
The container header the decoder needs leads the stream in band as a frame of its own, the convention FLAC's `fLaC` and raw AAC's
AudioSpecificConfig already use: the whole `strf` BITMAPINFOHEADER or
WAVEFORMATEX, the WAV `fmt ` chunk, the whole sample entry, or the Matroska
`CodecPrivate`. `wavparse` emits MP3 (0x55), AC-3 (0x2000) and DTS (0x2001) as coded caps for
`mpegaudioparse`, `ac3parse` and `dcaparse`, and decodebin pins its `stream=mp3|ac3|dts` from the
probed `fmt ` chunk, since these parsers pass any caps. AAC (0xFF) stays refused: WAV
gives its raw access units no boundaries. MS ADPCM past stereo is read as one
declared block per channel, as ffmpeg's wav demuxer reads it, and the `fmt ` header
a tagged decoder opens from carries the block align the data is cut at. `wavparse`
emits a tagged codec in whole blocks of its block
align, except XMA1 and XMA2, which go out in 2048-byte packets as ffmpeg's wav
demuxer reads them. An AVI `##pc` palette change rides the stream's next frame as a
`PaletteChange` frame meta, which `ffmpegdec` writes over its palette and hands
libavcodec with that packet. A truncated file keeps the cut last chunk or sample
of a tagged video stream, which libavformat also hands its decoder. The ffmpeg
decoders resolve the tag through libavformat's public tag tables, read from the
header the extradata, palette, `bits_per_coded_sample` and `block_align`
libavformat would hand libavcodec, and open on that first frame. A codec they
decode no typed caps can list, so the registry adds a second `ffmpegdec` /
`ffmpegaudiodec` auto-plug entry whose sink takes any caps and whose
`accepting_input` keeps the tags libavformat maps to a decoder. The container
hooks move a tagged stream no decoder takes back into `unsupported` under the
name its demuxer gave it before, so `decodebin` still fails at launch with
`no decoder for <tag>`. A tagged decoder's pixel format with no `RawVideoFormat`
(palettized, packed RGB, 4:1:0, 16-bit, ...) is converted with libswscale: to
the requested format, or under `Auto` to RGBA / RGB for RGB and palettized
sources, A420 for YUV with alpha, else planar YUV of the same subsampling at the
nearest depth, 4:2:0 when g2g has none. Typed mappings win: a demuxer emits
`Tagged` only for what it would reject, so each typed mapping added shrinks the
fallback, and without the feature those streams are reported unsupported exactly
as before.

- **playbin / uridecodebin** (`std`). `Registry::build_playbin(source_name,
  sink, target, max_depth)` assembles a complete `source → chain → sink` graph
  from a *named* registered source. `build_uridecodebin(uri, sink, target,
  max_depth)` is the URI front door over it: it parses `uri` (a minimal
  `scheme://rest` split, since core pulls no URL crate), dispatches on the scheme to
  a registered `UriSourceFactory` that builds the source *from the URI*
  (`udp://host:port`, `file:///clip.mp4`, `rtsp://…`, `v4l2:///dev/videoN`), and
  auto-plugs the decode chain to `target`. The scheme handlers are the analog of
  GStreamer's `GstURIHandler`; the concrete ones live in `g2g-plugins`
  (`uridecodebin.rs`), each gated to its source's feature, so an app registers
  only the schemes its build supports. A handler reports the *media type* it
  produces (geometry resolves at negotiation), which is all the chain search
  needs to pick the right decoder. The `file://` handler reads that type off the
  file's header (`typefind::sniff_caps`, M1025) rather than assuming one: an
  ISO-BMFF file becomes a self-demuxing `Mp4Src`, probed through `Mp4Src` for the
  first video track's caps and whether it has a clean aperture, anything else the sniff
  recognises a `FileSrc` declaring those caps, so an elementary stream or a
  non-MP4 container reaches the decode chain its content needs. When a
  primary-stream hook lists the streams of a local container, `build_uridecodebin`
  plugs the hook's single-stream demuxer for the first stream that reaches
  `target`, and the `uridecodebin` launch macro expands to `filesrc location=X !
  decodebin`. A demuxer's pad template lists raw video, so a search from the
  container caps alone ends at the demuxer with no decoder. A manifest URI has no
  file to list, so `Registry::register_manifest_source` names the source element
  that reads it and a hook that lists the streams behind it. `dash_streams` fetches
  the MPD and the init segment of the Representation `dashsrc` picks under the line's
  properties (`content-type=audio` picks an audio one), or its first
  segment when that is MPEG-TS, and `dashsrc location=X ! decodebin` and
  `uridecodebin uri=X` then plug `qtdemux` or `tsdemux` with that track, an H.265
  tile set included, and an encrypted track, whose keys can come from the MPD's license
  server during the run. `dash_playbin` and `dash_uri_fanout` build
  the `playbin` and named-pad forms from the same media. Both play a separate
  audio AdaptationSet from a second `dashsrc`, which `uridecodebin name=d` leaves out
  when no branch reads its pad. `#audio-lang=fr` on the URI picks
  its language, as it picks an HLS rendition, and `dashsrc` has it as `audio-lang`. Two and three letter
  codes match, so `fr` picks `fra` or `fre`. The
  first audio set plays when none is in that language. The two
  `dashsrc` share the presentation time at running time 0, so a track that starts late keeps its distance. When nothing
  matches at the first byte, the sniff scans the header for an ADTS, AC-3, E-AC-3,
  MPEG audio or MPEG-PS stream that starts later (a file cut mid-frame, or
  padded after its ID3v2 tag). An audio stream found there needs five frame
  headers in a row, or headers that chain to the end of the header buffer, as
  gst's MP3 typefind asks. A program stream needs a second start code behind
  its pack header.

- **uridecodebin fan-out** (`std`). `uridecodebin uri=X name=d` with `d.`
  references runs the URI fan-out hooks a lone `fallbacksrc` uses
  (`Registry::register_uri_fanout`). The hook's head, a byte source plus demuxer or a
  session source such as `RtspSrcN`, becomes the `d` node, and each reference
  decodes the port its pad request names: `d.video_N` / `d.audio_N` by kind,
  `d.src_N` by position. A bare `d.` takes the first port no other reference
  took whose kind the branch's first element declares on its sink pad (any kind
  when it declares none), as gst-launch's delayed link tries each new pad against
  the waiting branches in the order they are written. A branch that ends in a
  fan-in muxer answers from the kinds its `MuxerFactory` declares
  (`with_input_kinds`, none meaning any kind), so `p. ! queue ! m.` into `mp4mux`
  takes video or audio, a line gst-launch cannot link (its bare request pad behind
  a queue gets the muxer's first template). Named references claim their ports
  first. A URI no hook claims takes the
  single-stream expansion, its last node named `d`. The decode target of every
  fan-out port, here and behind `decodebin name=d`, follows the port's caps rather
  than the pad request, so a bare `d.` on an audio port decodes to raw audio.
  `decodebin name=d` hooks (`Registry::register_decodebin_select`) build a port
  per stream the file carries, and the references pick theirs the same way. When
  no hook reads the upstream's `location` as a file, a URI fan-out hook that
  answers it with a byte source plus demuxer (an HLS playlist behind `hlssrc` or
  `httpsrc`) supplies the demuxer, and its byte source replaces the line's, with
  the line's properties applied to it. Anything else fails
  `DecodebinFanoutUpstream`. A
  port no reference reads, here, behind `decodebin name=d` and on a fan-out
  source such as `rtspsrc name=s`, ends in a `fakesink` undecoded, where gst
  leaves the pad unlinked. A session source still sets that track up, as gst's
  `rtspsrc` does.

- **playbin (multi-stream front door)** (`std`). The single-stream expansion
  ends in `video-sink`, or in `audioconvert ! audioresample ! audio-sink` when
  the stream decodes to raw audio and not to raw video. Beyond that, g2g's `playbin` can split a container into *all* its
  streams and decode each to its own sink, built on the stream-collection model:
  a demuxer announces every track as a `BusMessage::StreamCollection` (for
  `MkvDemux`/`MkvDemuxN` and `TsDemux`/`Mp4Src`), the app selects among them
  via a `StreamSelectController`, and the multi-output `MkvDemuxN` (a
  `MultiOutputElement`) routes N elementary streams to N ports in one parse.
  Built from probed streams (`MkvDemuxN::from_stream_infos`,
  `TsDemuxN::from_stream_infos`) each port is pinned to its stream's Matroska
  TrackNumber or TS PID, so two tracks of one codec reach `d.audio_0` and
  `d.audio_1` separately. A port built from a codec alone carries the first
  track of that codec, and an app stream selection pins the selected track.
  `Registry::build_playbin_graph` assembles
  `source → demux → {decode chain → sink}` per `PlaybinPort`, with each port's
  branch statically negotiated against its codec via `port_output_caps` /
  `NodeConstraint::Demux` so a real decoder configures at startup, not
  only at runtime retype. The gst-launch front door is `playbin uri=X`:
  `parse_launch` routes a *lone* `playbin` to a registry `PlaybinHook`
  (`register_playbin`, a `Default`-friendly fn-pointer slot) that probes the
  container and auto-builds the multi-stream graph. The line's `video-sink` /
  `audio-sink` reach the hook as `PlaybinSinks`, defaulting to `autovideosink` /
  `autoaudiosink`. Cross-crate by design: the
  text DSL is core, the Matroska probe (`mkv_playbin`: read a bounded prefix,
  parse `Tracks`, one branch per `forwardable_streams` entry, video→autovideosink
  / audio→autoaudiosink) is `g2g-plugins`. The hook declines (`Ok(None)`) for a
  non-`file://` URI or non-Matroska container, falling back to single-stream
  `playbin`; it supplies a Matroska byte `FileSrc` via
  `build_playbin_graph_with_source` rather than the `file://` handler's
  MP4-self-demuxing source. The hook slot is a *list*: `register_playbin`
  appends and `parse_launch` tries each in turn, so one hook per container type
  coexists: `ts_playbin` is the MPEG-TS sibling (`TsDemuxN` multi-output
  demuxer), and a TS file is handled by it while an MKV file is handled by
  `mkv_playbin`, each declining the other's container. `decodebin_fanout_playbin`
  is registered after the container hooks: it sniffs the file and builds the
  same fan-out from the first `decodebin_select` hook that opens it (FLV, AVI,
  MXF and the rest). On the single-stream path, a `playbin` that names a sink
  decodes to raw video or raw audio by the sink's kind, because demuxers such as
  `flvdemux` list raw PCM among their streams. Every fan-out's sound branch ends
  in a link of `PLAYBIN_AUDIO_LINK_CAPACITY` frames (2 s of 20 ms frames, as
  gst's multiqueue), because a frame-threaded video decoder takes up to 32
  pictures before it releases the first, and the sound branch must absorb the
  interleaved audio until the video sink prerolls. An audio stream no decoder takes goes to
  a `fakesink` with a warning while the file has a video or a decodable audio stream, and a
  file with neither fails with the caps named (`m3064_playbin_undecodable_audio`). `mp4_playbin` is the
  fragmented-MP4 sibling (`Mp4DemuxN` multi-output demuxer), the multi-track
  read-side analog of the single-video-track `Mp4Src`: it parses every `moov/trak`
  (`fmp4::parse_all_tracks`) and routes each sample to the port matching its
  `track_ID`, picking the fragmented path (`parse_fragments_multi`, by `tfhd`
  `track_ID`) or the progressive `moov`+`mdat` path (`parse_progressive_multi`,
  per-track `stbl` sample tables) by the presence of a `moof`. A *fragmented*
  file is demuxed **progressively**: once the `moov` is buffered the layout
  is known (`mvex` = fragmented), and each complete `moof`+`mdat` fragment is parsed,
  emitted, and drained as it arrives, so a live / long CMAF stream flows segment by
  segment with a bounded buffer rather than stalling until EOS (the carrier that
  makes the fMP4-HLS caption overlay usable live). A *progressive*
  (non-fragmented) file has one big `mdat` its sample tables index, so it is
  accumulated whole and parsed at EOS. The per-sample emit (caps announce,
  parameter-set prepend, ADTS re-framing) is shared, with the per-port "caps
  announced" / "parameter sets owed" flags persisting across the incremental
  fragments. Compressed-audio port caps negotiate as `0/0`, the rate and
  channel wildcards, and the concrete sample rate and channel count are refined
  per port at runtime via `CapsChanged`, not advertised for the static branch
  solve. Demuxed AAC is re-framed to ADTS from the track's `esds`
  AudioSpecificConfig, so the audio elementary stream is self-describing and
  decodes without out-of-band config, symmetric with the in-band video parameter
  sets. Encrypted (cbcs / MPEG-CENC) multi-track files are supported under the
  `mp4-cenc` feature: `parse_all_tracks` reads `encv` / `enca` per-track
  `cenc` defaults, `parse_fragments_multi` decrypts each track's samples (per
  `traf` `senc`) via a callback, and `Mp4DemuxN::with_cenc_key` supplies the
  clear-key content key (the cbcs primitive lives in a shared `cenc` module, used
  by both this and the HLS fMP4 path). A timed-text `trak` (handler `text` / `sbtl`
  / `subt`) carrying a `tx3g` 3GPP-timed-text sample entry is read as a
  `TrackKind::Text` and fans out as a `Caps::Text { Utf8 }` port: the
  container supplies the per-cue timing (the sample table's PTS + duration), and a
  sample's 2-byte length prefix is stripped to the UTF-8 cue, so an embedded
  subtitle track feeds `SubParse` / `TextOverlayN` like a sidecar file would.
  `wvtt` / `stpp` sample formats are recognized-but-declined. When such a file also
  carries a video track, `mp4_playbin` routes the video branch through a
  `TextOverlayN` fed by the subtitle track
  (`uridecodebin::build_mp4_subtitle_overlay`): `Mp4DemuxN -> { video: decode ->
  videoconvert(RGBA8) -> overlay.video ; text -> overlay.text } ->
  videoconvert(NV12) -> autovideosink`. This is the one non-linear `playbin`
  branch: the decoder is auto-plugged, but the `videoconvert`s bracketing the
  overlay are wired explicitly (they are caps-driven `register_launch` elements
  outside the auto-plug search pool, and the overlay requires RGBA8 in/out while a
  display sink requires NV12), and the text port joins the overlay's second pad
  (through `SubParse` when the cue payload is a structured format, straight in for
  plain-UTF8 `tx3g`). An MP4 with no subtitle track keeps the plain per-stream
  fan-out. `hls_playbin` is the HLS sibling:
  it probes a `hls://` master playlist (the scheme maps to an `https` origin, and an
  `http://` or `https://` URL whose path ends in `.m3u8` is taken as is),
  discovers the selected variant's renditions (`hls` parses `#EXT-X-MEDIA`
  alternate renditions and the variant's `AUDIO` / `SUBTITLES` / `VIDEO` group
  bindings), and for a muxed MPEG-TS variant fetches the first segment (AES-128
  removed), reads its PMT and assembles `HlsSrc → TsDemuxN → {decode → sink}` with
  one port per forwardable stream, pinned to its PID, since `CODECS` names a codec
  once however many tracks carry it (the network-free assembly factored into
  `build_hls_ts_fanout`). A variant whose audio rendition has a playlist plays from
  two `HlsSrc`, each with the demuxer its first segment or init segment calls for, and
  `merge_av_fanouts` joins them as it does the two `dashsrc` of an MPD. Two playlists
  can time their first segments alike while the media timestamps differ, so the two
  sources share a `SharedPlaylistClock`: the media time less the playlist time of each
  discontinuity, set from the earlier track's first segment for a complete playlist and
  by the first source there otherwise. The offset counts the track's edit list, which the
  demuxer leaves out of its timestamps. `dashsrc` moves a segment that starts ahead of its
  Period by `ahead_of_period`, so the media before the Period is decoded and not
  presented. After a seek, the target is at running time 0 in
  every source of the presentation, wherever its segment starts.
  It declines to a single-stream `hls_handler` for a media-only / fMP4 / single-
  stream variant or a probe failure. The master probe is network-coupled
  (validated live, not CI).

- **Gapless playback** (`std`). The playbin `about-to-finish` + next-`uri`
  analog: `GaplessSrc` (`g2g-plugins`) concatenates a playlist of sources into
  one continuous, monotonically-timed stream, reusing the downstream decode chain
  across items (the read-side analog of GStreamer reusing one decodebin across
  URIs). It wraps a current `DynSourceLoop` and a shared `GaplessController`
  (core, the `SeekController`-shaped app<->source channel: an `enqueue` playlist
  queue, an about-to-finish back-channel, a latching `finish`, and a wakeful
  `wait_event` idle). The source plays the current item, posts about-to-finish
  when nothing is queued behind it (so the app enqueues the next item *during*
  playback for a seamless swap), and on the item's EOS pulls the next, rebasing
  its PTS/DTS and `Segment` onto the running timeline via an interposing `ShiftSink` that also
  swallows the inner item's `Eos`, so the only terminal `Eos` is the one
  `GaplessSrc` emits when the `finish`ed playlist drains. The next item starts at the
  running time where the edit list of the one before it ends. This is the source-swap
  counterpart of the segment loop (which loops *one* item via a `SEGMENT`
  seek); both are poll-based with a wakeful idle. An *instant* (flushing) switch
  that preempts the current item is also supported
  (`GaplessController::switch_now`, the `instant-uri` analog): `GaplessSrc` races
  the item's `run` against `wait_instant` with `select2`, so a `switch_now` drops
  the run future (cancelling the inner source mid-stream), pushes a `Flush`, and
  resets the timeline before playing the requested source. v1 concatenates
  same-codec items (a per-item caps refinement still flows via the inner source's
  `CapsChanged`). The `gapless_playbin` helper is the one-call builder over
  this: from a playlist of URIs it wraps the first source in a `GaplessSrc`,
  pre-enqueues the rest on a shared `GaplessController`, and auto-plugs one reused
  decode chain to the sink (via the factored-out `Registry::build_source_decodebin`),
  returning the graph + the controller for the app to drive. An A/V offset is a
  separate `AvOffset` transform
  (`avoffset`): a pass-through that shifts a branch's PTS/DTS by a signed `offset`
  ns (positive delays, negative advances, clamped at 0), the `av-offset` analog,
  placed on the audio (or video) branch of a multi-stream graph to re-align it.

- **`uriplaylistbin`** (`std`). `uriplaylistbin uris="<uri> <uri>" iterations=N`
  (or gst's `uris="<uri, uri>"`) plays a list of URIs one after the other, 0
  iterations repeating it for ever. The parser expands it into one
  `UriPlaylistSrc` with a pad per stream of the first item, each decoded once as a
  `uridecodebin` pad is. The source opens an item when its turn comes, through the
  same fan-out hooks as `uridecodebin`, and runs that item's byte source and
  demuxer itself, or both sources of an item whose audio is separate, as in an MPD or
  an HLS playlist with audio renditions (`m3092_playlist_separate_audio`). Only the
  item being played is open, however long the list is. A lone audio
  file has its framing element (`wavparse`, `mpegaudioparse`) in place of the
  demuxer. Every item starts, on all its pads, at the running time where the
  longest pad of the item before it ended. A segment with an edit list or a
  nonzero first timestamp is moved with its frames. Each pad needs a stream of the
  same kind in every later item, one of the same codec if there is one, and a stream
  the first item lacks is dropped. A pad is decoded by one `ItemDecoder`, which has
  the parser and decoder `decodebin` picks for the item's codec. At a change of codec
  it drains them and builds others that decode to the same raw format, with a
  `videoconvert` or `audioconvert` behind them when no decoder makes that format. So
  the elements after the pad see one format, whose size or sample rate can change with
  the item (`m3091_playlist_codecs`). Items are opened with the registry the line was
  parsed with. An item that does not open, or lacks a
  stream, ends the run with an error that includes its URI, after the items before
  it have played, as gst's does. `current-iteration` and `current-uri-index` are read
  with `GraphMutator::get_property` while the list plays. They are the item being read,
  which is ahead of the one on screen by the frames queued in between. As in gst,
  `current-iteration` stays 0 when `iterations` is 0.

- **Memory-feature-aware selection**. The `Caps` algebra encodes media
  type, format, and geometry but *not* the memory domain a producer emits, so a
  GPU-resident decoder (`NvDec` → NV12 in `MemoryDomain::Cuda`) is
  indistinguishable from a CPU one by caps alone. Rather than thread the domain
  through every `Caps` (446 construction sites, and it is orthogonal to the
  format algebra), it rides on the auto-plug metadata, as one field of a small
  `CapabilityDescriptor` (`ElementDesc::capabilities`): `output_memory`
  (`MemoryDomainKind`, the GStreamer `memory:CUDAMemory` caps-feature analog), an
  `Acceleration` (hardware vs software, independent of the domain: an ffmpeg
  VA-API decoder is hardware yet downloads to `System`), and a numeric `rank`.
  These are set per factory via `ElementFactory::produces(kind)` / `.hardware()` /
  `.rank(n)`, all defaulting to (software, `System`, 0).

  This is deliberately *not* GStreamer's flat global rank. A single integer can't
  express that the best element is context-dependent: a hardware decoder that
  keeps frames on the GPU beats a faster one that forces a PCIe download when the
  consumer is GPU-resident (g2g measured exactly this, the NVDEC-to-system-memory
  floor). So `CapabilityDescriptor::score(ctx)` ranks a candidate against a
  `SelectionContext { preferred_memory, prefer_hardware }`: a memory-domain match
  dominates, then a hardware preference, and `rank` is only the deterministic
  tiebreaker among otherwise-equal candidates (the explicit-override knob, the
  genuinely useful 20% of GStreamer's rank). `find_chain_with(.., ctx)` /
  `Registry::{autoplug,autoplug_names}_with(.., ctx)` score-order which candidate
  is *tried first*. The search is breadth-first, and a default `ctx` scores every
  candidate equally, so the visit order is registration order and a plain pipeline
  is unchanged (`NvDec` registered last never hijacks a CPU path).
  `find_chain_preferring` / `{autoplug,decodebin}_preferring(.., domain)` remain
  as the memory-only special case. Ranking matters *only* on the auto-plug path;
  an explicit typed graph names its element, so the descriptor never touches the
  core.

  When the input caps carry a fixed width and height, the chain is chosen by cost
  instead of length (M1718). Each descriptor has a `cost: FrameCost { fixed_us,
  per_megapixel_us }` (`ElementFactory::cost`), and the registry holds a
  `DomainTransferCost { from, to, per_megabyte_us }` per converter it prices
  (`Registry::register_transfer_cost`). A chain costs the sum of its elements'
  costs at the input's picture size, plus, when its last element's output domain
  is not `preferred_memory`, the transfer of one frame of that element's output
  format into it. The search still visits in score order, takes the first chain
  it finds, and then keeps searching to `max_depth` for a strictly cheaper one,
  pruning any path already as expensive as the best. A chain is priced only when
  one of its elements has a known cost and any transfer it needs is listed; an
  unpriced chain never replaces the first one, so an unmeasured element or an
  unpriced upload keeps the selection the score order gives. The first chain is
  final when it is unpriced or holds an element at the rank
  `G2G_PLUGIN_FEATURE_RANK`'s `max` sets, so a pin always wins over cost. An input
  whose size is not fixed takes the first chain, the shortest, exactly as without
  costs. The measured constants and the probes that report a size are in
  [decode.md](decode.md#decoder-cost-model).

  The preference is not the caller's to state: `Registry::decodebin` reads it off
  the graph it is splicing into (`Registry::derived_memory_preference`). The
  element behind the `to` pad already declares what memory it accepts
  (`input_domains`, the allocation cascade), so its most-preferred domain
  (GPU-resident before
  `System`, `DomainSet`'s order) becomes `preferred_memory`: a Cuda-only consumer
  gets `NvDec`, a `WgpuTexture` one gets `vulkanvideodec`, and a consumer that
  declares nothing (`DomainSet::ALL`, the default) derives `System`, leaving an
  ordinary graph's selection alone. Only the *immediate* consumer is consulted:
  `ALL` means "imposes no requirement", not "passes any domain through", and a CPU
  element never declares, so looking past one would hand it a GPU frame.
  `decodebin_preferring(.., domain)` overrides the derivation, and the resulting
  domain gap (an explicit `System` decode into a Cuda consumer) is closed by the
  converter auto-plug as usual.

  A `gst-launch` line reaches the same preference one step earlier, where the
  consumer is still only a name: the text parser expands `decodebin` /
  `uridecodebin` / `playbin` before any element exists, so it reads the element
  named right after the macro (or `playbin`'s own `video-sink=`) through
  `Registry::declared_memory_preference`, which default-constructs that name and
  asks it. Constructing to ask beats a factory-level copy of the same fact, which
  could drift from `input_domains`; a launch constructor takes no arguments and
  opens nothing (a sink reaches its device in `configure_pipeline`), so the
  throwaway instance costs an allocation. The rule is otherwise identical,
  immediate consumer only and `ALL` deriving `System`, so
  `... ! decodebin ! wgpusink` decodes on the GPU and
  `... ! decodebin ! filesink` still decodes on the CPU.

  The same consumer picks the decoder's output format (M1256). `expand_decodebin`
  builds that element with its line properties and searches again for a chain
  whose raw output the element's `caps_constraint_as_transform` accepts, so
  `decodebin ! video/x-raw,format=I420` builds `ffmpegdec` for I420 rather than
  the NV12 its template lists first. The second search is used only when it plugs
  the same elements as the plain search to raw: the consumer chooses caps, never
  elements, so it cannot route a demux's default video port to an audio decoder
  or replace a pinned decoder. Otherwise the plain chain is built and a mismatch
  fails at negotiation.

  Pad templates and memory domains say nothing about whether the hardware behind
  a decoder will accept a particular bitstream, and a driver that refuses one only
  says so once frames flow. Re-plugging around it takes three pieces (M1023): the
  runner posts `BusMessage::ElementError`, naming the element instance that failed
  (`G2gError` carries no identity, and the runner previously only logged the
  name); `Registry::factory_of_instance` maps that instance back to the factory
  that built it, constructing only the factories the auto-plug search can choose;
  and `parse_launch_avoiding(registry, line, avoided)` parses the
  same line with those factories barred from the search, so the next candidate is
  chosen. Barring every candidate fails the parse rather than substituting
  something, which is what lets a caller retry in a loop and terminate. Only the
  auto-plug search is bounded: an element the line names explicitly is still
  built, since the user asked for it by name.

  `G2G_PLUGIN_FEATURE_RANK` overrides ranks with the syntax of GStreamer's
  `GST_PLUGIN_FEATURE_RANK` (M1255): comma-separated `factory:rank` entries, where
  rank is an `i16`, `max`, or `none` to remove the factory. GStreamer's named
  ranks such as `primary` are not accepted. `default_registry` applies it last
  and panics on a bad entry or an unknown factory, so a pin to a decoder the build
  lacks cannot quietly test another one. `max` is `i16::MAX`, which outweighs the
  memory-domain and hardware terms of `score`. An overridden factory counts as
  asked for by name: `fallback_factory` does not replace it, and a pinned decoder
  whose output the next element rejects fails at negotiation.

  The policy sits with the caller, because only it knows whether restarting is
  safe: g2g has no dynamic re-plugging, so trying the next decoder means running
  the pipeline again, which is invisible only if the first attempt presented
  nothing. `g2g-launch` retries while `PipelineProgress::position()` is still
  `None` (no buffer has reached a sink) and `has_live_source` is false (a live
  source would be reopened, losing what was in flight), looping until a run
  succeeds or no candidate is left, and naming on stderr what it dropped and why.
  `fallback_factory` is the decision: it maps the failing instance to its factory
  and returns `None` when the line named that element itself, when it has already
  been barred, or when no factory owns it.

  The inline `decodebin` *instantiates* its chain from the search result instead
  of naming the factories (M1024), as `uridecodebin` always did. The caps the
  search chose a decoder to produce reach the element only through the factory
  that takes them, and a parameterless launch factory builds the decoder's
  default format again: that is how a chain reached a strict-NV12 sink with a
  decoder left on I420. The search target stays the plain shape (raw video or raw
  audio), since once the chosen caps arrive the solver re-fixates among the
  decoder's advertised formats, and a line that genuinely needs a converter fails
  as before rather than finding nothing.

## Current limits

The solver is **arc consistency** (constraint propagation over per-link caps),
not a complete CSP search. That bounds exactly where it is complete and where it
is not:

- **Linear chains are complete.** A linear pipeline is a tree of binary
  (adjacent-link) constraints, and arc consistency is complete for
  tree-structured binary CSPs: if a satisfying assignment exists it is found.
  With `DerivedCoupled`'s field-level coupling, a downstream pin on a
  passthrough field couples back through any number of passthrough transforms
  (`videoscale ! videoconvert ! caps`, and deeper). This family is closed.

- **Backward coupling through a format-changing (`DerivedOutput`) transform is
  partial, over its *invertible* fields.** A `DerivedOutput` is opaque, but its
  invertible fields are recovered by probing (`discover_passthrough`): a
  downstream pin on a passthrough field couples back through a decoder / rescaler,
  in both the full-chain solve and the mid-stream snapshot. A field
  the transform genuinely *re-derives* (a scaler's geometry) still cannot be
  inverted: a downstream pin on it does not narrow the input, and the snapshot
  leaves the upstream unconstrained on it (so a re-deriving transform mid-stream
  picks freely and the pin is enforced loud downstream if violated). This is the
  arc-consistency boundary, not a missing feature: a partial inverse over the
  invertible fields is exactly what is modelled.

- **Non-tree topologies: arc consistency plus a backtracking fixation.** Arc
  consistency is incomplete on cyclic constraint graphs, so for a true *diamond*
  (a tee whose branches diverge through format-changing transforms and re-converge
  at a fan-in) the per-link sweep can leave each edge with a locally-valid domain
  whose *greedy* per-edge fixation picks a jointly-impossible combination (two
  branches mapping the shared tee value to outputs whose alternative orders
  disagree). `solve_graph` therefore fixates by **backtracking search** over the
  arc-consistency-narrowed domains, not greedily: it assigns one fixated `Caps`
  per edge in id order, trying each edge's greedy choice first and pruning the
  moment a fully-assigned node violates its relation (a tee's branches must all
  carry its input; a transform's `(in, out)` must be a real `Mapping` pair /
  `Identity` equality / `f(in)` image). A chain or an independent fan-out has
  single-candidate domains and so fixates byte-for-byte as the greedy code did;
  only a genuinely coupled diamond explores alternatives, and one with no
  jointly-valid assignment fails loud (`NoConsistentFixation`). Diamonds are now
  solved, not a caveat. (A muxer that itself *couples* its input pads, beyond the
  per-pad accept sets the constraint vocabulary expresses today, would be the next
  step up; the search already has the shape to enforce it once such a constraint
  exists.)

- **Cross-field validity within one element is not modelled.** Constraints
  *among an element's own caps fields* (a 4:2:0 path requiring even dimensions,
  chroma siting) are non-binary and are deliberately kept out of the declarative
  constraint: caps fields stay independent within an alternative, and an element
  enumerates valid combinations as separate `CapsSet` alternatives instead. The
  hard cases were judged not worth a declarative encoding.

- **Allocation is a separate cascade.** Buffer-pool / stride / alignment
  negotiation (the allocation cascade) runs after caps fixation, not
  folded into the caps CSP. A downstream allocator whose layout requirement
  should feed back into the *caps* choice is not expressed; this is the most
  likely future pressure point as real GPU/hardware allocators land.

The fixation step is now a bounded backtracking search (above), so a diamond is
solved rather than greedily mis-fixated. Full *path consistency* during the
narrowing sweep (versus arc consistency plus search at fixation) is still not
implemented, but the search closes the practical gap: every shape that arises is
either complete or fails loud, and a coupled diamond with a satisfying assignment
now finds it instead of mis-fixating.
