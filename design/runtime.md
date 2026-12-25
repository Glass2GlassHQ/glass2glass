# Runtime: dynamic graphs, lifecycle and observability

Changing a graph while it runs, the state machine and seek model, and the bus and
logging channels an application watches. Part of the design in
[README.md](README.md).

## Two graph APIs

g2g exposes two graph APIs sharing the same element traits, the same negotiation
lifecycle, the same `PipelinePacket` variants, and the same runner primitives.
Only graph construction and slot mutation differ.

The static typed graph is a compile-time topology via tuple types, with no `dyn`
and zero cost, right for embedded, RTOS and static cloud pipelines. The
type-erased dynamic graph holds boxed elements (`Box<dyn DynAsyncElement>`) in
`ElementSlot`s, swappable at runtime, right for cloud
ingestion, desktop applications, and anything that needs runtime topology
evolution.

### ElementSlot

The dynamic graph holds elements in `arc_swap::ArcSwap<Box<dyn DynAsyncElement>>`
cells:

```rust
let new_element = SomeTransform::new();
new_element.configure_pipeline(&caps)?;
slot.handle.store(Arc::new(Box::new(new_element)));
```

Frames mid-`process()` against the old element complete naturally, and the next
push observes the new element. The cost is one atomic store plus the new
element's `configure_pipeline()` work, with no drain and no pipeline stall.

This is the primary response to a Phase 3 `ReFixate` or a mid-stream
`Reconfigure` signal: replace the affected slot's contents rather than rebuild
the graph. The swap is validated live under load, with an `ElementSlot` sitting
as a transform in `source -> slot -> sink` driven by `run_graph` and a
`SwapHandle::swap` mid-stream rerouting the remaining frames to the replacement
while every frame still reaches the sink.

### Router, Gate and Merger

A `Router` is a 1-to-N transform that reads an atomic discriminator per frame and
pushes the frame to exactly one of its outputs. A `Gate` is a 1-to-1 transform
that reads an atomic boolean and either forwards or discards each frame. A
`Merger` is an N-to-1 transform that reads from one of its inputs, switching on a
discriminator. Together they cover branch enable and disable and A/B switching.

### Runtime request pads

The request-pad analog is a pair of handles over a running graph.
`DynamicFanoutHandle::add_branch` attaches an output branch mid-run, round-robin
or broadcast under `FanOutMode`, where broadcast duplicates via `Frame::share`
and replays the caps, segment and tags in force to the late branch. `DynamicFaninHandle::add_input`
attaches a source as a new input of a running aggregator or muxer.

An input add is a negotiation, not a grant. The runner reserves the pad,
validates the source's caps against the pad constraint, then asks the element via
`MultiInputElement::accepts_runtime_input`, its veto for what pad count and caps
cannot express: no spare pad of that media kind, or a container that cannot carry
a second track. The caller holds a `PendingInput` whose `accepted()` resolves to
the verdict, and a refused input fails alone (`InputRefused`, logged under the
`fanin` category) while the run continues on the inputs it has.

## Mid-Playing splice: GraphMutator

`ElementSlot` swaps what sits in a position. `GraphMutator` changes the positions
themselves: it splices a transform onto a live edge of a running `run_graph` or
`run_graph_threaded` graph, lifts one back off, and swaps the source or the sink
on either end of it, while frames keep flowing. It also grows a tee by a branch and
a muxer by an input. `RunBuilder::run_mutable` and `run_threaded_mutable` hand the
caller the handle beside the run future, the way `run_source_router_dynamic` does.

`RunBuilder` is the one entry point for a run, whatever it carries: a bus, a state
controller, progress, a copy budget, an observer, a flight recorder, a visit
recorder, a tick timer and the mutator, in any combination. `RunBuilder::new(graph, &clock, capacity)`
takes the required parts and each `with_*` adds one. The `run_graph_*` functions
remain as shorthands for the single-feature cases.

The mechanism is a retargetable producing endpoint per edge. The arm pushing into
an edge does so through a `SenderSink` whose `LinkSender` the mutator can take
away and replace, so the producer is what moves rather than the consumer, and a
consumer never learns that its upstream changed. Between packets the producer
checks one relaxed atomic, and while a mutation is in flight it parks there,
holding the packet it has not sent, and resumes on whichever link the mutator
staged.

Resuming and parking again are separate steps, and a resume clears only the park
request it answers: on the thread-per-arm runner the next operation can ask for a
park while the producer is still on its way back from the last resume, and that
request has to survive, or it would wait on a park that already happened. The
endpoint also carries the edge's sticky caps, updated as each `CapsChanged`
crosses it, because a mid-stream re-solve moves the shape away from the negotiated
solution and a splice has to be configured against what is flowing now.

It carries the segment and the tags in force as well. An element that joins the
stream, spliced in, in place of a sink or on a new branch, gets both ahead of its
first frame, as gst sends a pad's sticky events to the element linked to it. A
spliced element passes them on, and its endpoint drops them there, because the
consumer has them already and a second `Segment` ends an encoder's timeline. A
remove sends the consumer whatever the lifted element had changed.

### Insert needs no drain

The new element's arm is given the producer's original sender as its output, and
the producer is retargeted to a fresh channel feeding the new element's input.
Packets already queued on the original channel therefore stay ahead of everything
the new element emits, in the same FIFO, so ordering is preserved without draining
anything.

Negotiation happens before the producer is touched: the element must accept the
edge's current caps through `intercept_caps` and `configure_pipeline`, and if what
it emits differs, that shape must be in the downstream feasibility set the run
computed at startup. A refusal leaves the graph untouched. When it does change the
caps, the mutator queues the `CapsChanged` on the original channel while the
producer is still parked, behind the packets already in flight and ahead of the new
element's first frame, which is exactly where the existing mid-stream re-solve
expects it.

Consent is required, not merely checked. A caps change with no feasibility set to
check it against is refused (`DownstreamRefused`), never waved through: an element
that turns one down mid-stream fails the whole run, so an unverifiable change is a
worse outcome than a refused operation. That covers the chains the startup backward
sweep cannot express, and the edge above a spliced element, which carries exactly
one known-good shape, the caps that element accepted and was configured for,
because nothing solved what else it would take. A further splice there must
therefore be caps-preserving.

### Remove drains, then flushes

Parking the producer and dropping the link it gave up closes the removed element's
input, so its arm consumes what is queued, forwards the results and ends, leaving
its output link on its own endpoint as it goes. Only then does the producer take
that link over, so every frame that was queued at the removed element passes
through it before the first bypassed frame arrives. The element itself is handed
back to the caller. A caps-changing element's consumer is about to start receiving
the producer's caps instead, so it must accept them, the same feasibility test and
refused otherwise, and is told with a `CapsChanged` ahead of the first frame.

The frames a removed element holds internally come out too, so a reordering
position is as removable as a stateless one. The mutator raises a drain flag on the
element's own endpoint before it closes the input, and when the arm reaches the end
of that input it hands the element an `Eos`, the one signal every g2g element
treats as release what you are holding, where `Flush` means discard. The frames
that produces enter the same downstream link, still ahead of the first bypassed
frame.

The marker itself stops at the element's sink adapter, which swallows an `Eos` for
the length of the flush: the consumer's run continues, and an end of stream
crossing here would end it. The adapter tests one bool before matching on the
packet, so an ordinary push pays a single short-circuiting branch for it. A real
`Eos` arriving from upstream mid-remove takes the arm's normal end-of-stream path
instead, unstripped, and propagates as it should, and the arm skips its post-`Eos`
wait on the allocation coordinator in that case, since the parked producer means no
other arm can end and the wait would never return.

### Replacing the two ends

A splice needs an edge on both sides of it, and the source and sink ends have only
one side each, so they are not splice positions. The element sitting on one is
still swappable.

`replace_sink` negotiates the new sink against the caps flowing on the edge, its
own sink constraint saying what shape it reads them as the way a mid-stream
re-solve does, parks the producer above it, and queues an `Eos` on the link it
takes from that producer. The old sink therefore renders everything still queued
for it and finalizes on its normal end-of-stream path, which is what a sink writing
a container needs before it is handed back. Only once its element has come back
does the replacement's arm start, on a fresh link the producer is then resumed
onto. The two never render the same stretch of stream, and the stall in between is
bounded by what was queued, exactly as for a remove.

`replace_source` is the transpose, with the node being replaced as the edge's
producer. The replacement is asked first for the shape already on the wire, which
needs no consent from anyone, and a source that cannot produce it picks one out of
the downstream feasibility set instead, and is refused (`DownstreamRefused`) when
that intersection is empty or there is no set, under the same consent rule a splice
follows. The old source is parked, its link taken, and then retired: a retired
endpoint resumes its producer onto the dead link it parked with, so the source's
next push fails and it leaves by the same path it takes when its consumer goes
away. Its arm reports no frames rather than that failure, since the swap is not a
run failure. What the old source had already queued stays on the link, which the
replacement inherits, and the one packet it was holding un-pushed is lost. Both
operations name the replacement afresh as `<category>N` and the name the old
element had is never handed out again.

A replacement source stamps from its own zero, and running time may not go
backwards, so the endpoint follows the timeline as well as the caps: the segment in
force and the last `DataFrame` PTS, with its duration, that crossed, updated per
push while a run is mutable and not at all otherwise. On the swap the mutator maps
that PTS through that segment and opens the replacement's stream with a segment
based at the result, so running time continues across the join while each source
keeps its own timestamps. An edge nothing has crossed yet continues from the base
of the segment in force. A caps change is announced ahead of that segment, where a
splice announces its own.

A replacement takes no part in the clock election or the latency fold, both settled
at startup: `provide_clock` is ignored and a slower replacement does not re-fold
the reported latency. It does receive what the election produced, so a replacement
sink is handed the same latency-folded `ClockSync` the startup sweep gave every
negotiated sink and paces presentation like the sink it took over from. A
replacement sink starts directly in the playing state, since there is no preroll for
it to take and no state transition to gate on. Neither takes part in the allocation
cascade, as a spliced element does not, and neither counts into `RunStats`, an arm
added mid-run landing past the per-arm bookkeeping. A wedged old sink, or a producer
that never reaches a packet boundary, defers the operation the way every other one is
deferred, and an end whose stream already carried its terminal `Eos` is
`GraphEnded`.

### Scope and addressing

The mutable position is a transform on a 1:1 edge carrying one stream. The
producing end is a source, a transform, or one output of a tee or demux, and the
consuming end is a transform, a sink, one input pad of a muxer or terminal fan-in,
or the single input of a tee or demux, where the splice feeds every branch at once
through the existing sticky-caps broadcast. `insert_after` on a fan-out node is
refused with `MutationError::NotMutable`, since which branch is ambiguous, as is a
source's upstream side or a sink's downstream side. Those two ends take
`replace_source` and `replace_sink` instead, and a terminal fan-in is neither, its
element not being the runner's to hand back.

Every node of a run carries an instance name, a plain broadcast tee included
(`tee0`, the same `<category>N` convention), which is what makes the edge above it
addressable and what labels it in topology dumps. Auto-generated names count past
every explicit `name=` in the graph, so one can never shadow a user's.

A removed or replaced element's node and edges leave the mutator's tables, and the
next element added takes their slots, as the next spliced arm takes a finished one's
slot in the run's arm set. A run mutated without end therefore keeps a flat heap
(`m1965_mutation_memory`). A name leaves with its node but is never handed out
again: the `<category>N` counter moves past it.

A refused remove leaves nothing behind. The drain flag and the output-link claim
are raised only once the producer's link is in hand: holding that link keeps the
element's input open, so its arm cannot yet have read either flag, and every
refusal before that point exits with the graph untouched. Raised earlier, a refusal
left an arm that swallowed its own end of stream and a claimed link holding the
consumer's channel open forever. The runner's own per-branch `Eos` behind a fan-out
element checks the port's terminal flag first, so an element that forwards `Eos`
itself does not put a second terminal behind it.

A structural edge needs no new gate. A tee, a demux and a muxer's producer all push
through the same `SenderSink`, so giving those edges an endpoint is all it takes,
and what changes is the addressing. The mutator's model is therefore a list of
edges rather than a property of each node, because neither end of an edge is unique
in general: a tee produces several and a muxer consumes several. An operation names
the end that is unique. `insert_after` takes the one edge below a node, which
addresses a producer feeding a muxer pad, and `insert_before` takes the one edge
above a node, which addresses a tee or demux branch by its consumer. A node with
several edges on the side asked for is `NotMutable` there and is addressed from the
other side. An element spliced onto a tee branch also inherits that branch's
reaction to an unsolvable mid-stream caps change, where a branch under
`AllowBranchDrop` drops rather than failing the run.

Every operation completes at the producer's next packet boundary, so a producer
that has gone quiet defers it, unless the handle carries a timeout.

### Chains, branches and inputs

`insert_chain_after` and `insert_chain_before` splice several elements in stream
order as one operation. The producer parks once, each element is negotiated against
what the one before it emits, and only the last one's output has to be accepted
below. Either every element goes in or none does, and the call returns the names in
order. `insert_after` and `insert_before` are the one-element case.

`add_branch` is the request-pad analog on a named tee. The branch is a list of
elements whose last one is the sink. It is negotiated against the caps the tee
broadcasts before the tee is touched, and the tee starts sending to it between two
packets. `remove_branch` names the branch by its sink. The tee stops feeding it at
its next packet boundary, what was queued drains through every element, and the
sink takes an end of stream so it finalizes before the elements come back. A new
branch sink starts playing and receives the elected clock, and like a replacement
sink it takes no part in the clock election, the latency fold or the allocation
cascade.

`add_input` attaches a source to the next free declared pad of a named muxer. The
muxer's arm negotiates the pad between two packets: the source's produce set against
the pad's constraint, then `accepts_runtime_input`, whose refusal comes back as
`Refused`. A muxer with every declared pad in use is `NoFreePad`. A launch line
builds a muxer with one pad per linked input, so only a muxer that declares a fixed
pad count, such as `cccombiner` fed only video, has a free pad there.

### Converters

A handle built `with_converters` splices converters behind an element whose output
the chain below would refuse, instead of refusing the operation. The handle holds a
`ConverterFactory`: given the caps the element produces and the set the edge
accepts, it returns the chain between them, or `None`. The element and its
converters go in as one splice. `Registry::converters` builds a factory from a
registry's autoplug search, at most `CONVERTER_MAX_DEPTH` (4) elements deep.
`g2g_plugins::registry::converters()` is that factory over `videoconvert` and
`audioconvert` alone, since the default registry's autoplug factories are parsers,
demuxers and decoders. `videoscale` is left out because it cannot be built from
search caps whose geometry is open.

A spliced element's output is worked out from its `caps_constraint_as_transform`
through `resolve_forward_output`, the same resolve a mid-stream re-solve uses, and
from `intercept_caps` only when the constraint gives no answer. A converter's
`intercept_caps` checks only its input, so without the constraint a spliced
`videoconvert format=I420` would claim to pass its input through.

### Timeouts

A handle built `with_timeout` gives up after that long waiting for a producer to
reach a packet boundary and answers `TimedOut` with the graph untouched. The bounded
wait is the one before anything moves. Once an old element is being ended the
operation completes regardless, since that step cannot be undone. A timed property
set whose arm has not taken it yet is withdrawn from the mailbox, so it is never
applied after the caller was told it failed. The deadline sleeps on the run's tick
timer, `with_ticker` or the clock's own `as_ticker`, and a run with neither answers
`NoTimer`.

The language bindings and the MCP server hand out `mutator_with_defaults` from
`g2g_plugins::registry`: a 5 s timeout and `converters()`. Their runs are on
`WallClock`, which is its own ticker. A pipeline a host registers with the MCP
server keeps the host's handle unchanged, since its run may have no timer.

### Reporting and sequence numbers

A run with a bus posts `BusMessage::GraphMutated` once per operation, property reads
excluded: the kind, the node it addressed, and the names it created or why it was
refused. The caller gets the same answer back, so the message is for whoever else
watches the topology.

A frame's sequence number keeps rising at the consumer across a splice. Each
endpoint records the last sequence it passed on. After a takeover, the endpoint
shifts the new producer's numbers only when they would otherwise repeat or go back,
so a replacement source that numbers from its own large base passes through as it
is.

### Setting a property while it runs

`set_property` and `get_property` name a node and a property, and the element's own
`set_property` / `get_property` runs inside the arm that owns that element, at that
arm's next packet boundary. The element is therefore only ever touched from the task
driving it, and a value takes effect between two packets rather than inside one. The
queue is one mailbox per node, an atomic flag over a small list, so an arm with
nothing waiting pays one acquire load per packet and allocates nothing.

A transform, a sink, a fan-in or a demuxer position carries a mailbox: those are the
arms that hand an element one packet at a time. A tee carries no element, so it is
`NotMutable`. A property a demuxer reads only once, such as the track it picks, is
refused with `PropError::NotWhileRunning` after that. A
spliced element and a replacement sink get one of their own, so they are as settable
as a negotiated element. A value the element refuses comes back as
`PropertyRejected` carrying the element's own `PropError`, which is also how an
unknown property name is reported. A get of a name the element does not carry is
`Ok(None)`, again the element's answer rather than the mutator's. An arm that ended
before it reached a boundary is `GraphEnded`.

A source's `run` future borrows the source until the end of the stream, so its arm
cannot call `set_property` on it. `SourceLoop::running_properties` instead returns
the properties that can still change, as an `Arc<dyn RunningProperties>` whose state
the running source also reads. The mutator sets a value through it at once, and the
source applies it when it next reads the state: `dashsrc visible-region` picks the
tiles of the next segment. Any other property the source declares is
`NotWhileRunning`. A source that returns no handle is `NotMutable`, and one that has
ended is `GraphEnded`.

## GStreamer dynamic-feature mapping

g2g's dynamic surface is intended to be a superset of GStreamer's dynamic
capabilities, achieved through a different set of primitives.

| GStreamer feature | g2g mechanism |
| :--- | :--- |
| Element hot-swap | `ElementSlot::swap` (ArcSwap) |
| Element or chain insertion / removal | `GraphMutator::insert_chain_after` / `remove` |
| Tee request pad | `GraphMutator::add_branch` / `remove_branch` |
| Muxer request pad | `GraphMutator::add_input` |
| Branch enable / disable, A/B switching | `Router` + `Gate` |
| Bin nesting | `Graph::merge` with ghost pads, flattened when built |
| Mid-stream caps change | `PipelinePacket::CapsChanged` + runner cascade |
| Allocation pressure backtrack | Phase 3 `ConfigureOutcome::ReFixate` |
| Demuxer dynamic-pad (bounded N) | Pre-allocated dark slots, populated on discovery |
| Live source push from app code | Direct `LinkSender::send` from external task |
| Multi-pipeline isolation | One pipeline per task tree; no shared mutable state |
| Async messages (bus) | Pipeline-level mpmc message channel |
| Latency aggregation query | Upstream-traveling query primitive |
| Allocation query | Downstream-proposed allocator handoff |
| Probes (`pad_block`, `pad_idle`) | `LinkInterceptor` trait registered on a slot |
| Seek with FLUSH | `PipelinePacket::Flush` + runner drain handling |
| Live clock distribution | `AsyncClock` provider election |
| EOS aggregation across N inputs | Fan-in / muxer |

### Differences forced by Rust ownership

GStreamer relies on parent-child reference cycles via GObject reference counting
plus signal callbacks. Rust's strict ownership does not allow that shape.
Equivalent functionality lives in message channels instead of direct
back-references: a child element that needs to notify its parent posts a bus
message and the parent reads it. That is functionally identical, structurally
cleaner, and has no `unref` ordering hazards.

Similarly, GStreamer's `gst_pad_link()` performs runtime pointer manipulation,
while the g2g equivalent, moving the receive end of a channel, requires explicit
ownership transfer under a brief gate hold. Same outcome, more honest about what
is happening.

Some things fall out for free. There is no silent caps mismatch at runtime,
because the typed `Caps` enum is exhaustive and `match` is checked at compile
time, where GStreamer's string-keyed caps regularly fail at runtime with
`not-negotiated`. Shutdown is deterministic, since Rust drop order is a
topological walk and no leaked refs hold pipelines alive forever. There is no GIL
and no global state, so independent pipelines spawn on the same async runtime with
zero coordination cost. And memory safety survives a hot-swap, since ArcSwap
guarantees no use-after-free when an element is replaced while a frame is in
flight, where GStreamer's `pad_block` and `pad_unlink` choreography is famously
bug-prone.

### The single architectural trade-off

Pre-allocated dark slots handle the common dynamic-pad case, a demuxer with at
most N tracks. If an application genuinely needs a runtime-growable pad count
without an upper bound, such as a session router that accepts new RTP streams
indefinitely, the dynamic layer uses a `Slab<Slot>` instead of a fixed array, and
per-push slot lookup becomes one extra indirection. Since this only matters inside
the already-type-erased dynamic layer, the cost is in the noise.

The bounded-N realization is `StreamDemux` (`g2g-plugins`), a `MultiOutputElement`
with N typed output ports, driven by `run_source_fanout`. Each port carries its own
declared caps and is fed by a caller-supplied classifier (`Fn(&Frame) -> usize`),
and the first frame routed to a port emits that port's `CapsChanged` so the branch
retypes from the demuxer's byte-stream input caps to the elementary stream's, the
same announce a single-output demuxer does. The N branch links the runner
pre-allocates are the dark slots: a port no stream ever routes to simply stays
silent and takes the merged EOS at end. This is the multi-output demuxer, one
element with several typed downstream branches, where the other fan-out elements,
`Router` and `Gate`, only broadcast or A-B-switch a single caps. Container parsers,
MPEG-TS multi-PID, wire onto it by keying the classifier on parsed stream identity.

The demux is also a first-class DAG node, the symmetric counterpart to the muxer
fan-in. Rather than a new `NodeKind`, a demux reuses `NodeKind::Tee(n)` for the
structural and solver view, since it negotiates exactly like a tee at startup per
the dark-slot retyping above, and carries a `GraphNodeRef::Demux` payload that the
runner dispatches to `demux_arm`, the transpose of `muxer_arm`, instead of the
broadcast `tee_arm`. So the solver is unchanged and only the runtime behaviour
differs. `Graph::add_demux` builds the node and `DynMultiOutputElement` is the
dyn-safe mirror of `MultiOutputElement`. In `gst-launch`, a name registered via
`register_demux` with several outputs builds a demux
(`src ! d.  d. ! ...  d. ! ...  <demux> name=d`) instead of erroring
`FanOutWithoutTee`, the transpose of the muxer's link-degree rule. There is no
content-agnostic default demux in the registry, because routing is inherently
stream-specific as the muxer side ships specific muxers, so `register_demux` is the
surface.

### Batch frames: `streammux` and `streamdemux`

A batch carries N video frames as one packet, so one inference element can see
several streams at once. The model is gst-plugins-rs's `analyticscombiner` and
`analyticssplitter`. The link caps are `Caps::Batch { streams }`, one entry per
mux input in input order, printed as
`multistream/x-analytics-batch,streams=<"video/x-raw,...","video/x-raw,...">`. The
printed stream caps carry only fixed fields, as every printed caps does, so a ranged
stream does not survive the round trip through text. The carrier frame's own buffer
is empty. Its `BatchMeta` lists each contributing stream as a `BatchStream` with the
mux input `index`, the stream `caps` and the `frame`. No pixels are copied.

`streammux` is `BatchMux` in Rust, a `MultiInputElement` built with the input count
from link degree. It takes raw video in system memory, any format and geometry per
input. Frames queue in an `InputAggregator`, and every complete round, one frame from
each input still running, becomes one batch. An ended input drops out once its queue
drains. There is no timeout, so a late input holds the batch back. The batch takes
input 0's timing when input 0 contributes, else the earliest contributing frame's.
Input 0's segments go out ahead of the batch with the first frame under them. Each frame
keeps the caps it came under, and the `CapsChanged` of the merged stream goes out ahead of
the first batch with new ones, so a round still waiting for its last frame is labelled with
its old caps. `design/caps.md` describes how the inputs flush together.

`streamdemux` is `BatchDemux` in Rust, a `MultiOutputElement`. The launch names
differ from the Rust names because `StreamDemux` is already the content-routing demux.
It takes each frame out of the meta and pushes it to the port of its mux input. A
stream missing from a batch pushes nothing, and a frame some earlier consumer already
took fails with `G2gError::BatchFrameTaken`. Its port count must equal the stream
count, else configure fails with `G2gError::PortCountMismatch`. A registered demux's
branches are wired in link order and a `d.src_N` suffix does not pick the port, so
`d.src_0`, `d.src_1` have to be written in that order.

The startup solve runs before any element is configured, so neither element could
state its caps there. `MultiInputElement::output_batches_inputs` and
`MultiOutputElement::ports_unbatch` give the solver two node shapes instead,
`NodeConstraint::BatchMuxer` and `NodeConstraint::BatchDemux`. The mux output edge is
every batch of its input edges' alternatives, and each input edge narrows back to its
stream of the output. Each demux port edge is its stream of the input edge, and the
input narrows back to the batches whose streams the ports accept. So every branch
negotiates against its own stream, and a branch's demand reaches the source feeding
that stream. Past `MAX_BATCH_ALTERNATIVES` combinations the mux lists one batch
instead, each input's first alternative, which is the format and size its producer
prefers. A `videotestsrc` offers over a hundred, so two of them settle that way, and a
capsfilter on an input keeps the branch's choice. A demux whose input would exceed the
cap fails the solve with `NegotiationFailure::TooManyBatchAlternatives`.

A batch can be teed. `BatchMeta`'s copy-on-write clone shares each frame with
`Frame::share`, the duplication the tee uses. `streammux` makes each frame shareable
as it enters the batch, which moves owned and pooled bytes behind an `Arc` and copies
bytes lent through the C ABI once.

## Lifecycle: state machine, preroll and seek

The lifecycle spine sits on top of the DAG runner. It turns build, run to EOS and
drop into a controllable `NULL -> READY -> PAUSED -> PLAYING` machine that can
preroll, pause, scrub and resume.

`PipelineState` and `StateChangeReturn` are ungated core types. A
`StateController` (`runtime` feature) carries the target state and a sink-side flow
gate: below `PLAYING` a sink parks at the gate, stops draining its edge, and
backpressure stalls the DAG upstream, so the state machine reuses the existing
channel backpressure rather than a separate pause mechanism.

For preroll, a non-live `PAUSED` transition admits exactly one buffer per sink and
then holds. The runner calls `expect_prerolls(n)` and each sink's
`notify_prerolled` aggregates, so the async `PAUSED` completes with a single
`AsyncDone` once all sinks have prerolled. Live pipelines under `set_live(true)`
take the `NoPreroll` path, holding no frame. The lifecycle is opt-in via
`run_simple_pipeline_stateful` and `run_graph_stateful`, and the plain runners are
unchanged. `set_state(Null)` ends a running pipeline: each sink stops at its gate,
the arms upstream end on the closed links, and the run returns its stats without
posting `Eos`.

`waylandsink` validates the negotiated format and opens its window on the
first frame using the latest caps. An unconstrained window follows changes
to the video dimensions. User resizes and compositor sizing modes set the
window bounds, and the sink fits the picture inside them.

Window sinks (`waylandsink`, `glsink`, `cudaglsink`, `d3d11videosink`, `wgpusink`)
start their window worker without waiting for it. On a live path, frames that
arrive before the window is up are dropped, so the decoder keeps running and the
first frame shown is current. On any other path the first frame waits for the
window. A window that is not up within 5 s, or whose worker reports a failure,
fails the pipeline.

`wgpusink` starts creating its wgpu instance on a background thread at
`configure_pipeline`, and `g2g-desktop client` starts it before it connects, so
the instance (150 to 330 ms on the Fedora laptop) overlaps the connect and the
window worker only opens the device and surface.

A display sink whose window the user closes returns `WindowClosed` from `process`.
The runner then asks every source to end its stream: each source arm stops the
source's `run` and sends `Eos` itself, the sink drops frames until that `Eos`
reaches it, and the run drains and returns its stats. A live camera, which never
ends its stream by itself, ends this way too. Audio sinks (classification `Sink/Audio`) also
drop their queued frames at that point, so the sound stops with the window, while
file and network sinks drain. GStreamer's `waylandsink` posts an error instead.

A finished run gives back what it took. Parsing, running and dropping pipelines
two hundred times leaves the heap, the open file descriptors and the thread count
where they started, through both the cooperative and the thread-per-arm runner and
elements that open files and sockets (`m2036_teardown_leak`). A thread-per-arm
run's arm threads exit just after the run returns its stats.

### Seek, segment and running time

`g2g-core::segment` is a pure-core, ungated model. `Seek`, `SeekType` and
`SeekFlags` describe the request, and `Segment` carries the rate- and
direction-aware running-time, stream-time and base-time math, the `GstSegment`
equivalent, with `clip`, `for_flush_seek` which resets `base` so running time
restarts after a flush, and `accumulate_seek`, the non-flushing seek where `base`
advances to the running time playback has already reached so the running-time line
stays monotonic across the seek, the gapless, segment-seek and loop case.

`PipelinePacket::Segment` is the carrier: the runner emits an opening SEGMENT and
every element forwards it, with transforms and decoders forwarding and sinks
consuming, the same way `Flush` already flows.

A `SeekController` (`runtime`) is a cloneable handle the application holds. A
seek-aware source's run loop polls `take_seek()` between frames and, on a
flushing seek, emits `Flush`, repositions, emits the post-flush `Segment`, and
resumes, so a seek reaches the source GStreamer-style, upstream, without a
back-reference.

`seek()` returns a `SeekTicket` that resolves to `Served`, `Refused` with a
`SeekRefusal`, or `Superseded` when a later seek replaced it before the element
took it. The element answers inside `take_seek`, through the check it passes:
`Ok` serves every seek, and `flushing_only` refuses a non-flushing one, which
`FileSrc`, `DownloadBuffer`, `HlsSrc` and `DashSrc` pass.
A refused seek is logged and playback carries on, as a GStreamer seek returning
false does. An element that passes the seek on and learns its outcome later, as
`ipcpipelinesrc` does, takes it with `take_seek_deferred` and answers through the
`PendingSeekAnswer` it returns, the seek counting as requested until then. `wait_for_seek` parks an element until a seek or `shutdown` arrives,
and `eos_then_wait_for_seek` ends a source's stream and parks it when the run
takes seeks after the end. `Mp4Src` is the first real repositioning source, with a flushing
seek, keyframe `SNAP_BEFORE` and re-prepended parameter sets, and `SyncSink` maps
PTS to running time through the `Segment` and clips pre-target frames so an accurate
seek presents the exact requested frame. A non-flushing seek emits only the
accumulating `Segment`, with no `Flush`, so the source keeps producing on a
continuous running-time line. The byte-stream demuxers serve one through
`DemuxSeek` as gst's demuxers do in pull mode: they byte-seek their source without
forwarding its `Flush`, and the `Segment` at the target carries running time on from
the end of the last unit out (`demuxseek::segment_after_seek`, which `Mp4Src` shares). A
unit whose container has no duration lasts as long as the shortest step between two units
(`m3400_non_flushing_seek_base`).
A seek's rate goes into the `Segment` at the target. Sinks schedule by it, and audio needs
a `scaletempo` behind its decoder to keep up (`m3060_demuxer_seek_rate`). A reverse seek
plays forward at the normal rate with a warning.
A seek's `Set` stop goes into the `Segment` at the target. A port ends at its first
unit with a decode time past the stop, so pictures shown before the stop go out with
the later ones they decode from. Once every port has ended, or one is 10 s past the
stop, the demuxer byte-seeks the source to its published length, so the source
flushes and sends `Eos` and the demuxer ends through its usual `Eos` path. A source
with no length reads on and the demuxer drops its units.
A SEGMENT seek's stop posts segment-done instead, and the demuxer waits at the top
of its next `process` for the app's loop seek, which holds the source behind its
input. A stop past the last unit posts segment-done at the source's `Eos`. A
transform or demux arm forwards no `Eos` whose `process` took a seek, since the
stream plays on from that seek. The byte-stream demuxers refuse an end-relative
edge with `SeekRefusal::UnknownDuration`, as `gst_segment_do_seek` refuses one
without a duration, and `Mp4DemuxN` counts it back from the parsed duration.

`HlsSrc` and `DashSrc` are time sources: a seek target is playlist time, or
presentation time across the Periods for DASH (a segment's time plus its Period's
`@start`), which the demuxer after them does not stamp. A DASH seek finds the
Period holding the target, then the segment. A TS segment's PTS carry the encoder's own start, 1.4 s for ffmpeg. So the
source sends its post-flush `Segment` with the first media it fetches after the
seek, once it has read the earliest PTS in it, with the same reader the demuxer uses
(`tsdemux::earliest_pts_ns`, `InitTimestamps::earliest_presentation_ns`). `start` is the
target moved onto those timestamps and `time` is the target itself, so the sink
clips the frames before the target and reports positions in playlist time. For fMP4 the
earliest time is the one any track presents after its edit list, on the timeline the tracks
share. `Mp4DemuxN` moves that `Segment` to each port by the media the track's edit list
skips, as it does with the segment of a seek it serves itself, and keeps its `time` and
`base`. `fmp4demux` leaves edit lists out of its timestamps and moves the `Segment` back to
media time (`m3392_adaptive_fmp4_segments`). gst's `hlsdemux2` and `dashdemux2` ignore the
edit lists. A
segment with no readable timestamp keeps the `Segment` on playlist time, with a
warning. At an HLS `#EXT-X-DISCONTINUITY` and a DASH Period boundary the source sends a `Segment` the same way, its
`base` the playlist time played since the first media out or the last seek, so
running time carries on over timestamps that jump. The source's `Segment` rides
the prebuffer window with the bytes it precedes. `tsdemux` keeps a `Segment` that
follows an upstream `Flush` or arrives once its stream is open, instead of opening
its own, while the runner's opening `Segment` it still replaces.
`attach_seek` skips a time source that feeds an element whose `seek_route` is
`Buffered`, since that element holds the whole stream and serves the seek. `qtdemux`
and `avidemux` seek only by byte-seeking a byte source, so behind `hlssrc` the seek goes to the
source. A pipeline
with several seekable elements, such as the separate audio and subtitle renditions of
an HLS playlist, each its own `HlsSrc`, seeks them all, as a gst pipeline seek reaches
every source. The first one answers the app's ticket, and each other element gets its
own controller that `SeekController::seek` passes every seek to, so each admits it by
its own rules and a pre-run seek reaches all of them before the first frame.

A seek on a live HLS or DASH stream has to land in the live window, gst
adaptivedemux's seek range (`adaptiveseek::LiveWindow`). For HLS the window runs
from the first listed segment to the end of the segment, or part, a fresh join
starts in. Playlist time 0 is the first segment of the first playlist loaded, and
each reload carries it over by media sequence. For DASH the window runs from now
less `timeShiftBufferDepth` to now less `maxSegmentDuration`, on presentation time
from `availabilityStartTime`, and a live MPD without one refuses every seek. A start
before the window moves onto it unless the seek is accurate, an `End` start counts
back from the window end, and a target still outside is refused with
`SeekRefusal::OutsideLiveWindow`, which `g2g-launch` reports before exiting.
Both sources also take a seek while a segment or an HLS part downloads, and while
they wait for the next playlist or MPD reload (`adaptiveseek::unless_seek`): a
served seek drops the download or the wait, and a refused one lets it finish, so
no segment is skipped or sent twice.

Reverse playback (`Seek::reverse`, `rate < 0`) needs no sink-specific code. The
source emits frames newest-PTS-first over `[start, stop]`, and `SyncSink` schedules
each by `Segment::to_running_time`, which measures reverse from `stop`, and clips
via `contains`, so descending PTS maps to ascending running time and presents in the
correct visual order, the `Segment` abstraction generalizing the sink to negative
rate transparently.

The producing half is GOP-batched, since a decoder only runs forward. On a
`rate < 0` seek `Mp4Src` walks the container's sync samples backward from the
segment `stop`, the `stss` index `parse_progressive` recovers or the `trun` keyframe
flags of a fragmented file, and emits one whole GOP at a time in decode order,
newest GOP first, including the samples above `stop` that later frames reference,
which the sink clips. `GopReverse` (`gopreverse`) closes the loop after the decoder:
it buffers a decoded GOP, detects its end by the PTS jumping backward into the next,
earlier GOP, and re-emits each batch in descending PTS, so the sink receives reverse
presentation order. A forward segment passes straight through it, so it can sit in
any graph that may seek backward.

Trick-mode KEY_UNIT frame selection, presenting only keyframes for a fast scrub,
works through `FrameTiming::keyframe`, a per-frame flag set by `h264parse` from
`annexb::au_is_keyframe` and by `mp4src` and `fmp4demux` from the container sync-sample
or `trun` keyframe flag. A `TRICKMODE` seek sets `Segment::key_units_only` in
`from_seek`, and `SyncSink` drops non-keyframe frames under such a segment before
scheduling them, counted by `trick_dropped()`.

### Segment playback and looping

`audiosegmentclip` and `videosegmentclip` apply the active `Segment` to raw
media. Audio trims whole interleaved sample frames at either edge. Video
shortens the presentation interval without touching the pixel buffer. A
missing video duration uses the negotiated frame period when available.
Both pass untimed buffers through and clear the active segment on a flush.
The source controls when playback ends, so a new segment can resume clipping
after buffers outside the previous window were dropped.

With the `metadata` feature, `timecodestamper` attaches `TimecodeMeta` to raw
video while retaining the input memory domain and timing. It stamps from a
frame counter, the active segment's running time, zero, or a counter anchored
to the last upstream timecode. `set` controls whether to keep or replace
upstream labels. `timeoverlay` can render the resulting label in buffer-time
mode.

Segment playback, the `GstSeekFlags::SEGMENT` analog, is consumed through the
`SeekController` rather than a new packet, because g2g has no `SEGMENT_DONE`
`PipelinePacket` and adding one would force a new control variant through every
element's exhaustive match. The controller carries it on the same app-to-source
channel a seek already uses.

A `SEGMENT`-flagged seek runs the source to `stop`. Instead of `Eos` the source
calls `notify_segment_done(stop)` and parks on `wait_event` for the app's next move. The
app observes `segment_done_count()` and `take_segment_done()` and re-arms a
non-flushing `SEGMENT` seek to loop, so `accumulate_seek` advances `base` by one
span per iteration, gapless with no `Flush` downstream, or calls `shutdown()` to end
the loop, at which point the idle source emits `Eos`.

The idle park is wakeful (`SeekController::wait_event`): the source awaits a future
that resolves when `seek` or `shutdown` wakes the registered waker, so a looping
source between loops costs nothing, no busy-poll, the poll-free analog of GStreamer
pausing the source task. `Mp4Src` is the first real source to loop on `SEGMENT`: it
clips playback to the segment `stop`, reports segment-done at the boundary, and
parks on `wait_event` for the app's loop seek, non-flushing and snapping to the
keyframe at or before the target so a decoder resumes cleanly, or for `shutdown`. It
honours non-flushing repositioning seeks, an accumulating `Segment` with no `Flush`,
as well as flushing ones.

An application seeks a pipeline built from a launch string through
`runtime::attach_seek(graph, seek)`. A source reports `seek_format()`, `Time` for
`Mp4Src` and `Bytes` for `FileSrc`. A transform or a multi-output demux reports
`seek_route()`: `Buffered` when it serves a time seek from the whole stream it holds,
`UpstreamBytes` when it byte-seeks the source that feeds it (the byte-stream
demuxers, and the audio parsers `flacparse`, `mpegaudioparse`, `aacparse`, `ac3parse`,
`ac4parse`, `dcaparse` and `wavpackparse`,
which rescan a bare file from its start and restart their sample count there), and
`ByteRelay` when it passes the byte stream on with a leading tag cut off (`id3demux`).
`attach_seek` looks through relays to the byte source, and the byte positions a demuxer
asks for and the stream length it reads are shifted by the bytes the relays dropped. The
MP3, AAC and AC-3 parsers also send the frames before the target that the decoder needs
first: one for the overlap with the previous frame, and for MP3 as many more as hold
the bit reservoir the frame may borrow from (511 bytes in MPEG-1, 255 in MPEG-2 and
2.5), counted from the sizes of the frames just read. An MP3 target counts from the
first sample the LAME gapless window keeps, as `ffmpeg -ss` does. `aacparse` refuses a
seek on a LOAS or raw AAC stream, which has no ADTS headers to count samples by. A `MultiOutputElement` reports the same, but the runner seeks no demux
node, so only `OnePortElement` reads it, for a demuxer run as its one-output
form. `attach_seek` finds the one node that can take the time seek, gives it a
controller with the seek already queued and a demuxer's byte source a second one,
so the seek lands before the first frame, and returns the seek's ticket. `attach_seek_controller` attaches the same
controllers with nothing queued, for a seek made while the pipeline runs, which
`g2g-launch --seek-at` issues once the sink reports a given position. After a seek every seekable source and
demuxer restarts at the keyframe at or before the target with a segment starting at
the target, so decoders drop the earlier frames and the first frame out is the first
one at or after the target, as `ffmpeg -ss` gives. Every seekable demuxer and source counts
the target from the stream's first timestamp, as ffmpeg's `-ss` counts from the start
time (gst counts from the first PCR in TS). `DemuxSeek` records the pts of the first
unit of any track, `flvdemux` lowers it to the earliest track's first pts as ffmpeg's FLV
start time is, while Matroska keeps the first unit since ffmpeg drops the AAC priming
from its start time there. A seek taken before that unit becomes a pts once it arrives. Until
the target, a Matroska unit of the selected track presenting earlier lowers that start, as gst
counts from an open GOP's leading B frames, and a seek to 0 opens the stream as playback does.
Any earlier MXF unit lowers it too, as ffmpeg counts from those B frames in an MXF cut at an open GOP. An
index lookup (Matroska `Cues`, the Ogg guess) waits for it and rescans from the file
start until then. `tsdemux` holds every PID's units while a seek waits for the stream
start, until each PMT stream has shown a stamped unit (or EOS, or 5 MB, ffmpeg's
probesize), and counts from the earliest of those first stamps, so a file whose audio
starts before its video seeks as ffmpeg does. `OggDemuxN` holds the units of its ports with
`OpeningUnits` for the same reason (`m3395_ogg_seek_origin`). `Mp4Src` counts from the earliest sample,
or from the edit-list start when that is later.
`Mp4Demux` counts a track from the later of the edit-list start and the first presented sample
when the edit list starts past the media start, since B frames can present before the
first decoded sample, and from the first decoded sample otherwise. Both MP4 elements take
the earliest of the file's audio and video tracks, linked or not, as ffmpeg's start time
does (`m3302_mp4_seek_origin`). A fragmented file whose tracks are in separate fragments
counts an unlinked track once its first fragment arrives. Positions use the same origin.

Every port of a demuxer opens with one segment, which starts at the earliest track. Without
a live source in the pipeline, `tsdemux`, `flvdemux`, `matroskademux`, `mpegpsdemux` and
`oggdemux` hold the first units until each linked audio and video track has sent a unit that
presents after its first one, or the units held span 700 ms of decode time, those of unlinked
tracks while no linked one has sent any, or the stream ends
(`OpeningUnits`, `m3303_segment_opens_at_the_earliest_start`). ffmpeg reads ahead the same
way to find its start time. gst's `tsdemux` opens at the first PCR instead, which plays
nothing for the time the muxer put between the PCR and the first frame, 0.7 s with ffmpeg's.
The runner reports a live source through `configure_liveness`, and behind one nothing is held:
the segment opens at the first unit. There, and past the 700 ms, a unit presenting before the
segment start or the stream start lowers both, as
does another FLV track's earlier first pts, and the demuxer sends the lowered segment again on every port that opened, as
`matroskademux` does. The frames that went out before play early by the difference. `tsdemux` compares by pts, so its opening at the first DTS stays.
`PsDemuxN` lowers its first-DTS base where gst's `mpegpsdemux` opens at the first SCR.
`Mp4DemuxN` lowers a port's start when a later fragment carries an earlier frame. A
seek's segment and the one kept across a source restart are never lowered. Every segment
a demuxer or `Mp4Src` sends has `time` set to its start minus the stream start, so the
sink arm's `Segment::to_stream_time` publishes a position that a seek takes back to the
same frame, as GStreamer's `matroskademux` does. `Segment::time` is signed, so a
`tsdemux` segment opening at the first DTS reads 0 at the first PTS. A target
inside the last unit of a track has no unit after it, so at the end of the stream
`DemuxSeek::admit_end` sends what the port kept when the unit's duration, or without one the
shortest distance between two units, reaches past the target. The sound from the target on
plays, and a last picture that starts before the target is dropped, as `ffmpeg -ss` does
(`m3308_seek_into_the_last_unit`). A seek
past the end gives no frames, which g2g-launch reports as an error.

### Seeks after the end of the stream

A run handed the controller (`RunBuilder::with_seek_controller`) takes a flushing seek
after the end of the stream and plays on from the target, as a GStreamer pipeline does
after EOS. Only such a run changes, and only when the pipeline holds no muxer, no
fan-in and no sink that finalizes its output at `Eos` (`finalizes_on_eos`: `hlssink`,
`splitmuxsink`). There the run ends at the end of the stream as before, and a seek that
comes after the source returned is never taken, which g2g-launch reports. A
byte-stream demuxer that took such a seek and gets the source's `Eos` instead of its
`Flush` fails with `SeekRefused`. `filesink` and `wavsink` keep writing after a
`Flush`, so a seek after the end appends to their file.

In a run that takes seeks after the end, the controller's `takes_seeks_after_end()` is
set before any arm starts. `Mp4Src`, `FileSrc` and `HttpSrc` push `Eos` at the end of the file and
park on `wait_event`: a seek pushes `Flush` and plays on, `shutdown` returns. A
byte-stream demuxer receives nothing while its source is parked, so after its `Eos` it
pushes the `Eos` itself and waits on the app controller inside `process`, then takes
the seek, which wakes the parked `FileSrc`. Every transform, sink, tee and demux arm from the seekable node down hands its
element the `Eos` and keeps reading, so a later `Flush` resets the chain, and still
ends when its input closes. `shutdown` on the app controller also shuts down the byte
source's controller, so the parked source returns and the chain ends through closed
links as before. An arm in that part of the graph that ends early, on an error or a
`Null` stop, shuts the controllers down too, so the parked source cannot hold the run
open.

The run ends the stream by counting. Every flushing seek taken from the app
controller counts, and the element that took it always pushes a `Flush` downstream.
Each arm counts the
`Flush` packets it has received, and an `Eos` that reaches an arm with fewer than the
seeks taken is stale: the source sent it before the `Flush` of a seek already taken,
so the arm drops it, and a decoder never drains frames the `Flush` would discard. A
byte-stream demuxer and the relays in front of it count against the byte source's
controller instead, its flushing seeks taken plus one still pending, since their
`Flush` packets come from the byte source. That covers a byte seek the demuxer asks for
on its own, to read an index at the end of the file: an `Eos` the source sent before
that seek's `Flush`, or one the demuxer answered by asking for the seek, does not end
its ports. Each
sink downstream of the seekable node records its `Flush` count and whether an `Eos`
came after its latest `Flush`. A future the runner drives next to the arms sees every
such sink at a current `Eos` with no seek pending, marks `stream_ended()` on the
controller, and calls `shutdown` unless the application holds the run open
(`keep_run_open`, released by `let_run_end`). `g2g-launch --seek-at` holds it until it
has issued the seek, or until the stream ended short of the position, so a seek near
the end does not race the run's end.

### Re-preroll and byte-source seek

A paused, prerolled pipeline backpressures its source, so a flushing seek issued now
would never take effect, since the held sink never drains.
`StateController::request_repreroll`, called by the app alongside the seek, bumps a
preroll generation, and `flow_gate` takes the arm's generation and reopens for a
stale one, so each sink arm re-prerolls. The arm drains the stale pre-seek frames,
discarding rather than presenting, until the `Flush`, then prerolls the post-flush
target and re-fires `AsyncDone`, so scrubbing a paused pipeline updates the shown
frame. It also clears the play anchor, since a flushing seek restarts running time
at zero, so the next `Playing` stamps a new base time as GStreamer's does after a
flush. A sink that took its `Eos` while playing waits on its link
rather than in `flow_gate`, so the seek's `Flush` can reach it before it reads the
new generation. A `Flush` therefore also takes a newer generation, and the next
frame is the preroll.

`FileSrc` is BYTES-format seekable through `with_seek`: a flushing seek repositions
the file read to a byte offset and emits `Flush`.

A byte-stream demuxer, a transform with no random access, becomes seekable by
driving that upstream byte source. A shared `DemuxSeek` helper turns an app time
seek into an upstream byte-seek to offset 0, drops in-flight pre-seek input until
the returned `Flush`, resets the demuxer's parser, then keeps the decoded units
from the last keyframe at or before the target and, when the first unit with pts at
or after the target arrives, hands them back with a `Segment` starting at the
target. The keyframe test follows decode order and the release follows pts, so
reordered B-frames below the target still go out and the decoder's segment check
drops them. An Opus port keeps 500 ms ahead of the target and a Vorbis port 200 ms
(`decoder_preroll_ns`), from which their decoders give the samples of an uninterrupted
decode, and an index lookup aims that much earlier (`m3397_opus_vorbis_preroll`). A run of more than 1024 units without a keyframe releases early under
the same segment. That is correct
for any container without an index, being a re-scan, with an index-derived offset a
later optimization.

Every demuxer carries it, the single-output `fmp4demux`, `mkvdemux`, `flvdemux` and
`oggdemux` and the multi-output `TsDemuxN`, `MkvDemuxN`, `FlvDemuxN`, `OggDemuxN`,
`PsDemuxN`, `AviDemuxN` and `Mp4DemuxN`. `tsdemux`, `mpegpsdemux`, `avidemux`, `mxfdemux`
and `qtdemux` with one output are one-port forms of these. Each output port keeps its own units
from its own last keyframe at or before the target, so an audio port restarts at
its last packet before the target while the video port restarts at its keyframe,
and the first port to reach the target releases the seek's `Segment` that every
port then opens with. When `AviDemuxN` streams a file read with its `idx1`,
the seek lands on the earliest of the forwarded streams' last keyframes at or
before the target, an audio stream's last chunk, and each stream's timing goes on
from the sample count the index gives at that byte. Otherwise it re-reads the
file from byte 0. `Mp4DemuxN` byte-seeks its
source. When it streams a progressive file from its sample tables, the seek
lands on the earliest of the forwarded tracks' last keyframes at or before the
target, read from the index, and the parse carries on from that byte. Otherwise
it re-scans from byte 0. An end-relative edge counts from the duration
`Mp4DemuxN` reads from `mvhd`. `MkvDemux` and `MkvDemuxN` share
the `Cues` prefetch (`CuePrefetch`), taken only when the run parks the source at
its end, since the source reads on past the `Cues` to the end of the file and
returns there otherwise. Without it the seek re-scans from byte 0. `OggDemux` and `OggDemuxN` share the
byte-offset guess (`OggSeekGuess`), which `OggDemuxN` takes only when every port's
stream can resume mid-file, an audio-only file, since VP8 and Theora are timed by
counting frames from the start. For a video-only file, `OggDemuxN` computes
duration from the last granule and the frame-counter origin recovered from
the first timestamped data page. `FlvDemuxN` prefers the duration from
`onMetaData`. If the opening tags lack it, the demuxer reads the file tail
and follows tag sizes backwards to the last complete media tag.
Each demuxer uses its own keyframe signal: the container flag, or
`annexb::au_is_keyframe` for TS whose units have none, while every audio packet is a
resync point and `oggdemux` accumulates an Opus PTS from the TOC byte. Where the
container has no index at all, `oggdemux` guesses the landing byte offset by
interpolating through observed `(byte offset, stream time)` anchors, clamped a
page-max below the byte length the source publishes on the seek controller
(`SeekController::set_stream_len`, from `FileSrc` by file size and from
`DownloadBuffer` once the spill is complete), so a guess through a front-dense file
cannot land at EOF.

The adaptive sources `HlsSrc` and `DashSrc` are TIME-seekable through `with_seek`.
Unlike the BYTES-format `FileSrc`, an app time seek resolves to the media segment
containing the target, HLS walking cumulative `#EXTINF` durations and DASH mapping
the target onto the `SegmentRef` `$Time$` line, then the source emits `Flush`, jumps
to that segment, re-emits the fMP4 init segment since the downstream demuxer reset
on the flush needs its `moov` again, emits the post-flush `Segment` at the segment
start, and resumes there. This is the CMAF and DASH segment-transition case, clamped
to the last segment, and a target past the end lands there.

## The bus

The pipeline `Bus` is a many-producer, single-consumer channel for out-of-band
events, so an element notifies the application without a back-reference.
`BusMessage` covers the lifecycle and quality signals an application reacts to.

- `StreamStart`, `Eos`, `Error`, `Warning`, `Info(String)`: stream lifecycle,
  faults, and non-fatal status. `StreamStart` is posted by the source arm before a
  source produces, one per source or fan-out source (`GST_MESSAGE_STREAM_START`), and `Eos` once
  by the runner when every arm has ended without error (`GST_MESSAGE_EOS`).
  `Info` is the third severity below `Warning`,
  element- or app-posted for status that is not a problem (`GST_MESSAGE_INFO`).
- `DurationChanged { duration_ns }`: the total stream duration became known, posted
  by the source arm from `SourceLoop::query_duration`
  (`GST_MESSAGE_DURATION_CHANGED`).
- `Tag { tags, program }`: container or stream metadata, posted out of band
  (`GST_MESSAGE_TAG`). `program` scopes the tags to one MPEG-TS `program_number`, an
  SDT service entry, so a multi-program multiplex reports each service separately,
  and is `None` for a container with a single metadata scope.
- `StreamTag { stream_id, tags }`: the same, scoped to one elementary stream, a
  Matroska `Tag` whose `Targets` names a `TagTrackUID`. `stream_id` is the id that
  stream has in the posted `StreamCollection`.
- `NegotiationFailed(NegotiationFailure)`: a structured caps conflict naming the
  responsible element pair, posted by the coordinator on a startup or mid-stream
  negotiation failure.
- `StateChanged { old, new }` and `AsyncDone`: every effective lifecycle
  transition, and the completion of an async `PAUSED` once preroll aggregates.
- `Qos { running_time_ns, jitter_ns, processed, dropped }`: a synchronizing sink,
  `SyncSink` or `WaylandSink`, that has fallen behind the clock drops a late frame
  and reports it, the `GST_MESSAGE_QOS` analog. The drop decision, count and post
  live in a shared `QosTracker` (`g2g-core::qos`), which also posts the running
  stats periodically (`with_qos_interval_ns`, on pipeline-clock cadence), so an app
  sees sink health without waiting for a drop. As in gst's `basesink`, a late
  frame whose running time is more than one second past the last presented one
  is presented anyway, with a `pacing` warning, so a pipeline slower than real
  time still updates the picture.
- `Buffering { percent, element }`: a link's fill, 0 for underrun and 100 for full,
  posted on a quartile crossing via `run_graph_with_bus` by the sink and transform
  arms, tagged with the instance name of the element the link feeds, and
  self-posting prebuffer sources leave it `None`. Since g2g has no `queue` element,
  this reports the bounded link channel's own occupancy (`fill_percent`), the
  `GST_MESSAGE_BUFFERING` analog.
- `SegmentDone { position_ns }`: a `SeekFlags::SEGMENT` seek reached its `stop`
  (`GST_MESSAGE_SEGMENT_DONE`), posted by `SeekController::notify_segment_done` when
  the app attached a bus to the controller through `set_bus`. The take-once
  back-channel is unchanged, and this is the push side of the same event, so a
  looping app drives the next loop seek from the bus instead of polling.
- `StreamStatus { entered, thread_id }`: a streaming thread started or finished
  (`GST_MESSAGE_STREAM_STATUS` enter and leave), posted only by the thread-per-arm
  runner, one pair per spawned arm thread including the coordinator's, so an app
  sees the graph's real thread fan-out. `thread_id` hashes the OS `ThreadId`, which
  has no stable numeric form, so only equality is meaningful.
- `ClockLost`: the elected clock lost the reference it disciplines to
  (`GST_MESSAGE_CLOCK_LOST`).
- `SourceRestart`: a `fallbacksrc` life started, is being retried, or stopped
  ([live.md](live.md)).

Posting is non-blocking through `try_post`: a control message never stalls the data
path, and a full bus drops the report rather than applying backpressure.

## Logging

Element-granular logging (`g2g-core::log`) is the complementary diagnostic channel,
the `GST_DEBUG` analog, for developer tracing rather than application-facing events.

A record carries a `category`, the element type such as `"VideoFlip"` and the
filtering key, an optional `instance` name, the element instance such as
`"VideoFlip0"`, an optional `timestamp_ns` from a host-installed `set_time_source`
since core reads no clock, and typed structured `fields` a sink renders or ships
without parsing the message (`g2g_log_fields!`).

An element may override its category per instance, through `set_log_category`,
`LogSource::log_category_override`, or `log-category=` on a launch line, the second
launch keyword beside `name=`, and the override is what the filter matches. The auto
instance name stays type-based, so a filter knob never renumbers probes or `t.`
handles.

`LogLevel` runs `Error`, the most severe, through `Trace`, matching GStreamer's
numeric levels. A per-category threshold table, a default plus overrides, decides
what is emitted, mirrored into an atomic so a disabled `g2g_trace!` in a hot loop
costs one atomic load. The macros, `g2g_error!` through `g2g_trace!`, take a
`LogSource`, an element via `self` or a `Target` for logging about a named element,
then a `format_args!` message, checked against the threshold before formatting.

Records route to an installed `LogSink`. The `std` feature provides a stderr sink
and `init_from_env`, which reads `G2G_DEBUG`, a `GST_DEBUG`-style
`*:warning,VideoFlip:trace` spec where category names take `*` and `?` globs such as
`*sink*:5`, with an exact override winning.

The runners, DAG, bespoke linear and fan-in, assign each element an instance name
before negotiation through a shared `InstanceNamer`, muxer, demux and fan-out
payloads included: an explicit `gst-launch` `name=`, carried on the graph node with
duplicates rejected at parse, or else `<category>N`, the `videotestsrc0` convention,
via `set_instance_name`, logging each element's addition. The name also keys the
element's latency probe, and an element that logs about itself, implementing
`LogSource` with a stored name, carries that name in its lines.

It pulls no external logging crate, so it holds on the `no_std` baseline. The sink
is the RTOS plug-in point over UART or RTT, and the built-in `RingSink`, bounded,
overwriting oldest, with drain and snapshot, is the flight-recorder variant for
postmortem dumps there. The `tracing` feature adds a `LogSink` that forwards records
to the `tracing` crate, on the `g2g` target with `category` and `instance` as
fields, so a host on `tracing-subscriber`, OTLP or tokio-console receives g2g's logs
in its existing pipeline, and `log::init_tracing()` installs it and defers filtering
to the subscriber.

## Application queries

A media-player UI needs to poll where playback is and how long the stream is,
GStreamer's POSITION and DURATION queries. GStreamer sends a query object upstream
along the pads, while g2g pushes forward and composes paths statically, as with the
latency fold, so instead the runner publishes into a shared
`runtime::PipelineProgress` handle the application holds and polls, `position()` and
`duration()` in ns. This inverts the `SeekController` idiom: there the app writes a
pending seek and the source reads it, and here the runner writes and the app reads.

Position is published by the DAG runner's sink arm, mapping each consumed buffer's
PTS through the active segment to stream time, the sink being the position authority
exactly as a GStreamer sink answers from its segment plus last buffer. A sink that
queues ahead of what it has played takes its `SinkPosition` through
`adopt_position` and publishes the sample playing now instead, as a GStreamer audio
sink answers from its ring buffer: the audio device sinks publish the end of the
audio handed to the device minus what it has not yet played, once a clock is
elected, and `fakeaudiosink` holds each buffer until its time on the elected clock
and publishes it then. `fakeaudiosink` waits on tokio's timer, so it offers a
clock only to a pipeline running on tokio, and under g2g's `block_on` with nothing
else elected it consumes as fast as it is fed. Each sink arm writes its own `SinkPosition`, and `position()`
answers the furthest sink, as a GStreamer bin answers a position query with the
largest of its sinks. A sink forgets its position on a `Flush`, and while every sink
is between a flush and its next buffer the last published value stands. A sink
downstream of a seekable source drops data frames that arrive before the latest
flushing seek's `Flush`, so a seek while playing does not first present what was
already queued. Duration is the source's answer:
`SourceLoop::query_duration() -> Option<u64>`, defaulting to `None` so a live source
stays unknown, polled by the source arm before producing, and `Mp4Src` reports it
from the `mdhd` box. A demuxer learns the length from the stream, so the demux arm
polls `MultiOutputElement::query_duration()` before each packet and publishes each
new value: `Mp4DemuxN` reads the `mvhd` box, `MkvDemuxN` the Segment `Info`
`Duration`, `FlvDemuxN` the `onMetaData` `duration`, and `AviDemuxN` the
longest stream's `strh` length. Ogg, TS and PS store no duration, so in a run
that parks its source `OggDemuxN`, `TsDemuxN` and `PsDemuxN` first read the last
250,000 bytes through a byte seek, as ffmpeg does, then seek back to byte 0
(`demuxseek::TailRead`). Ogg's duration is the longest audio stream's last
granule, TS and PS take the latest PES pts in the tail less the stream start.
A first duration also posts `BusMessage::DurationChanged` as a
push notification. `run_graph_with_progress` wires the handle in, and the handle is
plain atomics behind an `Arc`, so reading it from the app thread while the pipeline
runs needs no lock.

## Embeddable player

`g2g-player` is a libmpv-style library over `playbin` and `parse_launch`. `Player`
loads a URI or a launch line and runs it on a `g2g-player` thread under a
`StateController`. It reports through one event queue (`wait_event`, a wakeup
callback) and the `pause`, `time-pos`, `duration` and `eof-reached` properties,
read from `PipelineProgress` every 50 ms and posted to observers on change.
Each element has its own thread (`RunThreads`, on `TokioThreadSpawner`). On a
shared thread, the sinks are late for every frame due while a decoder waits on the
GPU. `select_track` is refused on all threads of a run, since it joins them.
On Windows the player thread requests a 1 ms timer period while it runs. At the default
period a sleep ends up to 15.6 ms late.

`Player::with_gpu_decode` (feature `vulkan-video`) opens one Vulkan Video device
with every decode profile its GPU has, since the codec of the next file is not
known when the device opens. It hands the host that device's `GpuContext` to
render with. The decode device opens with the adapter's features and limits,
less `MAPPABLE_PRIMARY_BUFFERS`, as Bevy opens its own, so a Bevy renderer
built on it runs every pass. `bevy-g2g`'s `VideoPlayerPlugins` builds Bevy on
that device and draws each picture into one screen image in the render world. Its `playervideosink` accepts `WgpuTexture` as well as System
memory, so `decodebin` picks `vulkanvideodec`. The player swaps each
`vulkanvideodec` in a built graph for one on its device, carrying over the
properties a launch line set. When the decoded picture is a texture, the
picture filter chain starts with a `wgpudownload`. `decodebin` reads the
memory preference past elements that declare `output_domain_follows_input`,
such as playbin's `deinterlace mode=auto`, as the allocation cascade does.

The render contexts draw PQ and HLG video as SDR, since a framebuffer or a texture
format does not name a colour space. That includes `Rgba16Float` and
`Rgb10a2Unorm` wgpu targets, which get BT.709 codes in 0..1 like the 8-bit ones.
`hdr_to_sdr::HdrSource` is set when the caps' transfer is PQ or HLG. The software
renderer runs `colorspace`'s `LightTransform` with BT.709 as the target.
`hdr_to_sdr_shader` writes the same steps as GLSL or WGSL text from the constants
in `colorspace`, between the YCbCr matrix and the dither: the PQ EOTF, or the HLG
inverse OETF and OOTF, the BT.2390 tone map, the primaries matrix and the BT.709
OETF. The text of an SDR shader has none of them. The RGBA shaders get the same
step, for the `Rgba16Float` textures Vulkan Video decodes HDR into. The PQ peak
comes from the frame's `HdrStaticMeta`, else it is 1000 cd/m2, and a new peak
rebuilds the shader. `wgpusink` draws through the same `VideoRenderer` with
`set_tone_map_to_sdr` off, so PQ values reach an HDR surface unchanged.

`scale-method` picks `videoscale`'s `ScaleMethod` for all three render contexts,
Lanczos by default. The software renderer passes it to `videoscale::scale`. The GL
and wgpu renderers convert the frame at its size into an `RGBA16F` texture, tone
map included, scale that across into a second one, then scale it down into the
target and dither. `videoscale::LanczosTable` has the weights of one axis as an
`R32F` texture, so the CPU and the shaders use the same kernel. A picture shown at
its size, and every bilinear one, is drawn in the single pass that converts it.
The filter runs on BT.709 codes, not in linear light. `wgpusink`, `glsink` and the
CUDA display sinks stay bilinear.

On Linux the GL renderer also draws `VulkanTexture` frames whose keep-alive is a
`sharedplanes::SharedPlanes`. `MultiCodecDecodeDevice::open_for_gl` opens Vulkan
Video on the GPU whose device and driver UUIDs the current GL context reports.
`vulkanvideodec` then copies each decoded picture into an `R8` and an `RG8` image,
16-bit ones for P010, whose memory `glsharedplanes` imports once per image with
`GL_EXT_memory_object_fd`. That works with GLX as well as EGL, where a DMABUF
import needs EGL. The copy inside the GPU remains, since the decoder uses its
pictures as references. It signals a semaphore that GL waits on before the first
draw. The renderer keeps a frame until a GL fence reports its draw calls done, and
the decoder writes into an image again once no frame uses it. A picture that was
never drawn leaves its semaphore signalled, so the next write gets a new one.

`Player::with_gl_decode` builds a player on `open_for_gl`. Its `playervideosink`
accepts `VulkanTexture` as well as System memory. Its registry has one
`vulkanvideodec` entry, whose sink template is the opened device's codecs and
sizes, so `decodebin` picks a CPU decoder for any other stream. When the device
does not open, the player logs the reason and decodes on the CPU. Picture filters
start with a `vulkandownload`, and the software renderer reads the frame back
before it draws one.

`g2g_player.h` exposes these controls and events through version 1 of the
player's C ABI. The player handle owns playback and the current event's error
text. Any thread can call into it while one thread waits for events, and an
update callback reports each new picture. The GL handle retains the frame feed
and uses the host's GL context.
`g2g_player.hpp` wraps those handles with C++ ownership and copies event text
so it remains valid after the next poll.

`track-list` reports each selectable local container track's kind, index
within that kind, caps, available tags and selection. A URI load uses the first
video, audio and embedded subtitle tracks by default. `select_track` picks a
track, restores automatic selection, or disables that kind. Embedded subtitles
need a video branch. The player builds the replacement graph from the selected
demux ports, then starts it with a flushing seek to the current position and
the same pause state. This lets a switch replace the decoder when the new track
uses a different codec. Single-stream sources and explicit launch graphs
report the audio and video branches reaching the player.

`load` takes `LoadOptions`, mpv's `start=` and `pause=` per-file options. A start
position goes to `attach_seek`, which queues the seek before the run starts, so the
first frame shown is the first at or after it. On media that cannot seek, a start
position fails the load with `LoadError::StartNotSeekable`. `pause` sets the paused
state the run starts in, and it stays set for later loads.

The run starts in `Paused` and moves to `Playing` once every sink has prerolled, so
the base time is stamped only when audio and video both hold their first buffer. A
seek, playing or paused, goes back to `Paused` and calls `request_repreroll` before
it is issued, GStreamer's lost-state on a flushing seek, and the run returns to
`Playing` once the sinks preroll the target. `play` during a preroll leaves the
transition to the run.

`seek_forward` and `seek_backward` seek from `time-pos`, and a seek back stops at
0. `frame_step` and `frame_back_step` pause and seek half a frame forward, or one
and a half frames back, from `time-pos`. A seek lands on the first frame at or after
its target, so for constant frame rate video that is the next or the previous
frame. The frame period comes from the framerate in the caps `playervideosink`
receives, and a step on video with no fixed framerate fails with
`SeekError::UnknownFrameRate`.

The end of the file behaves as mpv's `keep-open`. When the source can seek, `load`
holds the run open with `keep_run_open`. Once `stream_ended()` is true the player
pauses on the last frame and sets `eof-reached`, which a seek or the next `load`
clears. `stop` calls `shutdown` on the seek controller, since a run held open ends
only then. A run that ends by itself (a source that cannot seek, or a muxer in the
graph) also pauses and sets `eof-reached`, then posts `EndFile::Eof`.

A `Player` plays a list of entries, and `load` replaces it with a single one. Each
entry has its own graph and run, so position, duration, tracks and seeks are per
entry, which the joined timeline of `uriplaylistbin` cannot give. A `g2g-playlist`
thread opens the next entry once five seconds are left, or as soon as the current
one plays when it declares no duration. That run prerolls in `Paused`, and
`RunReports` queues what it reports (sizes, tracks, its first picture) until its
turn. A probe in front of each sink records the running time its last frame ends
at, and the latest of them is the end of the entry. 20 ms before it, the next run
goes to `Playing` through `StateController::play_after`, which puts its running
time zero at that end, and at the end the player swaps the two runs and lets the
old one drain. A pause, a seek, a playlist edit or a changed speed, volume,
mute, delay or sound output closes the entry opened ahead, and it is opened again. An entry
whose run fails while the current one still plays gets a second try at its turn,
since the current one can hold the audio device. A list where every entry fails
stops after one pass.

`chapter-list` has the top-level chapters that `mkvdemux` and `mp4demux` post as
`BusMessage::Chapters`, sorted by start, and `chapter` is the last one that starts
at or before `time-pos`.

`set_loop_file` and `set_ab_loop` jump back through the seek path `seek` uses, a
flushing seek. The run computes the jump time from the running time since the last
seek and the speed, so it does not depend on the size of the audio buffers. A seek
past the end of the a-b range leaves the loop until the file ends. The playlist
goes on to the next entry only once no loop is set.

`edlsrc uri="edl://..."` plays one stream of an mpv EDL timeline (`g2g_plugins::edl`
parses the URI). `stream` picks the stream, counting each `!new_stream`, and
`media` picks what is decoded from its files: `video`, delivered as NV12 in system
memory, or `audio`, delivered as the raw PCM the decoder outputs. Each segment
decodes in a child graph built by `build_uridecodebin` on its own thread. A video
child ends in a `videoconvert` to NV12, since openh264 decodes to I420. The child is
seeked to the segment start before it runs, and it sends each frame with its stream
time over a bounded channel. A frame's timeline pts is the segment's start on the
timeline plus its stream time past the segment start. A video segment ends at the
first frame within 1 ms of its end, since Matroska and millisecond-timescale MP4
store frame times rounded to whole milliseconds. Segment starts get the same 1 ms
allowance. An audio segment is cut to the sample at both edges. The next segment's
child starts when the current one does, so a cut does not wait for a decoder to
open. A flushing seek restarts the children at the target's segment, and
`query_duration` is the sum of the lengths. A segment with no length plays to the
end of its file: its length is the duration `discover` reports less its start,
read when caps are first queried. A segment without a length needs a file whose
container reports a duration (MPEG-TS does not).

`Media::Uri("edl://...")` loads `edlsrc` into `playervideosink` for stream 0 and,
when the timeline has a second stream, a second `edlsrc stream=1 media=audio` into
`autoaudiosink`. The audio of the picture stream's own files is not played.

`set_video_filters` takes the ffmpeg filter strings guikit passes to mpv's `vf add
@label:lavfi=[...]`: `yadif`, `hqdn3d` with no options, `crop`, `transpose`,
`hflip`, `vflip`, `scale` with `flags=lanczos` or `bilinear`, and `pad` with
`color=black` or `black@0`. Anything else is refused when it is set. A `playervideoparams` probe sits in front of the
first `playervideosink` and reports the decoded picture size. The run translates
the filters into `deinterlace`, `hqdn3d`, `videocrop`, `videoflip`, `videoscale`
and `videobox` for that size, and splices them in after the probe with a
`GraphMutator`. It rebuilds the chain when the filters or input geometry change,
removing the old chain from its last element to its first. The filters stay set
across loads, as mpv's do. When reduced-resolution decoding is active and
the demuxed size differs, the chain scales back to that size before applying
the source-pixel filters. On a paused seekable stream, the playback thread
discards queued frames during the splice, then seeks to the paused position to
show a frame through the updated chain. A pending user seek supplies the
replacement frame at the requested position.

`hqdn3d` is the element over the clean-room `hqdn3d` crate, with ffmpeg's four
strengths as properties and its defaults. It filters 8-bit I420, Y42B and Y444,
so the player converts to I420 in front of it. Its output is within a level or
two of ffmpeg's `hqdn3d`, not bit-exact, because ffmpeg quantizes the blend curve
into a table.

The probe also sets `video-params`, the decoded size, and `playervideosink` sets
`video-out-params`, the size after the filters, and `container-fps`, the frame
rate of its fixed-rate caps. A `DemuxProbe`, on the edge into the first
`Codec/Decoder/Video` element upstream of the video sink, sets `demux-size` from
the compressed caps, mpv's `demux-w` / `demux-h`, and records the stream time of
the furthest frame it passed. `demuxer-cache-duration` is that stream time minus
`time-pos`. `playervideosink` sets mpv's three other HUD counters:
`frame-drop-count`, the pacer's late drops plus due frames dropped before
the host rendered them, `vo-delayed-frame-count`, frames that reached it past
their deadline and inside `max-lateness`, and `estimated-vf-fps`, from the last 10
frame durations as mpv's is. All of them clear on `stop`.
`set_lowres` (feature `ffmpeg`), mpv's `vd-lavc-o=lowres`, sets `lowres` on every
node that declares it when the next file loads. `ffmpegdec` caps it at the codec's
`max_lowres` and `jpeg2000dec` at the stream's wavelet levels, so JPEG 2000,
MPEG-1/2, MPEG-4 Part 2 and H.263 decode smaller while the other codecs keep
their size. A timeline's clips decode inside `edlsrc`, which
the setting does not reach. A render
context sets `osd-dimensions` from the rectangle the renderer letterboxed the
picture into: the target's size and the bars on each side of the picture.

A `level` named `playerlevelmeter` sits above the converters in front of the first
audio sink, so it reads the decoded channels before playbin mixes them to stereo.
`set_level_meter` turns its `post-messages` on with the window as its `interval`,
or off, through the `GraphMutator`. The run reads its `BusMessage::Level` off the
run's bus into `audio_levels`, and only while the meter is on, since readings
posted before it was switched off still arrive after. A probe in front of the meter
sets `audio-params` from the decoded caps: the rate, the channel count and the
speaker layout, the conventional layout for the count when the stream names none.
The video and audio probes are one `CapsProbe` element with a callback.
A `scaletempo` and a `volume` named `playervolume` follow the meter. `set_volume`,
a linear gain, and `set_mute` reach it through the `GraphMutator`. `set_speed`
seeks to the current position with the speed as the segment rate, which
`scaletempo` turns into sound at the same pitch and `playervideosink`'s pacer
into earlier or later deadlines. Every later seek and load has the same rate.
Media that cannot seek refuse a speed other than 1.
An `AudioDelay` element follows the volume. For a positive delay it adds the delay
to the `base` of each segment. For a negative one it moves `start` and `time`
forward and cuts the sound before the new start. The timestamps are unchanged, so
`time-pos` stays the position in the file. `set_audio_delay_ns` seeks to the
current position, which sends the new segment.
`set_subtitle_delay_ns` shifts the time a render context looks up its cues at. For
an embedded track it sets `subtitle-ts-offset` on `textoverlay` or
`subpictureoverlay`, which draw the subtitles onto the decoded frames.
`screenshot` draws the shown frame a second time at its display size. The GL and
software contexts use the software renderer, since the GL renderer draws system
memory frames only. The wgpu context draws into a texture and reads it back. A
redraw is requested after it, since the screenshot can take a due frame before the
host has drawn it.
`set_sound_output(SoundOutput::Discard)`, mpv's `ao=null`, ends the sound branch
in `fakeaudiosink` instead of `autoaudiosink` from the next load on.
`set_audio_callback` selects `playeraudiosink` for the next URI load. It holds
the preroll PCM until playback, then uses the pipeline clock and segment to
deliver borrowed interleaved buffers with their negotiated format, rate, and
speaker layout on the playback thread. It reports a flush before PCM from a
new seek position and signals EOS after delivering the last samples.

The host draws the frame due now into its own target, as with libmpv's render API.
A URI load builds `playbin uri=... video-sink=playervideosink`. A launch line
includes `playervideosink` for video, `playeraudiosink` for host PCM, or both.
After `parse_launch` the player finds its sink nodes by metadata and attaches
the corresponding callback or `DueFrames`. `playervideosink` paces frames with
`PresentationPacer` against a `MonotonicClock` it provides, converts each due frame
to NV12 or RGBA, or a YUV frame deeper than 8 bits to P010
(`glnv12::convert_for_display`), on the pipeline thread, puts it in
`DueFrames` and calls the host's update callback. Two frames can wait there, since a
host that redraws at the frame rate gets two frames between some redraws. A third
drops the oldest. A render takes one frame and calls the callback again when another
waits. A seek or a stop drops the waiting frames. The render contexts run on the host's
UI thread, so they only upload. `time-pos` shows a seek's target from the request
until `playervideosink` presents the first frame after that seek's flush, as mpv's
does, and a frame step shows the frame it lands on. `GlRenderContext::render` draws it
into a `GlTarget` framebuffer through `g2g-plugins`' `GlVideoRenderer` (feature
`gl-render`, the NV12 and RGBA shaders `glsink` uses), and `WgpuRenderContext`
into a wgpu texture through `wgpusink`'s `VideoRenderer`. `SoftwareRenderContext` draws
into a caller's RGBA buffer through `software_render::SoftwareVideoRenderer` (feature
`software-render`), which converts the frame to RGBA and scales it bilinearly on the CPU,
for hosts and tests with no GPU context. `GlVideoRenderer` uploads
P010 to `R16` / `RG16` textures, so a 10-bit picture keeps its depth in a 10-bit
framebuffer, as mpv's 10-bit render does. The GL renderer uses NV12 on GLES
without `GL_EXT_texture_norm16`. The wgpu renderer uploads system-memory P010
as packed `R16Uint`, with NV12 as the fallback when the packed texture is too
tall for the device. Both renderers dither
the YCbCr conversion to the target's depth with interleaved gradient noise, as
mpv dithers to `dither-depth`: `GlTarget::bits_per_channel` is the host's depth,
mpv's `MPV_RENDER_PARAM_DEPTH`, and `WgpuRenderContext` takes 8 or 10 bits from a
unorm target format and leaves sRGB and float targets undithered. `glsink`,
`wgpusink` and `wgpucolorconvert` do not dither, as gst's `glimagesink` does not. `wants_redraw` is true
while a due frame waits or a redraw was requested, the same
condition as libmpv's `MPV_RENDER_UPDATE_FRAME`, and a render clears it.

`set_overlay` takes filled rectangles in pixels of the picture after the
filters, the rectangles guikit's grok player composes. The render contexts draw
them over the frame, mapped through the rectangle the picture was letterboxed
into, with `draw_rectangles` on the same renderers. Setting them requests a
redraw and calls the update callback, so a paused frame shows the change.

`set_subtitle_file` loads an SRT, WebVTT, SSA or TTML file into the `Subtitle`
slot at the bottom or the `Caption` slot at the top, mpv's `sid` and
`secondary-sid`. The `Subtitle` slot draws SSA with its styling (`AssTrack`, see
[text.md](text.md)) and the `Caption` slot draws its plain text, as mpv does. The
render contexts draw the cues that cover the shown frame's pts onto an RGBA canvas
the size of the letterboxed picture, then draw it with `draw_image`, as mpv
draws libass output at display size. The canvas is drawn again only when the
cues shown, the opacity or position of an SSA cue, a slot's file or visibility,
or the picture size change. The embedded tracks of a file are drawn by playbin's
`textoverlayn` onto the video frames, SSA in Matroska with its styling. `stop`
drops the files, as a load drops mpv's `sub-add` tracks, and visibility persists.

## Language bindings

The C ABI (`g2g-capi`), the Python bindings (`g2g-pyapi`) and the Kotlin and Swift
bindings (`g2g-uniffi`) all drive a pipeline through `g2g_plugins::launched::LaunchedPipeline`.
It parses a launch line, runs it on its own thread under a current-thread tokio
runtime, and turns each edit into a parse plus a `GraphMutator` call. The run thread
catches its own panic and stores the outcome itself, so `is_done` and `bus_poll`
answer from any thread while another thread blocks in `wait`. The C# and C++ wrappers
sit on the C ABI.

An Android app shows video through `surfacesink channel=<name>`. The app attaches the
`ANativeWindow` of its `Surface` under that name (`Surfaces.attach` in the Kotlin
bindings, a JNI call next to the UniFFI exports). The sink copies each RGBA frame into
the window and drops frames while nothing is attached. Sinks draw while holding the
lock on the attached windows, so `detach` returns only after the last draw, and an
app can call it from `surfaceDestroyed` before Android releases the window.

With `mediacodec-wgpu` the sink also takes the decoder's RGBA wgpu textures. On the
first one it builds a `wgpu::Surface` over the window from the `GpuContext` the frame
carries, sized to the window, and presents through `WgpuSink::with_surface`. That
presenter is stored in the window's entry ahead of the window, so it drops first. It
lives until `detach`, which keeps the last frame on screen after the run. A texture
from another device replaces it. `ANativeWindow_lock` fails once a wgpu
surface exists, so the first frame fixes the window to one kind, and a frame of the
other kind fails the run with `UnsupportedDomain`.
