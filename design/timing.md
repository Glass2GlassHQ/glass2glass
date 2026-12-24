# Timing: clocks, sync and QoS

Clock election and health, mid-graph pacing, the audio master clock, PTP, how a
sink anchors presentation, the latency fold, and the QoS report that travels back
upstream. Part of the design in [README.md](README.md), which defines
`FrameTiming` and the clock traits.

## Clock election and distribution

A pipeline runs against one elected clock. `elect_clock` orders candidates by
`ClockPriority`: a PTP grandmaster-disciplined clock (`PtpGrandmaster`) outranks a
live source's hardware clock (`LiveSource`), which outranks an audio sink's DAC
clock (`AudioProvider`), which outranks a plain monotonic provider such as a video
display sink (`Provider`), which outranks the system fallback.

The runner samples the elected clock's `now_ns()` once at startup as the base
time, the clock reading at running-time zero, and hands both to each sink via
`set_clock_sync(ClockSync { clock, base_time_ns })`, called once after election.
Both the linear runners and the DAG runner deliver it, the latter walking every
element node after election, transforms included, so a display sink PTS-paces in
any topology and `clocksync` and `mpegtslivesrc` read the elected clock. A sink that
synchronises presents a frame when the elected clock reaches
`base_time_ns + running_time`, where running time is the frame's `pts_ns` mapped
through the active `Segment`, and a sink that ignores the hook presents as fast as
backpressure allows.

Sources receive the same `ClockSync`. A capture source stamps its own zero-based
timeline (a sample count, the driver's first buffer timestamp), which says nothing
about when the pipeline started or what a foreign master reads, so `CaptureAnchor`
samples the running time at the first captured buffer and every stamp after it is
that anchor plus the source's own elapsed time. The anchor walks back the lead
between capture and delivery (one period for an audio read, one interval for a
camera frame). The audio sources behind `run_capture` (`audiocapture.rs`) also
compare each chunk's delivery time with its count of samples. `SkewAverage`, the
average the sinks' skew slaving uses, moves the anchor once the two are 20 ms
apart, so a sound card's drift and samples lost in an overrun do not stay in the
timestamps. `AlsaSrc`, `PulseSrc`, `PipeWireSrc`, `WasapiSrc`, `CoreAudioSrc`,
`AAudioSrc` and `AvfAudioSrc` take that path. `V4l2Src`, `LibCameraSrc`,
`AvfVideoSrc` and `ScreenCaptureSrc` stamp through `VideoCaptureTimeline`
(`videocapturetimeline.rs`), and `PipeWireVideoSrc` and `MfVideoSrc` use a
`CaptureAnchor` directly. When no element offers a clock, the runner still hands
every source one `ClockSync` on `MonotonicClock` based at startup (`std` builds),
as gst gives live sources its system clock, so the sources of one graph share a
running time while the sinks, handed nothing, present as fast as backpressure
allows. A source run with no runner keeps its own zero.

An elected clock can lose the reference it is disciplined to, a PTP servo going
free-running when its grandmaster disappears, which `PipelineClock::healthy`
reports: true by default, since a clock reading a monotonic counter or a DAC has
nothing to lose, and overridden by `PtpClock`, healthy in `Locked` and `Holdover`
but not in `FreeRunning`.

When a bus is attached and the runner has a timer to sleep on, `run_graph`,
cooperative and thread-per-arm alike, runs a health monitor alongside the arms. It
reads the elected clock once a second and, on a loss, posts
`BusMessage::ClockLost`, elects again over the candidates that are still healthy,
and retargets every sink. The retarget works because in that mode the sinks'
`ClockSync` points at an `ElectedClock`, a shared handle over a swappable target,
rather than at the clock itself, since the elements are already inside their arms,
on other threads under the thread-per-arm runner, so there is no second
`set_clock_sync`. A sink re-anchors on its next frame, as it does for any epoch
change. `ElectedClock` answers `shared_ticker`, which is owned, but not
`as_ticker`, a borrow into a target that can be replaced, which is why the
indirection is installed only when the monitor runs. With no healthy candidate
left the pipeline keeps the clock it has: it still tells time, it is just not
disciplined, and a later re-lock is picked up by the same check.

## Pacing mid-graph

Presentation is not the only place a stream needs to run at real time. A publisher
muxing to a live transport, such as
`videotestsrc ! x264enc ! mp4mux ! moqtsink`, has no sync sink at all, so nothing
stops it producing minutes of media per minute of wall clock.

`ClockSyncTransform` (`clocksync`) is the sink's pacing as a pass-through
transform: it holds each buffer until its PTS, anchored on the first one, is due
on the clock, and forwards everything else unchanged. It shares the display sinks'
`PresentationPacer`, so the anchor, the segment mapping and the seek re-anchor
behave identically, and differs in two ways. It never drops, because a late or
segment-clipped buffer is forwarded immediately since a hole in a transform's
output is one downstream cannot recover. And it supplies its own monotonic clock
when none was handed to it, which is both GStreamer's fallback to the pipeline
system clock and a necessity here, since the runners deliver `ClockSync` to sink
nodes only and a `clocksync` sits mid-graph. `sync=false` reduces it to an
identity, and `ts-offset` shifts the whole schedule.

`videotestsrc` and `audiotestsrc` with `is-live=true` pace themselves instead,
as GStreamer's do. `LivePacer` stamps each frame's running time through a
`CaptureAnchor` and waits until it is due, and the source reports one frame or
buffer period as live latency. The wait, `livesource::sleep_until`, uses the
clock's ticker when it has one, so an MCU clock with a HAL tick paces without
std. Without a ticker it uses the tokio timer under std and fails otherwise.
`clocksync` waits through the same function.

## Audio as the sync master

For playback the audio sink should drive timing, because samples leave the DAC at
the hardware's real rate, which drifts from wall time by tens to hundreds of ppm.

`DriftClock` (`g2g-core`) turns that into a usable pipeline clock. It is fed
`(local_ns, master_ns)` observations, `local_ns` from a monotonic reference and
`master_ns` the true playout position, and fits
`master ~= slope * local + offset` by least squares over a sliding window, so
`now_ns()` projects the current reference time through the fit, both estimating
the playout rate and smoothing the coarse, jittery per-observation readings.

The fit is exponentially weighted, each sample 0.95x the weight of the one after
it, newest first, so half of a rate step is taken up 24 samples after it rather
than 32, at the cost of 37% more slope noise. The rate stays 1.0 until the
observations span 300 ms or fill the window, since a position one 43 ms PipeWire
quantum late fits a rate in the hundreds over less. An observation landing further from
the current fit than the outlier gate, 10 ms by default and 20 ms for the PTP
servo below which sees delayed packets rather than delay jitter, is dropped rather
than folded in, so an underrun recovery or a stale `snd_pcm_delay()` reading cannot
bend the fit for a whole window. Eight rejections in a row mean the timeline
genuinely moved, a device re-open, so the window clears and the fit restarts from
the new samples.

`AlsaSink`'s worker samples `frames_written - snd_pcm_delay()` after each blocking
`writei` and feeds the clock, offering it to election at the `AudioProvider` tier,
gated by a `provide-clock` property. A video sink then slaves to it: because the
elected clock is the disciplined audio timeline rather than raw wall time, video
presentation follows audio, giving true A/V sync. A `LiveSource` capture clock
still wins when present, so a live pipeline paces to capture.

`PulseSink` requests a timing update from the server after each write and takes
the position from `pa_stream_get_time`. Its `pa_stream` has no
`INTERPOLATE_TIMING`, because libpulse's interpolated position falls up to 109 ms
behind on PipeWire in the first seconds. The clock gets an observation only when
the server's read index has moved: PipeWire repeats a position for a whole
quantum, and the writes that fill an empty buffer take under 1 ms. The read index
includes the quantum being played, so the clock moves by the difference when
PipeWire changes its quantum.

`PipeWireSink` offers the same `AudioProvider` clock on the PipeWire path. Its
realtime process callback probes `pw_stream_get_time_n` via `pipewire-sys`, the
0.8 safe binding having no wrapper, and feeds the graph tick counter, scaled
through the stream rate, as `master_ns`. The tick counter is the graph driver's
sample position, advancing at the device's real rate and independent of the sink's
leaky byte queue, so producer-side drops never skew the fit and the constant
graph-to-speaker delay lands in the affine offset. Each callback fills only the
frames the buffer's `requested` field asks for, one graph cycle, so the clock gets
one observation per cycle and the sink adds no more than a cycle of latency.

`WasapiSink`, `CoreAudioSink` and `AAudioSink` offer the same clock. WASAPI takes
frames written minus `GetCurrentPadding` after each top-up, Core Audio the
queue's sample time from `AudioQueueGetCurrentTime`, and AAudio the stream's
`frames_read`. `PlayoutClock` (`audioskew.rs`) holds each of these sinks' clock,
the `provide-clock` flag and the skew slaving below.

Every audio render sink (ALSA, PulseAudio, PipeWire, WASAPI, Core Audio, AAudio)
hands its samples to a device thread through `PlayoutLink` (`audiooutput.rs`),
and that thread runs `run_device_worker`, which owns the start gate, the flush,
the pause and the resync below as well as device switching and continue-on-error.
PipeWire's device thread fills a 200 ms byte queue that the realtime callback
drains. A sink whose queue to the device thread is full waits on a waker the
thread wakes when it takes a command or exits, so a full queue costs the
executor no polls.

On a `Flush` the sinks skip the samples still queued for their device thread
(`PendingFlushes`) and drop what the device buffered, so a seek does not first
play out the audio from before it. At `Eos` a sink waits for its device thread to
play out and close the device. The link keeps what opened it, so a seek after the
end of the stream opens the device again on the next samples.

The sinks also start each stream at its deadline, as GStreamer's audio base sink
does. `PlayoutStart` holds a preroll buffer while the play anchor is armed but
unstamped, then sends the first buffer's deadline on the elected clock, base time
plus running time plus path latency, as a `StartAt` ahead of the samples. The
device thread's `PlayoutGate` sleeps until it, and drops the leading samples of a
start more than 5 ms late. Samples before the segment start are clipped first, and
the first kept sample is stamped at the segment start, as GStreamer's audio
clipping does, so a seek target between two samples still gets a deadline.

While the pipeline is out of `Playing` the device thread pauses the device:
`snd_pcm_pause`, `IAudioClient::Stop`, `AudioQueuePause`, AAudio
`request_pause`, `pa_stream_cork`, or silence from the PipeWire callback. Writes
go out in 20 ms slices so a pause lands within one slice. The device resumes at
play time plus the audio it played past the pause. 100 ms after each start or resume the gate
compares the playing position (samples handed out minus the device delay)
against the start timeline and drops audio or plays silence when it is more than
10 ms off, since pipewire-alsa loses 5 to 20 ms on an unpause.

`PlayoutStart` also counts the running time the samples it sent have covered. A
buffer more than 40 ms away from that count, GStreamer's `alignment-threshold`,
goes out behind a `Retime`: a gap plays as silence, no longer than the buffer has
until it is due, and time the stream repeats is dropped. GStreamer waits for an
offset under a second to last `discont-wait`, one second, and g2g does not. The
count leaves out what skew slaving added or dropped, and a new segment whose
running time follows on, a loop, moves nothing. A device that ran dry before more
samples came is compared with the timeline again 100 ms later, with the same
40 ms.

New caps in mid-stream open a new worker. The old one plays out what it was sent
first, while the element waits without blocking the executor.

Device counters start near zero, while a `DriftClock` passes its reference, the
process's monotonic time, through until the first observation, and the pipeline
base time is read in that window. `DeviceClockOffset` adds the difference between
the clock's projection and the counter at the first observation to every later
reading, so the clock continues from the time it already gave instead of jumping
back by the process age. A counter that falls more than `STALL_NS` (100 ms)
behind the projection stopped playing, through a pause, a flush or an underrun,
and takes a fresh offset there, so the clock keeps running at its fitted rate
through the gap as the pause accounting in `ClockSync` expects. After a shorter stop,
such as a PipeWire sink that restarts, the clock stays behind by the length of the
stop, as the sound does. During the first
eight readings after a start or a stall, a counter that reads ahead of the
projection also takes a fresh offset: the earlier position was late, and keeping
its offset puts the clock ahead of the audio. Every audio sink, `AlsaSrc` and the DeckLink output feed
their counters through it. A new PipeWire stream after a
target switch takes a fresh offset against the clock the previous stream disciplined.
The PTP and PCR servos feed absolute master time and do not use it.

An audio sink whose clock loses the election follows the winner instead, by
GStreamer's `slave-method=skew`. `SkewSlaver` (`audioskew.rs`, in every audio
sink's `PlayoutClock`) compares the sink's own playout
clock with the elected clock on every buffer, once the playout clock has eight
observations, keeping the difference at the first comparison as the zero. It
averages the change from that zero with the newest value weighted 1/32, as
gst's `audiobasesink` does. Past half of `drift-tolerance` (40 ms by default)
the average moves the playout position: a device ahead of the elected clock
plays that much silence first, a device behind skips that many frames, and the
zero moves by the same amount so the window recentres. A sink that is itself
the elected clock measures no difference and never corrects, so it needs no
check of which clock won. The playout clock is now disciplined whether or not
`provide-clock` offers it.

`alsasink`, `pulsesink` and `wasapisink` take a new `device` while they play.
`OutputDevice` (`audiooutput.rs`) queues a `SwitchDevice` command behind the
samples already sent, so the worker drains the old device, opens the new one and
plays on in order. The sample counter the playout clock is fitted against keeps
counting across the switch, so the clock does not jump. `pulsesink` takes its
position from the new stream, against a fresh `DeviceClockOffset`. With
`continue-on-error`, as in gst's `wasapi2sink`, a device that fails to open,
fails a write or disappears posts `BusMessage::Warning`, and the worker keeps
taking buffers at their real-time rate with no device, advancing the same
counter, until the next `device` set opens one. `pipewiresink` restarts its
stream on a `target-object` set and offsets the new stream's tick counter so the
clock continues from where the old stream left it. Its `continue-on-error`
covers a failed connection to the PipeWire daemon only: a stream whose target
disappears is moved by the session manager rather than failing.

## MPEG-TS PCR clock

`mpegtslivesrc` gives a live MPEG-TS pipeline the sender's clock, as
gst-plugins-rs's element of that name does. GStreamer's is a bin around the
source. Here it is a pass-through after any TS source, and the launch parser
rewrites gst's `mpegtslivesrc source="udpsrc ..."` into `udpsrc ... !
mpegtslivesrc`. A `TsDemuxer` in PCR-only mode reads the tables and each PCR of
the first program. Each PCR, paired with the `arrival_ns` of the buffer that
carried it, is an observation for a `DriftClock` offered at `LiveSource`
priority, fitted over `window-size` observations (32 by default, as in gst). The
clock reads the monotonic clock at the first PCR and runs at the sender's rate
from there.

A PCR that cannot be unwrapped to within 15 s of the previous one, lands more than
a second from the clock's projection, or carries the discontinuity indicator
starts a new timeline, the same rules as gst's. The new timeline is anchored at
the clock's projection, so the clock never jumps. Each timeline sends `tsdemux`
a `Segment` that puts the PCR's stream time at the running time it arrived:
`start` is the PCR in `tsdemux`'s PTS nanoseconds, and `base` is its clock time
minus the base time. A frame then presents when the sender's clock reaches its
PTS plus the path latency. `tsdemux` keeps a segment that follows the runner's
opening one, so it needs no mode of its own, where gst's needs `ignore-pcr=true`.
A PTS leads its PCR, so it wraps first. `tsdemux` places a PID's first stamp
against the PCR or another PID's stamp, so it lands in the segment past the wrap.

## PTP

For facility-wide sync in Pro AV and SMPTE ST 2110, the shared reference is a PTP
grandmaster and every device slaves to it, so a `PtpGrandmaster` clock outranks
all of the above.

`PtpServo` (`g2g-core::ptp`) is the servo: fed the four timestamps of each PTP
delay request-response, it computes the standard `offset` and `mean_path_delay` and
folds `(local, master)` into the same `DriftClock` machinery, disciplining the
local monotonic reference to the grandmaster's TAI timeline with lock, holdover
and outlier-rejection state. `PtpClock` wraps it, interior-mutable so one worker
drives it while sinks read `now_ns` through a shared `Arc`, and offers itself to
election only once locked. Because the elected timeline is grandmaster-derived, two
machines locked to the same grandmaster read the same clock, so the A/V pacing
above holds across devices, not just within one process.

Two sources feed the servo: raw PTP message timestamps (`sync_exchange`) or a
direct absolute-time observation (`observe_master`). Two backends supply them.
`PtpSystemClock` (`g2g-plugins`, Linux) delegates to an OS PTP-disciplined
`CLOCK_TAI` from `linuxptp` or `phc2sys`, sampled on a worker. `PtpClient`
(`g2g-plugins`) is a from-scratch software PTP SLAVE that speaks PTP over UDP
itself, the `ptp::wire` message parser plus the `ptp::slave` delay-request-response
state machine plus a UDP transport, so an endpoint with no OS PTP daemon can still
lock. The wire parser and slave state machine are `no_std` and CI-tested end to end
from parse through slave to servo without sockets.

Both backends coexist with a host `ptp4l`. `PtpClient`'s sockets take
`SO_REUSEADDR` and `SO_REUSEPORT` so the daemon keeps receiving its own copy of
each multicast message, and `PtpSystemClock` polls the daemon over its management
socket (`ptp::management` builds the same GET `pmc` sends, and
`g2g-plugins::ptp4l` carries it over the Unix datagram socket) so
`grandmaster_locked` reports the port state behind `CLOCK_TAI` rather than trusting
a clock that is readable either way.

Distinct time newtypes guard the seam where three "just an integer" times meet:
`TaiNs` for PTP/TAI nanoseconds, absolute, `RtpTs` for the 32-bit wrapping RTP
media-clock timestamp on the wire, and `RefNs` for the pipeline's monotonic
reference nanoseconds, a relative timeline with an arbitrary epoch. `MediaClock`
takes a `TaiNs` and returns an `RtpTs`, so the compiler rejects handing it the
wrong clock, a monotonic reference minus a TAI master being meaningless. The PTP
servo's own seam is typed the same way: `sync_exchange` takes
`(TaiNs, RefNs, RefNs, TaiNs)` and `observe_master` takes `(RefNs, TaiNs)`, so
master and reference cannot be swapped. Durations stay a plain `u64`. The
ST 2110 media transport built over `MediaClock` is in
[transports.md](transports.md).

## Anchoring and the latency fold

`WaylandSink` holds each frame until its running-time deadline, tracking the
`Segment`, clipping pre-target frames after an accurate seek, and re-anchoring on
`Flush`. It also does QoS late-drop, matching `SyncSink`: a frame whose end is
already past by more than a configurable `max_lateness` bound is dropped instead of
presented late, so the sink catches up instead of accumulating lag, posting a
`BusMessage::Qos` with running time, jitter and cumulative processed and dropped
counts per drop. As in GStreamer's basesink, a frame ends at its deadline plus its
`duration_ns` in running time, clipped to the segment stop. A video sink hands its
caps to `PresentationPacer::adopt_framerate` on configure and on every
`CapsChanged`, so a frame with no duration lasts one period of a fixed caps
framerate, as in `GstVideoSink`. With neither, the frame lasts the running average
of the spacing between frame starts. Every video display sink starts from
`PresentationPacer::for_video_sink`, whose bound is 5 ms, GStreamer's
`GstVideoSink` default. `SyncSink` and `clocksync` keep the never-drop default. The
pacer's `sync` property, on every sink that paces through it and on
`fpsdisplaysink`, which passes it to its child as gst's does, turns all of this
off: with `sync=false` each frame presents on arrival, never held and never
dropped late.

`SyncSink` is the same sink without a display, so clock slaving is CI-testable with
no hardware. It paces through the shared `PresentationPacer` and adopts the elected
`ClockSync`, so in an A/V graph its deadlines land on the audio master's
`DriftClock` timeline. Its own clock stays the timer, the only thing that can sleep
in `no_std`, and the pacer's wait is relative so the two can be different
timelines. Until a clock is elected it paces on its own clock with the anchor
pinned at zero (`PresentationPacer::set_anchor_ns`), which makes a frame's deadline
its running time and the recorded drift a real end-to-end latency reading, and
adopting an elected clock drops the pin since that clock's epoch is its own.

The startup base time is sampled before the data plane and before the application
presses play. For a non-live, prerolled pipeline that sits in `Paused` for a while,
that is the wrong epoch: the preroll frame is consumed during `Paused`, so a sink
that anchored on the startup base, or on that first frame, then rushes or drops
once `Playing` finally arrives.

So when a `StateController` drives the run, the runner arms a `PlayAnchor`, a
shared cell, on the elected clock and hands each sink `ClockSync::with_play_anchor`.
`set_state(Playing)` stamps the anchor with `clock.now_ns()` at the exact play
edge, and a transition down to `Ready` or `Null` clears it so a replay re-bases.
`Playing -> Paused` marks the anchor paused and the next `Playing` adds the paused
span to `paused_total_ns`, which `PresentationPacer` adds to every deadline, so
frames after a resume present at their running time instead of being dropped as late.
`ClockSync::base_time()` then resolves to the play-edge stamp once armed, else the
eager startup base time. `WaylandSink` reads it per frame: it first-frame-anchors a
preroll frame consumed during `Paused`, presenting it immediately, then re-bases
onto the play edge once `Playing` stamps it, and a seek `Flush` forces a
first-frame re-anchor so the seek target presents immediately rather than against
the stale play base. The non-stateful runners keep the eager base time, having no
`StateController` and no play edge to anchor to.

Live paths never first-frame-anchor. Each runner folds the path's `LatencyReport`
into the sink's `ClockSync` through `with_path_latency`. When the aggregate says
live, the pacer anchors on `base_time()` unconditionally, stamped or eager, and
every deadline adds the aggregated minimum latency, GStreamer's
`base_time + running_time + latency` model. A startup stall, a hardware decoder's
first-frame initialization, then makes the opening frames late, they present
immediately and the backlog drains, instead of the stall being latched into a
first-frame anchor as the run's standing latency. First-frame anchoring remains the
non-live behaviour, where frames arrive at read speed and an absolute anchor would
defeat pacing entirely.

A non-live path adds no latency to its deadlines: `ClockSync::deadline_latency_ns`
is zero there, as GStreamer configures latency only on a live pipeline. The sinks
preroll before `Playing` instead, so the pictures a frame-threaded `ffmpegdec`
holds back delay the first frame after a load or seek once, not every deadline.

A sink that syncs to the clock reports its `processing-deadline` as its own
latency, `PresentationPacer::latency()`, so on a live path every deadline also
leaves that much time for upstream processing. The video sinks default to 15 ms,
GStreamer's `GstVideoSink` value. The audio device sinks, through `PlayoutLink`, and
the DeckLink sinks default to 20 ms, GStreamer's `GstBaseSink` value, and expose
`processing-deadline` as their only pacing property. `syncsink` defaults to zero. A
sink with `sync=false` reports nothing. GStreamer shortens the allowance when it exceeds the
path's maximum latency. g2g does not, since the runner never enforces the maximum.

The DAG runner folds every node that carries an element: sources, transforms, sinks,
fan-ins and demuxes. A fan-in contributes `MultiInputElement::latency()` the way a
transform contributes its own, so a `fallbackswitch` declares its stall slack there.
A demux contributes `MultiOutputElement::latency()`, added once at the demux node,
so every output branch carries it, and a fan-out source contributes
`MultiOutputSource::latency()`. A tee is structural and contributes nothing.

A demux only learns what it holds once media flows, and a decoder only learns its
reorder depth from the stream's parameter sets, so the fold is kept for the run
instead of computed once. Each demux and transform arm reads its element's
`latency()` after every `process` and compares it with the last report it published, so an
unchanged value costs a comparison and no lock. On a change the arm stores the
report in the run's per-node table, folds the startup topology again under that
table's lock, and stores the new minimum into the `ClockSync` every sink holds.
`ClockSync` keeps the minimum in an `Arc<AtomicU64>` shared by all its clones, the
way `ElectedClock` reaches sinks already inside their arms, so the next deadline a
sink computes includes it. `RunStats::latency` reports the last fold, and liveness
stays what the startup fold decided. An element a `GraphMutator` splices in takes
no part in the fold, so its arm publishes nothing.

A source can learn its latency mid-run too, as `remotewtsrc` does from its first
datagram. It calls `OutputSink::latency_changed` on its output, and the graph
runner's source arm publishes the report into the same table. The linear runner
and spliced-in sources ignore the call. Wrapper sinks inside `gaplesssrc` and
`fallbacksrc` forward it to the arm.

A video decoder reports the pictures it holds back times the frame period
(`LatencyReport::held_pictures`, 25 fps when the rate is unknown, as GStreamer
assumes). Decoders that reorder through `ReorderBuffer` count the stream's reorder
depth. openh264, Media Foundation and MediaCodec reorder inside the codec, so
`HeldPictures` counts the most units fed and not yet output since the last flush.

`tsdemux` keeps each PES until the next one on its PID starts, so its fan-out
latches the decode-time step between the first two timestamped units on each audio
or video port and reports the largest. A step longer than the 0.7 s MPEG-TS allows
between timestamps is a discontinuity and is ignored, and subtitle and KLV ports
are left out because a sparse stream's gap says nothing about the media.
`mpegpsdemux` reframes video on picture start codes, so it holds one picture and
reports the frame period of the last sequence header.
`oggdemux` emits a page's packets once the whole page has parsed, so each port
latches the summed packet durations of its first audio page and the fan-out
reports the largest. Header pages do not count, a chained file keeps the first
chain's value, and a page longer than 2 s, twice the page duration ffmpeg cuts
by default, is ignored.
`mp4demux` keeps a fragment's `moof` until its `mdat` lands and then emits the
whole fragment, so each port latches the span of its track's samples in the
first fragment that carries them, from the earliest presentation time to the
latest end. A span over 30 s is ignored. A progressive file is parsed whole at
`Eos` and reports zero, since adding the file's length to every deadline would
pace nothing.

The fold follows paths, not the node list. Each node's upstream aggregate is its
inputs' merged, plus its own contribution (`LatencyReport::combine`, the sum a
chain has always used). Where branches meet, they merge instead of summing
(`LatencyReport::join_branches`): a fan-in cannot produce until its slowest branch
delivers, so the minimums take the larger, and the branch that overflows first sets
the ceiling, so an unbounded branch never lifts a finite one. The run's figure
merges the same way over its sinks, GStreamer's rule for aggregating a latency
query across a bin. A branched graph therefore reports the slowest path rather than
the sum of every element in it, and a fan-in has the aggregate of the branches
feeding it, which is what a per-pad or minimum-upstream figure has to be measured
against.

The aggregate's `live` flag does not only fold into the sink's `ClockSync`, it also
reaches every element: each runner calls `AsyncElement::configure_liveness`, and
`MultiInputElement::configure_liveness` on a fan-in and `MultiOutputElement::configure_liveness`
on a fan-out in a graph, after the fold and before any arm starts, unconditionally, so a path with no live source
is told `false` rather than left to assume one. A `GraphMutator` splice hands the
run's flag to the spliced element beside its caps. The graph runner also hands
each element the folded latency of the path into it, its own included, through
`configure_path_latency`, which `ipcpipelinesink` sends to the process it feeds. The demuxers
read the liveness to decide whether to wait for every track's start
([runtime.md](runtime.md)), and `ffmpegdec` picks its threads from it: `thread-type=auto` resolves to slice threading off a live source and to
frame threading otherwise, gst-libav's rule, which trades the `thread_count - 1`
pictures libavcodec then holds back for throughput when nothing is pacing the
stream. The fold reads `latency()` first, so the pictures a decoder starts holding
because of the answer are not in that run's reported aggregate.

A first-frame anchor is `clock.now_ns() - running_time`, and a stream whose PTS
epoch runs ahead of the elected clock's puts that below zero: an audio `DriftClock`
reads the playout position, seconds since the device opened, while an HLS feed's
PTS is the publisher's uptime, hours. `PresentationPacer` keeps `anchor_ns` as an
`i64` for exactly that case, clamping only the finished deadline at zero, so a
video sink slaved to an audio master presents its first frame on arrival rather
than holding it for the difference between the two epochs.

## Deadline telemetry

`WaylandSink` asks the compositor for `wp_presentation` feedback on every frame it
commits, and the compositor reports the time the frame reached the screen or that
it was discarded. Presented and discarded feedback are the sink's presented and
dropped counts, and the latency sample is the presentation time minus the frame's
arrival. The sink moves the presentation time onto the elected clock by reading
that clock and adding the presentation time's offset from now on the compositor's
clock, which mutter can report as later than the feedback's arrival, then records the signed difference from that frame's deadline
(`PresentationPacer::last_deadline_ns`, captured where `judge` derived it, so the
reading is against the anchor the frame was actually held to). At end of stream
the sink waits for the feedback of the frames it has committed, until 250 ms pass
with no feedback, since a compositor sends none for a surface it is not painting,
and counts the frames still without feedback as dropped.

When the compositor offers both `wp_fifo_v1` and `wp_commit_timing_v1` (mutter
does, Weston 13 does not), `WaylandSink` stops waiting for frame callbacks and
commits each frame with a fifo barrier and the deadline, moved onto the
compositor's clock, as its target time. The compositor then shows it at the first
refresh at or after the target. On a 30 Hz mutter desktop, 60 frames of
`videotestsrc` in a release build land a median 3 to 15 ms after their deadlines,
depending on the phase of the deadlines against the refresh, against 15 to 21 ms
when the sink commits at the deadline and waits for frame callbacks. Without both
protocols the sink commits and waits for the frame callback.

The sink gives the pacer the time a frame takes from commit to the screen through
`PresentationPacer::set_present_delay_ns`. `judge` wakes the sink that long before
the deadline, and drops a frame when the clock plus the delay is past the deadline
by more than `max-lateness`. With timed commits the delay is the refresh the last
feedback reported, since the compositor holds an earlier commit until its target.
Without them it is the median commit-to-screen time of the last 30 presented
frames. On the STM32MP257 under Weston 13, 60 frames of `videotestsrc` land a
median 10 to 30 ms after their deadlines with the delay, against 50 to 60 ms
without it, and the earliest 5% land up to 7 ms before the deadline.
`deadline_error_samples()` returns the run's samples, capped like the latency
samples and empty for an unpaced sink. In an A/V graph the elected clock is the
audio sink's, which makes the series the video-against-audio sync error: its p95 is
the presentation jitter and its drift across a long run is lip sync.
`g2g-plugins/tests/av_lipsync_soak.rs` is the live harness that bounds both over a
real display and a real audio device.

A frame that misses its deadline looks the same whether the sink is presenting
early or the feed is arriving late, so the deadline error alone cannot name the
culprit. Under `G2G_DEBUG=WaylandSink` the sink prints one line a second holding
the elected clock, the frame PTS and the frame deadline as cumulative differences
against this host's monotonic clock, next to that frame's pacer wait and its age
since the source stamped it. An elected clock running at the wrong rate moves the
first, a presentation anchor moving under the stream separates the third from the
second, and a feed delivering slower than the media rate it stamps leaves all three
flat while the age decays toward zero, and only once it reaches zero does the media
line sag away from the clock line, which is where the late drops start.
`PipeWireSink` prints the master clock's own discipline, playout position, fitted
slope and window depth, once a second under `G2G_DEBUG=PipeWireSink`, which is the
same question asked at the source of the timeline.

## Upstream QoS

Upstream QoS carries that lateness back to the producer so it sheds load too, not
just the sink. It rides the same per-link reverse channel as `Reconfigure`: a sink
returns a `QosMessage` from `AsyncElement::take_qos`, the runner stores it into the
incoming link's reverse `QosSlot`, and the producer observes it as
`PushOutcome::Qos` on its next push. Reconfigure wins when both are pending, and
QoS is advisory and never holds the packet back. `PresentationPacer` originates it
on a late-drop, and on a presented frame at most once per
`UPSTREAM_QOS_INTERVAL_NS` (100 ms) with the frame's signed jitter, so a producer
also learns when the sink is on time again. A sink that learns when its frames
reached the screen passes the latest on-screen error to
`PresentationPacer::record_presented_error_ns`, and the periodic report carries
that as its jitter instead. `WaylandSink` does, from presentation feedback. `VideoTestSrc` reacts to a positive
jitter by skipping about `jitter / frame_period` frames, advancing PTS without
generating them.

Relaying through a transform carries the report the rest of the way to the source
in a multi-element pipeline. A transform observes a downstream QoS as a
`PushOutcome::Qos` inside `process`, but that outcome is discarded by a generic
transform, and the runner rather than the element owns the reverse slots, so the
relay is runner-mediated: the runner wires the transform's output `SenderSink` with
a relay handle to its input link's `QosSlot` (`relay_qos_to`). When the output
adapter then sees a downstream QoS it stores it onto the input link instead of
surfacing it, so the upstream neighbour observes it on its next push, and across N
transforms the report walks one hop at a time back to the source. The element's
`process` is unaffected. A tee and a demux relay the same way onto their one input
link, and a muxer onto every input link, so a report from a sink behind a
`streamdemux` reaches the element between the muxer and the demux, and the
decoders above the muxer.

Acting on the report is the other half. An element that returns `true` from
`AsyncElement::handles_qos` observes the report as `PushOutcome::Qos` from its own
`push` and sheds work itself, the same opt-out `handles_keyframe_requests` and
`handles_bitrate_requests` give an encoder. By default such an element is not
relayed past. One that also returns `true` from `AsyncElement::relays_qos` gets
both: the output adapter stores the report onto the input link and surfaces it.

`pyelement` does that under its `qos` property, on by default, and relays the
report, so every element above it sheds work too, as a GStreamer QoS event
travels through every element. A detector upstream of an overlay pyelement
then drops a late frame before inference instead of the overlay dropping its
result.

`GstBaseTransform` drops every frame up to the late frame's running time plus its
jitter, which for an element slower than the stream picks the frame due right
now, and that frame is late again by one run when it reaches the sink, so the display freezes.
`pyelement` instead reads every report, early or late, as the sink's clock, the
frame's running time plus its signed jitter, at the moment the sink judged the
frame, which the report carries as `taken_ns` since the relay delivers it one push
per element later. `pyelement` drops nothing while the sink's latest report is on
time or early. After a late report it drops a frame, before any Python call, when
the frame's end, its running time plus its duration or the caps frame period, plus the
sink's 5 ms bound is below that clock advanced
to now plus the hosted element's last run time, that is when the frame would reach
the sink later than the sink accepts. The report also carries
`downstream_proc_ns`, the processing time of the elements it crossed on the way
up: each relaying output adapter adds its element's compute time on the latest
`process()` call that pushed a frame, and an element sees the report before its
own time is added. `pyelement` adds that sum, so a detector ahead of a pose model
and an overlay drops a frame that its own run would deliver on time but the
stages below it would not. Time the frame will wait in queues further
down is left out: the frames queued ahead of it have earlier running times, so a
paced sink shows them before this one comes due. Counting that wait drops every
frame of a live stream once the queues drain, because a dropped frame reaches no
sink and so no report arrives to correct the estimate. The last run time counts
only for 100 ms after that run (`RUN_TIME_STALE_AFTER_NS`): a dropped frame never
runs, so one run that ran long would otherwise drop every frame after it. A hosted
detector slower than the stream then runs on the frames the display can still
show, one every run time, instead of turning playback into slow motion. A flush
forgets the clock.

`FfmpegVideoDec` does that under its `qos` property: a report arms a skip budget of
`jitter / frame_period` pictures, capped by `max-skip-frames`, during which the
codec context runs with `AVDISCARD_NONREF`, so libavcodec stops decoding the
pictures nothing references. Decode cost drops without touching a reference chain,
so every frame still emitted is bit-identical to a full decode, and the budget
counting down to zero is the recovery. It is wired in the bespoke
`run_source_transform_sink` runner and in the DAG runner (`run_graph` and
`run_linear_chain`, which the `WaylandSink` demo uses), so the sink's own load-shed
reaches the source through interior transforms such as an overlay or a convert.
