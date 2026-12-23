// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::caps::Caps;
use crate::clock::{ClockCandidate, ClockSync};
use crate::error::G2gError;
use crate::format_element::{CapsConstraint, CapsPreferences};
use crate::frame::PipelinePacket;
use crate::memory::{DomainSet, GpuDevice, MemoryDomainKind};
use crate::meta::OrientationSet;
use crate::progress::SinkPosition;
use crate::property::{ElementMetadata, PropError, PropValue, PropertySpec};
use crate::query::{AllocationParams, LatencyReport};

#[cfg(feature = "multi-thread")]
pub trait ElementBound: Send {}
#[cfg(feature = "multi-thread")]
impl<T: Send> ElementBound for T {}

#[cfg(not(feature = "multi-thread"))]
pub trait ElementBound {}
#[cfg(not(feature = "multi-thread"))]
impl<T> ElementBound for T {}

/// Boxed future alias for dyn-safe async methods in element / sink traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Downstream-originated request to renegotiate caps. Travels upstream
/// along a link's reverse channel and is surfaced to the producing element
/// as a [`PushOutcome::Reconfigure`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Reconfigure {
    /// Downstream proposes specific replacement caps (Phase 3 counter).
    Propose(Caps),
    /// Downstream wants renegotiation but has no specific proposal —
    /// the upstream element picks freely. Equivalent to GStreamer's
    /// bare RECONFIGURE event.
    Renegotiate,
    /// Downstream needs a keyframe now (no caps change): an encoder should emit
    /// an IDR / key frame on its next output. Originated by a WebRTC egress sink
    /// on a remote PLI (Picture Loss Indication) and carried up the reverse
    /// channel to the encoder. The GStreamer `GstForceKeyUnit` upstream-event
    /// analog.
    ForceKeyframe,
    /// The sink downstream applies an
    /// `OrientationMeta` itself for the orientations in the set, so a rotation
    /// upstream by one of them should attach the descriptor rather than remap
    /// the pixels. Sent once by a display sink that can turn a buffer for free
    /// (a Wayland `set_buffer_transform`, a KMS plane rotation) before the first
    /// frame is pulled, and relayed past any transform that does not answer it
    /// (see [`AsyncElement::handles_orientation`]).
    AbsorbOrientation(OrientationSet),
    /// The receiver lost the frames from `from_pts_ns` on: an encoder that can
    /// should predict its next frame only from references older than that, and
    /// an encoder that cannot sends a key frame instead. A Moonlight client asks
    /// for this in place of a key frame when its decoder supports it.
    InvalidateReferences { from_pts_ns: u64 },
}

/// Downstream-originated quality-of-service signal: a synchronising sink dropped
/// a late frame, or reports how early or late it presented one, at most once per
/// `UPSTREAM_QOS_INTERVAL_NS`. Travels upstream along a link's reverse channel
/// and is surfaced to the producing element as a [`PushOutcome::Qos`], so a
/// source / decoder can shed load (skip frames) to let the pipeline catch up.
/// The GStreamer QoS event analog (the
/// [`BusMessage::Qos`](crate::BusMessage::Qos) report is the out-of-band sibling
/// the application observes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QosMessage {
    /// How far past its deadline the frame was, ns. Positive is late (behind
    /// the clock), negative early. On a late report the producer skips roughly
    /// this much stream time to catch up.
    pub jitter_ns: i64,
    /// Running time (PTS) of the judged frame, for reference.
    pub running_time_ns: u64,
    /// `metrics::monotonic_ns` when the sink judged the frame, 0 without `std`.
    pub taken_ns: u64,
    // summed processing time of the elements the report crossed from the sink, queue waits left out
    pub downstream_proc_ns: u64,
}

/// Cumulative presentation counters a paced sink kept over a run, read via
/// [`AsyncElement::presentation_stats`] once the sink's arm ends. `consumed`
/// alone can't say whether frames actually reached the display on time; these
/// counters split it into shown vs shed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PresentationStats {
    /// Frames the sink actually presented (e.g. committed and acknowledged by
    /// the display server).
    pub presented: u64,
    /// Frames overwritten before they ever painted (a `DropOldest` pacing
    /// policy under a slow consumer).
    pub dropped: u64,
    /// Frames discarded by QoS late-drop (past their deadline beyond the
    /// configured bound).
    pub late_dropped: u64,
}

/// Outcome of pushing a packet downstream. Sources and transforms must
/// react to `Reconfigure` before pushing any further data; terminal sinks
/// and intermediate adapters that can't renegotiate may ignore it. `Qos` is
/// advisory: the packet still flowed, but the producer may shed load.
#[derive(Debug, Clone, PartialEq)]
pub enum PushOutcome {
    /// Downstream accepted the packet; continue normally.
    Accepted,
    /// Downstream signaled a reconfigure request between this push and
    /// the previous one. The producer should handle the request before
    /// pushing further `DataFrame`s.
    Reconfigure(Reconfigure),
    /// Downstream reports its lateness (a sink dropped a late frame, or the
    /// periodic report of a presented one). Advisory: the producer may skip
    /// ahead to shed load. Reconfigure takes priority when both are pending
    /// (negotiation correctness over QoS).
    Qos(QosMessage),
    /// Downstream reports a target send bitrate in bits/second (a WebRTC sink
    /// relaying its congestion-control / BWE estimate). Advisory: an encoder
    /// upstream should retarget its bitrate. Lowest priority of the reverse
    /// signals (Reconfigure > Qos > Bitrate); a held estimate surfaces on a
    /// later push, and BWE updates far slower than the frame rate. A target of
    /// `0` is the shed-layer idle hint: the consumer downstream is
    /// discarding this stream (a starved simulcast layer), so the encoder
    /// should mostly stop encoding until a non-zero target resumes it.
    Bitrate(u32),
}

/// Downstream output for elements. Push is async so backpressure-aware
/// implementations can await downstream capacity instead of erroring on a
/// full link. The required method is the poll form, so a push through a
/// `dyn OutputSink` costs no heap: `push` wraps it in the concrete
/// [`PushFuture`] (provided here for concrete sinks and on the trait object
/// for `&mut dyn OutputSink` callers, so `out.push(pkt).await` reads the same
/// either way).
pub trait OutputSink {
    /// Drive one packet toward downstream. `packet` is `Some` until this
    /// implementation commits it (or resolves it early: a probe drop, a
    /// pre-send reconfigure); the caller re-polls with the same slot until
    /// `Ready`. Taking the packet on an early outcome matches the old
    /// by-value push, where an unsent packet was dropped with the future.
    fn poll_push(
        &mut self,
        cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>>;

    /// Discard any phase a cancelled earlier push left behind. Runs once per
    /// [`PushFuture`] construction; stateless sinks keep the no-op.
    fn begin_push(&mut self) {}

    fn latency_changed(&mut self, _latency: LatencyReport) {}
}

/// `push` for concrete (sized) sinks. Separate from [`OutputSink`] because a
/// provided method there is ambiguous against the inherent `push` on the
/// trait object (an inherent impl on `dyn` does not shadow trait methods).
pub trait OutputSinkExt: OutputSink + Sized {
    fn push(&mut self, packet: PipelinePacket) -> PushFuture<'_, Self> {
        self.begin_push();
        PushFuture {
            sink: self,
            packet: Some(packet),
        }
    }
}

impl<S: OutputSink> OutputSinkExt for S {}

impl<'e> dyn OutputSink + 'e {
    /// [`OutputSinkExt::push`] for trait objects (the provided method needs
    /// `Self: Sized`).
    pub fn push(&mut self, packet: PipelinePacket) -> PushFuture<'_, dyn OutputSink + 'e> {
        self.begin_push();
        PushFuture {
            sink: self,
            packet: Some(packet),
        }
    }
}

/// The packets one element sends, kept to hand to the next element.
#[derive(Debug, Default)]
pub struct CollectedPackets {
    pub packets: Vec<PipelinePacket>,
}

impl OutputSink for CollectedPackets {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.packets
            .push(packet.take().expect("poll_push without a packet"));
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

/// Concrete future behind [`OutputSinkExt::push`]: the packet slot
/// [`OutputSink::poll_push`] drains. No heap.
#[allow(missing_debug_implementations)]
pub struct PushFuture<'a, S: OutputSink + ?Sized> {
    sink: &'a mut S,
    packet: Option<PipelinePacket>,
}

impl<S: OutputSink + ?Sized> Future for PushFuture<'_, S> {
    type Output = Result<PushOutcome, G2gError>;

    fn poll(
        self: Pin<&mut Self>,
        cx: &mut core::task::Context<'_>,
    ) -> core::task::Poll<Self::Output> {
        let this = self.get_mut();
        this.sink.poll_push(cx, &mut this.packet)
    }
}

// Closed set: intentionally exhaustive (not #[non_exhaustive]); see STABILITY.md.
#[derive(Debug)]
pub enum ConfigureOutcome {
    Accepted,
    ReFixate(Caps),
}

impl ConfigureOutcome {
    /// Reject a mid-negotiation renegotiation request: at startup the caps handed
    /// to `configure_pipeline` are already fixated, so an element that answers
    /// `ReFixate` cannot be honored and is a hard error. Collapses the
    /// `if let ConfigureOutcome::ReFixate(_) = elem.configure_pipeline(..)? { return
    /// Err(FixationFailed) }` guard repeated across the runner startup paths.
    pub fn reject_refixate(self) -> Result<(), G2gError> {
        match self {
            ConfigureOutcome::Accepted => Ok(()),
            ConfigureOutcome::ReFixate(_) => Err(G2gError::FixationFailed),
        }
    }
}

/// A transform or sink element. `run_graph` negotiates its caps through
/// [`caps_constraint_as_transform`](Self::caps_constraint_as_transform) or
/// [`caps_constraint_as_sink`](Self::caps_constraint_as_sink), passes the solved
/// caps to [`configure_pipeline`](Self::configure_pipeline), then feeds each
/// packet to [`process`](Self::process). Sources implement `SourceLoop` instead.
pub trait AsyncElement: ElementBound {
    type ProcessFuture<'a>: Future<Output = Result<(), G2gError>> + 'a
    where
        Self: 'a;

    /// Returns the caps this element accepts for `upstream_caps`, or
    /// `Err(G2gError::CapsMismatch)`. `run_graph` never calls this on a
    /// transform or sink, at startup or on a mid-stream `CapsChanged`: it
    /// negotiates through the `caps_constraint_as_*` methods. A `GraphMutator`
    /// calls it when inserting the element into a running pipeline, and a launch
    /// line that expands an encoder calls it to decide whether a converter goes
    /// in front. Keep the answer consistent with the constraint.
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError>;

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError>;

    /// Receive this element's negotiated OUTPUT (source-pad) caps after the
    /// solve, alongside the input caps from [`AsyncElement::configure_pipeline`]. A
    /// geometry / format / rate-changing transform (videoscale, videoconvert,
    /// audioresample) uses this to take its target from a downstream capsfilter
    /// instead of its own properties, the gst caps-driven idiom. Default: no-op,
    /// so elements that don't need it (and runners that don't yet deliver it)
    /// are unaffected. Called only on transforms, with their single output
    /// link's caps; sources and sinks never receive it.
    fn configure_output(&mut self, _output_caps: &Caps) -> Result<(), G2gError> {
        Ok(())
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a>;

    /// This element's contribution to the pipeline latency query.
    /// Default: zero, non-live. Transforms that buffer (jitter buffers,
    /// reorder queues) and live sources override this; the linear runners
    /// fold the chain into `RunStats::latency`.
    fn latency(&self) -> LatencyReport {
        LatencyReport::ZERO
    }

    /// The path's aggregated liveness: the inbound half of the latency
    /// query, where [`latency`](Self::latency) is the outbound one. True when
    /// any element on the path is a live source. The runner calls this once on
    /// every element after it folds the chain and before the first `process`,
    /// unconditionally, so an all-offline path is told `false` rather than left
    /// to assume. An element that would trade output delay for throughput (a
    /// decoder choosing frame threading) reads it to decide. Default: ignore.
    fn configure_liveness(&mut self, _live: bool) {}

    #[cfg(all(feature = "runtime", feature = "std"))]
    fn configure_path_latency(&mut self, _path: crate::runtime::PathLatency) {}

    /// The memory domain of the frames this element emits on its output pad.
    /// Default [`System`](MemoryDomainKind::System); a GPU producer (a hardware
    /// decoder emitting into VRAM, a wgpu/CUDA bridge) overrides it. Surfaced
    /// per edge by the negotiate-only path so the DOT dump can mark the GPU /
    /// zero-copy links (it is not part of `Caps`; see design/caps.md).
    fn output_memory(&self) -> MemoryDomainKind {
        MemoryDomainKind::System
    }

    /// The full set of memory domains this element *can* emit on its output pad,
    /// not just its preferred one. The producer-capability half of the
    /// two-sided allocation-domain negotiation: the runner intersects it with the
    /// downstream consumers' acceptance set and settles on a single domain, so a
    /// decoder that can deliver to System *or* stay resident on the GPU lets the
    /// runner keep the frame copy-free when a downstream wants it. Default: just
    /// [`output_memory`](Self::output_memory), so a single-domain element
    /// negotiates exactly as before. A multi-domain producer overrides this.
    fn output_domains(&self) -> DomainSet {
        DomainSet::only(self.output_memory())
    }

    /// The memory domains this element can accept on its *input* pad, for
    /// the domain-converter auto-plug. Default [`DomainSet::ALL`] (no requirement,
    /// so no converter is forced); a domain-strict element (a CUDA encoder/sink
    /// that needs device-resident input) narrows it, and the auto-plug splices a
    /// converter when the upstream cannot produce a domain in this set. A pure
    /// pass-through element (a memory-domain converter, an aggregator) leaves it
    /// `ALL`. Caps-free so the splice runs before the caps solve.
    fn input_domains(&self) -> DomainSet {
        DomainSet::ALL
    }

    fn gpu_device(&self) -> Option<GpuDevice> {
        None
    }

    /// True when every frame leaves in the memory it arrived in, like a caps filter.
    fn output_domain_follows_input(&self) -> bool {
        false
    }

    /// Answer the upstream peer's allocation query: the buffer size,
    /// count, alignment, and memory domain this element needs allocated so a
    /// pool can be handed over without a copy. Default: no preference
    /// (`None`). A transform that has already received its own downstream
    /// proposal via [`configure_allocation`](Self::configure_allocation) can
    /// fold it in with [`AllocationParams::merge`].
    fn propose_allocation(&self, _caps: &Caps) -> Option<AllocationParams> {
        None
    }

    /// Receive the downstream peer's allocation proposal so this element
    /// can allocate its output buffers from a compatible pool. Default:
    /// ignore and allocate however the element sees fit.
    fn configure_allocation(&mut self, _params: &AllocationParams) {}

    /// Offer a clock to the pipeline's clock election. Default: none.
    /// Elements that pace to real hardware (an audio sink to its DAC) override
    /// this; the runner elects the highest-priority offered clock.
    fn provide_clock(&self) -> Option<ClockCandidate> {
        None
    }

    /// Receive the pipeline's elected clock + base time after election, so a
    /// sink can present each frame at its running-time deadline (PTS mapped
    /// through the active `Segment`) — the "use PTS to decide when to display"
    /// path. The runner calls this once before streaming, only when a clock was
    /// elected. Default: ignore (present as fast as backpressure allows, the
    /// pre-sync behaviour). See [`ClockSync`].
    fn set_clock_sync(&mut self, _sync: ClockSync) {}

    fn adopt_position(&mut self, position: SinkPosition) -> Option<SinkPosition> {
        Some(position)
    }

    /// Take any QoS signal this element wants to send upstream, consuming it. A
    /// synchronising sink that dropped a late frame, or presented one with its
    /// periodic report due, returns a [`QosMessage`] here. The runner forwards
    /// it onto the element's incoming link, where the producer observes it as
    /// [`PushOutcome::Qos`]. Called by the runner after each `process`.
    /// Default: nothing to send.
    fn take_qos(&mut self) -> Option<QosMessage> {
        None
    }

    /// Cumulative presentation counters a paced sink kept over the run, read by
    /// the runner once its arm ends and surfaced in `RunStats::per_element`. A
    /// display / audio sink that counts what it actually presented overrides
    /// this. Default: not a presenting sink.
    fn presentation_stats(&self) -> Option<PresentationStats> {
        None
    }

    /// Take any [`Reconfigure`] this element wants to send upstream, consuming
    /// it. The sink/transform analog of [`Self::take_qos`]: the runner forwards
    /// it onto the element's incoming link, where the producer observes it as
    /// [`PushOutcome::Reconfigure`]. The keyframe-request path uses this: a
    /// WebRTC egress sink that received a remote PLI returns
    /// [`Reconfigure::ForceKeyframe`] so the upstream encoder emits an IDR.
    /// Called by the runner after each `process`. Default: nothing to send.
    fn take_reconfigure(&mut self) -> Option<Reconfigure> {
        None
    }

    /// Take a target send bitrate (bits/second) this element wants to push
    /// upstream, consuming it. A WebRTC egress sink returns its latest
    /// congestion-control / BWE estimate here; the runner forwards it onto the
    /// incoming link, where the encoder observes it as [`PushOutcome::Bitrate`]
    /// and retargets. Called by the runner after each `process`. Default: none.
    fn take_bitrate(&mut self) -> Option<u32> {
        None
    }

    /// Whether this element consumes a downstream keyframe request
    /// (`PushOutcome::Reconfigure(ForceKeyframe)`) and a reference invalidation
    /// (`InvalidateReferences`) itself, i.e. it is an encoder that forces an IDR.
    /// Default `false`: the runner then relays the
    /// request onto the element's input link, so a PLI crosses any
    /// number of pass-through transforms (a parser between the encoder and a
    /// WebRTC sink) to reach the encoder.
    fn handles_keyframe_requests(&self) -> bool {
        false
    }

    /// As [`Self::handles_keyframe_requests`], for a downstream bitrate target
    /// (`PushOutcome::Bitrate`): an encoder that retargets returns `true`.
    fn handles_bitrate_requests(&self) -> bool {
        false
    }

    /// The orientations this sink applies from an
    /// `OrientationMeta` itself, i.e. the ones it can
    /// turn the picture by for free at present time. The runner sends
    /// [`Reconfigure::AbsorbOrientation`] with this set up this sink's input
    /// link before the first frame is pulled, so a `videoflip` upstream whose
    /// method is in the set attaches the descriptor instead of remapping pixels.
    /// Default empty: the flip realizes the rotation as it always did.
    fn absorbed_orientations(&self) -> OrientationSet {
        OrientationSet::EMPTY
    }

    /// Whether [`Reconfigure::AbsorbOrientation`] stops at this element instead
    /// of being relayed toward the source. `true` for `videoflip`, which answers
    /// it by switching to the descriptor, and for any transform whose output
    /// geometry is chosen in the buffer's stored coordinates (a crop), which
    /// would mean something different once the picture is turned. Default
    /// `false`: the advertisement crosses.
    ///
    /// An element that returns `true` sees the signal as
    /// [`PushOutcome::Reconfigure`] from its own `push`, and the pre-send check
    /// holds that packet back rather than enqueuing it, so it has to push the
    /// packet again.
    fn handles_orientation(&self) -> bool {
        false
    }

    /// Whether this element acts on a downstream QoS report itself, ie it sheds
    /// work when the sink is behind (a decoder skipping non-reference frames).
    /// Default `false`: `process` never sees the report. `true` surfaces it as
    /// [`PushOutcome::Qos`] from the element's own `push`. Whether the report
    /// also travels on toward the source is [`AsyncElement::relays_qos`].
    fn handles_qos(&self) -> bool {
        false
    }

    /// Whether the runner relays a downstream QoS report onto this element's
    /// input link, as well as surfacing it to this element when
    /// [`AsyncElement::handles_qos`] is `true`. Default `!handles_qos()`: a
    /// decoder that sheds non-reference frames keeps the report to itself. An
    /// element that drops whole frames on a report (a hosted Python element)
    /// returns `true`, so the elements upstream of it shed their work as well.
    fn relays_qos(&self) -> bool {
        !self.handles_qos()
    }

    /// Declares that this element changes the caps "domain" between its
    /// input and output: a decoder turns compressed bitstream into raw
    /// pixels, an encoder turns raw pixels into compressed bitstream, a
    /// format converter shifts color space, etc. Default: false.
    ///
    /// Currently informational. The runner uses a single linear caps
    /// cascade and the three workarounds documented in
    /// `architecture_caps_nego_debt` apply on its behalf. The planned
    /// caps redesign (Plan 2) will use this hint to split the pipeline
    /// into per-domain negotiation segments, eliminating the
    /// pass-through `intercept_caps` and deferred-configure dance that
    /// sinks downstream of a boundary currently rely on.
    ///
    /// Declaring this true today changes no behavior — it's a forward
    /// declaration so the redesign can roll out without simultaneously
    /// migrating every decoder.
    fn is_format_boundary(&self) -> bool {
        false
    }

    /// Derive the element's *output* caps from its negotiated input
    /// caps. Only consulted by the runner when `is_format_boundary()`
    /// is true. Default: pass input through (correct for non-boundary
    /// elements that don't change format).
    ///
    /// Boundary elements (decoders, encoders, format converters)
    /// override this to advertise their post-transform caps so the
    /// downstream segment can negotiate honestly. A decoder typically
    /// reads dims from the input caps (already populated from the
    /// stream's SPS / container header) and returns raw video caps at
    /// matching geometry.
    ///
    /// If the output caps genuinely can't be known until first decoded
    /// frame (rare for modern stream containers), return ranged caps
    /// here and emit a fixing `CapsChanged` mid-stream.
    fn propose_output_caps(&self, input: &Caps) -> Caps {
        input.clone()
    }

    /// The metadata [`Transform`](crate::meta::Transform) this element applies to
    /// per-frame metadata, or `None` to opt out (the default). When `Some(t)` the
    /// runner clones each input frame's metadata,
    /// [`propagate(t)`](crate::meta::FrameMetaSet::propagate)s it, and attaches
    /// the survivors to output frames whose own metadata is empty
    /// (element-authored meta is never overwritten). `None` means the element
    /// carries meta through itself (a pass-through forwarding the same frame) or
    /// produces none, so the runner does nothing. Association is exact for a
    /// 1-in-1-out transform; a pipelined element gets most-recent-input
    /// association. See design/ml.md.
    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<crate::meta::Transform> {
        None
    }

    /// The per-frame metadata this element wants attached to the frames it
    /// receives, the pull half of `meta_transform`'s push half. The
    /// runner unions the declaration into the allocation cascade travelling
    /// upstream, so a producer any number of hops away can ask
    /// `MetaRequests::wants` in
    /// [`configure_allocation`](Self::configure_allocation) and skip work nobody
    /// downstream reads. Default: nothing requested, so the element adds no
    /// meta to the cascade.
    ///
    /// Requesting a meta is a hint, never a guarantee: a consumer must still
    /// handle a frame arriving without it (no producer upstream may be able to
    /// attach one). Without the `metadata` feature
    /// [`MetaRequests`](crate::meta::MetaRequests) is a zero-sized empty set, so
    /// overriding this can only return the default.
    fn meta_requests(&self) -> crate::meta::MetaRequests {
        crate::meta::MetaRequests::new()
    }

    /// Declare this element's negotiation-time constraint
    /// when used as the **sink** of a chain. The default accepts anything.
    /// A sink that narrows what it takes overrides with `Accepts(CapsSet)`.
    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    /// The constraint `run_graph` negotiates this element with in the
    /// **transform** role. The default passes caps through unchanged. A
    /// transform that narrows or changes caps overrides with `Identity` /
    /// `Mapping` / `DerivedOutput` / `DerivedFields`.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    /// What this element is willing to pay for each alternative of the set its
    /// `caps_constraint_as_*` advertises. Default `None`: the alternatives are
    /// already in preference order and cost their index. An element overrides
    /// this to declare *equal* cost between alternatives it does not care
    /// about (so a neighbour's preference decides) or a gap wide enough that a
    /// neighbour's preference cannot pull the chain onto its fallback.
    /// A scaler can also prefer a width that preserves the input display aspect.
    fn caps_preferences(&self) -> Option<CapsPreferences> {
        None
    }

    /// The runtime properties this element type exposes, the GObject
    /// property-spec analog. Default: none. An element overrides this (and
    /// [`set_property`](Self::set_property) / [`get_property`](Self::get_property))
    /// to be settable by name from a `gst-launch` pipeline or inspectable by a
    /// `gst-inspect` dump. The `with_*` builders remain the zero-cost
    /// construction path; this is the string-keyed runtime face.
    fn properties(&self) -> &'static [PropertySpec] {
        &[]
    }

    /// Static introspection metadata for this element type: the
    /// `gst-inspect` "Factory Details" (long-name / classification / description
    /// / author). Default: empty, like [`properties`](Self::properties). An
    /// element overrides it with a `const ElementMetadata` to document itself.
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::default()
    }

    /// Receive this instance's log name, assigned by the runner as
    /// `<category>N`. Default: ignore. An element that logs about itself stores
    /// it and returns it from its [`LogSource`](crate::log::LogSource) so its log
    /// lines carry the instance name.
    fn set_instance_name(&mut self, _name: alloc::string::String) {}

    /// Receive the run's message bus, the [`SourceLoop::set_bus`](crate::runtime::SourceLoop::set_bus)
    /// counterpart for a transform or sink, so an element can post out of band
    /// (a `metasink` posting each record it writes). Only the graph runner hands
    /// it out, and only when the run has a bus. Default: ignore.
    #[cfg(feature = "runtime")]
    fn set_bus(&mut self, _bus: crate::bus::BusHandle) {}

    // sends what is held from earlier frames, under the caps and segment they came with. The runner calls it before
    // `configure_pipeline` with changed caps and before a new `Segment`, never at `Eos`
    fn finish_timeline<'a>(
        &'a mut self,
        _out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        None
    }

    // forgets everything that came from earlier frames, after `finish_timeline` and before a `Flush`
    fn reset_timeline(&mut self) {}

    // the controller of a stateful run, for an element that relays the pipeline state elsewhere
    #[cfg(feature = "runtime")]
    fn set_state_controller(&mut self, _state: crate::runtime::StateController) {}

    // the run's position and duration, for an element that relays them elsewhere
    #[cfg(feature = "runtime")]
    fn set_progress(&mut self, _progress: crate::runtime::PipelineProgress) {}

    // how this element serves a time seek, `None` when it cannot
    #[cfg(feature = "runtime")]
    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        None
    }

    // called only when `seek_route` is `UpstreamBytes`
    #[cfg(feature = "runtime")]
    fn set_seek(
        &mut self,
        _app: crate::runtime::SeekController,
        _upstream: crate::runtime::SeekController,
    ) {
    }

    // called only when `seek_route` is `Buffered`
    #[cfg(feature = "runtime")]
    fn set_buffered_seek(&mut self, _app: crate::runtime::SeekController) {}

    // where the runtime puts the content keys a source upstream fetches, `None` when this element decrypts nothing
    #[cfg(feature = "runtime")]
    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        None
    }

    // called only when `seek_route` is `ByteRelay` and a demuxer behind this element seeks
    #[cfg(feature = "runtime")]
    fn set_byte_relay(&mut self, _upstream: crate::runtime::SeekController) {}

    // the pipeline's seek controller, for an element that passes on seeks made in another process
    #[cfg(feature = "runtime")]
    fn relay_seeks(&mut self, _app: crate::runtime::SeekController) {}

    // a sink that completes its output at Eos, so a seek after the end cannot continue it
    fn finalizes_on_eos(&self) -> bool {
        false
    }

    /// Override this instance's log category, which is otherwise the
    /// element type name. Default: ignore. An element that logs about itself
    /// stores it (in a [`LogName`](crate::log::LogName)) and returns it from
    /// `LogSource::log_category_override`, so `G2G_DEBUG` filtering keys off the
    /// override for this instance while its siblings keep the type category.
    fn set_log_category(&mut self, _category: alloc::string::String) {}

    /// Set a property by name. Default: every name is
    /// [`PropError::Unknown`] (no properties). An overriding element validates
    /// the value kind against its [`properties`](Self::properties) spec and
    /// applies it.
    fn set_property(&mut self, _name: &str, _value: PropValue) -> Result<(), PropError> {
        Err(PropError::Unknown)
    }

    /// Read a property back by name. Default: `None`. Overriding elements
    /// return the current value for a known property.
    fn get_property(&self, _name: &str) -> Option<PropValue> {
        None
    }

    /// The log category for this element: its short type name by
    /// default, the `G2G_DEBUG` filtering key. A wrapper that erases another
    /// element forwards the inner one's category instead.
    fn log_category(&self) -> &'static str {
        crate::log::short_type_name::<Self>()
    }
}

/// Dyn-safe variant of [`AsyncElement`] for plugin registries on `std` targets.
/// `no_std` graphs use the monomorphised `AsyncElement` directly.
#[cfg(feature = "std")]
pub trait DynAsyncElement: ElementBound {
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError>;

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError>;

    /// Dyn-safe mirror of [`AsyncElement::configure_output`]. Defaults to
    /// no-op so unaffected erased elements need not implement it.
    fn configure_output(&mut self, _output_caps: &Caps) -> Result<(), G2gError> {
        Ok(())
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> core::pin::Pin<alloc::boxed::Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn finish_timeline<'a>(
        &'a mut self,
        _out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        None
    }

    fn reset_timeline(&mut self) {}

    /// Dyn-safe mirror of [`AsyncElement::caps_constraint_as_sink`], so a
    /// `Box`-erased branch sink (fan-out Phase C FO-2) can be re-solved
    /// against its declared constraint on a mid-stream `CapsChanged`.
    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_>;

    /// Dyn-safe mirror of [`AsyncElement::caps_constraint_as_transform`], so
    /// an interior element of an N-element linear chain (`run_linear_chain`)
    /// declares its transform constraint to the solver while erased.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_>;

    /// Dyn-safe mirror of [`AsyncElement::caps_preferences`], so an erased
    /// element's declared per-alternative costs reach the solver. Defaults to
    /// `None` (cost = alternative index), matching `AsyncElement`.
    fn caps_preferences(&self) -> Option<CapsPreferences> {
        None
    }

    /// Dyn-safe mirror of [`AsyncElement::propose_allocation`], so a
    /// `Box`-erased branch sink can re-derive its own pool on a mid-stream
    /// caps change (fan-out element-local α).
    fn propose_allocation(&self, caps: &Caps) -> Option<AllocationParams>;

    /// Dyn-safe mirror of [`AsyncElement::configure_allocation`].
    fn configure_allocation(&mut self, params: &AllocationParams);

    /// Dyn-safe mirror of [`AsyncElement::latency`], so a buffering interior
    /// element of an N-element chain (`run_linear_chain`) contributes to the
    /// runner's latency fold. Defaults to zero, matching `AsyncElement`.
    fn latency(&self) -> LatencyReport {
        LatencyReport::ZERO
    }

    /// Dyn-safe mirror of [`AsyncElement::configure_liveness`], so an erased
    /// element is told whether the path it sits on is live. Defaults to ignore.
    fn configure_liveness(&mut self, _live: bool) {}

    #[cfg(feature = "runtime")]
    fn configure_path_latency(&mut self, _path: crate::runtime::PathLatency) {}

    /// Dyn-safe mirror of [`AsyncElement::output_memory`]. Default
    /// [`System`](MemoryDomainKind::System).
    fn output_memory(&self) -> MemoryDomainKind {
        MemoryDomainKind::System
    }

    /// Dyn-safe mirror of [`AsyncElement::output_domains`]. Default
    /// `only(output_memory())`.
    fn output_domains(&self) -> DomainSet {
        DomainSet::only(self.output_memory())
    }

    /// Dyn-safe mirror of [`AsyncElement::input_domains`]. Default
    /// [`DomainSet::ALL`].
    fn input_domains(&self) -> DomainSet {
        DomainSet::ALL
    }

    fn gpu_device(&self) -> Option<GpuDevice> {
        None
    }

    fn type_name(&self) -> &'static str {
        core::any::type_name::<Self>()
    }

    fn output_domain_follows_input(&self) -> bool {
        false
    }

    /// Dyn-safe mirror of [`AsyncElement::meta_transform`]. Default `None`.
    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<crate::meta::Transform> {
        None
    }

    /// Dyn-safe mirror of [`AsyncElement::meta_requests`]. Default: nothing
    /// requested.
    fn meta_requests(&self) -> crate::meta::MetaRequests {
        crate::meta::MetaRequests::new()
    }

    /// Dyn-safe mirror of [`AsyncElement::provide_clock`], so an interior
    /// element that paces to hardware joins the runner's clock election.
    /// Defaults to none.
    fn provide_clock(&self) -> Option<ClockCandidate> {
        None
    }

    /// Dyn-safe mirror of [`AsyncElement::set_clock_sync`], so an erased sink
    /// receives the elected clock + base time. Defaults to ignore.
    fn set_clock_sync(&mut self, _sync: ClockSync) {}

    fn adopt_position(&mut self, position: SinkPosition) -> Option<SinkPosition> {
        Some(position)
    }

    /// Dyn-safe mirror of [`AsyncElement::take_qos`], so an erased sink can send
    /// a QoS signal upstream. Defaults to nothing.
    fn take_qos(&mut self) -> Option<QosMessage> {
        None
    }

    /// Dyn-safe mirror of [`AsyncElement::presentation_stats`], so the runner
    /// can read an erased sink's presentation counters at end of run.
    fn presentation_stats(&self) -> Option<PresentationStats> {
        None
    }

    /// Dyn-safe mirror of [`AsyncElement::take_reconfigure`], so an erased sink
    /// can request a keyframe / renegotiation upstream. Defaults to nothing.
    fn take_reconfigure(&mut self) -> Option<Reconfigure> {
        None
    }

    /// Dyn-safe mirror of [`AsyncElement::take_bitrate`], so an erased sink can
    /// push a target bitrate upstream. Defaults to nothing.
    fn take_bitrate(&mut self) -> Option<u32> {
        None
    }

    /// Dyn-safe mirror of [`AsyncElement::handles_keyframe_requests`].
    fn handles_keyframe_requests(&self) -> bool {
        false
    }

    /// Dyn-safe mirror of [`AsyncElement::handles_bitrate_requests`].
    fn handles_bitrate_requests(&self) -> bool {
        false
    }

    /// Dyn-safe mirror of [`AsyncElement::absorbed_orientations`].
    fn absorbed_orientations(&self) -> OrientationSet {
        OrientationSet::EMPTY
    }

    /// Dyn-safe mirror of [`AsyncElement::handles_orientation`].
    fn handles_orientation(&self) -> bool {
        false
    }

    /// Dyn-safe mirror of [`AsyncElement::handles_qos`].
    fn handles_qos(&self) -> bool {
        false
    }

    /// Dyn-safe mirror of [`AsyncElement::relays_qos`].
    fn relays_qos(&self) -> bool {
        !self.handles_qos()
    }

    /// Dyn-safe mirror of [`AsyncElement::properties`], so a `gst-inspect` dump
    /// and the `gst-launch` parser can introspect / set an erased element.
    fn properties(&self) -> &'static [PropertySpec] {
        &[]
    }

    /// Dyn-safe mirror of [`AsyncElement::metadata`], so a `gst-inspect` dump can
    /// read an erased element's "Factory Details". Defaults to empty.
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::default()
    }

    /// The log category for this erased element: its short type name by
    /// default (the blanket impl fills it from `core::any::type_name`), so the
    /// runner can name (`<category>N`) and log about any element. Filtering key.
    fn log_category(&self) -> &'static str {
        "element"
    }

    /// Dyn-safe mirror of [`AsyncElement::set_instance_name`], so the runner can
    /// name an erased element instance for logging.
    fn set_instance_name(&mut self, _name: alloc::string::String) {}

    /// Dyn-safe mirror of [`AsyncElement::set_bus`].
    #[cfg(feature = "runtime")]
    fn set_bus(&mut self, _bus: crate::bus::BusHandle) {}

    #[cfg(feature = "runtime")]
    fn set_state_controller(&mut self, _state: crate::runtime::StateController) {}

    #[cfg(feature = "runtime")]
    fn set_progress(&mut self, _progress: crate::runtime::PipelineProgress) {}

    #[cfg(feature = "runtime")]
    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        None
    }

    #[cfg(feature = "runtime")]
    fn set_seek(
        &mut self,
        _app: crate::runtime::SeekController,
        _upstream: crate::runtime::SeekController,
    ) {
    }

    #[cfg(feature = "runtime")]
    fn set_buffered_seek(&mut self, _app: crate::runtime::SeekController) {}

    #[cfg(feature = "runtime")]
    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        None
    }

    #[cfg(feature = "runtime")]
    fn set_byte_relay(&mut self, _upstream: crate::runtime::SeekController) {}

    #[cfg(feature = "runtime")]
    fn relay_seeks(&mut self, _app: crate::runtime::SeekController) {}

    fn finalizes_on_eos(&self) -> bool {
        false
    }

    /// Dyn-safe mirror of [`AsyncElement::set_log_category`].
    fn set_log_category(&mut self, _category: alloc::string::String) {}

    /// Dyn-safe mirror of [`AsyncElement::set_property`]. Defaults to "no
    /// properties" so a hand-written `DynAsyncElement` need not implement it; the
    /// blanket `impl<T: AsyncElement>` overrides it to forward to the element.
    fn set_property(&mut self, _name: &str, _value: PropValue) -> Result<(), PropError> {
        Err(PropError::Unknown)
    }

    /// Dyn-safe mirror of [`AsyncElement::get_property`]. Defaults to `None`; the
    /// blanket impl forwards to the element.
    fn get_property(&self, _name: &str) -> Option<PropValue> {
        None
    }

    /// Consume this element into its graph-runner transform arm. The
    /// blanket impl monomorphizes the arm loop over the concrete element type,
    /// so the per-frame `process` future is unboxed: the one box is this
    /// method's returned arm future, once per run. Implementations outside the
    /// blanket cannot build the runner's `TransformArmIo`; implement
    /// [`AsyncElement`] instead.
    #[cfg(feature = "runtime")]
    #[doc(hidden)]
    fn drive_transform_arm<'s>(
        self: alloc::boxed::Box<Self>,
        io: crate::runtime::TransformArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's;

    /// As [`Self::drive_transform_arm`], for the sink arm.
    #[cfg(feature = "runtime")]
    #[doc(hidden)]
    fn drive_sink_arm<'s>(
        self: alloc::boxed::Box<Self>,
        io: crate::runtime::SinkArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's;

    // As `drive_transform_arm` on a borrow, so a lent element comes back when its
    // arm ends. Only the blanket impl over `AsyncElement` can drive one.
    #[cfg(feature = "runtime")]
    #[doc(hidden)]
    fn drive_transform_arm_borrowed<'s>(
        &'s mut self,
        _io: crate::runtime::TransformArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>> {
        alloc::boxed::Box::pin(core::future::ready(Err(G2gError::NotConfigured)))
    }

    // As `drive_transform_arm_borrowed`, for the sink arm.
    #[cfg(feature = "runtime")]
    #[doc(hidden)]
    fn drive_sink_arm_borrowed<'s>(
        &'s mut self,
        _io: crate::runtime::SinkArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>> {
        alloc::boxed::Box::pin(core::future::ready(Err(G2gError::NotConfigured)))
    }
}

/// Blanket adapter: every [`AsyncElement`] is usable as a
/// [`DynAsyncElement`] by boxing its `process` future (design/README.md).
/// This is what lets real plugin elements drop into a `Box<dyn
/// DynAsyncElement>` slot without a hand-written impl. Method calls are
/// disambiguated to `AsyncElement::` because the two traits share names.
#[cfg(feature = "std")]
impl<T: AsyncElement> DynAsyncElement for T {
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        AsyncElement::intercept_caps(self, upstream_caps)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        AsyncElement::configure_pipeline(self, absolute_caps)
    }

    fn configure_output(&mut self, output_caps: &Caps) -> Result<(), G2gError> {
        AsyncElement::configure_output(self, output_caps)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> BoxFuture<'a, Result<(), G2gError>> {
        Box::pin(AsyncElement::process(self, packet, out))
    }

    fn finish_timeline<'a>(
        &'a mut self,
        out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        AsyncElement::finish_timeline(self, out)
    }

    fn reset_timeline(&mut self) {
        AsyncElement::reset_timeline(self)
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        AsyncElement::caps_constraint_as_sink(self)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        AsyncElement::caps_constraint_as_transform(self)
    }

    fn caps_preferences(&self) -> Option<CapsPreferences> {
        AsyncElement::caps_preferences(self)
    }

    fn propose_allocation(&self, caps: &Caps) -> Option<AllocationParams> {
        AsyncElement::propose_allocation(self, caps)
    }

    fn configure_allocation(&mut self, params: &AllocationParams) {
        AsyncElement::configure_allocation(self, params)
    }

    fn latency(&self) -> LatencyReport {
        AsyncElement::latency(self)
    }

    fn configure_liveness(&mut self, live: bool) {
        AsyncElement::configure_liveness(self, live)
    }

    #[cfg(feature = "runtime")]
    fn configure_path_latency(&mut self, path: crate::runtime::PathLatency) {
        AsyncElement::configure_path_latency(self, path)
    }

    fn output_memory(&self) -> MemoryDomainKind {
        AsyncElement::output_memory(self)
    }

    fn output_domains(&self) -> DomainSet {
        AsyncElement::output_domains(self)
    }

    fn input_domains(&self) -> DomainSet {
        AsyncElement::input_domains(self)
    }

    fn gpu_device(&self) -> Option<GpuDevice> {
        AsyncElement::gpu_device(self)
    }

    fn output_domain_follows_input(&self) -> bool {
        AsyncElement::output_domain_follows_input(self)
    }

    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<crate::meta::Transform> {
        AsyncElement::meta_transform(self)
    }

    fn meta_requests(&self) -> crate::meta::MetaRequests {
        AsyncElement::meta_requests(self)
    }

    fn provide_clock(&self) -> Option<ClockCandidate> {
        AsyncElement::provide_clock(self)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        AsyncElement::set_clock_sync(self, sync)
    }

    fn adopt_position(&mut self, position: SinkPosition) -> Option<SinkPosition> {
        AsyncElement::adopt_position(self, position)
    }

    fn take_qos(&mut self) -> Option<QosMessage> {
        AsyncElement::take_qos(self)
    }

    fn presentation_stats(&self) -> Option<PresentationStats> {
        AsyncElement::presentation_stats(self)
    }

    fn take_reconfigure(&mut self) -> Option<Reconfigure> {
        AsyncElement::take_reconfigure(self)
    }

    fn take_bitrate(&mut self) -> Option<u32> {
        AsyncElement::take_bitrate(self)
    }

    fn handles_keyframe_requests(&self) -> bool {
        AsyncElement::handles_keyframe_requests(self)
    }

    fn handles_bitrate_requests(&self) -> bool {
        AsyncElement::handles_bitrate_requests(self)
    }

    fn absorbed_orientations(&self) -> OrientationSet {
        AsyncElement::absorbed_orientations(self)
    }

    fn handles_orientation(&self) -> bool {
        AsyncElement::handles_orientation(self)
    }

    fn handles_qos(&self) -> bool {
        AsyncElement::handles_qos(self)
    }

    fn relays_qos(&self) -> bool {
        AsyncElement::relays_qos(self)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        AsyncElement::properties(self)
    }

    fn metadata(&self) -> ElementMetadata {
        AsyncElement::metadata(self)
    }

    fn log_category(&self) -> &'static str {
        AsyncElement::log_category(self)
    }

    fn set_instance_name(&mut self, name: alloc::string::String) {
        AsyncElement::set_instance_name(self, name)
    }

    #[cfg(feature = "runtime")]
    fn set_bus(&mut self, bus: crate::bus::BusHandle) {
        AsyncElement::set_bus(self, bus)
    }

    #[cfg(feature = "runtime")]
    fn set_state_controller(&mut self, state: crate::runtime::StateController) {
        AsyncElement::set_state_controller(self, state)
    }

    #[cfg(feature = "runtime")]
    fn set_progress(&mut self, progress: crate::runtime::PipelineProgress) {
        AsyncElement::set_progress(self, progress)
    }

    #[cfg(feature = "runtime")]
    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        AsyncElement::seek_route(self)
    }

    #[cfg(feature = "runtime")]
    fn set_buffered_seek(&mut self, app: crate::runtime::SeekController) {
        AsyncElement::set_buffered_seek(self, app)
    }

    #[cfg(feature = "runtime")]
    fn set_byte_relay(&mut self, upstream: crate::runtime::SeekController) {
        AsyncElement::set_byte_relay(self, upstream)
    }

    #[cfg(feature = "runtime")]
    fn relay_seeks(&mut self, app: crate::runtime::SeekController) {
        AsyncElement::relay_seeks(self, app)
    }

    fn finalizes_on_eos(&self) -> bool {
        AsyncElement::finalizes_on_eos(self)
    }

    #[cfg(feature = "runtime")]
    fn set_seek(
        &mut self,
        app: crate::runtime::SeekController,
        upstream: crate::runtime::SeekController,
    ) {
        AsyncElement::set_seek(self, app, upstream)
    }

    #[cfg(feature = "runtime")]
    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        AsyncElement::content_key_slot(self)
    }

    fn set_log_category(&mut self, category: alloc::string::String) {
        AsyncElement::set_log_category(self, category)
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        AsyncElement::set_property(self, name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        AsyncElement::get_property(self, name)
    }

    #[cfg(feature = "runtime")]
    fn drive_transform_arm<'s>(
        self: Box<Self>,
        io: crate::runtime::TransformArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's,
    {
        Box::pin(crate::runtime::transform_arm(*self, io))
    }

    #[cfg(feature = "runtime")]
    fn drive_sink_arm<'s>(
        self: Box<Self>,
        io: crate::runtime::SinkArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's,
    {
        Box::pin(crate::runtime::sink_arm(*self, io))
    }

    #[cfg(feature = "runtime")]
    fn drive_transform_arm_borrowed<'s>(
        &'s mut self,
        io: crate::runtime::TransformArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>> {
        Box::pin(crate::runtime::transform_arm_on(self, io))
    }

    #[cfg(feature = "runtime")]
    fn drive_sink_arm_borrowed<'s>(
        &'s mut self,
        io: crate::runtime::SinkArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>> {
        Box::pin(crate::runtime::sink_arm_on(self, io))
    }
}

/// Forwarding impl so a borrowed `&mut dyn DynAsyncElement` can be boxed into a
/// `Box<dyn DynAsyncElement + 'a>` graph node (the convenience wrappers build a
/// borrowing `Graph` over their `&mut` element references). Disjoint from the
/// `AsyncElement` blanket above: a `&mut dyn DynAsyncElement` does not implement
/// `AsyncElement`.
#[cfg(feature = "std")]
impl<'b> DynAsyncElement for &'b mut (dyn DynAsyncElement + 'b) {
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        (**self).intercept_caps(upstream_caps)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        (**self).configure_pipeline(absolute_caps)
    }

    fn configure_output(&mut self, output_caps: &Caps) -> Result<(), G2gError> {
        (**self).configure_output(output_caps)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> BoxFuture<'a, Result<(), G2gError>> {
        (**self).process(packet, out)
    }

    fn finish_timeline<'a>(
        &'a mut self,
        out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        (**self).finish_timeline(out)
    }

    fn reset_timeline(&mut self) {
        (**self).reset_timeline()
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        (**self).caps_constraint_as_sink()
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        (**self).caps_constraint_as_transform()
    }

    fn caps_preferences(&self) -> Option<CapsPreferences> {
        (**self).caps_preferences()
    }

    fn propose_allocation(&self, caps: &Caps) -> Option<AllocationParams> {
        (**self).propose_allocation(caps)
    }

    fn configure_allocation(&mut self, params: &AllocationParams) {
        (**self).configure_allocation(params)
    }

    fn latency(&self) -> LatencyReport {
        (**self).latency()
    }

    fn configure_liveness(&mut self, live: bool) {
        (**self).configure_liveness(live)
    }

    #[cfg(feature = "runtime")]
    fn configure_path_latency(&mut self, path: crate::runtime::PathLatency) {
        (**self).configure_path_latency(path)
    }

    fn output_memory(&self) -> MemoryDomainKind {
        (**self).output_memory()
    }

    fn output_domains(&self) -> DomainSet {
        (**self).output_domains()
    }

    fn input_domains(&self) -> DomainSet {
        (**self).input_domains()
    }

    fn gpu_device(&self) -> Option<GpuDevice> {
        (**self).gpu_device()
    }

    fn type_name(&self) -> &'static str {
        (**self).type_name()
    }

    fn output_domain_follows_input(&self) -> bool {
        (**self).output_domain_follows_input()
    }

    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<crate::meta::Transform> {
        (**self).meta_transform()
    }

    fn meta_requests(&self) -> crate::meta::MetaRequests {
        (**self).meta_requests()
    }

    fn provide_clock(&self) -> Option<ClockCandidate> {
        (**self).provide_clock()
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        (**self).set_clock_sync(sync)
    }

    fn adopt_position(&mut self, position: SinkPosition) -> Option<SinkPosition> {
        (**self).adopt_position(position)
    }

    fn take_qos(&mut self) -> Option<QosMessage> {
        (**self).take_qos()
    }

    fn presentation_stats(&self) -> Option<PresentationStats> {
        (**self).presentation_stats()
    }

    fn take_reconfigure(&mut self) -> Option<Reconfigure> {
        (**self).take_reconfigure()
    }

    fn take_bitrate(&mut self) -> Option<u32> {
        (**self).take_bitrate()
    }

    fn handles_keyframe_requests(&self) -> bool {
        (**self).handles_keyframe_requests()
    }

    fn handles_bitrate_requests(&self) -> bool {
        (**self).handles_bitrate_requests()
    }

    fn absorbed_orientations(&self) -> OrientationSet {
        (**self).absorbed_orientations()
    }

    fn handles_orientation(&self) -> bool {
        (**self).handles_orientation()
    }

    fn handles_qos(&self) -> bool {
        (**self).handles_qos()
    }

    fn relays_qos(&self) -> bool {
        (**self).relays_qos()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        (**self).properties()
    }

    fn metadata(&self) -> ElementMetadata {
        (**self).metadata()
    }

    fn log_category(&self) -> &'static str {
        (**self).log_category()
    }

    fn set_instance_name(&mut self, name: alloc::string::String) {
        (**self).set_instance_name(name)
    }

    #[cfg(feature = "runtime")]
    fn set_bus(&mut self, bus: crate::bus::BusHandle) {
        (**self).set_bus(bus)
    }

    #[cfg(feature = "runtime")]
    fn set_state_controller(&mut self, state: crate::runtime::StateController) {
        (**self).set_state_controller(state)
    }

    #[cfg(feature = "runtime")]
    fn set_progress(&mut self, progress: crate::runtime::PipelineProgress) {
        (**self).set_progress(progress)
    }

    #[cfg(feature = "runtime")]
    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        (**self).seek_route()
    }

    #[cfg(feature = "runtime")]
    fn set_buffered_seek(&mut self, app: crate::runtime::SeekController) {
        (**self).set_buffered_seek(app)
    }

    #[cfg(feature = "runtime")]
    fn set_byte_relay(&mut self, upstream: crate::runtime::SeekController) {
        (**self).set_byte_relay(upstream)
    }

    #[cfg(feature = "runtime")]
    fn relay_seeks(&mut self, app: crate::runtime::SeekController) {
        (**self).relay_seeks(app)
    }

    fn finalizes_on_eos(&self) -> bool {
        (**self).finalizes_on_eos()
    }

    #[cfg(feature = "runtime")]
    fn set_seek(
        &mut self,
        app: crate::runtime::SeekController,
        upstream: crate::runtime::SeekController,
    ) {
        (**self).set_seek(app, upstream)
    }

    #[cfg(feature = "runtime")]
    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        (**self).content_key_slot()
    }

    fn set_log_category(&mut self, category: alloc::string::String) {
        (**self).set_log_category(category)
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        (**self).set_property(name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (**self).get_property(name)
    }

    #[cfg(feature = "runtime")]
    fn drive_transform_arm<'s>(
        self: Box<Self>,
        io: crate::runtime::TransformArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's,
    {
        let element: &'b mut (dyn DynAsyncElement + 'b) = *self;
        element.drive_transform_arm_borrowed(io)
    }

    #[cfg(feature = "runtime")]
    fn drive_transform_arm_borrowed<'s>(
        &'s mut self,
        io: crate::runtime::TransformArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>> {
        (**self).drive_transform_arm_borrowed(io)
    }

    #[cfg(feature = "runtime")]
    fn drive_sink_arm<'s>(
        self: Box<Self>,
        io: crate::runtime::SinkArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's,
    {
        let element: &'b mut (dyn DynAsyncElement + 'b) = *self;
        element.drive_sink_arm_borrowed(io)
    }

    #[cfg(feature = "runtime")]
    fn drive_sink_arm_borrowed<'s>(
        &'s mut self,
        io: crate::runtime::SinkArmIo,
    ) -> BoxFuture<'s, Result<u64, G2gError>> {
        (**self).drive_sink_arm_borrowed(io)
    }
}
