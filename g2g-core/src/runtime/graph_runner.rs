// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! DAG pipeline runner (design/TODO.md "DAG runner" D3).
//!
//! [`run_graph`] drives an arbitrary multimedia DAG built with [`Graph`]:
//! whole-graph CSP negotiation via [`solve_graph`] (D2), then one spawned arm
//! per node over per-edge channels, joined with [`join_all`]. It collapses the
//! linear + fan-out runner shapes into one entry point.
//!
//! Scope: source / transform / sink / tee (fan-out) + muxer (fan-in) + terminal
//! fan-in. A tee
//! broadcasts each packet to all its branches via [`MemoryDomain::share`]:
//! a zero-copy refcount bump for the GPU domains and the shared-CPU
//! `SystemView`, a deep copy only for owned-CPU `System` bytes. So a GPU-decoded
//! frame fans out to several consumers (inference + display) with no
//! device-to-host copy. A muxer node
//! runs a [`DynMultiInputElement`]: per-input forwarder arms tag each packet
//! with its pad and feed one muxer arm that combines them, emitting a single
//! `Eos` after every input ends (the `run_muxer_sink` shape). A terminal fan-in
//! node ([`Graph::add_fanin_sink`]) runs a `DynMultiInputElement` with NO
//! downstream (the `run_fanin_session` shape, e.g. a WebRTC session publishing
//! its inputs): one arm drains the input edges round-robin, delivers per-input
//! `Eos` flushes, ends once every input has ended, and relays each pad's
//! reverse signal (PLI / BWE) onto its own in-edge so it reaches the encoder
//! feeding that pad.
//!
//! D4 adds the mid-stream re-solve and the β allocation re-cascade over the
//! DAG. Each arm gets a per-edge downstream feasibility snapshot at startup
//! ([`graph_downstream_feasibility`]); on a mid-stream `CapsChanged` a transform
//! steers its forwarded output toward a downstream-acceptable shape (Caps-α),
//! and a sink re-solves its input against its declared constraint. A node-keyed
//! [`GraphCoordinator`] walks the sink's re-derived allocation proposal one hop
//! upstream per reply via [`ValidatedGraph::in_edges`], resolving through
//! structural tee nodes; a source terminates the walk. Tee branches re-solve
//! independently (each broadcast `CapsChanged` lands in its own arm); muxer
//! inputs re-configure per pad. A muxer's per-pad allocation demand
//! (`propose_allocation_for_input`) crosses the boundary both at startup
//! negotiation and mid-stream: a `CapsChanged` on one pad re-cascades the
//! re-derived proposal up that pad's branch alone (`RecascadeRoute::Pad`),
//! leaving the other inputs untouched. From there the walk continues *through*
//! the boundary ([`MuxBeta`]): the merged-output pool is re-derived from
//! every pad, pushed to the consumer arms, and absorbed by the element, and the
//! other pads re-cascade only if that moved their demand.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::ToString;
use alloc::vec::Vec;
use core::pin::Pin;

// The thread-per-arm `ThreadSpawner` uses `std::thread`; `std` is otherwise
// unused by this (no_std baseline) module.
#[cfg(all(feature = "std", feature = "multi-thread"))]
extern crate std;

use crate::aggregator::InputAggregator;
use crate::bus::{BusHandle, BusMessage};
use crate::caps::{Caps, CapsSet};
use crate::clock::{
    elect_clock, ClockCandidate, ClockPriority, ClockSync, DynAsyncClock, ElectedClock,
    PipelineClock,
};
use crate::controller::{ArmController, ControlTarget, CONTROL_CATEGORY};
use crate::element::{
    AsyncElement, BoxFuture, ConfigureOutcome, DynAsyncElement, ElementBound, OutputSink,
    OutputSinkExt, PushOutcome, Reconfigure,
};
use crate::error::G2gError;
use crate::fanout::{
    DuplexInbound, DynMultiDuplexSession, DynMultiOutputSource, MultiDuplexSession,
    MultiInputElement, MultiOutputElement, MultiOutputSink, MultiOutputSinkExt, MultiOutputSource,
    MultiSenderSink, ReverseChannel, MOST_PICTURES_AHEAD,
};
use crate::format_element::{CapsConstraint, CapsPreferences};
use crate::frame::{Frame, PipelinePacket};
use crate::graph::{FanOutPolicy, Graph, NodeId, NodeKind, ValidatedGraph};
use crate::joint_restart::JointRestart;
use crate::log::ElementLogName;
use crate::memory::{DomainSet, GpuDevice, MemoryDomainKind};
use crate::meta::MetaRequests;
use crate::progress::PipelineProgress;
use crate::property::{ElementMetadata, PropError, PropValue, PropertySpec};
use crate::query::{with_meta_demand, AllocationParams, LatencyReport};
use crate::runtime::channel::{
    advertise_orientation, bounded, link, link_with_transit, LinkReceiver, LinkSender,
    ProducerEndpoint, QosSlot, Receiver, ReconfigureAnswered, Sender, SenderSink,
};
use crate::runtime::coordinator::{
    log_caps_forward, log_caps_rejected, realloc_local_dyn, report_nego_failure, ArmDirective,
};
use crate::runtime::fanin::{select_branch_caps, DynMultiInputElement, DynSourceLoop};
use crate::runtime::instrument::{
    frame_stamp, journey_ring, snapshot_all, ElementProbe, FrameStamp, Probe, VisitRecorder,
};
use crate::runtime::join::{dynamic_join_open, join_all, join_until_error, select2, Either};
use crate::runtime::mutate::{
    lent_sink_arm, lent_source_arm, mutation_channel, spliced_arm, GraphMutator, Growth, Handback,
    LiveEdge, LiveNode, LiveTopology, MutationRequest, MutationService, MutationSpawn, PadAdd,
};
use crate::runtime::packet_log::log_received;
use crate::runtime::property_mailbox::{drain_properties, PropertyAccess, PropertyMailbox};
use crate::runtime::run_end::RunEndRequest;
use crate::runtime::runner::{
    re_solve_downstream_dyn_sink, LinkCapacity, NullSink, RunStats, SourceLoop,
    MAX_FIXATION_ATTEMPTS,
};
use crate::runtime::seek_after_end::{
    shut_down_when_done, ArmFlushCount, SeekAfterEnd, SinkEndReport,
};
use crate::runtime::solver::{
    graph_downstream_feasibility, resolve_forward_output_preferred, solve_graph_preferred,
    solve_linear, ForwardResolve, NegotiationFailure, NodeConstraint,
};
use crate::runtime::state::{fallback_source_sync, pipeline_clock_sync, Flow, StateController};
use crate::runtime::FlightRecorder;
use crate::runtime::Observer;
use crate::runtime::SeekController;
use crate::runtime::TimelineTracker;
use crate::segment::{shifted_ns, OpenedSegment, Segment};
use crate::state::PipelineState;

/// Element payload for a [`Graph`] driven by [`run_graph`]. Sources,
/// transforms/sinks, and muxers implement different traits (a source has no
/// input pad, a muxer has many), so the payload is an enum the runner matches
/// on per node kind. A tee carries no element (`Graph::add_tee` takes none).
///
/// The `'a` lifetime is the lifetime of the boxed elements. Owned `'static`
/// elements (the common case, [`GraphNode`]) use `source` / `element` / `muxer`;
/// the convenience wrappers build a *borrowing* graph over their `&mut` element
/// references with `source_ref` / `element_ref` / `muxer_ref`, so they can call
/// `run_graph` without taking ownership and the caller keeps its elements.
pub enum GraphNodeRef<'a> {
    Source(Box<dyn DynSourceLoop + 'a>),
    Element(Box<dyn DynAsyncElement + 'a>),
    Muxer(Box<dyn DynMultiInputElement + 'a>),
    /// A terminal fan-out source: 0 inputs, N outputs it generates
    /// itself (a WebRTC session receiving several tracks). `Graph::add_fanout_src`.
    FanoutSource(Box<dyn DynMultiOutputSource + 'a>),
    /// A content-routing demultiplexer: 1 input, N outputs. Structurally a tee
    /// (its node kind is `Tee(n)`), so it negotiates as a tee at startup, but it
    /// carries a [`MultiOutputElement`] that routes each packet to a chosen
    /// output instead of broadcasting, and emits per-output `CapsChanged` so each
    /// branch retypes from the byte-stream input. `Graph::add_demux`.
    Demux(Box<dyn DynMultiOutputElement + 'a>),
    Duplex(Box<dyn DynMultiDuplexSession + 'a>),
}

/// The owning, `'static` graph payload: what most callers build directly.
pub type GraphNode = GraphNodeRef<'static>;

pub fn linear_graph(
    source: GraphNode,
    transforms: impl IntoIterator<Item = GraphNode>,
    sink: GraphNode,
) -> Graph<GraphNode> {
    let mut graph = Graph::new();
    let mut previous = graph.add_source(source);
    for transform in transforms {
        let node = graph.add_transform(transform);
        graph
            .link(previous, node)
            .expect("transforms have one input and one output pad");
        previous = node;
    }
    let sink = graph.add_sink(sink);
    graph
        .link(previous, sink)
        .expect("sinks have one input pad");
    graph
}

impl<'a> GraphNodeRef<'a> {
    /// Box an owned source (`add_source`).
    pub fn source<S: SourceLoop + 'static>(source: S) -> Self {
        GraphNodeRef::Source(Box::new(source))
    }

    /// Box an owned transform or sink (`add_transform` / `add_sink`).
    pub fn element<E: AsyncElement + 'static>(element: E) -> Self {
        GraphNodeRef::Element(Box::new(element))
    }

    /// Box an owned fan-in muxer (`add_muxer`).
    pub fn muxer<M: MultiInputElement + 'static>(muxer: M) -> Self {
        GraphNodeRef::Muxer(Box::new(muxer))
    }

    /// Box an owned terminal fan-out source (`add_fanout_src`).
    pub fn fanout_source<S: MultiOutputSource + 'static>(source: S) -> Self {
        GraphNodeRef::FanoutSource(Box::new(source))
    }

    /// Box a borrowed source, for a borrowing graph (the convenience wrappers).
    pub fn source_ref(source: &'a mut (dyn DynSourceLoop + 'a)) -> Self {
        GraphNodeRef::Source(Box::new(source))
    }

    /// Box a borrowed transform or sink.
    pub fn element_ref(element: &'a mut (dyn DynAsyncElement + 'a)) -> Self {
        GraphNodeRef::Element(Box::new(element))
    }

    /// Box a borrowed fan-in muxer.
    pub fn muxer_ref(muxer: &'a mut (dyn DynMultiInputElement + 'a)) -> Self {
        GraphNodeRef::Muxer(Box::new(muxer))
    }

    /// Box a borrowed terminal fan-out source.
    pub fn fanout_source_ref(source: &'a mut (dyn DynMultiOutputSource + 'a)) -> Self {
        GraphNodeRef::FanoutSource(Box::new(source))
    }

    /// Box an owned fan-out demultiplexer (`add_demux`).
    pub fn demux<D: MultiOutputElement + 'static>(demux: D) -> Self {
        GraphNodeRef::Demux(Box::new(demux))
    }

    /// Box a borrowed fan-out demultiplexer.
    pub fn demux_ref(demux: &'a mut (dyn DynMultiOutputElement + 'a)) -> Self {
        GraphNodeRef::Demux(Box::new(demux))
    }

    pub fn duplex<S: MultiDuplexSession + 'static>(session: S) -> Self {
        GraphNodeRef::Duplex(Box::new(session))
    }

    pub fn duplex_ref(session: &'a mut (dyn DynMultiDuplexSession + 'a)) -> Self {
        GraphNodeRef::Duplex(Box::new(session))
    }

    /// The element's log category, its short type name, e.g.
    /// `videotestsrc`. The runner uses it to derive instance names
    /// (`<category>N`); a DOT dump uses it as the node label before the run
    /// assigns the suffixed name. Fan-in / fan-out elements don't expose a
    /// category on their dyn trait (the runner doesn't name them either), so
    /// they report their structural role.
    pub fn log_category(&self) -> &'static str {
        match self {
            GraphNodeRef::Source(s) => s.log_category(),
            GraphNodeRef::Element(e) => e.log_category(),
            GraphNodeRef::Muxer(_) => "mux",
            GraphNodeRef::FanoutSource(_) => "session-src",
            GraphNodeRef::Demux(_) => "demux",
            GraphNodeRef::Duplex(_) => "duplex",
        }
    }

    /// The memory domain of the frames this node emits on its output pad(s):
    /// the source's / element's `output_memory`, surfaced per edge for
    /// the DOT dump so a GPU / zero-copy link is marked. A fan-in reports the
    /// preferred domain it declares; fan-out elements are reported as `System`
    /// (their domain is the upstream's; the per-edge derivation does not
    /// propagate through them yet).
    pub fn output_memory(&self) -> crate::memory::MemoryDomainKind {
        match self {
            GraphNodeRef::Source(s) => s.output_memory(),
            GraphNodeRef::Element(e) => e.output_memory(),
            GraphNodeRef::Muxer(m) => m.output_domains().preferred().unwrap_or_default(),
            GraphNodeRef::FanoutSource(_) | GraphNodeRef::Demux(_) | GraphNodeRef::Duplex(_) => {
                crate::memory::MemoryDomainKind::System
            }
        }
    }

    /// The full set of memory domains this node can emit, the
    /// producer-capability half of the two-sided allocation-domain negotiation.
    /// A source's / element's / fan-in's `output_domains`; fan-out nodes report a
    /// System singleton (their domain follows the upstream, like
    /// [`output_memory`](Self::output_memory)).
    pub fn output_domains(&self) -> crate::memory::DomainSet {
        match self {
            GraphNodeRef::Source(s) => s.output_domains(),
            GraphNodeRef::Element(e) => e.output_domains(),
            GraphNodeRef::Muxer(m) => m.output_domains(),
            GraphNodeRef::FanoutSource(_) | GraphNodeRef::Demux(_) | GraphNodeRef::Duplex(_) => {
                crate::memory::DomainSet::only(crate::memory::MemoryDomainKind::System)
            }
        }
    }

    /// The runtime properties this node's element declares, whatever its shape.
    /// The animated-property check reads it to validate a
    /// [`ControlProgram`](crate::ControlProgram) against the element it targets.
    pub fn properties(&self) -> &'static [PropertySpec] {
        match self {
            GraphNodeRef::Source(s) => s.properties(),
            GraphNodeRef::Element(e) => e.properties(),
            GraphNodeRef::Muxer(m) => m.properties(),
            GraphNodeRef::FanoutSource(s) => s.properties(),
            GraphNodeRef::Demux(d) => d.properties(),
            GraphNodeRef::Duplex(d) => d.properties(),
        }
    }

    pub fn get_property(&self, name: &str) -> Option<PropValue> {
        match self {
            GraphNodeRef::Source(s) => s.get_property(name),
            GraphNodeRef::Element(e) => e.get_property(name),
            GraphNodeRef::Muxer(m) => m.get_property(name),
            GraphNodeRef::FanoutSource(s) => s.get_property(name),
            GraphNodeRef::Demux(d) => d.get_property(name),
            GraphNodeRef::Duplex(d) => d.get_property(name),
        }
    }

    pub fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match self {
            GraphNodeRef::Source(s) => s.set_property(name, value),
            GraphNodeRef::Element(e) => e.set_property(name, value),
            GraphNodeRef::Muxer(m) => m.set_property(name, value),
            GraphNodeRef::FanoutSource(s) => s.set_property(name, value),
            GraphNodeRef::Demux(d) => d.set_property(name, value),
            GraphNodeRef::Duplex(d) => d.set_property(name, value),
        }
    }

    /// The memory domains this node accepts on its input pad(s), for the
    /// converter auto-plug and the allocation cascade. A muxer declares one set
    /// covering every input pad; a terminal fan-out source has no input, so it
    /// reports [`DomainSet::ALL`] (no requirement), as does a source.
    pub fn input_domains(&self) -> crate::memory::DomainSet {
        match self {
            GraphNodeRef::Element(e) => e.input_domains(),
            GraphNodeRef::Muxer(m) => m.input_domains(),
            GraphNodeRef::Demux(d) => d.input_domains(),
            GraphNodeRef::Source(_) | GraphNodeRef::FanoutSource(_) | GraphNodeRef::Duplex(_) => {
                crate::memory::DomainSet::ALL
            }
        }
    }

    pub fn gpu_device(&self) -> Option<GpuDevice> {
        match self {
            GraphNodeRef::Element(e) => e.gpu_device(),
            GraphNodeRef::Muxer(m) => m.gpu_device(),
            GraphNodeRef::Source(_)
            | GraphNodeRef::FanoutSource(_)
            | GraphNodeRef::Demux(_)
            | GraphNodeRef::Duplex(_) => None,
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            GraphNodeRef::Element(e) => e.type_name(),
            GraphNodeRef::Muxer(m) => m.type_name(),
            GraphNodeRef::Source(s) => s.type_name(),
            GraphNodeRef::FanoutSource(s) => s.type_name(),
            GraphNodeRef::Demux(d) => d.type_name(),
            GraphNodeRef::Duplex(d) => d.type_name(),
        }
    }
}

impl core::fmt::Debug for GraphNodeRef<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GraphNodeRef::Source(_) => f.write_str("GraphNodeRef::Source(..)"),
            GraphNodeRef::Element(_) => f.write_str("GraphNodeRef::Element(..)"),
            GraphNodeRef::Muxer(_) => f.write_str("GraphNodeRef::Muxer(..)"),
            GraphNodeRef::FanoutSource(_) => f.write_str("GraphNodeRef::FanoutSource(..)"),
            GraphNodeRef::Demux(_) => f.write_str("GraphNodeRef::Demux(..)"),
            GraphNodeRef::Duplex(_) => f.write_str("GraphNodeRef::Duplex(..)"),
        }
    }
}

/// Dyn-safe mirror of [`MultiOutputElement`] for a fan-out demux node in the DAG
/// runner, the transpose of [`DynMultiInputElement`]. Boxes `process`'s future
/// and forwards the `Self: Sized` constraint methods. Only the methods the
/// runner uses are mirrored.
pub trait DynMultiOutputElement: ElementBound {
    fn caps_constraint_as_input(&self) -> CapsConstraint<'_>;

    fn type_name(&self) -> &'static str {
        core::any::type_name::<Self>()
    }
    /// Dyn-safe mirror of [`MultiOutputElement::input_domains`]. Default
    /// [`DomainSet::ALL`].
    fn input_domains(&self) -> DomainSet {
        DomainSet::ALL
    }
    fn port_output_caps(&self, port: usize) -> Option<Caps>;
    /// Dyn-safe mirror of [`MultiOutputElement::ports_unbatch`].
    fn ports_unbatch(&self) -> bool {
        false
    }
    /// Dyn-safe mirror of [`MultiOutputElement::port_caps_constraint`].
    fn port_caps_constraint(&self, port: usize) -> Option<CapsConstraint<'_>> {
        self.port_output_caps(port)
            .map(|caps| CapsConstraint::Produces(CapsSet::one(caps)))
    }
    /// Dyn-safe mirror of [`MultiOutputElement::name_output_ports`].
    fn name_output_ports(&mut self, _pad_names: &[&str]) -> Result<(), usize> {
        Ok(())
    }
    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError>;
    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> BoxFuture<'a, Result<(), G2gError>>;
    fn properties(&self) -> &'static [PropertySpec];
    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError>;
    fn get_property(&self, name: &str) -> Option<PropValue>;

    /// Dyn-safe mirror of [`MultiOutputElement::set_instance_name`], so the
    /// runner can name an erased demux instance for logging.
    fn set_instance_name(&mut self, _name: alloc::string::String) {}

    /// Dyn-safe mirror of [`MultiOutputElement::set_log_category`].
    fn set_log_category(&mut self, _category: alloc::string::String) {}

    /// Dyn-safe mirror of [`MultiOutputElement::set_bus`].
    fn set_bus(&mut self, _bus: BusHandle) {}

    fn set_clock_sync(&mut self, _sync: crate::clock::ClockSync) {}

    /// Consume this element into its graph-runner demux arm, the
    /// fan-out analog of
    /// [`DynAsyncElement::drive_transform_arm`](crate::element::DynAsyncElement::drive_transform_arm).
    /// The blanket impl monomorphizes the arm over the concrete element type,
    /// so the per-packet `process` future is unboxed. Implementations outside
    /// the blanket cannot build the runner's [`DemuxArmIo`]; implement
    /// [`MultiOutputElement`] instead.
    #[doc(hidden)]
    fn drive_demux_arm<'s>(self: Box<Self>, io: DemuxArmIo) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's;

    /// Dyn-safe mirror of [`MultiOutputElement::latency`], so the DAG runner
    /// folds a demux's latency contribution like it folds a transform's.
    fn latency(&self) -> LatencyReport {
        LatencyReport::ZERO
    }

    /// Dyn-safe mirror of [`MultiOutputElement::metadata`], for the
    /// `gst-inspect` "Factory Details" of an erased demux.
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::default()
    }

    fn query_duration(&self) -> Option<u64> {
        None
    }

    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        None
    }

    fn set_seek(
        &mut self,
        _app: crate::runtime::SeekController,
        _upstream: crate::runtime::SeekController,
    ) {
    }

    fn set_buffered_seek(&mut self, _app: crate::runtime::SeekController) {}

    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        None
    }
}

impl<T: MultiOutputElement> DynMultiOutputElement for T {
    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        MultiOutputElement::caps_constraint_as_input(self)
    }

    fn input_domains(&self) -> DomainSet {
        MultiOutputElement::input_domains(self)
    }

    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        MultiOutputElement::port_output_caps(self, port)
    }

    fn ports_unbatch(&self) -> bool {
        MultiOutputElement::ports_unbatch(self)
    }

    fn port_caps_constraint(&self, port: usize) -> Option<CapsConstraint<'_>> {
        MultiOutputElement::port_caps_constraint(self, port)
    }

    fn name_output_ports(&mut self, pad_names: &[&str]) -> Result<(), usize> {
        MultiOutputElement::name_output_ports(self, pad_names)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        MultiOutputElement::configure_pipeline(self, absolute_caps)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> BoxFuture<'a, Result<(), G2gError>> {
        Box::pin(MultiOutputElement::process(self, packet, out))
    }

    fn properties(&self) -> &'static [PropertySpec] {
        MultiOutputElement::properties(self)
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        MultiOutputElement::set_property(self, name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        MultiOutputElement::get_property(self, name)
    }

    fn set_instance_name(&mut self, name: alloc::string::String) {
        MultiOutputElement::set_instance_name(self, name)
    }

    fn set_log_category(&mut self, category: alloc::string::String) {
        MultiOutputElement::set_log_category(self, category)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        MultiOutputElement::set_bus(self, bus)
    }

    fn set_clock_sync(&mut self, sync: crate::clock::ClockSync) {
        MultiOutputElement::set_clock_sync(self, sync)
    }

    fn drive_demux_arm<'s>(self: Box<Self>, io: DemuxArmIo) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's,
    {
        Box::pin(demux_arm(*self, io))
    }

    fn latency(&self) -> LatencyReport {
        MultiOutputElement::latency(self)
    }

    fn metadata(&self) -> ElementMetadata {
        MultiOutputElement::metadata(self)
    }

    fn query_duration(&self) -> Option<u64> {
        MultiOutputElement::query_duration(self)
    }

    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        MultiOutputElement::seek_route(self)
    }

    fn set_seek(
        &mut self,
        app: crate::runtime::SeekController,
        upstream: crate::runtime::SeekController,
    ) {
        MultiOutputElement::set_seek(self, app, upstream)
    }

    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        MultiOutputElement::content_key_slot(self)
    }

    fn set_buffered_seek(&mut self, app: crate::runtime::SeekController) {
        MultiOutputElement::set_buffered_seek(self, app)
    }
}

/// Private [`MultiOutputElement`] face over an erased demux, so the generic
/// (monomorphized) arm can drive a `&mut dyn DynMultiOutputElement` graph node
/// too. Its per-packet process future stays boxed (the element underneath is
/// erased).
struct DemuxRef<'b>(&'b mut (dyn DynMultiOutputElement + 'b));

impl MultiOutputElement for DemuxRef<'_> {
    type ProcessFuture<'a>
        = BoxFuture<'a, Result<(), G2gError>>
    where
        Self: 'a;

    /// Only reachable by a direct call: the arm drives `process`, and
    /// `caps_constraint_as_input` below forwards the erased element's own
    /// constraint rather than routing through here.
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        let upstream = CapsConstraint::Produces(CapsSet::one(upstream_caps.clone()));
        let own = self.0.caps_constraint_as_input();
        solve_linear(&[&upstream, &own])
            .map_err(|_| G2gError::CapsMismatch)?
            .last()
            .cloned()
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        self.0.caps_constraint_as_input()
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.0.configure_pipeline(absolute_caps)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        self.0.process(packet, out)
    }

    fn input_domains(&self) -> DomainSet {
        self.0.input_domains()
    }

    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        self.0.port_output_caps(port)
    }

    fn ports_unbatch(&self) -> bool {
        self.0.ports_unbatch()
    }

    fn port_caps_constraint(&self, port: usize) -> Option<CapsConstraint<'_>> {
        self.0.port_caps_constraint(port)
    }

    fn name_output_ports(&mut self, pad_names: &[&str]) -> Result<(), usize> {
        self.0.name_output_ports(pad_names)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        self.0.properties()
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.0.set_property(name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.0.get_property(name)
    }

    fn set_instance_name(&mut self, name: alloc::string::String) {
        self.0.set_instance_name(name)
    }

    fn set_log_category(&mut self, category: alloc::string::String) {
        self.0.set_log_category(category)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.0.set_bus(bus)
    }

    fn set_clock_sync(&mut self, sync: crate::clock::ClockSync) {
        self.0.set_clock_sync(sync)
    }

    fn latency(&self) -> LatencyReport {
        self.0.latency()
    }

    fn metadata(&self) -> ElementMetadata {
        self.0.metadata()
    }

    fn query_duration(&self) -> Option<u64> {
        self.0.query_duration()
    }

    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        self.0.seek_route()
    }

    fn set_seek(
        &mut self,
        app: crate::runtime::SeekController,
        upstream: crate::runtime::SeekController,
    ) {
        self.0.set_seek(app, upstream)
    }

    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        self.0.content_key_slot()
    }

    fn set_buffered_seek(&mut self, app: crate::runtime::SeekController) {
        self.0.set_buffered_seek(app)
    }
}

/// Forwarding impl so a borrowed `&mut dyn DynMultiOutputElement` can be boxed
/// into a `Box<dyn DynMultiOutputElement + 'a>` graph node (the borrowing-graph
/// convenience wrappers). Disjoint from the `MultiOutputElement` blanket above.
impl<'b> DynMultiOutputElement for &'b mut (dyn DynMultiOutputElement + 'b) {
    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        (**self).caps_constraint_as_input()
    }

    fn type_name(&self) -> &'static str {
        (**self).type_name()
    }

    fn input_domains(&self) -> DomainSet {
        (**self).input_domains()
    }

    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        (**self).port_output_caps(port)
    }

    fn ports_unbatch(&self) -> bool {
        (**self).ports_unbatch()
    }

    fn port_caps_constraint(&self, port: usize) -> Option<CapsConstraint<'_>> {
        (**self).port_caps_constraint(port)
    }

    fn name_output_ports(&mut self, pad_names: &[&str]) -> Result<(), usize> {
        (**self).name_output_ports(pad_names)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        (**self).configure_pipeline(absolute_caps)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> BoxFuture<'a, Result<(), G2gError>> {
        (**self).process(packet, out)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        (**self).properties()
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        (**self).set_property(name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (**self).get_property(name)
    }

    fn set_instance_name(&mut self, name: alloc::string::String) {
        (**self).set_instance_name(name)
    }

    fn set_log_category(&mut self, category: alloc::string::String) {
        (**self).set_log_category(category)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        (**self).set_bus(bus)
    }

    fn set_clock_sync(&mut self, sync: crate::clock::ClockSync) {
        (**self).set_clock_sync(sync)
    }

    fn drive_demux_arm<'s>(self: Box<Self>, io: DemuxArmIo) -> BoxFuture<'s, Result<u64, G2gError>>
    where
        Self: 's,
    {
        Box::pin(demux_arm(DemuxRef(*self), io))
    }

    fn latency(&self) -> LatencyReport {
        (**self).latency()
    }

    fn metadata(&self) -> ElementMetadata {
        (**self).metadata()
    }

    fn query_duration(&self) -> Option<u64> {
        (**self).query_duration()
    }

    fn seek_route(&self) -> Option<crate::runtime::ElementSeekRoute> {
        (**self).seek_route()
    }

    fn set_seek(
        &mut self,
        app: crate::runtime::SeekController,
        upstream: crate::runtime::SeekController,
    ) {
        (**self).set_seek(app, upstream)
    }

    fn content_key_slot(&mut self) -> Option<&mut Option<crate::runtime::ContentKeyStore>> {
        (**self).content_key_slot()
    }

    fn set_buffered_seek(&mut self, app: crate::runtime::SeekController) {
        (**self).set_buffered_seek(app)
    }
}

/// A β allocation re-cascade report from an arm to the [`GraphCoordinator`].
/// A sink reports the proposal it re-derived on a mid-stream `CapsChanged`; an
/// interior transform reports the proposal it re-derived after applying an
/// upstream directive; a muxer reports the per-pad demands and the merged-output
/// pool it re-derived while walking a change through itself.
#[derive(Debug, Clone)]
struct Recascade {
    node: NodeId,
    route: RecascadeRoute,
    proposal: Option<AllocationParams>,
}

/// Where the coordinator sends a [`Recascade`]'s proposal.
#[derive(Debug, Clone, Copy)]
enum RecascadeRoute {
    /// Up the reporting node's input edge (the ordinary single-input transform /
    /// sink path).
    Upstream,
    /// Up exactly this input edge of a muxer. A muxer has many inputs, so a
    /// change on one pad names the edge feeding *that* branch rather than
    /// re-cascading to all of them.
    Pad(usize),
    /// Downstream to this consumer arm, as an
    /// [`ArmDirective::ProducerAllocation`]: the pool a muxer settled on for its
    /// merged output, told to the element that reads it.
    Consumer(NodeId),
}

/// Producer end of the graph coordinator's control channel, cloned to each
/// transform and sink arm so it can report a [`Recascade`].
#[derive(Debug, Clone)]
pub(crate) struct GraphCoordHandle {
    tx: Sender<Recascade>,
}

impl GraphCoordHandle {
    async fn report(&self, event: Recascade) {
        let _ = self.tx.send(event).await;
    }

    /// A handle with no coordinator behind it, for an arm the graph mutator
    /// spliced in: it takes no part in the β cascade, so its reports go
    /// nowhere and never block.
    pub(crate) fn detached() -> Self {
        let (tx, rx) = bounded(1);
        drop(rx);
        Self { tx }
    }
}

/// A β directive channel with no coordinator behind it: an arm outside the
/// cascade sees the control side closed and selects on data alone.
pub(crate) fn dead_directives() -> Receiver<ArmDirective> {
    let (tx, rx) = bounded(1);
    drop(tx);
    rx
}

/// Node-keyed β coordinator for the DAG (the DAG analog of the linear
/// [`Coordinator`](crate::runtime::coordinator::Coordinator)). It owns one
/// [`ArmDirective`] sender per interruptible arm (transforms, sinks, muxers),
/// keyed by node id, plus what produces each edge. On each report it walks the
/// proposal up the reporting node's input edge to the nearest arm, which
/// re-derives and reports again, so the cascade walks the DAG without a global
/// lock. A tee on the way holds each branch's latest proposal and passes on
/// their join, so one branch's demand never overrides its siblings'; a source
/// terminates the walk. A report's [`RecascadeRoute`] overrides the input-edge
/// walk: `Pad` names one branch of a muxer, `Consumer` pushes the muxer's
/// settled output pool downstream instead. The walk is reactive and
/// non-blocking (`try_send`), so it never wedges the data plane.
#[derive(Debug)]
struct GraphCoordinator {
    rx: Receiver<Recascade>,
    arm_ctrl: Vec<Option<Sender<ArmDirective>>>,
    reporter_input_edges: Vec<Option<usize>>,
    edge_producers: Vec<EdgeProducer>,
    tee_branch_proposals: Vec<Option<AllocationParams>>,
}

#[derive(Debug)]
enum EdgeProducer {
    Arm(NodeId),
    Tee {
        input_edge: usize,
        branch_edges: Vec<usize>,
        accepts: DomainSet,
    },
    Source,
}

fn edge_producer(vg: &ValidatedGraph<GraphNodeRef<'_>>, edge_id: usize) -> EdgeProducer {
    let src = vg.edge(edge_id).src.node;
    match vg.kind(src) {
        NodeKind::Transform | NodeKind::Muxer(_) => EdgeProducer::Arm(src),
        NodeKind::Tee(_) => EdgeProducer::Tee {
            input_edge: vg.in_edges(src)[0],
            branch_edges: vg.out_edges(src).to_vec(),
            accepts: node_input_domains(vg, src),
        },
        _ => EdgeProducer::Source,
    }
}

fn join_tee_branches(
    branches: impl IntoIterator<Item = Option<AllocationParams>>,
    accepts: DomainSet,
) -> Result<Option<AllocationParams>, G2gError> {
    // The first branch seeds the join: a `None` from there on means a
    // branch that asked for nothing, which is not the same as no
    // branch yet (it vetoes a demand needing every consumer).
    let mut joined: Option<AllocationParams> = None;
    for (i, proposal) in branches.into_iter().enumerate() {
        joined = match i {
            0 => proposal,
            _ => join_alloc(joined, proposal)?,
        };
    }
    Ok(narrow_to_input_domains(joined, accepts))
}

impl GraphCoordinator {
    fn send_to(&self, node: NodeId, directive: ArmDirective) {
        if let Some(ctrl) = &self.arm_ctrl[node.0 as usize] {
            let _ = ctrl.try_send(directive);
        }
    }

    fn deliver(&mut self, edge: usize, proposal: AllocationParams) {
        let (input_edge, joined) = match &self.edge_producers[edge] {
            EdgeProducer::Arm(node) => {
                self.send_to(*node, ArmDirective::Recascade(proposal));
                return;
            }
            EdgeProducer::Source => return,
            EdgeProducer::Tee {
                input_edge,
                branch_edges,
                accepts,
            } => {
                self.tee_branch_proposals[edge] = Some(proposal);
                let branches = branch_edges
                    .iter()
                    .map(|&branch| self.tee_branch_proposals[branch].clone());
                (*input_edge, join_tee_branches(branches, *accepts))
            }
        };
        match joined {
            Ok(Some(p)) => self.deliver(input_edge, p),
            Ok(None) => {}
            Err(_) => crate::g2g_error!(
                crate::log::Target::category(crate::log::RUNTIME_CATEGORY),
                "a tee's branches no longer share a memory domain, so its producer keeps the allocation it has"
            ),
        }
    }

    async fn run(mut self) -> u64 {
        let mut observed = 0u64;
        while let Some(event) = self.rx.recv().await {
            observed += 1;
            if let Some(p) = event.proposal {
                match event.route {
                    RecascadeRoute::Pad(edge) => self.deliver(edge, p),
                    RecascadeRoute::Consumer(t) => {
                        self.send_to(t, ArmDirective::ProducerAllocation(p))
                    }
                    RecascadeRoute::Upstream => {
                        if let Some(edge) = self.reporter_input_edges[event.node.0 as usize] {
                            self.deliver(edge, p);
                        }
                    }
                }
            }
        }
        observed
    }
}

/// The nearest upstream interruptible arm feeding `edge_id`: a transform is an
/// arm; a muxer is one too (it continues the walk per input pad); a
/// structural tee is skipped to its own single input; a source terminates the β
/// walk (it is not interruptible).
fn nearest_upstream_arm<E>(vg: &ValidatedGraph<E>, edge_id: usize) -> Option<NodeId> {
    let src = vg.edge(edge_id).src.node;
    match vg.kind(src) {
        NodeKind::Transform | NodeKind::Muxer(_) => Some(src),
        NodeKind::Tee(_) => nearest_upstream_arm(vg, vg.in_edges(src)[0]),
        _ => None,
    }
}

/// The arms that read `edge_id`, so a muxer can tell its consumers the pool it
/// settled on for the merged output. A transform / sink is such an arm; a
/// structural tee broadcasts, so every branch is one. The walk stops at another
/// multi-input boundary: the notice concerns one specific input pad, which this
/// downstream-facing route cannot name.
fn consumer_arms<E>(vg: &ValidatedGraph<E>, edge_id: usize, out: &mut Vec<NodeId>) {
    let dst = vg.edge(edge_id).dst.node;
    match vg.kind(dst) {
        NodeKind::Transform | NodeKind::Sink => {
            if !out.contains(&dst) {
                out.push(dst);
            }
        }
        NodeKind::Tee(_) => {
            for &oe in vg.out_edges(dst) {
                consumer_arms(vg, oe, out);
            }
        }
        _ => {}
    }
}

/// Build a muxer arm's β state from the solved graph: one slot per input
/// edge (in `in_edges` order, so it aligns with the arm's `pad_rxs`) carrying that
/// pad's negotiated caps and the arm feeding its branch, plus the arms reading the
/// merged output and the demand they sent into it at startup.
fn mux_beta<E>(
    vg: &ValidatedGraph<E>,
    node: NodeId,
    in_e: &[usize],
    out_e: usize,
    solution: &[Caps],
    consumer_demand: Option<AllocationParams>,
    coord: GraphCoordHandle,
) -> MuxBeta {
    let pads = in_e
        .iter()
        .map(|&eid| MuxPad {
            pad: vg.edge(eid).dst.index as usize,
            upstream_edge: nearest_upstream_arm(vg, eid).is_some().then_some(eid),
            caps: solution[eid].clone(),
            alloc: None,
        })
        .collect();
    let mut consumers = Vec::new();
    consumer_arms(vg, out_e, &mut consumers);
    MuxBeta {
        node,
        coord,
        pads,
        consumers,
        out_alloc: None,
        consumer_demand,
        rounds: 0,
    }
}

/// The fan-out policy of the nearest tee on the path from `node` up toward a
/// source, or `None` if `node` is on a single-producer chain. A node behind a
/// tee shares its upstream with sibling branches, so it can't reverse-
/// reconfigure on a rejected mid-stream change: under `FailLoud` it fails the
/// run (the `run_source_fanout` strict default), under `AllowBranchDrop` it
/// drops out. A node on a single-producer chain (`run_linear_chain` /
/// `run_source_transform_sink`) forwards a feasible re-solve and keeps flowing,
/// but a genuinely infeasible one fails loud too: no runtime producer
/// renegotiates its output caps, so there is nothing to reverse-reconfigure into.
fn behind_tee_policy<E>(vg: &ValidatedGraph<E>, node: NodeId) -> Option<FanOutPolicy> {
    let mut cur = node;
    loop {
        let ins = vg.in_edges(cur);
        if ins.is_empty() {
            return None;
        }
        let src = vg.edge(ins[0]).src.node;
        if matches!(vg.kind(src), NodeKind::Tee(_)) {
            return Some(vg.fanout_policy(src));
        }
        cur = src;
    }
}

/// How a branch arm reacts to a mid-stream `CapsChanged` it cannot negotiate,
/// derived from its position ([`behind_tee_policy`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BranchMode {
    /// Single-producer chain: a feasible mid-stream re-solve is forwarded and
    /// the chain keeps flowing; a genuinely infeasible one fails the run loud,
    /// since no runtime producer renegotiates its output caps.
    Reconfigure,
    /// Behind a `FailLoud` tee: a rejected change fails the whole run loud.
    FailLoud,
    /// Behind an `AllowBranchDrop` tee: a rejected change drops this branch (its
    /// arm ends Ok) while the siblings keep flowing.
    Drop,
}

fn branch_mode<E>(vg: &ValidatedGraph<E>, node: NodeId) -> BranchMode {
    match behind_tee_policy(vg, node) {
        None => BranchMode::Reconfigure,
        Some(FanOutPolicy::FailLoud) => BranchMode::FailLoud,
        Some(FanOutPolicy::AllowBranchDrop) => BranchMode::Drop,
    }
}

/// Name the caps an arm could not re-solve at runtime, at error level on the
/// caps category (the same channel the negotiation solver narrates a conflict
/// on), so the run's `CapsMismatch` is diagnosable rather than opaque. The
/// common cause is a rate / format the chain has no converter for (e.g. a
/// 44.1 kHz decode reaching a `rate=48000` pin with no `audioresample` to bridge
/// it). A tee branch cannot reverse-reconfigure its shared upstream; a
/// single-producer chain has nothing to reverse-reconfigure into either, since
/// no runtime producer renegotiates its output caps. Either way the refinement
/// has no solution, so the run fails here rather than flowing stale caps.
fn report_runtime_caps_conflict(rejected: &Caps) {
    crate::g2g_error!(
        crate::log::Target::category(crate::log::CAPS_CATEGORY),
        "runtime caps {} cannot be re-solved against the downstream chain (no converter bridges the refinement, and no upstream element renegotiates its output caps)",
        rejected.to_gst_string()
    );
}

/// Resolve every node's animated-property program against the element it
/// targets, before negotiation and before any frame flows: an unknown property, a
/// non-numeric one, an empty curve, or a node whose arm has no per-frame hook
/// fails the run here rather than animating nothing. Returns the resolved
/// controllers indexed by node id, for the arm loop to take.
fn resolve_controllers(
    vg: &mut ValidatedGraph<GraphNodeRef<'_>>,
    topo: &[NodeId],
) -> Result<Vec<Option<ArmController>>, G2gError> {
    let mut resolved: Vec<Option<ArmController>> = (0..vg.node_count()).map(|_| None).collect();
    for &node in topo {
        let Some(program) = vg.take_node_control(node) else {
            continue;
        };
        if program.is_empty() {
            continue;
        }
        let name = vg.node_name(node).unwrap_or("<unnamed>");
        let kind = vg.kind(node);
        // Only an arm that hands packets to its element one at a time can sample
        // between frames. A source drives itself (it has no per-frame runner
        // hook), and a tee carries no element at all.
        if !matches!(
            kind,
            NodeKind::Transform | NodeKind::Sink | NodeKind::Muxer(_)
        ) {
            crate::g2g_error!(
                crate::log::Target::category(CONTROL_CATEGORY),
                "node {} ({name}) is a {kind:?} and cannot carry animated properties (transform, sink, and fan-in nodes can)",
                node.0
            );
            return Err(G2gError::ControlBinding);
        }
        let specs = vg.element(node).map(|e| e.properties()).unwrap_or(&[]);
        match program.resolve(specs) {
            Ok(controller) => resolved[node.0 as usize] = Some(controller),
            Err(fault) => {
                crate::g2g_error!(
                    crate::log::Target::category(CONTROL_CATEGORY),
                    "node {} ({name}): {fault}",
                    node.0
                );
                return Err(G2gError::ControlBinding);
            }
        }
    }
    Ok(resolved)
}

/// Sample a controlled element's animated properties at `pts_ns` and set them,
/// before the element sees the frame that carries that timestamp. A
/// rejected value fails the run loud, naming the element and the property.
fn apply_control_at<T: ControlTarget + ?Sized>(
    control: Option<&ArmController>,
    target: &mut T,
    pts_ns: u64,
    probe: &Probe,
) -> Result<(), G2gError> {
    let Some(controller) = control else {
        return Ok(());
    };
    controller.apply(target, pts_ns).map_err(|fault| {
        let element = probe.as_deref().map(|p| p.name()).unwrap_or("element");
        crate::g2g_error!(
            crate::log::Target::category(CONTROL_CATEGORY),
            "{element} at pts {pts_ns}: {fault}"
        );
        G2gError::ControlBinding
    })
}

/// [`apply_control_at`] for a packet: a `DataFrame`'s PTS is the sampling time,
/// and a control packet (caps / segment / flush / tick) carries none, so it
/// samples nothing.
fn apply_control<T: ControlTarget + ?Sized>(
    control: Option<&ArmController>,
    target: &mut T,
    packet: &PipelinePacket,
    probe: &Probe,
) -> Result<(), G2gError> {
    match packet {
        PipelinePacket::DataFrame(frame) => {
            apply_control_at(control, target, frame.timing.pts_ns, probe)
        }
        _ => Ok(()),
    }
}

/// A reusable recipe for an owned graph: a builder closure that produces a fresh
/// [`Graph<GraphNode>`](Graph) each time it is [`instantiate`](Self::instantiate)d.
///
/// [`run_graph`] consumes the elements it runs (it `take()`s the boxed payloads
/// out of the graph), so a graph cannot be run twice. Seek-and-replay (re-run
/// from the start after a flushing seek), retry-on-error, and A/B benchmarking
/// all need a *fresh* set of elements per run, because real elements carry state
/// (a decoder's reference frames, a source's file offset) that cannot simply be
/// rewound. A template rebuilds them via the closure rather than cloning, which
/// is cleaner than making `Graph` itself reusable: that would force every element
/// to be `Clone` or re-initialisable in place, a contract the element traits
/// deliberately do not impose.
pub struct GraphTemplate {
    build: Box<dyn Fn() -> Graph<GraphNode> + Send + Sync>,
}

impl GraphTemplate {
    /// Wrap a graph-builder closure. The closure must construct the whole graph
    /// (nodes + links) from scratch on each call, so each instance gets its own
    /// elements.
    pub fn new(build: impl Fn() -> Graph<GraphNode> + Send + Sync + 'static) -> Self {
        Self {
            build: Box::new(build),
        }
    }

    /// Build a fresh runnable graph. Call once per [`run_graph`] invocation.
    pub fn instantiate(&self) -> Graph<GraphNode> {
        (self.build)()
    }
}

impl core::fmt::Debug for GraphTemplate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GraphTemplate").finish_non_exhaustive()
    }
}

/// Drive an arbitrary DAG to EOS. Negotiates the whole graph at once, then runs
/// one arm per node over per-edge channels. `link_capacity` accepts a
/// [`LatencyProfile`](crate::runtime::LatencyProfile) or a `usize` depth.
///
/// Reports the stats (latency / clock / allocation) folded over the graph,
/// the same as the linear runners. The graph payload may own its elements
/// ([`GraphNode`]) or borrow them ([`GraphNodeRef<'a>`], what the convenience
/// wrappers build). A non-`System` frame in a tee or a negotiation conflict
/// fails loud.
///
/// When `clock` can sleep on a deadline
/// ([`PipelineClock::as_ticker`](crate::PipelineClock::as_ticker), which every
/// [`AsyncClock`](crate::AsyncClock) answers), each fan-in arm also gets a
/// **deadline tick**: a fan-in element declaring a
/// [`tick_interval_ns`](crate::MultiInputElement::tick_interval_ns) receives
/// [`PipelinePacket::Tick`] on that period even while its inputs are silent, so a
/// compositor can hold its output rate over a stalled pad (zero-order-hold on
/// that pad's last frame) instead of freezing with it. A clock that only tells
/// time, or an element that declares no interval, runs untimed.
pub async fn run_graph<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .await
}

/// As [`run_graph`], but hands back a [`GraphMutator`] over the running graph:
/// a transform can be spliced onto a live edge, or lifted back off,
/// while frames keep flowing. Drive the returned future and use the handle from
/// another task, as with
/// [`run_source_router_dynamic`](crate::runtime::run_source_router_dynamic).
///
/// A mutable run keeps every transform's element reachable so a remove can hand
/// it back, which costs that element the unboxed `process` future the ordinary
/// run gives it. Nothing else changes: the per-frame cost of the splice point
/// itself is one relaxed atomic load.
pub fn run_graph_mutable<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &'a Clk,
    link_capacity: impl Into<LinkCapacity>,
) -> (
    GraphMutator<'a>,
    impl core::future::Future<Output = Result<RunStats, G2gError>> + 'a,
) {
    let capacity: LinkCapacity = link_capacity.into();
    let (mutator, requests) = mutation_channel(MUTATION_QUEUE_DEPTH);
    let run = run_graph_inner(
        graph,
        clock,
        capacity,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(requests),
        None,
    );
    (mutator, run)
}

/// As [`run_graph`], but enforces a memory-domain [`CopyPolicy`](crate::copyplan::CopyPolicy)
/// as a graph-level contract. After negotiation resolves every link's memory
/// domain, the copy plan (`crate::copyplan`) is checked against `policy` *before any
/// frame flows*: a pipeline that must stay zero-copy
/// ([`CopyPolicy::DenyAll`](crate::copyplan::CopyPolicy::DenyAll)) refuses to start
/// with [`G2gError::CopyBudget`] if an accidental host round-trip appears, rather than
/// paying it at runtime. This turns "is this pipeline zero-copy?" from a question
/// measured after the fact into a guarantee checked at construction. Use
/// [`copy_plan`] on the same graph for the offending-transfer detail.
pub async fn run_graph_with_copy_policy<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    policy: crate::copyplan::CopyPolicy,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        None,
        None,
        None,
        Some(policy),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .await
}

/// Splice memory-domain converters where a producer and consumer cannot agree on
/// a domain, the structural complement to the in-band domain
/// negotiation: negotiation settles a *shared* domain when one exists, and this
/// inserts a converter when one does not. For each original edge `P -> C`, the
/// producer domain is traced through structural tee/demux nodes and elements whose
/// output domain follows their input (a caps filter) back to the real producer
/// ([`output_domains`](GraphNodeRef::output_domains)); if it shares no
/// domain with `C`'s [`input_domains`](GraphNodeRef::input_domains), `factory` is
/// asked for a converter from the producer's preferred domain to each domain `C`
/// accepts in preference order, and the first one it returns is spliced onto that
/// edge ([`Graph::insert_on_edge`]).
///
/// Converters are caps-transparent (`Identity`), so the subsequent caps solve is
/// unaffected. `factory` returns `None` when it has no converter for a pair, in
/// which case the edge is left as-is and the conflict surfaces later as an
/// [`AllocationConflict`](G2gError::AllocationConflict) (the loud failure domain
/// negotiation gives). The converter elements live in `g2g-plugins`, so the caller
/// supplies the factory (the crate layering keeps `g2g-core` converter-agnostic);
/// `g2g-plugins` provides the CUDA wrapper.
pub fn auto_plug_domain_converters<'a>(
    mut graph: Graph<GraphNodeRef<'a>>,
    factory: &dyn Fn(
        MemoryDomainKind,
        MemoryDomainKind,
        Option<GpuDevice>,
    ) -> Option<GraphNodeRef<'a>>,
) -> Graph<GraphNodeRef<'a>> {
    // Snapshot the original edge count: splicing appends nodes and a `K -> C`
    // edge and only rewires the edge being spliced, so original ids stay valid.
    let original_edges = graph.edges().len();
    for e in 0..original_edges {
        let edge = graph.edges()[e];
        let producer = traced_output_domains(&graph, edge.src.node);
        let consumer = graph
            .element(edge.dst.node)
            .map(|n| n.input_domains())
            .unwrap_or(DomainSet::ALL);
        let (Some(from), Some(to)) = (producer.preferred(), consumer.preferred()) else {
            continue;
        };
        let consumer_device = graph.element(edge.dst.node).and_then(|n| n.gpu_device());
        let on_another_gpu = !from.is_system()
            && !to.is_system()
            && consumer_device.is_some_and(|wanted| {
                traced_gpu_device(&graph, edge.src.node).is_some_and(|held| held != wanted)
            });
        // Nothing to do when the two ends already agree on a domain, unless the
        // only thing they agree on is system memory while both would rather stay
        // on the GPU.
        let shared = producer.intersect(consumer);
        let shares_a_device_domain = shared.preferred().is_some_and(|k| !k.is_system());
        let agrees = shares_a_device_domain || (!shared.is_empty() && !bridges_two_gpus(from, to));
        if agrees && !on_another_gpu {
            continue;
        }
        // Skip domains the producer emits itself, bar the preferred one a GPU bridge targets.
        let converter = consumer
            .iter()
            .filter(|&k| k == to || !producer.contains(k))
            .find_map(|k| factory(from, k, consumer_device));
        if let Some(conv) = converter {
            graph.insert_on_edge(e, conv);
        }
    }
    graph
}

/// Whether a converter beats the domain the two ends would otherwise agree on:
/// both prefer to keep the frame on the GPU, but in different GPU
/// domains, so the only domain they share is system memory. Bridging the two GPU
/// domains costs a device-to-device copy where agreeing on system memory costs a
/// download and an upload, so the bridge wins whenever the factory has one (a
/// CUDA decoder feeding a wgpu display sink is the case this exists for). When
/// either end prefers system memory, the shared domain is what it asked for and
/// nothing is spliced.
fn bridges_two_gpus(from: MemoryDomainKind, to: MemoryDomainKind) -> bool {
    from != to && !from.is_system() && !to.is_system()
}

fn traced_gpu_device(graph: &Graph<GraphNodeRef<'_>>, node: NodeId) -> Option<GpuDevice> {
    if let Some(device) = graph.element(node).and_then(|n| n.gpu_device()) {
        return Some(device);
    }
    let on_gpu = traced_output_domains(graph, node)
        .preferred()
        .is_some_and(|kind| !kind.is_system());
    if !on_gpu {
        return None;
    }
    let input = graph.edges().iter().find(|e| e.dst.node == node)?;
    traced_gpu_device(graph, input.src.node)
}

/// Domains the node emits, tracing through structural tee/demux nodes and
/// domain-forwarding elements (which forward their single input's domain) to the
/// real producer. Used by the converter auto-plug so a tee or caps filter fed by
/// a GPU decoder reports the GPU domain downstream rather than the `System`
/// default.
fn traced_output_domains<'a>(graph: &Graph<GraphNodeRef<'a>>, node: NodeId) -> DomainSet {
    let is_tee = matches!(graph.node_kind(node), Some(NodeKind::Tee(_)));
    if is_tee || forwards_input_domain(graph.element(node)) {
        // Domain-transparent: trace its single input's producer.
        return match graph.edges().iter().find(|e| e.dst.node == node) {
            Some(in_edge) => traced_output_domains(graph, in_edge.src.node),
            None => DomainSet::only(MemoryDomainKind::System),
        };
    }
    graph
        .element(node)
        .map(|n| n.output_domains())
        .unwrap_or(DomainSet::only(MemoryDomainKind::System))
}

fn forwards_input_domain(node: Option<&GraphNodeRef<'_>>) -> bool {
    matches!(node, Some(GraphNodeRef::Element(e)) if e.output_domain_follows_input())
}

/// As [`run_graph`], but posts pipeline [`BusMessage`](crate::BusMessage)s to
/// `bus`: a startup `NegotiationFailed`, per transform / sink a `Buffering`
/// level report each time that element's input link crosses a fill quartile
/// (interior links included), and a `DurationChanged` when a source first
/// reports its duration, so the app can show a buffering indicator, wait
/// for a full buffer, or size a seek bar.
pub async fn run_graph_with_bus<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    bus: &BusHandle,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        Some(bus),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .await
}

/// As [`run_graph`], but taps live telemetry into `observer` and (optionally)
/// posts events to `bus`, the pairing a dev dashboard consumes: the observer
/// carries the graph topology plus per-element `process()` latency / input-link
/// fill, readable mid-run via [`Observer::snapshot`](crate::runtime::Observer::snapshot)
/// from a concurrent task, while the bus carries the out-of-band events (caps
/// changes surface as `Info`/`NegotiationFailed`, plus `Buffering` / `Qos` /
/// `Eos` / `Error`). Pass `bus: None` for telemetry only.
pub async fn run_graph_observed<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    observer: &Observer,
    bus: Option<&BusHandle>,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        bus,
        None,
        None,
        None,
        Some(observer),
        None,
        None,
        None,
        None,
        None,
    )
    .await
}

/// As [`run_graph_observed`], with a [`GraphMutator`] for changing the running
/// graph. The observer and mutator share the same prepared graph and caps.
pub fn run_graph_observed_mutable<'a, 'o, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &'a Clk,
    link_capacity: impl Into<LinkCapacity>,
    observer: &'o Observer,
    bus: Option<&'o BusHandle>,
) -> (GraphMutator<'a>, BoxFuture<'o, Result<RunStats, G2gError>>)
where
    'a: 'o,
{
    let capacity: LinkCapacity = link_capacity.into();
    let (mutator, requests) = mutation_channel(MUTATION_QUEUE_DEPTH);
    let run = run_graph_inner(
        graph,
        clock,
        capacity,
        bus,
        None,
        None,
        None,
        Some(observer),
        None,
        None,
        None,
        Some(requests),
        None,
    );
    (mutator, Box::pin(run))
}

/// As [`run_graph`], but publishes playback progress into `progress`: the
/// sink arm publishes the stream-time [`position`](PipelineProgress::position) of
/// every buffer it consumes, and the source arm publishes the
/// [`duration`](PipelineProgress::duration) its source reports
/// ([`SourceLoop::query_duration`]). The application polls the handle while the
/// pipeline runs, the `POSITION` / `DURATION` query analog.
///
/// `bus` carries the out-of-band messages of [`run_graph_with_bus`] (the
/// matching `DurationChanged` push notification, and the `ElementError` naming
/// what ended the run); pass `None` for progress alone. A caller that reacts to a
/// failure by re-plugging the graph needs both, since the decision is "which
/// element failed" plus "had anything been presented yet".
pub async fn run_graph_with_progress<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    progress: &PipelineProgress,
    bus: Option<&BusHandle>,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        bus,
        None,
        Some(progress),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .await
}

/// Coarsen a link fill percent into a 0..=4 quartile band, so an arm posts a
/// `Buffering` message on a meaningful level transition (underrun, quarter
/// steps, full) rather than on every packet.
fn buffering_bucket(percent: u8) -> u8 {
    (percent / 25).min(4)
}

// One sample per loop pass serves both the bus report and the probe.
fn sample_fill(bus: Option<&BusHandle>, probe: &Probe, in_rx: &LinkReceiver) -> Option<u8> {
    (bus.is_some() || probe.is_some()).then(|| in_rx.fill_percent())
}

/// Post a `Buffering` level when an arm's input-link fill crosses a quartile
/// band, naming the element the link feeds so an application can tell an
/// interior link from the one feeding a sink. `last` carries the band across
/// loop iterations.
fn report_buffering(
    bus: Option<&BusHandle>,
    probe: &Probe,
    fill: Option<u8>,
    last: &mut Option<u8>,
) {
    let (Some(b), Some(pct)) = (bus, fill) else {
        return;
    };
    let bucket = buffering_bucket(pct);
    if *last != Some(bucket) {
        *last = Some(bucket);
        b.try_post(BusMessage::Buffering {
            percent: pct,
            element: probe
                .as_deref()
                .map(|p| alloc::string::String::from(p.name())),
        });
    }
}

#[cfg(feature = "metadata")]
fn frame_capture_unix_ns(packet: &PipelinePacket) -> Option<i64> {
    let PipelinePacket::DataFrame(frame) = packet else {
        return None;
    };
    frame
        .meta
        .get::<crate::meta::WallClockMeta>()
        .map(|wall_clock| wall_clock.unix_nanos)
}

#[cfg(feature = "metadata")]
fn post_frame_identity(
    bus: Option<&BusHandle>,
    probe: &Probe,
    report: Option<crate::frame_identity::FrameIdentityStats>,
) {
    let (Some(bus), Some(stats)) = (bus, report) else {
        return;
    };
    bus.try_post(BusMessage::FrameIdentity {
        element: probe
            .as_deref()
            .map(|p| alloc::string::String::from(p.name()))
            .unwrap_or_default(),
        stats,
    });
}

/// As [`run_graph`], but driven by a [`StateController`]: every `Sink`
/// arm gates on the controller, so the whole DAG (linear / fan-out / fan-in /
/// diamond) honors `NULL → READY → PAUSED → PLAYING`. Preroll aggregates: the
/// async `Paused` transition completes only when *all* sinks have prerolled
/// (the runner calls [`StateController::expect_prerolls`] with the sink count).
pub async fn run_graph_stateful<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    state: &StateController,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        None,
        Some(state.clone()),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .await
}

/// As [`run_graph_with_progress`], but with a [`FlightRecorder`] attached:
/// every edge keeps a bounded ring of its most recent packets while the
/// run goes, and on failure the caller writes them out with
/// [`FlightRecorder::dump_to_dir`] as one replayable recording per edge. An hour
/// of live streaming that ends in an error hands back the last moments of
/// traffic instead of nothing.
///
/// `progress` is optional (the recorder does not need it); pass `None` for the
/// plain [`run_graph`] behavior plus recording.
pub async fn run_graph_recorded<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    progress: Option<&PipelineProgress>,
    bus: Option<&BusHandle>,
    recorder: &FlightRecorder,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        bus,
        None,
        progress,
        None,
        None,
        Some(recorder),
        None,
        None,
        None,
        None,
    )
    .await
}

/// [`run_graph_observed`] plus the [`run_graph_recorded`] flight recorder, for a
/// tool that watches a run live and still wants the last packets when it fails.
pub async fn run_graph_observed_recorded<'a, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    observer: &Observer,
    bus: Option<&BusHandle>,
    recorder: &FlightRecorder,
) -> Result<RunStats, G2gError> {
    run_graph_inner(
        graph,
        clock,
        link_capacity,
        bus,
        None,
        None,
        None,
        Some(observer),
        Some(recorder),
        None,
        None,
        None,
        None,
    )
    .await
}

/// As [`run_graph`], but posts a structured
/// [`BusMessage::NegotiationFailed`](crate::BusMessage::NegotiationFailed) to
/// `bus` on a startup negotiation failure. The convenience wrappers' `_with_bus`
/// variants build a borrowing `Graph` and route through here; `run_graph` passes
/// `None`.
/// Result of negotiating and configuring a graph, shared by the cooperative and
/// thread-per-arm drivers: the DAG-wide folds (latency / clock / allocation)
/// plus the solved per-edge caps, computed once before the arms take the elements.
#[derive(Debug)]
struct Prepared {
    solution: Vec<Caps>,
    feasibility: Vec<Option<CapsSet>>,
    latency: LatencyReport,
    latency_fold: alloc::sync::Arc<LatencyFold>,
    allocation: Option<AllocationParams>,
    startup_edge_proposals: Vec<Option<AllocationParams>>,
    clock_priority: ClockPriority,
    base_time_ns: u64,
    /// Every clock the elements offered, kept so the health monitor can re-elect
    /// over the survivors. Empty when no monitor runs.
    clock_candidates: Vec<ClockCandidate>,
    /// The swappable handle the sinks' [`ClockSync`] points at, so a re-election
    /// retargets them. `Some` exactly when the monitor runs.
    elected_clock: Option<alloc::sync::Arc<ElectedClock>>,
    /// Every node's instance name, indexed by `NodeId`. The arm loop copies
    /// these into arm order so a failed run can name the element that raised the
    /// error.
    names: Vec<alloc::string::String>,
    /// The latency-folded [`ClockSync`] the sinks received, kept so a sink the
    /// mutator splices in later is paced like the ones negotiated at startup.
    /// `None` when no clock was elected.
    sink_clock_sync: Option<ClockSync>,
}

// Returns the first counter-proposal, paired with the node producing into its proposer.
fn configure_nodes(
    vg: &mut ValidatedGraph<GraphNodeRef<'_>>,
    topo: &[NodeId],
    solution: &[Caps],
) -> Result<Option<(NodeId, Caps)>, G2gError> {
    for &node in topo {
        match vg.kind(node) {
            NodeKind::Source => {
                let caps = solution[vg.out_edges(node)[0]].clone();
                let GraphNodeRef::Source(src) =
                    vg.element_mut(node).ok_or(G2gError::CapsMismatch)?
                else {
                    return Err(G2gError::CapsMismatch);
                };
                if let ConfigureOutcome::ReFixate(counter) = src.configure_pipeline(&caps)? {
                    return Ok(Some((node, counter)));
                }
            }
            NodeKind::Transform | NodeKind::Sink => {
                let caps = solution[vg.in_edges(node)[0]].clone();
                // A transform also learns its negotiated OUTPUT caps (M185), so a
                // caps-driven transform (videoscale fed by a downstream
                // capsfilter) can take its target from the solve. Sinks have no
                // output edge and skip it.
                let out_caps = vg.out_edges(node).first().map(|&eid| solution[eid].clone());
                let GraphNodeRef::Element(elem) =
                    vg.element_mut(node).ok_or(G2gError::CapsMismatch)?
                else {
                    return Err(G2gError::CapsMismatch);
                };
                if let ConfigureOutcome::ReFixate(counter) = elem.configure_pipeline(&caps)? {
                    return Ok(Some((vg.edge(vg.in_edges(node)[0]).src.node, counter)));
                }
                if let Some(out_caps) = out_caps {
                    elem.configure_output(&out_caps)?;
                }
            }
            NodeKind::Tee(_) => {
                // A plain (broadcast) tee carries no element. A demux is a
                // tee-shaped node carrying a `MultiOutputElement`, configured
                // with its single input edge's negotiated caps (the byte stream);
                // each branch retypes later via per-output `CapsChanged`.
                if matches!(vg.element(node), Some(GraphNodeRef::Demux(_))) {
                    let caps = solution[vg.in_edges(node)[0]].clone();
                    let GraphNodeRef::Demux(elem) =
                        vg.element_mut(node).ok_or(G2gError::CapsMismatch)?
                    else {
                        return Err(G2gError::CapsMismatch);
                    };
                    if let ConfigureOutcome::ReFixate(counter) = elem.configure_pipeline(&caps)? {
                        return Ok(Some((vg.edge(vg.in_edges(node)[0]).src.node, counter)));
                    }
                }
            }
            // A terminal fan-out source has no configure hook: its ports'
            // caps were solved from `output_caps` and each downstream sink
            // configures from its own in-edge.
            NodeKind::FanoutSrc(_) => {}
            NodeKind::Muxer(_) | NodeKind::FaninSink(_) => {
                // Configure each input pad with its in-edge's negotiated caps
                // (a terminal fan-in has no output edge to configure).
                let in_edges: Vec<usize> = vg.in_edges(node).to_vec();
                for &eid in &in_edges {
                    let pad = vg.edge(eid).dst.index as usize;
                    let caps = solution[eid].clone();
                    let GraphNodeRef::Muxer(elem) =
                        vg.element_mut(node).ok_or(G2gError::CapsMismatch)?
                    else {
                        return Err(G2gError::CapsMismatch);
                    };
                    if let ConfigureOutcome::ReFixate(counter) =
                        elem.configure_pipeline(pad, &caps)?
                    {
                        return Ok(Some((vg.edge(eid).src.node, counter)));
                    }
                }
                if let Some(&out_edge) = vg.out_edges(node).first() {
                    let GraphNodeRef::Muxer(elem) =
                        vg.element_mut(node).ok_or(G2gError::CapsMismatch)?
                    else {
                        return Err(G2gError::CapsMismatch);
                    };
                    elem.configure_output(&solution[out_edge])?;
                }
            }
            // Only the input pads configure: the outputs carry caps the session
            // declared in `output_caps`.
            NodeKind::Duplex { .. } => {
                let in_edges: Vec<usize> = vg.in_edges(node).to_vec();
                for &eid in &in_edges {
                    let pad = vg.edge(eid).dst.index as usize;
                    let caps = solution[eid].clone();
                    let GraphNodeRef::Duplex(session) =
                        vg.element_mut(node).ok_or(G2gError::CapsMismatch)?
                    else {
                        return Err(G2gError::CapsMismatch);
                    };
                    if let ConfigureOutcome::ReFixate(counter) =
                        session.configure_input(pad, &caps)?
                    {
                        return Ok(Some((vg.edge(eid).src.node, counter)));
                    }
                }
            }
        }
    }
    Ok(None)
}

// A demux or muxer on the way up has no source whose caps the counter could replace.
fn upstream_source(vg: &ValidatedGraph<GraphNodeRef<'_>>, mut node: NodeId) -> Option<NodeId> {
    loop {
        let passes_caps_up = match vg.kind(node) {
            NodeKind::Source => return Some(node),
            NodeKind::Transform => true,
            NodeKind::Tee(_) => vg.element(node).is_none(),
            _ => false,
        };
        if !passes_caps_up {
            return None;
        }
        node = vg.edge(vg.in_edges(node)[0]).src.node;
    }
}

const FANOUT_SOURCE_CATEGORY: &str = "session-src";

#[derive(Clone, Copy)]
struct ProbeTaps<'t> {
    observer: Option<&'t Observer>,
    visit_recorder: Option<&'t alloc::sync::Arc<dyn VisitRecorder>>,
}

// the domain of the node producing onto each edge
fn edge_memory(vg: &ValidatedGraph<GraphNodeRef<'_>>) -> Vec<crate::memory::MemoryDomainKind> {
    (0..vg.edge_count())
        .map(|id| producer_memory(vg, vg.edge(id).src.node))
        .collect()
}

// tees and domain-forwarding elements emit the domain of their single input
fn producer_memory(vg: &ValidatedGraph<GraphNodeRef<'_>>, node: NodeId) -> MemoryDomainKind {
    let is_tee = matches!(vg.kind(node), NodeKind::Tee(_));
    if is_tee || forwards_input_domain(vg.element(node)) {
        if let Some(&in_edge) = vg.in_edges(node).first() {
            return producer_memory(vg, vg.edge(in_edge).src.node);
        }
    }
    vg.element(node)
        .map(|e| e.output_memory())
        .unwrap_or(MemoryDomainKind::System)
}

/// Phases 1-3.5 of the graph runner: name instances + mint probes, probe source
/// caps, solve + configure the whole DAG, run the allocation cascade, and elect
/// the clock. Mutates `vg` (configure / clock-sync / instance names) and returns
/// the per-node probes plus the folded [`Prepared`] stats. Shared verbatim by
/// [`run_graph_inner`] (cooperative) and [`run_graph_threaded`] (thread-per-arm)
/// so both negotiate identically and differ only in how they run the arms.
async fn prepare_graph<'a>(
    vg: &mut ValidatedGraph<GraphNodeRef<'a>>,
    topo: &[NodeId],
    state: &Option<StateController>,
    bus: Option<&BusHandle>,
    clock: &dyn PipelineClock,
    taps: ProbeTaps<'_>,
    clock_monitor: bool,
) -> Result<(Vec<Probe>, Prepared), G2gError> {
    let ProbeTaps {
        observer,
        visit_recorder,
    } = taps;
    let n = vg.node_count();
    // M78: tell the controller how many sinks must preroll before the async
    // `Paused` transition completes (aggregated `AsyncDone`).
    if let Some(sc) = state {
        let sinks = topo
            .iter()
            .filter(|&&n| matches!(vg.kind(n), NodeKind::Sink))
            .count();
        sc.expect_prerolls(sinks);
    }

    // M179: give every payload instance (source, transform, sink, muxer, demux,
    // session) a log name and log its addition: the launch line's `name=` when it
    // set one (M842), else `<category>N` per category (the GStreamer
    // `videotestsrc0` convention). Done before negotiation
    // so an element's own log lines (e.g. at `configure_pipeline`) already carry
    // the instance name. Naming runs whether or not a sink is installed (it is
    // cheap; the `g2g_info!` is threshold-gated).
    // M399: while naming, mint a measured-latency probe for each interior element
    // (Transform / Sink: the nodes with a `process()`), keyed by its instance name.
    let mut probes: Vec<Probe> = (0..n).map(|_| None).collect();
    // Per-node instance names, captured for the observer tap. Indexed by
    // `NodeId`, like `probes`.
    let mut names: Vec<alloc::string::String> = alloc::vec![alloc::string::String::new(); n];
    {
        let reserved = (0..n).filter_map(|i| {
            vg.node_name(NodeId(i as u32))
                .map(alloc::string::String::from)
        });
        let mut namer = crate::log::InstanceNamer::with_reserved(reserved);
        for &node in topo {
            // M694: fan-in / fan-out nodes carry a `process()` too, so name and
            // probe them alongside transforms / sinks. M1146: a plain broadcast
            // tee carries no element, and is named all the same, so a mutator can
            // address the edge into it and the topology dumps show it.
            let category = match vg.kind(node) {
                // A terminal fan-in carries a `Muxer` payload but is a session
                // sink, not a merging mux; name it accordingly. The fan-out
                // source is its receive-side mirror.
                NodeKind::FaninSink(_) => "session",
                NodeKind::FanoutSrc(_) => FANOUT_SOURCE_CATEGORY,
                NodeKind::Tee(_) if vg.element(node).is_none() => "tee",
                _ => match vg.element_mut(node) {
                    Some(GraphNodeRef::Source(src)) => src.log_category(),
                    Some(GraphNodeRef::Element(elem)) => elem.log_category(),
                    Some(GraphNodeRef::Muxer(_)) => "mux",
                    Some(GraphNodeRef::FanoutSource(_)) => FANOUT_SOURCE_CATEGORY,
                    Some(GraphNodeRef::Demux(_)) => "demux",
                    Some(GraphNodeRef::Duplex(_)) => "duplex",
                    None => continue, // no element and no structural name of its own
                },
            };
            // M847: a launch line's `log-category=` replaces the type category for
            // this instance's own log lines and their filtering. Applied before
            // naming so the element's first lines already carry it; naming still
            // keys on the type category, so siblings keep counting `<type>N`.
            let category_override = vg.node_log_category(node).map(alloc::string::String::from);
            if let Some(over) = category_override.clone() {
                match vg.element_mut(node) {
                    Some(GraphNodeRef::Source(src)) => src.set_log_category(over),
                    Some(GraphNodeRef::Element(elem)) => elem.set_log_category(over),
                    Some(GraphNodeRef::Muxer(mux)) => mux.set_log_category(over),
                    Some(GraphNodeRef::FanoutSource(src)) => src.set_log_category(over),
                    Some(GraphNodeRef::Demux(demux)) => demux.set_log_category(over),
                    Some(GraphNodeRef::Duplex(_)) | None => {}
                }
            }
            let name = namer.add(category, vg.node_name(node));
            let log_name = ElementLogName {
                category,
                category_override,
                instance: name.clone(),
            };
            names[node.0 as usize] = name.clone();
            match vg.element_mut(node) {
                Some(GraphNodeRef::Source(src)) => src.set_instance_name(name.clone()),
                Some(GraphNodeRef::Element(elem)) => elem.set_instance_name(name.clone()),
                Some(GraphNodeRef::Muxer(mux)) => mux.set_instance_name(name.clone()),
                Some(GraphNodeRef::FanoutSource(src)) => src.set_instance_name(name.clone()),
                Some(GraphNodeRef::Demux(demux)) => demux.set_instance_name(name.clone()),
                Some(GraphNodeRef::Duplex(_)) | None => {}
            }
            // M1164: a source reports out of band about itself, a fanned-out
            // session included (M1170); a transform or sink posts what it
            // observes (a metasink's records), a demux its streams and tags.
            if let Some(bus) = bus {
                match vg.element_mut(node) {
                    Some(GraphNodeRef::Source(src)) => src.set_bus(bus.clone()),
                    Some(GraphNodeRef::FanoutSource(src)) => src.set_bus(bus.clone()),
                    Some(GraphNodeRef::Element(elem)) => elem.set_bus(bus.clone()),
                    Some(GraphNodeRef::Demux(demux)) => demux.set_bus(bus.clone()),
                    Some(GraphNodeRef::Muxer(mux)) => mux.set_bus(bus.clone()),
                    _ => {}
                }
            }
            if let Some(state) = state {
                match vg.element_mut(node) {
                    Some(GraphNodeRef::Source(src)) => src.set_state_controller(state.clone()),
                    Some(GraphNodeRef::Element(elem)) => elem.set_state_controller(state.clone()),
                    _ => {}
                }
            }
            // Mint a measured-latency probe for every node with a `process()`:
            // transforms, sinks, muxers, and demuxers (a demux is a `Tee`-kind
            // node whose payload is a `Demux` element).
            let has_process = matches!(
                vg.kind(node),
                NodeKind::Transform | NodeKind::Sink | NodeKind::Muxer(_) | NodeKind::FaninSink(_)
            ) || matches!(vg.element(node), Some(GraphNodeRef::Demux(_)));
            if has_process {
                // M851: only an observed run records per-frame journeys; the
                // end-of-run report needs the histograms alone.
                probes[node.0 as usize] = Some(ElementProbe::recording(
                    log_name,
                    observer.is_some().then(journey_ring),
                    visit_recorder.cloned(),
                ));
            }
        }
    }

    // Dev-tooling tap: hand the observer the topology + a clone of every probe
    // `Arc`, so a concurrent task can read live per-element telemetry while the
    // arms run. No-op (and zero cost) when no observer was supplied.
    if let Some(obs) = observer {
        let roles: Vec<crate::runtime::NodeRole> =
            (0..n).map(|i| vg.kind(NodeId(i as u32)).into()).collect();
        let edges: Vec<crate::runtime::EdgeInfo> = vg
            .edges()
            .iter()
            .map(|e| crate::runtime::EdgeInfo {
                from: e.src.node.0 as usize,
                to: e.dst.node.0 as usize,
                ..Default::default()
            })
            .collect();
        obs.register(names.clone(), roles, probes.clone(), edges);
    }

    // Phase 1: probe each source's produce set (async) into an owned map,
    // releasing the mutable borrow before the constraint phase borrows every
    // node. A source that offers alternatives (a camera's pixel formats) hands
    // over all of them, so the solve picks the one downstream can take.
    let mut source_caps = probe_sources(vg).await?;

    let mut attempts = 0u32;
    let (solution, feasibility, allocation, startup_edge_proposals) = loop {
        attempts += 1;
        if attempts > MAX_FIXATION_ATTEMPTS {
            return Err(G2gError::FixationFailed);
        }
        // Phase 2: build a per-node constraint and solve the whole DAG, and snapshot
        // each edge's downstream feasibility (D4) for the mid-stream re-solve. The
        // transform/sink constraints borrow their elements immutably (coexisting),
        // so both are computed and the borrows released before configure.
        let (solution, feasibility): (Vec<Caps>, Vec<Option<CapsSet>>) = {
            let constraints = build_node_constraints(vg, &source_caps)?;
            let preferences = build_node_preferences(vg);
            let solution =
                solve_graph_preferred(vg, &constraints, &preferences, &|node| caps_label(vg, node))
                    .map_err(|f| {
                        report_nego_failure(bus, f);
                        G2gError::CapsMismatch
                    })?;
            let feasibility = graph_downstream_feasibility(vg, &constraints, &solution);
            (solution, feasibility)
        };

        // Allocation cascade in reverse topo order: each element absorbs the
        // proposal arriving on its output edge(s) (`configure_allocation`), then
        // proposes from its output-link caps; the proposal is stored on its input
        // edge(s) for its upstream to absorb. A tee joins its branch proposals
        // (most-restrictive intersection, loud failure on a domain conflict) onto
        // its single input; a muxer proposes its own per-pad demand onto each input
        // edge (the boundary now crosses at startup). The source's absorbed proposal
        // is the reported `allocation`. For a linear chain this is byte-for-byte the
        // linear runner's sink->source fold. It runs before Phase 3 so a decoder
        // sizes its pool from the downstream `min_buffers` when it opens.
        let CascadeOutcome {
            allocation,
            startup_edge_proposals,
        } = cascade_allocation(vg, topo, &solution)?;

        // Phase 3: configure each element with its negotiated caps.
        let Some((proposer, counter)) = configure_nodes(vg, topo, &solution)? else {
            break (solution, feasibility, allocation, startup_edge_proposals);
        };
        // A counter-proposal restarts negotiation with it as the upstream source's produce set.
        let source = upstream_source(vg, proposer).ok_or(G2gError::FixationFailed)?;
        source_caps[source.0 as usize] = Some(CapsSet::one(counter));
    };
    for edge in vg.edges() {
        let Some(GraphNodeRef::Element(producer)) = vg.element(edge.src.node) else {
            continue;
        };
        let emits = producer.output_domains();
        // elements that never declared their memory report System, pass-throughs of GPU frames included
        if emits.contains(MemoryDomainKind::System) || producer.output_domain_follows_input() {
            continue;
        }
        if !emits
            .intersect(node_input_domains(vg, edge.dst.node))
            .is_empty()
        {
            continue;
        }
        crate::g2g_error!(
            crate::log::Target::category(crate::log::RUNTIME_CATEGORY),
            "{} emits only {emits:?} memory, which {} does not accept: link a converter between them, or call Registry::splice_domain_converters on the graph before running it",
            names[edge.src.node.0 as usize],
            names[edge.dst.node.0 as usize]
        );
        return Err(G2gError::UnsupportedDomain);
    }
    if let Some(obs) = observer {
        obs.register_edge_memory(edge_memory(vg));
    }

    // Phase 3.5: DAG-wide M12 folds, so the runner reports the same latency /
    // clock / allocation the linear runners do (the convenience wrappers reduce
    // to thin builders over this). Done before Phase 4 takes the elements.
    //
    // Latency fold + clock election over every element node (tee is structural
    // and contributes neither).
    let mut latency_fold = LatencyFold::new(vg, topo);
    let latency = latency_fold.aggregate();
    let clocks: Vec<Option<ClockCandidate>> =
        topo.iter().map(|&node| element_clock(vg, node)).collect();

    // M1123: hand the fold's liveness back down to every element, before any
    // arm starts. Unconditional, unlike the clock below: a path with no live
    // source is told `false` rather than left to assume one.
    for &node in topo {
        match vg.element_mut(node) {
            Some(GraphNodeRef::Element(elem)) => elem.configure_liveness(latency.live),
            Some(GraphNodeRef::Muxer(elem)) => elem.configure_liveness(latency.live),
            _ => {}
        }
    }

    let elected = elect_clock(clocks.iter().cloned());
    let (clock_priority, base_time_ns) = match &elected {
        Some(c) => (c.priority, c.clock.now_ns()),
        None => (ClockPriority::SystemFallback, clock.now_ns()),
    };

    // M1004: when the runner is going to watch the elected clock's health, the
    // sinks read it through a swappable handle instead of directly, so a
    // re-election after a loss retargets them without reaching the elements
    // again (they are already inside their arms by then).
    let elected_clock = elected
        .as_ref()
        .filter(|_| clock_monitor)
        .map(|c| alloc::sync::Arc::new(ElectedClock::new(c.clock.clone())));
    let clock_candidates: Vec<ClockCandidate> = if clock_monitor {
        clocks.into_iter().flatten().collect()
    } else {
        Vec::new()
    };

    // Hand the elected clock + base time to every sink so each presents its
    // frames at their running-time deadline (PTS pacing), the same as the linear
    // runners (M169). Only when a clock was elected; without one the sinks present
    // as fast as backpressure allows. Transforms get it too: `clocksync` paces on
    // it, and `mpegtslivesrc` maps stream time onto running time with its base.
    // The same sync is kept for a sink the mutator later splices in (M1149).
    // M176: under a state controller, arm one Playing-transition anchor
    // (shared across sinks) so each bases presentation on the play edge,
    // not on startup / its preroll frame; without one, the eager base time
    // stands. Armed once outside the loop; the anchor is cheaply cloned.
    let sink_clock_sync = elected.as_ref().map(|c| {
        let sink_clock: alloc::sync::Arc<dyn PipelineClock + Send + Sync> = match &elected_clock {
            Some(handle) => handle.clone(),
            None => c.clock.clone(),
        };
        pipeline_clock_sync(sink_clock, base_time_ns, state.as_ref(), latency)
    });
    // A live capture source or network session stamps running time off the
    // same sync, or off a fallback clock when none was elected.
    let source_clock_sync = sink_clock_sync
        .clone()
        .unwrap_or_else(|| fallback_source_sync(state.as_ref(), latency));
    for &node in topo {
        match (vg.element_mut(node), &sink_clock_sync) {
            (Some(GraphNodeRef::Source(src)), _) => src.set_clock_sync(source_clock_sync.clone()),
            (Some(GraphNodeRef::FanoutSource(src)), _) => {
                src.set_clock_sync(source_clock_sync.clone())
            }
            (Some(GraphNodeRef::Duplex(session)), _) => {
                session.set_clock_sync(source_clock_sync.clone())
            }
            (Some(GraphNodeRef::Element(elem)), Some(sync)) => elem.set_clock_sync(sync.clone()),
            (Some(GraphNodeRef::Demux(demux)), Some(sync)) => demux.set_clock_sync(sync.clone()),
            _ => {}
        }
    }
    latency_fold.sink_clock_sync = sink_clock_sync.clone();
    let latency_fold = alloc::sync::Arc::new(latency_fold);
    for &node in topo {
        if let Some(GraphNodeRef::Element(elem)) = vg.element_mut(node) {
            elem.configure_path_latency(PathLatency {
                fold: latency_fold.clone(),
                node,
            });
        }
    }

    Ok((
        probes,
        Prepared {
            solution,
            feasibility,
            latency,
            latency_fold,
            allocation,
            startup_edge_proposals,
            clock_priority,
            base_time_ns,
            clock_candidates,
            elected_clock,
            names,
            sink_clock_sync,
        },
    ))
}

/// Per-edge bounded channels plus the D4 β re-cascade coordinator, shared by the
/// cooperative and thread-per-arm drivers. Returns the edge sender/receiver
/// slots (taken by the arm loop), the shared leaky-link drop counter, the
/// per-transform `ArmDirective` receivers, and the coordinator + its handle.
struct GraphChannels {
    txs: Vec<Option<LinkSender>>,
    rxs: Vec<Option<LinkReceiver>>,
    dropped: alloc::sync::Arc<spin::Mutex<u64>>,
    arm_ctrl_rx: Vec<Option<Receiver<ArmDirective>>>,
    coord_handle: GraphCoordHandle,
    coordinator: GraphCoordinator,
    /// Per edge, the retargetable producing end a [`GraphMutator`] splices at.
    /// All `None` unless the run was asked for one.
    endpoints: Vec<Option<alloc::sync::Arc<ProducerEndpoint>>>,
}

/// Whether an edge is a mutation position: a 1:1 link carrying one stream, whose
/// producing end is a source, a transform or one output of a tee / demux, and
/// whose consuming end is a transform, a sink, one input pad of a muxer or
/// terminal fan-in, or the single input of a tee / demux. The
/// structural nodes themselves are not splice points: their caps and pad model is
/// not a 1:1 transform position, so a tee is addressed from above (the one edge
/// into it) and from below by each branch's consumer.
fn mutable_edge<E>(vg: &ValidatedGraph<E>, edge: usize) -> bool {
    matches!(
        vg.kind(vg.edge(edge).src.node),
        NodeKind::Source | NodeKind::Transform | NodeKind::Tee(_)
    ) && matches!(
        vg.kind(vg.edge(edge).dst.node),
        NodeKind::Transform
            | NodeKind::Sink
            | NodeKind::Muxer(_)
            | NodeKind::FaninSink(_)
            | NodeKind::Tee(_)
    )
}

/// The mutator's view of the running graph: every mutable edge with its
/// producing end, and every node with the edges that touch it. The arm loop
/// fills in each transform's element-return channel as it builds it.
fn live_topology<'a>(
    vg: &ValidatedGraph<GraphNodeRef<'a>>,
    names: &[alloc::string::String],
    endpoints: &[Option<alloc::sync::Arc<ProducerEndpoint>>],
    feasibility: &[Option<CapsSet>],
    link_capacity: usize,
) -> LiveTopology<'a> {
    let mut nodes: Vec<LiveNode<'a>> = Vec::with_capacity(vg.node_count());
    let mut branch_adds = Vec::with_capacity(vg.node_count());
    let mut pad_adds = Vec::with_capacity(vg.node_count());
    for (i, name) in names.iter().enumerate() {
        let node = NodeId(i as u32);
        // A plain tee and a muxer take new edges while they run; the receiving
        // end waits here for the arm that is built later.
        let (growth, branch_rx, pad_rx) = match vg.kind(node) {
            NodeKind::Tee(_) if !matches!(vg.element(node), Some(GraphNodeRef::Demux(_))) => {
                let (tx, rx) = bounded(MUTATION_QUEUE_DEPTH);
                let mode = match vg.fanout_policy(node) {
                    FanOutPolicy::FailLoud => BranchMode::FailLoud,
                    FanOutPolicy::AllowBranchDrop => BranchMode::Drop,
                };
                (Growth::Branches { adds: tx, mode }, Some(rx), None)
            }
            NodeKind::Muxer(_) => {
                let declared = match vg.element(node) {
                    Some(GraphNodeRef::Muxer(mux)) => mux.input_count(),
                    _ => 0,
                };
                let pads_in_use = vg
                    .in_edges(node)
                    .iter()
                    .map(|&eid| vg.edge(eid).dst.index as usize)
                    .collect();
                let (tx, rx) = bounded(MUTATION_QUEUE_DEPTH);
                let growth = Growth::Inputs {
                    adds: tx,
                    pads_in_use,
                    declared,
                };
                (growth, None, Some(rx))
            }
            _ => (Growth::Fixed, None, None),
        };
        branch_adds.push(branch_rx);
        pad_adds.push(pad_rx);
        nodes.push(LiveNode {
            name: name.clone(),
            named_at_startup: true,
            out_edges: Vec::new(),
            in_edges: Vec::new(),
            total_out_edges: vg.out_edges(node).len(),
            total_in_edges: vg.in_edges(node).len(),
            done: None,
            removable: matches!(vg.kind(node), NodeKind::Transform),
            properties: match (vg.kind(node), vg.element(node)) {
                (NodeKind::Transform | NodeKind::Sink | NodeKind::Muxer(_), _)
                | (NodeKind::Tee(_), Some(GraphNodeRef::Demux(_))) => {
                    Some(PropertyAccess::Arm(PropertyMailbox::new()))
                }
                (NodeKind::Source, Some(GraphNodeRef::Source(source))) => {
                    PropertyAccess::of_source(&**source)
                }
                (NodeKind::FanoutSrc(_), Some(GraphNodeRef::FanoutSource(source))) => {
                    PropertyAccess::of_fanout_source(&**source)
                }
                _ => None,
            },
            growth,
        });
    }
    let mut edges: Vec<LiveEdge> = Vec::new();
    for eid in 0..vg.edge_count() {
        let Some(endpoint) = endpoints[eid].clone() else {
            continue;
        };
        let edge = vg.edge(eid);
        let producer = edge.src.node.0 as usize;
        let consumer = edge.dst.node.0 as usize;
        nodes[producer].out_edges.push(edges.len());
        nodes[consumer].in_edges.push(edges.len());
        edges.push(LiveEdge {
            endpoint,
            consumer,
            feasible: feasibility[eid].clone(),
            policy: edge.policy,
            capacity: edge.capacity.unwrap_or(link_capacity),
            mode: branch_mode(vg, edge.dst.node),
        });
    }
    LiveTopology {
        nodes,
        edges,
        branch_adds,
        pad_adds,
    }
}

fn build_channels<'a>(
    vg: &ValidatedGraph<GraphNodeRef<'a>>,
    topo: &[NodeId],
    startup_edge_proposals: Vec<Option<AllocationParams>>,
    link_capacity: usize,
    instrument: bool,
    mutable: bool,
) -> GraphChannels {
    let n = vg.node_count();
    // Phase 4: one bounded channel per edge, then one arm per node. Each arm
    // takes the senders of its outgoing edges and the receivers of its
    // incoming edges (a tee holds n senders, a sink one receiver, etc.).
    let ne = vg.edge_count();
    let mut txs: Vec<Option<LinkSender>> = Vec::with_capacity(ne);
    let mut rxs: Vec<Option<LinkReceiver>> = Vec::with_capacity(ne);
    let mut endpoints: Vec<Option<alloc::sync::Arc<ProducerEndpoint>>> = Vec::with_capacity(ne);
    // Shared drop counter: leaky links (`LinkPolicy::DropOldest`/`DropNewest`)
    // increment it per dropped frame, so the total surfaces in `RunStats`.
    let dropped = alloc::sync::Arc::new(spin::Mutex::new(0u64));
    for eid in 0..ne {
        // A per-edge depth (a `queue max-size-buffers=N`) overrides the graph-wide
        // default; most edges leave it `None` and take `link_capacity`.
        let cap = vg.edge(eid).capacity.unwrap_or(link_capacity);
        // Transit instrumentation only where it is measured + read: `Block` edges
        // (no drops -> the stamp ring stays aligned) into a transform, sink, muxer,
        // fan-in sink or demux arm (which pops the stamp). Elsewhere a plain link
        // (zero cost).
        let dst = vg.edge(eid).dst.node;
        let pops_transit = matches!(
            vg.kind(dst),
            NodeKind::Transform | NodeKind::Sink | NodeKind::Muxer(_) | NodeKind::FaninSink(_)
        ) || matches!(vg.element(dst), Some(GraphNodeRef::Demux(_)));
        let instr_edge =
            instrument && vg.edge(eid).policy == crate::link::LinkPolicy::Block && pops_transit;
        let (mut tx, rx) = if instr_edge {
            link_with_transit(cap)
        } else {
            link(cap)
        };
        let policy = vg.edge(eid).policy;
        tx.set_policy(policy);
        if policy != crate::link::LinkPolicy::Block {
            tx.set_drop_counter(dropped.clone());
        }
        // Live per-edge traffic counters, on every edge while an observer or a
        // visit recorder is attached (unlike transit, they cost nothing to keep
        // aligned).
        if instrument {
            tx.set_counters(alloc::sync::Arc::new(
                crate::runtime::instrument::EdgeCounters::default(),
            ));
        }
        // M1115: the mutation gate, on the edges a splice can address.
        let endpoint = (mutable && mutable_edge(vg, eid)).then(ProducerEndpoint::new);
        tx.set_mutation(endpoint.clone());
        endpoints.push(endpoint);
        txs.push(Some(tx));
        rxs.push(Some(rx));
    }

    // D4 β coordinator: one `ArmDirective` channel per interruptible arm, plus
    // the upstream-arm adjacency the coordinator walks. Transforms take an
    // upstream demand; a muxer continues the walk through itself per input pad
    // (M839); a sink is the downstream end of a producer's settled pool. When
    // every such arm finishes (EOS-driven), the report handles drop and the
    // coordinator ends.
    let mut arm_ctrl: Vec<Option<Sender<ArmDirective>>> = (0..n).map(|_| None).collect();
    let mut arm_ctrl_rx: Vec<Option<Receiver<ArmDirective>>> = (0..n).map(|_| None).collect();
    let mut reporter_input_edges: Vec<Option<usize>> = (0..n).map(|_| None).collect();
    for &node in topo {
        if matches!(
            vg.kind(node),
            NodeKind::Transform | NodeKind::Sink | NodeKind::Muxer(_)
        ) {
            let (ctx, crx) = bounded::<ArmDirective>(link_capacity);
            arm_ctrl[node.0 as usize] = Some(ctx);
            arm_ctrl_rx[node.0 as usize] = Some(crx);
        }
    }
    // β reporters are transforms (after a directive) and sinks (on caps change);
    // each forwards up its single input edge.
    for &node in topo {
        if matches!(vg.kind(node), NodeKind::Transform | NodeKind::Sink) {
            reporter_input_edges[node.0 as usize] = vg.in_edges(node).first().copied();
        }
    }
    let (coord_tx, coord_rx) = bounded::<Recascade>(link_capacity);
    let coord_handle = GraphCoordHandle { tx: coord_tx };
    let coordinator = GraphCoordinator {
        rx: coord_rx,
        arm_ctrl,
        reporter_input_edges,
        edge_producers: (0..ne).map(|edge| edge_producer(vg, edge)).collect(),
        tee_branch_proposals: startup_edge_proposals,
    };

    GraphChannels {
        txs,
        rxs,
        dropped,
        arm_ctrl_rx,
        coord_handle,
        coordinator,
        endpoints,
    }
}

/// Start the flight recorder on every edge, through the same per-edge
/// content-inspection slot an observer's preview tap uses. Called once the
/// channels are built and before any packet flows, so each edge's ring opens
/// with its negotiated caps and the element names the run assigned. Generic over
/// the node payload because the cooperative runner borrows its elements and the
/// thread-per-arm one owns them, while the edges this reads are the same.
fn install_flight_recorder<E>(
    recorder: &crate::runtime::FlightRecorder,
    vg: &ValidatedGraph<E>,
    txs: &[Option<LinkSender>],
    solution: &[Caps],
    names: &[alloc::string::String],
) {
    for (eid, tx) in txs.iter().enumerate() {
        let (Some(tx), Some(caps)) = (tx.as_ref(), solution.get(eid)) else {
            continue;
        };
        let edge = vg.edge(eid);
        let label = crate::runtime::flight_recorder::edge_label(
            names,
            edge.src.node.0 as usize,
            edge.dst.node.0 as usize,
        );
        recorder.record_edge(label, caps, &tx.probe);
    }
}

/// Hand `obs` the per-edge taps that only exist once the channels are built: the
/// content-inspection slot, the negotiated caps, and the live traffic counters.
/// Aligned with the edge ids registered during `prepare_graph`.
fn register_edge_taps(
    obs: &Observer,
    txs: &[Option<LinkSender>],
    solution: &[Caps],
    link_capacity: usize,
) {
    obs.set_link_capacity(link_capacity);
    let probes: Vec<crate::runtime::channel::ProbeSlot> = txs
        .iter()
        .map(|o| o.as_ref().map(|s| s.probe.clone()).unwrap_or_default())
        .collect();
    let counters: Vec<Option<alloc::sync::Arc<crate::runtime::instrument::EdgeCounters>>> =
        txs.iter().map(|o| o.as_ref()?.counters.clone()).collect();
    obs.register_edges(probes, solution.to_vec(), counters);
}

/// The pre-flow copy-budget check both runners make: negotiation has
/// settled every edge's memory domain, so the copy plan is exact and a pipeline
/// that must stay zero-copy refuses to start rather than paying a host
/// round-trip at runtime.
fn enforce_copy_policy(
    vg: &ValidatedGraph<GraphNodeRef<'_>>,
    solution: &[Caps],
    policy: crate::copyplan::CopyPolicy,
) -> Result<(), G2gError> {
    let plan = copy_plan(vg, solution, &edge_memory(vg));
    plan.check(policy).map_err(|error| {
        crate::g2g_error!(
            crate::log::Target::category(crate::log::RUNTIME_CATEGORY),
            "{error}"
        );
        G2gError::CopyBudget
    })
}

/// One graph node's arm with its element and every link and handle it runs on,
/// ready to drive. The cooperative and thread-per-arm runners build the same
/// plans and differ only in where each arm's future is built and polled.
enum ArmPlan<'a> {
    Source {
        source: Box<dyn DynSourceLoop + 'a>,
        io: SourceArmIo,
        done: Option<Sender<Box<dyn DynSourceLoop + 'a>>>,
    },
    Transform {
        element: Box<dyn DynAsyncElement + 'a>,
        io: TransformArmIo,
        done: Option<Sender<Box<dyn DynAsyncElement + 'a>>>,
    },
    Sink {
        element: Box<dyn DynAsyncElement + 'a>,
        io: SinkArmIo,
        done: Option<Sender<Box<dyn DynAsyncElement + 'a>>>,
    },
    Demux {
        demux: Box<dyn DynMultiOutputElement + 'a>,
        io: DemuxArmIo,
    },
    Tee {
        in_rx: LinkReceiver,
        out_txs: Vec<LinkSender>,
        branch_drop: bool,
        adds: Option<Receiver<LinkSender>>,
        flush_count: Option<ArmFlushCount>,
    },
    FaninSink {
        session: Box<dyn DynMultiInputElement + 'a>,
        io: FaninSinkArmIo,
    },
    FanoutSrc {
        source: Box<dyn DynMultiOutputSource + 'a>,
        ports: MultiSenderSink,
        bus: Option<BusHandle>,
        probe: Probe,
    },
    Muxer {
        muxer: Box<dyn DynMultiInputElement + 'a>,
        parts: MuxerArmParts,
    },
    Duplex {
        session: Box<dyn DynMultiDuplexSession + 'a>,
        io: DuplexArmIo,
    },
}

impl<'a> ArmPlan<'a> {
    /// The arm's future. `drive_muxer` builds a muxer's, whose deadline ticker
    /// the two runners hold differently (a borrow vs a shared handle).
    fn drive<'f>(
        self,
        drive_muxer: impl FnOnce(
            Box<dyn DynMultiInputElement + 'a>,
            MuxerArmParts,
        ) -> BoxFuture<'f, Result<u64, G2gError>>,
    ) -> BoxFuture<'f, Result<u64, G2gError>>
    where
        'a: 'f,
    {
        #[cfg(feature = "std")]
        let probe = self.visit_probe();
        let arm: BoxFuture<'f, Result<u64, G2gError>> = match self {
            ArmPlan::Source {
                source,
                io,
                done: Some(done),
            } => Box::pin(lent_source_arm(source, io, done)),
            ArmPlan::Source {
                mut source,
                io,
                done: None,
            } => Box::pin(async move { run_source(&mut *source, io).await }),
            ArmPlan::Transform {
                element,
                io,
                done: Some(done),
            } => Box::pin(spliced_arm(element, io, done)),
            ArmPlan::Transform {
                element,
                io,
                done: None,
            } => element.drive_transform_arm(io),
            ArmPlan::Sink {
                element,
                io,
                done: Some(done),
            } => Box::pin(lent_sink_arm(element, io, done)),
            ArmPlan::Sink {
                element,
                io,
                done: None,
            } => element.drive_sink_arm(io),
            ArmPlan::Demux { demux, io } => demux.drive_demux_arm(io),
            ArmPlan::Tee {
                in_rx,
                out_txs,
                branch_drop,
                adds,
                flush_count,
            } => Box::pin(tee_arm(in_rx, out_txs, branch_drop, adds, flush_count)),
            ArmPlan::FaninSink { session, io } => session.drive_fanin_sink_arm(io),
            ArmPlan::FanoutSrc {
                source,
                ports,
                bus,
                probe,
            } => Box::pin(fanout_src_arm(source, ports, bus, probe)),
            ArmPlan::Muxer { muxer, parts } => drive_muxer(muxer, parts),
            ArmPlan::Duplex { session, io } => Box::pin(duplex_arm(session, io)),
        };
        #[cfg(feature = "std")]
        if let Some(probe) = probe {
            return Box::pin(PollTimed { arm, probe });
        }
        arm
    }

    #[cfg(feature = "std")]
    fn visit_probe(&self) -> Probe {
        let probe = match self {
            ArmPlan::Source { io, .. } => &io.probe,
            ArmPlan::Transform { io, .. } => &io.probe,
            ArmPlan::Sink { io, .. } => &io.probe,
            ArmPlan::Demux { io, .. } => &io.probe,
            ArmPlan::Tee { .. } => &None,
            ArmPlan::FaninSink { io, .. } => &io.probe,
            ArmPlan::FanoutSrc { probe, .. } => probe,
            ArmPlan::Muxer { parts, .. } => &parts.probe,
            ArmPlan::Duplex { io, .. } => &io.probe,
        };
        probe.clone().filter(|probe| probe.records_visits())
    }
}

#[cfg(feature = "std")]
struct PollTimed<'f> {
    arm: BoxFuture<'f, Result<u64, G2gError>>,
    probe: alloc::sync::Arc<ElementProbe>,
}

#[cfg(feature = "std")]
impl core::future::Future for PollTimed<'_> {
    type Output = Result<u64, G2gError>;

    fn poll(
        mut self: Pin<&mut Self>,
        cx: &mut core::task::Context<'_>,
    ) -> core::task::Poll<Self::Output> {
        self.probe.start_poll(crate::metrics::monotonic_ns());
        let polled = self.arm.as_mut().poll(cx);
        self.probe.end_poll(crate::metrics::monotonic_ns());
        polled
    }
}

/// An [`ArmPlan`] with the node kind and instance name its result is folded under.
struct PlannedArm<'a> {
    kind: NodeKind,
    name: alloc::string::String,
    plan: ArmPlan<'a>,
    seek_controller_ended_with: Option<SeekController>,
}

/// The negotiated run state [`plan_arms`] hands out to the arms.
struct ArmInputs<'r, 'a> {
    txs: &'r mut [Option<LinkSender>],
    rxs: &'r mut [Option<LinkReceiver>],
    arm_ctrl_rx: &'r mut [Option<Receiver<ArmDirective>>],
    coord_handle: &'r GraphCoordHandle,
    solution: &'r [Caps],
    feasibility: &'r [Option<CapsSet>],
    startup_edge_proposals: &'r [Option<AllocationParams>],
    probes: &'r [Probe],
    visit_recorder: Option<&'r alloc::sync::Arc<dyn VisitRecorder>>,
    names: &'r [alloc::string::String],
    controllers: &'r mut [Option<ArmController>],
    live: &'r mut Option<LiveTopology<'a>>,
    latency_fold: &'r alloc::sync::Arc<LatencyFold>,
    bus: Option<&'r BusHandle>,
    state: &'r Option<StateController>,
    progress: Option<&'r PipelineProgress>,
    seek_after_end: Option<&'r SeekAfterEnd>,
    run_end: &'r RunEndRequest,
}

/// Take each node's element and links, in topological order, and build its arm.
fn plan_arms<'a>(
    vg: &mut ValidatedGraph<GraphNodeRef<'a>>,
    topo: &[NodeId],
    inputs: ArmInputs<'_, 'a>,
) -> Result<Vec<PlannedArm<'a>>, G2gError> {
    let ArmInputs {
        txs,
        rxs,
        arm_ctrl_rx,
        coord_handle,
        solution,
        feasibility,
        startup_edge_proposals,
        probes,
        visit_recorder,
        names,
        controllers,
        live,
        latency_fold,
        bus,
        state,
        progress,
        seek_after_end,
        run_end,
    } = inputs;
    let mut planned = Vec::with_capacity(topo.len());
    let paused_sources = alloc::sync::Arc::new(PausedSources::default());
    for &node in topo {
        if let Some(progress) = progress {
            match vg.element_mut(node) {
                Some(GraphNodeRef::Source(src)) => src.set_progress(progress.clone()),
                Some(GraphNodeRef::Element(elem)) => elem.set_progress(progress.clone()),
                _ => {}
            }
        }
        let index = node.0 as usize;
        let kind = vg.kind(node);
        let in_e: Vec<usize> = vg.in_edges(node).to_vec();
        let out_e: Vec<usize> = vg.out_edges(node).to_vec();
        let mut in_rxs: Vec<LinkReceiver> = in_e
            .iter()
            .map(|&e| rxs[e].take().expect("edge rx present"))
            .collect();
        let mut out_txs: Vec<LinkSender> = out_e
            .iter()
            .map(|&e| txs[e].take().expect("edge tx present"))
            .collect();
        let element = vg.take_element(node);
        let flush_count = seek_after_end.and_then(|seek| seek.arm_flush_count(node));
        let properties = live
            .as_ref()
            .and_then(|t| t.nodes[index].properties.as_ref()?.arm_mailbox());
        // M1149: a mutable run keeps every source, transform and sink element
        // reachable, so a replace or remove can hand it back once its arm ends.
        let element_done = |live: &mut Option<LiveTopology<'a>>| {
            live.as_mut().map(|topology| {
                let (done_tx, done_rx) = bounded(1);
                topology.nodes[index].done = Some(Handback::Element(done_rx));
                done_tx
            })
        };
        let plan = match (kind, element) {
            (NodeKind::Muxer(_), Some(GraphNodeRef::Muxer(muxer))) => {
                let pads: Vec<usize> = in_e
                    .iter()
                    .map(|&eid| vg.edge(eid).dst.index as usize)
                    .collect();
                // The arm drains each input link round-robin. A single shared
                // FIFO would let a fast input (e.g. a free-running background)
                // monopolize the queue and starve a slower real-time input (e.g. a
                // 30 fps camera): the camera's overlay would freeze and, worse,
                // its EOS would never arrive, hanging the all-inputs-EOS
                // aggregation forever. Links are indexed by pad so a muxer's
                // `process(pad, ..)` keeps its per-input geometry straight even if
                // pads link out of order.
                let input_qos: Vec<QosSlot> = in_rxs.iter().map(LinkReceiver::qos_slot).collect();
                let input_count = in_rxs.len();
                ArmPlan::Muxer {
                    muxer,
                    parts: MuxerArmParts {
                        pad_rxs: pads.into_iter().zip(in_rxs).collect(),
                        readable_inputs: ReadableInputs::new(
                            &paused_sources,
                            source_groups(vg, node),
                        ),
                        input_qos,
                        out_tx: out_txs.pop().expect("muxer output edge"),
                        input_count,
                        current_output: solution[out_e[0]].clone(),
                        beta: Box::new(mux_beta(
                            vg,
                            node,
                            &in_e,
                            out_e[0],
                            solution,
                            startup_edge_proposals[out_e[0]].clone(),
                            coord_handle.clone(),
                        )),
                        arm_rx: arm_ctrl_rx[index].take().expect("muxer ctrl rx"),
                        probe: probes[index].clone(),
                        control: controllers[index].take(),
                        properties,
                        pad_adds: live.as_mut().and_then(|t| t.pad_adds[index].take()),
                    },
                }
            }
            (NodeKind::Source, Some(GraphNodeRef::Source(source))) => {
                let log_name = ElementLogName {
                    category: source.log_category(),
                    category_override: vg.node_log_category(node).map(alloc::string::String::from),
                    instance: names[index].clone(),
                };
                ArmPlan::Source {
                    io: SourceArmIo {
                        out_tx: out_txs.pop().expect("source output edge"),
                        bus: bus.cloned(),
                        progress: progress.cloned(),
                        segment: Segment::new(),
                        probe: traced_source_probe(&log_name, visit_recorder),
                        log_name,
                        run_end: run_end.clone(),
                        latency: Some(LatencyFold::publisher(latency_fold, node)),
                    },
                    source,
                    done: live.as_mut().map(|topology| {
                        let (done_tx, done_rx) = bounded(1);
                        topology.nodes[index].done = Some(Handback::Source(done_rx));
                        done_tx
                    }),
                }
            }
            (NodeKind::Transform, Some(GraphNodeRef::Element(element))) => {
                let out_edge = out_e[0];
                ArmPlan::Transform {
                    element,
                    io: TransformArmIo {
                        in_rx: in_rxs.pop().expect("transform input edge"),
                        out_tx: out_txs.pop().expect("transform output edge"),
                        arm_rx: arm_ctrl_rx[index].take().expect("transform ctrl rx"),
                        coord: coord_handle.clone(),
                        node,
                        in_caps: solution[in_e[0]].clone(),
                        out_caps: solution[out_edge].clone(),
                        downstream_feasible: feasibility[out_edge].clone(),
                        mode: branch_mode(vg, node),
                        bus: bus.cloned(),
                        probe: probes[index].clone(),
                        control: controllers[index].take(),
                        properties,
                        flush_count,
                        keep_after_eos: false,
                        latency: Some(LatencyFold::publisher(latency_fold, node)),
                    },
                    done: element_done(live),
                }
            }
            (NodeKind::Sink, Some(GraphNodeRef::Element(element))) => {
                let in_rx = in_rxs.pop().expect("sink input edge");
                advertise_orientation(&in_rx, element.absorbed_orientations());
                ArmPlan::Sink {
                    element,
                    io: SinkArmIo {
                        in_rx,
                        arm_rx: arm_ctrl_rx[index].take().expect("sink ctrl rx"),
                        coord: coord_handle.clone(),
                        node,
                        mode: branch_mode(vg, node),
                        bus: bus.cloned(),
                        state: state.clone(),
                        progress: progress.cloned(),
                        probe: probes[index].clone(),
                        control: controllers[index].take(),
                        properties,
                        stream_end: seek_after_end.and_then(|seek| seek.sink_report(node)),
                        run_end: run_end.clone(),
                    },
                    done: element_done(live),
                }
            }
            // A tee-shaped node carrying a demux element routes per-output; a
            // plain tee broadcasts.
            (NodeKind::Tee(_), Some(GraphNodeRef::Demux(demux))) => ArmPlan::Demux {
                demux,
                io: DemuxArmIo {
                    in_rx: in_rxs.pop().expect("tee input edge"),
                    out_txs: out_txs_by_port(vg, node, out_txs),
                    probe: probes[index].clone(),
                    latency: LatencyFold::publisher(latency_fold, node),
                    flush_count,
                    bus: bus.cloned(),
                    progress: progress.cloned(),
                    properties,
                },
            },
            // Under `AllowBranchDrop` the broadcast tolerates a branch that has
            // dropped out (closed its channel).
            (NodeKind::Tee(_), None) => ArmPlan::Tee {
                in_rx: in_rxs.pop().expect("tee input edge"),
                out_txs,
                branch_drop: vg.fanout_policy(node) == FanOutPolicy::AllowBranchDrop,
                adds: live.as_mut().and_then(|t| t.branch_adds[index].take()),
                flush_count,
            },
            (NodeKind::FaninSink(_), Some(GraphNodeRef::Muxer(session))) => {
                let (pad_rxs, reverse) =
                    fanin_sink_pads(vg, node, in_rxs, |pad| session.reverse_channel(pad));
                ArmPlan::FaninSink {
                    session,
                    io: FaninSinkArmIo {
                        pad_rxs,
                        readable_inputs: ReadableInputs::new(
                            &paused_sources,
                            source_groups(vg, node),
                        ),
                        reverse,
                        probe: probes[index].clone(),
                    },
                }
            }
            (NodeKind::FanoutSrc(_), Some(GraphNodeRef::FanoutSource(source))) => {
                ArmPlan::FanoutSrc {
                    source,
                    ports: MultiSenderSink::new(
                        out_txs_by_port(vg, node, out_txs)
                            .into_iter()
                            .map(SenderSink::new)
                            .collect(),
                    ),
                    bus: bus.cloned(),
                    probe: traced_source_probe(
                        &ElementLogName::new(FANOUT_SOURCE_CATEGORY, names[index].clone()),
                        visit_recorder,
                    ),
                }
            }
            (NodeKind::Duplex { .. }, Some(GraphNodeRef::Duplex(session))) => {
                let (pad_rxs, reverse) =
                    fanin_sink_pads(vg, node, in_rxs, |pad| session.reverse_channel(pad));
                let input_count = pad_rxs.len();
                ArmPlan::Duplex {
                    session,
                    io: DuplexArmIo {
                        inbound: DuplexPads {
                            pad_rxs,
                            reverse,
                            open: alloc::vec![true; input_count],
                            next: 0,
                        },
                        ports: MultiSenderSink::new(
                            out_txs_by_port(vg, node, out_txs)
                                .into_iter()
                                .map(SenderSink::new)
                                .collect(),
                        ),
                        probe: traced_source_probe(
                            &ElementLogName::new("duplex", names[index].clone()),
                            visit_recorder,
                        ),
                        run_end: run_end.clone(),
                    },
                }
            }
            _ => return Err(G2gError::CapsMismatch),
        };
        planned.push(PlannedArm {
            kind,
            name: names[index].clone(),
            plan,
            seek_controller_ended_with: seek_after_end
                .and_then(|seek| seek.controller_ended_with(node)),
        });
    }
    Ok(planned)
}

fn finish_graph(
    graph: Graph<GraphNodeRef<'_>>,
) -> Result<ValidatedGraph<GraphNodeRef<'_>>, G2gError> {
    for index in 0..graph.node_count() {
        let node = NodeId(index as u32);
        if graph.node_kind(node) != Some(NodeKind::Transform) {
            continue;
        }
        let Some(GraphNodeRef::Element(element)) = graph.element(node) else {
            continue;
        };
        if element.metadata().is_sink() {
            let name = graph.node_name(node).unwrap_or(element.log_category());
            crate::g2g_error!(
                crate::log::Target::category(crate::log::RUNTIME_CATEGORY),
                "{name} is a sink and has no output, but the graph links it to a downstream element"
            );
            return Err(G2gError::CapsMismatch);
        }
    }
    graph.finish().map_err(|_| G2gError::CapsMismatch)
}

fn run_visit_recorder(
    visit_recorder: Option<alloc::sync::Arc<dyn VisitRecorder>>,
    observer: Option<&Observer>,
) -> Result<Option<alloc::sync::Arc<dyn VisitRecorder>>, G2gError> {
    match (visit_recorder, observer.and_then(Observer::visit_recorder)) {
        (Some(_), Some(_)) => Err(G2gError::VisitRecorderConflict),
        (Some(visit_recorder), None) => Ok(Some(visit_recorder)),
        (None, from_observer) => Ok(from_observer.cloned()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_graph_inner<'a: 'c, 'c, Clk: PipelineClock>(
    graph: Graph<GraphNodeRef<'a>>,
    clock: &'c Clk,
    link_capacity: impl Into<LinkCapacity>,
    bus: Option<&BusHandle>,
    state: Option<StateController>,
    progress: Option<&PipelineProgress>,
    copy_policy: Option<crate::copyplan::CopyPolicy>,
    observer: Option<&Observer>,
    recorder: Option<&crate::runtime::FlightRecorder>,
    visit_recorder: Option<alloc::sync::Arc<dyn VisitRecorder>>,
    ticker: Option<&'c dyn DynAsyncClock>,
    mutation: Option<Receiver<MutationRequest<'a>>>,
    seek: Option<&SeekController>,
) -> Result<RunStats, G2gError> {
    let visit_recorder = run_visit_recorder(visit_recorder, observer)?;
    // A pipeline clock that can sleep on a deadline is the fan-in tick timer
    // (M880), so every entry point ticks without one of its own. An explicit
    // `ticker` still wins.
    let ticker = ticker.or_else(|| clock.as_ticker());
    let link_capacity: usize = link_capacity.into().get();
    let seek_after_end = match seek {
        Some(controller) => SeekAfterEnd::plan(&graph, controller)?,
        None => None,
    };
    let mut vg = finish_graph(graph)?;
    let n = vg.node_count();
    if n < 2 {
        return Err(G2gError::CapsMismatch);
    }
    let topo = vg.topo().to_vec();
    // M882: animated properties are checked against their elements before
    // negotiation, so a bad binding fails before configure opens any device.
    let mut controllers = resolve_controllers(&mut vg, &topo)?;

    let (
        probes,
        Prepared {
            solution,
            feasibility,
            latency,
            latency_fold,
            allocation,
            startup_edge_proposals,
            clock_priority,
            base_time_ns,
            clock_candidates,
            elected_clock,
            names,
            sink_clock_sync,
        },
    ) = prepare_graph(
        &mut vg,
        &topo,
        &state,
        bus,
        clock,
        ProbeTaps {
            observer,
            visit_recorder: visit_recorder.as_ref(),
        },
        bus.is_some() && ticker.is_some(),
    )
    .await?;

    // Enforce the memory-domain copy budget (M617) before any frame flows: the graph
    // is negotiated, so the per-edge domains are known and the copy plan is exact. A
    // zero-copy pipeline (`CopyPolicy::DenyAll`) refuses to start rather than silently
    // paying a host round-trip at runtime. Configure side effects already ran (bound
    // sockets etc.) and are released when the doomed graph drops.
    if let Some(policy) = copy_policy {
        enforce_copy_policy(&vg, &solution, policy)?;
    }

    let GraphChannels {
        mut txs,
        mut rxs,
        dropped,
        mut arm_ctrl_rx,
        coord_handle,
        coordinator,
        endpoints,
    } = build_channels(
        &vg,
        &topo,
        startup_edge_proposals.clone(),
        link_capacity,
        observer.is_some() || visit_recorder.is_some(),
        mutation.is_some(),
    );

    // M1115: the mutation gates open on the negotiated shape; from here each one
    // tracks the caps its edge is actually carrying.
    for (eid, endpoint) in endpoints.iter().enumerate() {
        if let Some(endpoint) = endpoint {
            endpoint.set_caps(&solution[eid]);
        }
    }
    let mut live = mutation
        .is_some()
        .then(|| live_topology(&vg, &names, &endpoints, &feasibility, link_capacity));

    // Dev-tooling edge tap: hand the observer each edge's content-inspection slot
    // (shared with the arm's `SenderSink`), its negotiated caps, and its live
    // traffic counters, so a preview subscriber can sample packets crossing any
    // edge and a dashboard can watch its packet / byte / drop totals. No arm
    // changes needed; the slot is empty (pass-through) until a subscriber
    // installs an interceptor.
    if let Some(obs) = observer {
        register_edge_taps(obs, &txs, &solution, link_capacity);
    }
    // Flight recorder: a bounded ring of recent packets per edge, dumped by the
    // caller once the run has failed. Same per-edge slot as the observer's
    // preview tap, so an unrecorded run stays exactly as cheap as before.
    if let Some(rec) = recorder {
        install_flight_recorder(rec, &vg, &txs, &solution, &names);
    }

    let run_end = RunEndRequest::default();
    let planned = plan_arms(
        &mut vg,
        &topo,
        ArmInputs {
            txs: &mut txs,
            rxs: &mut rxs,
            arm_ctrl_rx: &mut arm_ctrl_rx,
            coord_handle: &coord_handle,
            solution: &solution,
            feasibility: &feasibility,
            startup_edge_proposals: &startup_edge_proposals,
            probes: &probes,
            visit_recorder: visit_recorder.as_ref(),
            names: &names,
            controllers: &mut controllers,
            live: &mut live,
            latency_fold: &latency_fold,
            bus,
            state: &state,
            progress,
            seek_after_end: seek_after_end.as_ref(),
            run_end: &run_end,
        },
    )?;
    let mut arms: Vec<BoxFuture<'c, Result<u64, G2gError>>> = Vec::with_capacity(n + 1);
    let mut arm_kinds: Vec<NodeKind> = Vec::with_capacity(n);
    // Arm order, not node order: an arm index cannot index `names` directly.
    let mut arm_names: Vec<alloc::string::String> = Vec::with_capacity(n + 1);
    for PlannedArm {
        kind,
        name,
        plan,
        seek_controller_ended_with,
    } in planned
    {
        arms.push(shut_down_when_done(
            plan.drive(|mux, parts| mux.drive_muxer_arm(MuxerArmIo { parts, ticker })),
            seek_controller_ended_with,
        ));
        arm_kinds.push(kind);
        arm_names.push(name);
    }

    // Drop the template handle so the coordinator can end once every arm's
    // clone drops; append the coordinator as the final arm. Its result is the
    // count of re-cascade events it observed.
    drop(coord_handle);
    let coord_arm_index = arms.len();
    arms.push(Box::pin(async move { Ok(coordinator.run().await) }));

    // M1115: a spliced element's arm joins the set while the run is going, so a
    // mutable run joins its arms growably.
    let (new_arm_tx, new_arm_rx) = match live.is_some() {
        true => {
            let (tx, rx) = bounded(MUTATION_QUEUE_DEPTH);
            (Some(tx), Some(rx))
        }
        false => (None, None),
    };
    let service = match (mutation, live, new_arm_tx) {
        (Some(rx), Some(topology), Some(tx)) => Some(
            MutationService::new(
                rx,
                topology,
                tx,
                MutationSpawn {
                    transform: Box::new(|elem, io, done| Box::pin(spliced_arm(elem, io, done))),
                    sink: Box::new(|elem, io, done| Box::pin(lent_sink_arm(elem, io, done))),
                    source: Box::new(|src, io, done| Box::pin(lent_source_arm(src, io, done))),
                },
                bus.cloned(),
                progress.cloned(),
                dropped.clone(),
                latency.live,
                sink_clock_sync.clone(),
                link_capacity,
                ticker,
                visit_recorder.clone(),
                run_end.clone(),
                seek_after_end.is_some(),
            )
            .run(),
        ),
        _ => None,
    };

    // M1004: with a swappable elected clock installed, the health monitor runs
    // alongside the arms and is dropped once they finish (it never ends itself),
    // as does the mutation service.
    let monitor = match (elected_clock, bus, ticker) {
        (Some(handle), Some(b), Some(t)) => {
            Some(clock_health_monitor(clock_candidates, handle, b.clone(), t))
        }
        _ => None,
    };
    let run_end = seek_after_end
        .as_ref()
        .map(SeekAfterEnd::end_when_nothing_more_is_sought);
    let results = match select2(
        join_arms(arms, new_arm_rx),
        select2(
            never_or(monitor),
            select2(never_or(service), never_or(run_end)),
        ),
    )
    .await
    {
        Either::Left(results) => results,
        Either::Right(
            Either::Left(never) | Either::Right(Either::Left(never) | Either::Right(never)),
        ) => match never {},
    };
    fold_run_stats(
        results,
        &arm_kinds,
        &arm_names,
        coord_arm_index,
        &dropped,
        &probes,
        latency_fold.aggregate(),
        allocation,
        clock_priority,
        base_time_ns,
        bus,
        state
            .as_ref()
            .is_some_and(|state| state.state() == PipelineState::Null),
    )
}

/// Depth of the mutator's request and new-arm channels: how many structural
/// operations can be in flight at once before a caller waits its turn.
pub(crate) const MUTATION_QUEUE_DEPTH: usize = 4;

/// Join the arms, growably when the run can be mutated: a spliced
/// element's arm arrives on `new_arms` and is folded in mid-run. Results keep
/// arm order, so the per-arm bookkeeping [`fold_run_stats`] indexes by position
/// still lines up and a spliced arm's error lands past it.
async fn join_arms<'f>(
    arms: Vec<BoxFuture<'f, Result<u64, G2gError>>>,
    new_arms: Option<Receiver<BoxFuture<'f, Result<u64, G2gError>>>>,
) -> Vec<Result<u64, G2gError>> {
    match new_arms {
        Some(rx) => dynamic_join_open(arms, rx).await,
        None => join_all(arms).await,
    }
}

/// Run `f` if there is one, and otherwise nothing, forever. Lets the run select
/// over its optional never-ending companions (the clock-health monitor, the
/// mutation service) without a case per combination.
async fn never_or<F: core::future::Future<Output = core::convert::Infallible>>(
    f: Option<F>,
) -> core::convert::Infallible {
    match f {
        Some(f) => f.await,
        None => core::future::pending().await,
    }
}

/// Fold each arm's per-node frame count into the final [`RunStats`], shared by
/// the cooperative ([`run_graph_inner`]) and thread-per-arm
/// ([`run_graph_threaded`]) drivers, which differ only in how the arms are run
/// (one executor vs one OS thread each), not in how their results aggregate.
/// `results` is in arm order (source / transform / sink / muxer arms, then the
/// coordinator last at `coord_arm_index`); `arm_kinds` labels every arm except
/// the coordinator.
#[allow(clippy::too_many_arguments)]
fn fold_run_stats(
    results: Vec<Result<u64, G2gError>>,
    arm_kinds: &[NodeKind],
    arm_names: &[alloc::string::String],
    coord_arm_index: usize,
    dropped: &alloc::sync::Arc<spin::Mutex<u64>>,
    probes: &[Probe],
    latency: LatencyReport,
    allocation: Option<AllocationParams>,
    clock_priority: ClockPriority,
    base_time_ns: u64,
    bus: Option<&BusHandle>,
    stopped_at_null: bool,
) -> Result<RunStats, G2gError> {
    // M81: surface a substantive arm error over a secondary `Shutdown` (a real
    // error in one node closes links, which surfaces as `Shutdown` on the
    // others; reporting the first-in-topo-order error would often mask the
    // cause).
    let failed = |only_substantive: bool| {
        results
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.as_ref().err().map(|e| (i, e)))
            .find(|(_, e)| !only_substantive || **e != G2gError::Shutdown)
    };
    // `set_state(Null)` ends the sink arms, and the arms feeding them end on the closed links
    let null_stop = stopped_at_null && failed(true).is_none();
    if let Some((arm, e)) = failed(true)
        .or_else(|| failed(false))
        .filter(|_| !null_stop)
    {
        let name = arm_names.get(arm).map(|n| n.as_str());
        crate::log::report_element_failure(name, e);
        // Named on the bus too: the returned error carries no element identity,
        // so an application that reacts per element has nothing else to key on.
        if let (Some(bus), Some(name)) = (bus, name.filter(|n| !n.is_empty())) {
            bus.try_post(crate::bus::BusMessage::ElementError {
                element: alloc::string::String::from(name),
                error: e.clone(),
            });
        }
        return Err(e.clone());
    }
    // an arm a Null stop ended with `Shutdown` reports no count
    let counts: Vec<u64> = results.into_iter().map(|r| r.unwrap_or(0)).collect();
    // every arm ended without error, so every sink has taken its EOS
    if let (Some(bus), false) = (bus, null_stop) {
        bus.try_post(crate::bus::BusMessage::Eos);
    }
    let coordinator_events = counts[coord_arm_index];
    let mut emitted = 0u64;
    let mut consumed = 0u64;
    for (kind, &count) in arm_kinds.iter().zip(counts.iter()) {
        match kind {
            NodeKind::Source | NodeKind::FanoutSrc(_) => emitted += count,
            NodeKind::Sink | NodeKind::FaninSink(_) => consumed += count,
            _ => {}
        }
    }

    let frames_dropped = *dropped.lock();
    // M399: every arm has joined, so its probe is no longer being written; snapshot
    // each interior element's measured latency + fill into the report.
    let per_element = snapshot_all(probes);
    Ok(RunStats {
        frames_emitted: emitted,
        frames_consumed: consumed,
        frames_dropped,
        latency,
        allocation,
        clock_priority,
        base_time_ns,
        coordinator_events,
        per_element,
    })
}

/// A graph arm's future, built and driven entirely on one worker thread. It is
/// deliberately **not** `Send`: the thread-per-arm runner never moves a future
/// between threads (only the element + channels, all `Send`, cross at setup), so
/// an element whose future is `!Send` (a hardware decoder holding a raw context)
/// runs unchanged, exactly as under the cooperative runner.
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub type LocalArmFuture =
    core::pin::Pin<alloc::boxed::Box<dyn core::future::Future<Output = Result<u64, G2gError>>>>;

/// Executor abstraction for [`run_graph_threaded`]. The runner hands each graph
/// node's arm to `spawn_arm` as a `Send` builder closure; the spawner runs the
/// builder on a dedicated worker thread and drives the [`LocalArmFuture`] it
/// returns to completion there, resolving the returned handle with the arm's
/// frame count (or its error). This is the GStreamer streaming-thread model: one
/// OS thread per element, so CPU-bound stages (software decode/encode) overlap
/// across cores instead of serialising on one cooperative executor.
///
/// `g2g-core` stays executor-agnostic; `g2g-plugins` supplies a tokio-backed
/// `ThreadSpawner`. Only the element and its channels (all `Send`) cross the
/// thread boundary; the future stays put, so elements need no `Send` future.
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub trait GraphSpawner {
    /// Run `build` on a worker thread and drive its future there; the returned
    /// handle resolves (on the caller thread) once that arm finishes.
    fn spawn_arm(
        &self,
        build: alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send>,
    ) -> BoxFuture<'static, Result<u64, G2gError>>;
}

/// Identifies the calling OS thread for
/// [`BusMessage::StreamStatus`](crate::BusMessage::StreamStatus). `ThreadId` has
/// no stable numeric form on the MSRV (`as_u64` is unstable), so hash it: only
/// equality between an enter and its leave is meaningful.
#[cfg(all(feature = "std", feature = "multi-thread"))]
fn current_thread_id() -> u64 {
    use core::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    hasher.finish()
}

/// Bracket one arm's builder with its [`BusMessage::StreamStatus`](crate::BusMessage::StreamStatus)
/// enter / leave pair. The builder itself runs on the worker thread, so posting
/// there names the thread the arm will be driven on; the leave rides on the
/// arm's own future so it lands when that arm finishes. Without a bus the
/// builder is returned untouched.
#[cfg(all(feature = "std", feature = "multi-thread"))]
fn with_stream_status(
    bus: Option<BusHandle>,
    build: alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send>,
) -> alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send> {
    let Some(bus) = bus else {
        return build;
    };
    alloc::boxed::Box::new(move || -> LocalArmFuture {
        let thread_id = current_thread_id();
        bus.try_post(BusMessage::StreamStatus {
            entered: true,
            thread_id,
        });
        let arm = build();
        Box::pin(async move {
            let result = arm.await;
            bus.try_post(BusMessage::StreamStatus {
                entered: false,
                thread_id,
            });
            result
        })
    })
}

/// Thread-per-arm sibling of [`run_graph_inner`]: negotiates the graph
/// identically (shared [`prepare_graph`] / [`build_channels`] / [`fold_run_stats`]),
/// then hands each arm to `spawner` to run on its own OS thread rather than
/// cooperatively multiplexing them on the caller's executor. The graph must own
/// its elements (`Graph<GraphNode>`, i.e. `'static`) so each arm can move its
/// element onto a worker thread. All `vg`-borrowing / reference-typed inputs are
/// resolved to owned values *before* each arm's builder closure, since the
/// closure runs on another thread and may not borrow `vg`, `bus`, or `progress`.
/// `ticker` follows that rule too: the fan-in arm's deadline clock is a shared
/// [`Arc`](alloc::sync::Arc), not a borrow, so each muxer builder can carry it
/// onto its thread.
#[cfg(all(feature = "std", feature = "multi-thread"))]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_graph_threaded_inner<S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: &dyn PipelineClock,
    link_capacity: impl Into<LinkCapacity>,
    bus: Option<&BusHandle>,
    state: Option<StateController>,
    progress: Option<&PipelineProgress>,
    copy_policy: Option<crate::copyplan::CopyPolicy>,
    observer: Option<&Observer>,
    recorder: Option<&FlightRecorder>,
    visit_recorder: Option<alloc::sync::Arc<dyn VisitRecorder>>,
    ticker: Option<alloc::sync::Arc<dyn DynAsyncClock + Send + Sync>>,
    spawner: &S,
    mutation: Option<Receiver<MutationRequest<'static>>>,
    seek: Option<&SeekController>,
) -> Result<RunStats, G2gError> {
    let visit_recorder = run_visit_recorder(visit_recorder, observer)?;
    // Same rule as the cooperative runner (M880), through the shared handle the
    // arm threads can own: a pipeline clock that can sleep on a deadline is the
    // fan-in tick timer, so every threaded entry point ticks without one of its
    // own. An explicit `ticker` still wins.
    let ticker = ticker.or_else(|| clock.shared_ticker());
    let link_capacity: usize = link_capacity.into().get();
    let seek_after_end = match seek {
        Some(controller) => SeekAfterEnd::plan(&graph, controller)?,
        None => None,
    };
    let mut vg = finish_graph(graph)?;
    let n = vg.node_count();
    if n < 2 {
        return Err(G2gError::CapsMismatch);
    }
    let topo = vg.topo().to_vec();
    // M882: same pre-negotiation check as the cooperative runner; a resolved
    // controller is owned data, so it rides each arm's builder closure onto its
    // worker thread like the element itself.
    let mut controllers = resolve_controllers(&mut vg, &topo)?;

    let (
        probes,
        Prepared {
            solution,
            feasibility,
            latency,
            latency_fold,
            allocation,
            startup_edge_proposals,
            clock_priority,
            base_time_ns,
            clock_candidates,
            elected_clock,
            names,
            sink_clock_sync,
        },
    ) = prepare_graph(
        &mut vg,
        &topo,
        &state,
        bus,
        clock,
        ProbeTaps {
            observer,
            visit_recorder: visit_recorder.as_ref(),
        },
        bus.is_some() && ticker.is_some(),
    )
    .await?;

    if let Some(policy) = copy_policy {
        enforce_copy_policy(&vg, &solution, policy)?;
    }

    let GraphChannels {
        mut txs,
        mut rxs,
        dropped,
        mut arm_ctrl_rx,
        coord_handle,
        coordinator,
        endpoints,
    } = build_channels(
        &vg,
        &topo,
        startup_edge_proposals.clone(),
        link_capacity,
        observer.is_some() || visit_recorder.is_some(),
        mutation.is_some(),
    );

    // M1115: the mutation gates, seeded with the negotiated shape (see the
    // cooperative path).
    for (eid, endpoint) in endpoints.iter().enumerate() {
        if let Some(endpoint) = endpoint {
            endpoint.set_caps(&solution[eid]);
        }
    }
    let mut live = mutation
        .is_some()
        .then(|| live_topology(&vg, &names, &endpoints, &feasibility, link_capacity));

    // Dev-tooling edge tap: same as the cooperative path.
    if let Some(obs) = observer {
        register_edge_taps(obs, &txs, &solution, link_capacity);
    }
    // Flight recorder: installed here, before the arms move onto their threads,
    // so each ring is shared with the worker that fills it (see the cooperative
    // path for the mechanism).
    if let Some(rec) = recorder {
        install_flight_recorder(rec, &vg, &txs, &solution, &names);
    }

    let run_end = RunEndRequest::default();
    let planned = plan_arms(
        &mut vg,
        &topo,
        ArmInputs {
            txs: &mut txs,
            rxs: &mut rxs,
            arm_ctrl_rx: &mut arm_ctrl_rx,
            coord_handle: &coord_handle,
            solution: &solution,
            feasibility: &feasibility,
            startup_edge_proposals: &startup_edge_proposals,
            probes: &probes,
            visit_recorder: visit_recorder.as_ref(),
            names: &names,
            controllers: &mut controllers,
            live: &mut live,
            latency_fold: &latency_fold,
            bus,
            state: &state,
            progress,
            seek_after_end: seek_after_end.as_ref(),
            run_end: &run_end,
        },
    )?;
    // One `spawn_arm` handle per arm (mirrors the cooperative `arms` vec). Each
    // handle resolves on this thread once its worker thread finishes.
    let mut handles: Vec<BoxFuture<'static, Result<u64, G2gError>>> = Vec::with_capacity(n + 1);
    let mut arm_kinds: Vec<NodeKind> = Vec::with_capacity(n);
    let mut arm_names: Vec<alloc::string::String> = Vec::with_capacity(n + 1);
    for PlannedArm {
        kind,
        name,
        plan,
        seek_controller_ended_with,
    } in planned
    {
        let mux_ticker = ticker.clone();
        let build: alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send> =
            alloc::boxed::Box::new(move || -> LocalArmFuture {
                plan.drive(|mux, parts| {
                    mux.drive_muxer_arm_owned_tick(MuxerArmOwnedTickIo {
                        parts,
                        ticker: mux_ticker,
                    })
                })
            });
        handles.push(shut_down_when_done(
            spawner.spawn_arm(with_stream_status(bus.cloned(), build)),
            seek_controller_ended_with,
        ));
        arm_kinds.push(kind);
        arm_names.push(name);
    }

    // Drop the template handle so the coordinator ends once every arm's clone
    // drops; append the coordinator as the final arm on its own thread.
    drop(coord_handle);
    let coord_arm_index = handles.len();
    handles.push(spawner.spawn_arm(with_stream_status(
        bus.cloned(),
        alloc::boxed::Box::new(move || -> LocalArmFuture {
            Box::pin(async move { Ok(coordinator.run().await) })
        }),
    )));

    // M1115: a spliced arm goes onto its own worker thread like every other one;
    // only its handle joins the set here.
    let (new_arm_tx, new_arm_rx) = match live.is_some() {
        true => {
            let (tx, rx) = bounded(MUTATION_QUEUE_DEPTH);
            (Some(tx), Some(rx))
        }
        false => (None, None),
    };
    let service = match (mutation, live, new_arm_tx) {
        (Some(rx), Some(topology), Some(tx)) => {
            let bus_transform = bus.cloned();
            let bus_sink = bus.cloned();
            let bus_source = bus.cloned();
            Some(
                MutationService::new(
                    rx,
                    topology,
                    tx,
                    MutationSpawn {
                        transform: alloc::boxed::Box::new(move |elem, io, done| {
                            let build: alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send> =
                                alloc::boxed::Box::new(move || {
                                    Box::pin(spliced_arm(elem, io, done))
                                });
                            spawner.spawn_arm(with_stream_status(bus_transform.clone(), build))
                        }),
                        sink: alloc::boxed::Box::new(move |elem, io, done| {
                            let build: alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send> =
                                alloc::boxed::Box::new(move || {
                                    Box::pin(lent_sink_arm(elem, io, done))
                                });
                            spawner.spawn_arm(with_stream_status(bus_sink.clone(), build))
                        }),
                        source: alloc::boxed::Box::new(move |src, io, done| {
                            let build: alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send> =
                                alloc::boxed::Box::new(move || {
                                    Box::pin(lent_source_arm(src, io, done))
                                });
                            spawner.spawn_arm(with_stream_status(bus_source.clone(), build))
                        }),
                    },
                    bus.cloned(),
                    progress.cloned(),
                    dropped.clone(),
                    latency.live,
                    sink_clock_sync.clone(),
                    link_capacity,
                    ticker.as_deref().map(|t| t as &dyn DynAsyncClock),
                    visit_recorder.clone(),
                    run_end.clone(),
                    seek_after_end.is_some(),
                )
                .run(),
            )
        }
        _ => None,
    };

    // M1004: same clock-health watch as the cooperative runner, driven on the
    // caller's executor rather than a worker thread (it only sleeps and reads).
    let monitor = match (elected_clock, bus, &ticker) {
        (Some(handle), Some(b), Some(t)) => Some(clock_health_monitor(
            clock_candidates,
            handle,
            b.clone(),
            &**t,
        )),
        _ => None,
    };
    let run_end = seek_after_end
        .as_ref()
        .map(SeekAfterEnd::end_when_nothing_more_is_sought);
    let results = match select2(
        join_arms(handles, new_arm_rx),
        select2(
            never_or(monitor),
            select2(never_or(service), never_or(run_end)),
        ),
    )
    .await
    {
        Either::Left(results) => results,
        Either::Right(
            Either::Left(never) | Either::Right(Either::Left(never) | Either::Right(never)),
        ) => match never {},
    };
    fold_run_stats(
        results,
        &arm_kinds,
        &arm_names,
        coord_arm_index,
        &dropped,
        &probes,
        latency_fold.aggregate(),
        allocation,
        clock_priority,
        base_time_ns,
        bus,
        state
            .as_ref()
            .is_some_and(|state| state.state() == PipelineState::Null),
    )
}

/// Run a DAG with one OS thread per arm via `spawner` (opt-in multicore; the
/// GStreamer streaming-thread model). Cooperative [`run_graph`] stays the default
/// for lowest latency and the `no_std` / wasm executors; this trades a per-stage
/// thread handoff for CPU-bound stages overlapping across cores.
///
/// Fan-in arms tick exactly as they do cooperatively: when `clock` hands
/// out a shared timer ([`PipelineClock::shared_ticker`](crate::PipelineClock::shared_ticker),
/// which the wall clock does), an element declaring a
/// [`tick_interval_ns`](crate::MultiInputElement::tick_interval_ns) receives
/// [`PipelinePacket::Tick`] on that period while its inputs are silent.
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub async fn run_graph_threaded<Clk: PipelineClock, S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    spawner: &S,
) -> Result<RunStats, G2gError> {
    run_graph_threaded_inner(
        graph,
        clock,
        link_capacity,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        spawner,
        None,
        None,
    )
    .await
}

/// As [`run_graph_threaded`], but hands back a [`GraphMutator`] over the running
/// graph, the thread-per-arm sibling of [`run_graph_mutable`]. A spliced
/// element's arm gets its own worker thread from `spawner`, like every other arm.
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub fn run_graph_threaded_mutable<'s, Clk: PipelineClock, S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: &'s Clk,
    link_capacity: impl Into<LinkCapacity>,
    spawner: &'s S,
) -> (
    GraphMutator<'static>,
    impl core::future::Future<Output = Result<RunStats, G2gError>> + 's,
) {
    let capacity: LinkCapacity = link_capacity.into();
    let (mutator, requests) = mutation_channel(MUTATION_QUEUE_DEPTH);
    let run = run_graph_threaded_inner(
        graph,
        clock,
        capacity,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        spawner,
        Some(requests),
        None,
    );
    (mutator, run)
}

/// As [`run_graph_threaded`], but takes the arms' **deadline tick** timer
/// explicitly: `clock` is both the pipeline clock and the timer the arms
/// sleep on, so a fan-in element declaring a
/// [`tick_interval_ns`](crate::MultiInputElement::tick_interval_ns) receives
/// [`PipelinePacket::Tick`] on that period even while its inputs are silent.
///
/// The clock arrives as a shared handle rather than a borrow because each arm's
/// builder closure moves onto its own OS thread: `Arc::new(my_clock)` (any
/// [`AsyncClock`](crate::AsyncClock) that is `Send + Sync`) coerces to it. This is
/// the entry for a clock that cannot hand out such a handle from `&self`, which is
/// what [`run_graph_threaded`] reads
/// ([`PipelineClock::shared_ticker`](crate::PipelineClock::shared_ticker)).
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub async fn run_graph_threaded_ticked<S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: alloc::sync::Arc<dyn DynAsyncClock + Send + Sync>,
    link_capacity: impl Into<LinkCapacity>,
    spawner: &S,
) -> Result<RunStats, G2gError> {
    run_graph_threaded_inner(
        graph,
        &clock,
        link_capacity,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(clock.clone()),
        spawner,
        None,
        None,
    )
    .await
}

/// As [`run_graph_threaded`], but posts pipeline messages to `bus` (the
/// thread-per-arm analog of [`run_graph_with_bus`]). This runner adds the
/// [`StreamStatus`](crate::BusMessage::StreamStatus) enter / leave pair per arm
/// thread, which the cooperative runner has no equivalent of.
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub async fn run_graph_threaded_with_bus<Clk: PipelineClock, S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    bus: &BusHandle,
    spawner: &S,
) -> Result<RunStats, G2gError> {
    run_graph_threaded_inner(
        graph,
        clock,
        link_capacity,
        Some(bus),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        spawner,
        None,
        None,
    )
    .await
}

/// As [`run_graph_threaded`], but publishes playback progress (the thread-per-arm
/// analog of [`run_graph_with_progress`]).
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub async fn run_graph_threaded_with_progress<Clk: PipelineClock, S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    progress: &PipelineProgress,
    bus: Option<&BusHandle>,
    spawner: &S,
) -> Result<RunStats, G2gError> {
    run_graph_threaded_inner(
        graph,
        clock,
        link_capacity,
        bus,
        None,
        Some(progress),
        None,
        None,
        None,
        None,
        None,
        spawner,
        None,
        None,
    )
    .await
}

/// As [`run_graph_threaded`], but taps live telemetry into `observer` (the
/// thread-per-arm analog of [`run_graph_observed`]): a concurrent task reads
/// per-element `process()` latency / input-link fill mid-run via
/// [`Observer::snapshot`](crate::runtime::Observer::snapshot) while the arms run
/// on their own OS threads.
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub async fn run_graph_threaded_observed<Clk: PipelineClock, S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    observer: &Observer,
    spawner: &S,
) -> Result<RunStats, G2gError> {
    run_graph_threaded_inner(
        graph,
        clock,
        link_capacity,
        None,
        None,
        None,
        None,
        Some(observer),
        None,
        None,
        None,
        spawner,
        None,
        None,
    )
    .await
}

/// [`run_graph_recorded`]'s thread-per-arm twin: the same [`FlightRecorder`],
/// with each arm on its own OS thread. The rings are shared with the worker
/// threads that fill them, so a heavy multicore pipeline (the kind that runs
/// under [`run_graph_threaded`] in the first place) leaves the same replayable
/// per-edge recording behind when it fails.
///
/// `progress` is optional, as in [`run_graph_recorded`].
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub async fn run_graph_threaded_recorded<Clk: PipelineClock, S: GraphSpawner>(
    graph: Graph<GraphNode>,
    clock: &Clk,
    link_capacity: impl Into<LinkCapacity>,
    progress: Option<&PipelineProgress>,
    bus: Option<&BusHandle>,
    recorder: &FlightRecorder,
    spawner: &S,
) -> Result<RunStats, G2gError> {
    run_graph_threaded_inner(
        graph,
        clock,
        link_capacity,
        bus,
        None,
        progress,
        None,
        None,
        Some(recorder),
        None,
        None,
        spawner,
        None,
        None,
    )
    .await
}

/// Zero-dependency [`GraphSpawner`]: each arm runs on its own `std` thread driven
/// by the park-based [`block_on`](crate::runtime::block_on). Dependency-free and
/// sufficient for graphs of pure-core elements (core channels + clock). Elements
/// that need a tokio reactor (network sources) require a tokio-backed spawner
/// instead (`g2g-plugins`' `TokioThreadSpawner`), since `block_on` provides no
/// I/O driver.
#[cfg(all(feature = "std", feature = "multi-thread"))]
#[derive(Debug, Default, Clone, Copy)]
pub struct ThreadSpawner;

#[cfg(all(feature = "std", feature = "multi-thread"))]
impl GraphSpawner for ThreadSpawner {
    fn spawn_arm(
        &self,
        build: alloc::boxed::Box<dyn FnOnce() -> LocalArmFuture + Send>,
    ) -> BoxFuture<'static, Result<u64, G2gError>> {
        // A capacity-1 channel is the handle: the worker delivers its one result,
        // the caller awaits it. Cross-thread wake is via the channel's waker.
        let (tx, rx) = crate::runtime::channel::bounded::<Result<u64, G2gError>>(1);
        let thread = std::thread::spawn(move || {
            let result = crate::runtime::block_on(build());
            // Best-effort: a dropped handle (the join aborted after a sibling's
            // error) just discards the result.
            let _ = tx.try_send(result);
        });
        Box::pin(async move {
            let result = rx.recv().await.unwrap_or(Err(G2gError::Shutdown));
            // std threads run thread-local destructors after the send, which races process exit
            thread.join().map_err(|_| G2gError::Shutdown)?;
            result
        })
    }
}

/// Each node's declared per-alternative costs, indexed by node id, for the
/// solver's minimum-cost fixation. Source, transform and sink nodes declare
/// them; a muxer / demux node is not part of a linear chain, which is the only
/// topology the cost minimization covers. A source's costs index its produce
/// set, which without them is read in its own order.
fn build_node_preferences(vg: &ValidatedGraph<GraphNodeRef<'_>>) -> Vec<Option<CapsPreferences>> {
    (0..vg.node_count())
        .map(|i| {
            let node = NodeId(i as u32);
            match vg.kind(node) {
                NodeKind::Source => source_ref(vg, node).and_then(|s| s.caps_preferences()),
                NodeKind::Transform | NodeKind::Sink => {
                    element_ref(vg, node).and_then(|e| e.caps_preferences())
                }
                _ => None,
            }
        })
        .collect()
}

// each source's produce set by node id, once every fan-out source has done the I/O its port caps need
async fn probe_sources(
    vg: &mut ValidatedGraph<GraphNodeRef<'_>>,
) -> Result<Vec<Option<CapsSet>>, G2gError> {
    let nodes = vg
        .elements_mut()
        .map(
            |(kind, element)| -> BoxFuture<'_, Result<Option<CapsSet>, G2gError>> {
                match (kind, element) {
                    (NodeKind::Source, Some(GraphNodeRef::Source(src))) => {
                        Box::pin(async move { src.produced_caps().await.map(Some) })
                    }
                    (NodeKind::FanoutSrc(_), Some(GraphNodeRef::FanoutSource(src))) => {
                        Box::pin(async move { src.resolve_output_caps().await.map(|_| None) })
                    }
                    (NodeKind::Source | NodeKind::FanoutSrc(_), _) => {
                        Box::pin(core::future::ready(Err(G2gError::CapsMismatch)))
                    }
                    _ => Box::pin(core::future::ready(Ok(None))),
                }
            },
        )
        .collect();
    // one source's caps can arrive over a connection another source opens
    join_until_error(nodes).await
}

/// View a node's payload as a source. `None` for any other node kind.
fn source_ref<'g, 'a>(
    vg: &'g ValidatedGraph<GraphNodeRef<'a>>,
    node: NodeId,
) -> Option<&'g (dyn DynSourceLoop + 'a)> {
    match vg.element(node)? {
        GraphNodeRef::Source(src) => Some(&**src),
        GraphNodeRef::Element(_)
        | GraphNodeRef::Muxer(_)
        | GraphNodeRef::FanoutSource(_)
        | GraphNodeRef::Demux(_)
        | GraphNodeRef::Duplex(_) => None,
    }
}

/// View a node's payload as a transform/sink element. `None` for a source or a
/// muxer (whose constraints the runner builds from their own trait methods).
fn element_ref<'g, 'a>(
    vg: &'g ValidatedGraph<GraphNodeRef<'a>>,
    node: NodeId,
) -> Option<&'g (dyn DynAsyncElement + 'a)> {
    match vg.element(node)? {
        GraphNodeRef::Element(elem) => Some(&**elem),
        GraphNodeRef::Source(_)
        | GraphNodeRef::Muxer(_)
        | GraphNodeRef::FanoutSource(_)
        | GraphNodeRef::Demux(_)
        | GraphNodeRef::Duplex(_) => None,
    }
}

/// Build the per-node solver constraints for a validated graph, given each
/// source's probed produce set (indexed by node id, `None` for non-sources). The
/// constraints borrow their elements immutably, so the returned vec must be
/// dropped before any `&mut` borrow (configure). Shared by the runner's Phase 2
/// and the negotiate-only tooling path ([`negotiate_graph`]).
fn build_node_constraints<'g, 'a>(
    vg: &'g ValidatedGraph<GraphNodeRef<'a>>,
    source_caps: &[Option<CapsSet>],
) -> Result<Vec<NodeConstraint<'g>>, G2gError> {
    let mut constraints: Vec<NodeConstraint<'g>> = Vec::with_capacity(vg.node_count());
    for (i, src_caps) in source_caps.iter().enumerate() {
        let node = NodeId(i as u32);
        let nc = match vg.kind(node) {
            NodeKind::Source => {
                let set = src_caps.clone().ok_or(G2gError::CapsMismatch)?;
                NodeConstraint::Element(CapsConstraint::Produces(set))
            }
            NodeKind::Transform => {
                let elem = element_ref(vg, node).ok_or(G2gError::CapsMismatch)?;
                NodeConstraint::Element(elem.caps_constraint_as_transform())
            }
            NodeKind::Sink => {
                let elem = element_ref(vg, node).ok_or(G2gError::CapsMismatch)?;
                NodeConstraint::Element(elem.caps_constraint_as_sink())
            }
            // A plain (broadcast) tee is structural; the solver couples its
            // branches via `IdentityAny`. A demux that declares per-port caps
            // (M380) instead negotiates each branch against its port: build a
            // `Demux` constraint so a downstream decoder configures at startup.
            NodeKind::Tee(_) if matches!(vg.element(node), Some(GraphNodeRef::Demux(elem)) if elem.ports_unbatch()) =>
            {
                let Some(GraphNodeRef::Demux(elem)) = vg.element(node) else {
                    return Err(G2gError::CapsMismatch);
                };
                NodeConstraint::BatchDemux {
                    input: elem.caps_constraint_as_input(),
                }
            }
            NodeKind::Tee(n) => {
                let ports: Vec<Option<CapsConstraint<'g>>> = match vg.element(node) {
                    Some(GraphNodeRef::Demux(elem)) => (0..n as usize)
                        .map(|p| elem.port_caps_constraint(p))
                        .collect(),
                    _ => Vec::new(),
                };
                if !ports.is_empty() && ports.iter().all(Option::is_some) {
                    let input = match vg.element(node) {
                        Some(GraphNodeRef::Demux(elem)) => elem.caps_constraint_as_input(),
                        _ => CapsConstraint::AcceptsAny,
                    };
                    let ports = ports.into_iter().map(|c| c.expect("all Some")).collect();
                    NodeConstraint::Demux { input, ports }
                } else {
                    NodeConstraint::Element(CapsConstraint::IdentityAny)
                }
            }
            NodeKind::Muxer(_) => {
                let GraphNodeRef::Muxer(elem) = vg.element(node).ok_or(G2gError::CapsMismatch)?
                else {
                    return Err(G2gError::CapsMismatch);
                };
                let inputs: Vec<CapsConstraint<'g>> = (0..elem.input_count())
                    .map(|pad| elem.caps_constraint_as_input(pad))
                    .collect();
                if elem.output_batches_inputs() {
                    constraints.push(NodeConstraint::BatchMuxer { inputs });
                    continue;
                }
                let follows = elem.output_follows_input();
                // An identity-passthrough mux derives its output from a pad, so it
                // need not (and may be unable to) declare output caps up front;
                // only ask for them in the independent-output case.
                let output = match follows {
                    Some(_) => CapsConstraint::AcceptsAny,
                    None => elem
                        .caps_constraint_for_output()
                        .map_err(|_| G2gError::CapsMismatch)?,
                };
                NodeConstraint::Muxer {
                    inputs,
                    output,
                    follows,
                }
            }
            // A terminal fan-out source produces per-port caps: the demux
            // constraint shape with the input half inert (no input edge).
            NodeKind::FanoutSrc(n) => {
                let GraphNodeRef::FanoutSource(elem) =
                    vg.element(node).ok_or(G2gError::CapsMismatch)?
                else {
                    return Err(G2gError::CapsMismatch);
                };
                let ports: Vec<CapsConstraint<'g>> = (0..n as usize)
                    .map(|p| {
                        elem.output_caps(p)
                            .map(|c| CapsConstraint::Produces(CapsSet::one(c)))
                    })
                    .collect::<Result<_, _>>()?;
                NodeConstraint::Demux {
                    input: CapsConstraint::AcceptsAny,
                    ports,
                }
            }
            // A terminal fan-in reuses the muxer constraint shape with the
            // output half inert (no output edge exists to couple).
            NodeKind::FaninSink(_) => {
                let GraphNodeRef::Muxer(elem) = vg.element(node).ok_or(G2gError::CapsMismatch)?
                else {
                    return Err(G2gError::CapsMismatch);
                };
                let inputs: Vec<CapsConstraint<'g>> = (0..elem.input_count())
                    .map(|pad| elem.caps_constraint_as_input(pad))
                    .collect();
                NodeConstraint::Muxer {
                    inputs,
                    output: CapsConstraint::AcceptsAny,
                    follows: None,
                }
            }
            NodeKind::Duplex { inputs, outputs } => {
                let GraphNodeRef::Duplex(session) =
                    vg.element(node).ok_or(G2gError::CapsMismatch)?
                else {
                    return Err(G2gError::CapsMismatch);
                };
                let inputs: Vec<CapsConstraint<'g>> = (0..inputs as usize)
                    .map(|pad| session.caps_constraint_as_input(pad))
                    .collect();
                let ports: Vec<CapsConstraint<'g>> = (0..outputs as usize)
                    .map(|p| {
                        session
                            .output_caps(p)
                            .map(|c| CapsConstraint::Produces(CapsSet::one(c)))
                    })
                    .collect::<Result<_, _>>()?;
                NodeConstraint::Duplex { inputs, ports }
            }
        };
        constraints.push(nc);
    }
    Ok(constraints)
}

/// A node's label for the caps explainer and the DOT dump: the element's log
/// category (e.g. `h264parse`), falling back to the structural kind for a tee
/// (which carries no element).
fn caps_label(vg: &ValidatedGraph<GraphNodeRef<'_>>, node: NodeId) -> alloc::string::String {
    match vg.element(node) {
        Some(e) => e.log_category().to_string(),
        None => match vg.kind(node) {
            NodeKind::Tee(_) => "tee".to_string(),
            k => alloc::format!("{k:?}"),
        },
    }
}

/// Run startup caps negotiation only, without running the pipeline: validate the
/// graph, probe each source's caps (Phase 1, async), and solve the whole-graph
/// CSP (Phase 2), returning the validated graph, the fixated caps per edge, and
/// each edge's memory domain (all indexed by edge id, as
/// [`crate::dot::DotAnnotations`] expects). The per-edge domain is the producing
/// node's [`output_memory`](GraphNodeRef::output_memory), so a GPU /
/// zero-copy link shows up in the dump. For tooling that wants the *chosen* caps
/// without moving data, e.g. `g2g-launch --dot`. It performs the same
/// source-caps probing the runner does, so a source that connects on
/// `intercept_caps` (a live ingress) will do so here too; a negotiation failure
/// returns `CapsMismatch` (the caller can fall back to a topology-only dump).
pub async fn negotiate_graph<'a>(
    graph: Graph<GraphNodeRef<'a>>,
) -> Result<
    (
        ValidatedGraph<GraphNodeRef<'a>>,
        Vec<Caps>,
        Vec<crate::memory::MemoryDomainKind>,
    ),
    G2gError,
> {
    negotiate_graph_explained(graph).await.map_err(|e| match e {
        NegotiateError::Setup(err) => err,
        NegotiateError::Solve(_) => G2gError::CapsMismatch,
    })
}

/// Why [`negotiate_graph_explained`] could not negotiate a graph. `Setup` is a
/// structural / I/O failure before the solve (too few nodes, a bad source, a
/// source caps-probe error); `Solve` carries the structured
/// [`NegotiationFailure`] naming the conflicting link, which the opaque
/// [`negotiate_graph`] flattens to `CapsMismatch`.
#[derive(Debug)]
#[non_exhaustive]
pub enum NegotiateError {
    Setup(G2gError),
    Solve(NegotiationFailure),
}

/// As [`negotiate_graph`], but preserves the structured [`NegotiationFailure`]
/// on a solve conflict (for the caps-negotiation explainer / `validate`
/// tooling). `negotiate_graph` is the opaque wrapper over this.
pub async fn negotiate_graph_explained<'a>(
    graph: Graph<GraphNodeRef<'a>>,
) -> Result<
    (
        ValidatedGraph<GraphNodeRef<'a>>,
        Vec<Caps>,
        Vec<crate::memory::MemoryDomainKind>,
    ),
    NegotiateError,
> {
    let mut vg = finish_graph(graph).map_err(NegotiateError::Setup)?;
    let n = vg.node_count();
    if n < 2 {
        return Err(NegotiateError::Setup(G2gError::CapsMismatch));
    }
    let topo = vg.topo().to_vec();

    // Phase 1: probe each source's produce set (async), releasing the mutable
    // borrow before the constraint phase borrows every node immutably.
    let source_caps = probe_sources(&mut vg)
        .await
        .map_err(NegotiateError::Setup)?;

    // Phase 2: build constraints and solve. Scope the immutable borrow so `vg`
    // moves out cleanly in the return.
    let solution = {
        let constraints =
            build_node_constraints(&vg, &source_caps).map_err(NegotiateError::Setup)?;
        let preferences = build_node_preferences(&vg);
        solve_graph_preferred(&vg, &constraints, &preferences, &|node| {
            caps_label(&vg, node)
        })
        .map_err(NegotiateError::Solve)?
    };

    // The runner's allocation cascade, run for its effect on the elements: it is
    // what settles a multi-domain producer (a decoder that can keep frames on
    // the GPU or download them) on the domain its consumer asked for. Reading
    // `output_memory` without it reports every producer's default preference, so
    // the dump would call a downloading link a GPU link.
    cascade_allocation(&mut vg, &topo, &solution).map_err(NegotiateError::Setup)?;

    let edge_memory = edge_memory(&vg);
    Ok((vg, solution, edge_memory))
}

/// Build the [`CopyPlan`](crate::copyplan::CopyPlan) for a negotiated graph from the
/// three arrays [`negotiate_graph`] returns (the validated graph, per-edge fixated
/// caps, and per-edge memory domain). Extracts each node's label + output domain and
/// each edge's producer/consumer/domain/caps into the flat profiles the pure
/// analysis works over, so tooling (e.g. `g2g-launch --copy-plan`) or a graph-level
/// copy budget can inspect the memory-domain path before running.
pub fn copy_plan(
    vg: &ValidatedGraph<GraphNodeRef<'_>>,
    edge_caps: &[Caps],
    edge_memory: &[crate::memory::MemoryDomainKind],
) -> crate::copyplan::CopyPlan {
    let nodes: Vec<crate::copyplan::NodeProfile> = (0..vg.node_count())
        .map(|i| {
            let node = NodeId(i as u32);
            crate::copyplan::NodeProfile {
                label: caps_label(vg, node),
                out_domain: vg
                    .element(node)
                    .map(|e| e.output_memory())
                    .unwrap_or(crate::memory::MemoryDomainKind::System),
            }
        })
        .collect();
    let edges: Vec<crate::copyplan::EdgeProfile> = (0..vg.edge_count())
        .map(|id| {
            let e = vg.edge(id);
            crate::copyplan::EdgeProfile {
                src: e.src.node.0 as usize,
                dst: e.dst.node.0 as usize,
                domain: edge_memory[id],
                caps: edge_caps[id].clone(),
            }
        })
        .collect();
    let mut plan = crate::copyplan::CopyPlan::analyze(&nodes, &edges);
    for (edge, (caps, memory)) in vg.edges().iter().zip(edge_caps.iter().zip(edge_memory)) {
        if !matches!(caps, Caps::RawVideo { .. }) || !memory.is_system() {
            continue;
        }
        let source = edge.src.node;
        if let Some(domain) = vg
            .element(source)
            .and_then(|node| node.output_domains().preferred())
        {
            if !domain.is_system() {
                let label = caps_label(vg, source);
                plan.device_fallbacks
                    .push(alloc::format!("{label}: {domain:?} -> {memory:?}"));
            }
        }
    }
    plan
}

struct CascadeOutcome {
    allocation: Option<AllocationParams>,
    startup_edge_proposals: Vec<Option<AllocationParams>>,
}

/// Run the allocation cascade over a solved graph, in reverse topo order: each
/// element absorbs the proposal arriving on its output edge(s)
/// (`configure_allocation`), then proposes from its output-link caps, and the
/// proposal is stored on its input edge(s) for its upstream to absorb. A tee
/// joins its branch proposals (most-restrictive intersection, loud failure on a
/// domain conflict) onto its single input; a muxer proposes its own per-pad
/// demand onto each input edge. For a linear chain this is byte-for-byte the
/// linear runner's sink->source fold.
///
/// Returns the source's absorbed proposal (what the runner reports as its
/// `allocation`) and the proposal each edge's producer received, which the β
/// coordinator joins again when one tee branch re-cascades mid-stream and a
/// muxer arm forwards when a pad changes. Shared with
/// [`negotiate_graph`], which runs it purely to settle each element's domain so a
/// graph dump reports the negotiated memory domain rather than every producer's
/// default preference.
fn cascade_allocation(
    vg: &mut ValidatedGraph<GraphNodeRef<'_>>,
    topo: &[NodeId],
    solution: &[Caps],
) -> Result<CascadeOutcome, G2gError> {
    let nee = vg.edge_count();
    let mut edge_proposal: Vec<Option<AllocationParams>> = (0..nee).map(|_| None).collect();
    let mut startup_edge_proposals: Vec<Option<AllocationParams>> =
        (0..nee).map(|_| None).collect();
    let mut allocation: Option<AllocationParams> = None;
    for &node in topo.iter().rev() {
        match vg.kind(node) {
            NodeKind::Sink => {
                let in_e = vg.in_edges(node)[0];
                let caps = solution[in_e].clone();
                edge_proposal[in_e] = element_propose(vg, node, &caps, MetaRequests::new(), None);
            }
            NodeKind::Transform => {
                let in_e = vg.in_edges(node)[0];
                let out_e = vg.out_edges(node)[0];
                // A transform is a memory-domain pass-through here: it forwards the
                // downstream proposal to its own pool and re-proposes upstream
                // unchanged. Domain capability is enforced at the buffer-pool
                // origin (the source) and at the sibling join (the tee), not at
                // every hop, so a GPU proposal merely passing through a plain
                // transform is not rejected against its System default (M351).
                let downstream_proposal = edge_proposal[out_e].take();
                startup_edge_proposals[out_e] = downstream_proposal.clone();
                if let Some(p) = &downstream_proposal {
                    element_configure_alloc(vg, node, p);
                }
                let caps = solution[out_e].clone();
                let downstream = edge_meta_requests(downstream_proposal.as_ref());
                // The downstream demand reaches past an element that forwards frames untouched.
                let forwarded =
                    downstream_proposal.filter(|_| forwards_input_domain(vg.element(node)));
                edge_proposal[in_e] = element_propose(vg, node, &caps, downstream, forwarded);
            }
            NodeKind::Tee(_) => {
                let in_e = vg.in_edges(node)[0];
                for &oe in vg.out_edges(node) {
                    startup_edge_proposals[oe] = edge_proposal[oe].take();
                }
                let branches = vg
                    .out_edges(node)
                    .iter()
                    .map(|&oe| startup_edge_proposals[oe].clone());
                // A plain tee carries no element and narrows nothing; a demux
                // node folds in the domains it declared it can parse, so a
                // System-only demuxer makes a GPU producer download (M1039).
                edge_proposal[in_e] = join_tee_branches(branches, node_input_domains(vg, node))?;
            }
            NodeKind::Source => {
                let out_e = vg.out_edges(node)[0];
                startup_edge_proposals[out_e] = edge_proposal[out_e].clone();
                if let Some(p) = edge_proposal[out_e].take() {
                    // M351: reconcile against the source's emittable domains, the
                    // upstream end of the two-sided negotiation. The reconciled
                    // proposal is what the source allocates and what `RunStats`
                    // reports.
                    let can = node_output_domains(vg, node);
                    // A proposal carrying only metadata demand accepts every
                    // domain, so reconciling it would let a metadata request pick
                    // the source's memory domain: pass it through untouched.
                    let resolved = match p.constrains_pool() {
                        true => p.resolve_for_producer(can)?,
                        false => p,
                    };
                    if let GraphNodeRef::Source(src) =
                        vg.element_mut(node).ok_or(G2gError::CapsMismatch)?
                    {
                        src.configure_allocation(&resolved);
                    }
                    allocation = Some(resolved);
                }
            }
            // A terminal fan-out source exposes no allocation hook (its
            // outputs are network-generated System bytes).
            NodeKind::FanoutSrc(_) | NodeKind::Duplex { .. } => {}
            NodeKind::Muxer(_) | NodeKind::FaninSink(_) => {
                // A muxer / terminal fan-in asks each input pad for the allocation
                // it wants (most are content-agnostic and propose nothing), storing
                // it on that input edge so the demand crosses the boundary and
                // re-cascades up the branch like any other downstream proposal. The
                // muxer's own output edge proposal is not absorbed here: a container
                // muxer's byte output has no memory-domain tie to its inputs, and a
                // terminal fan-in has no output at all.
                //
                // M976: downstream *metadata* demand does cross the output, on its
                // own, because it describes the frames the fan-in writes (a GPU
                // compositor deciding whether to declare its row padding). Nothing
                // is called when no demand was declared.
                let out_demand = vg
                    .out_edges(node)
                    .first()
                    .map(|&out_e| edge_meta_requests(edge_proposal[out_e].as_ref()))
                    .unwrap_or_default();
                if !out_demand.is_empty() {
                    if let Some(GraphNodeRef::Muxer(mux)) = vg.element_mut(node) {
                        mux.configure_allocation_for_output(&AllocationParams::meta_demand(
                            out_demand,
                        ));
                    }
                }
                let accepts = node_input_domains(vg, node);
                if let Some(GraphNodeRef::Muxer(mux)) = vg.element(node) {
                    let forwarded_pad = mux.output_domain_follows_input();
                    let output_proposal = vg
                        .out_edges(node)
                        .first()
                        .and_then(|&out_e| edge_proposal[out_e].clone());
                    if let Some(&out_e) = vg.out_edges(node).first() {
                        startup_edge_proposals[out_e] = output_proposal.clone();
                    }
                    for &in_e in vg.in_edges(node) {
                        let pad = vg.edge(in_e).dst.index as usize;
                        let caps = solution[in_e].clone();
                        let forwarded = output_proposal
                            .clone()
                            .filter(|_| forwarded_pad == Some(pad));
                        edge_proposal[in_e] = narrow_to_input_domains(
                            mux.propose_allocation_for_input(pad, &caps).or(forwarded),
                            accepts,
                        );
                    }
                }
            }
        }
    }
    Ok(CascadeOutcome {
        allocation,
        startup_edge_proposals,
    })
}

fn upstream_proposal<E: DynAsyncElement + ?Sized>(
    elem: &E,
    caps: &Caps,
    downstream: MetaRequests,
    forwarded: Option<AllocationParams>,
) -> Option<AllocationParams> {
    with_meta_demand(
        narrow_to_input_domains(
            elem.propose_allocation(caps).or(forwarded),
            elem.input_domains(),
        ),
        elem.meta_requests().carry_upstream(downstream),
    )
}

/// A transform/sink node's allocation proposal from `caps` (its output-link caps
/// for a transform, its input-link caps for a sink), carrying the node's own meta
/// requests plus `downstream`'s onward up the cascade. `None` for other
/// kinds.
fn element_propose(
    vg: &ValidatedGraph<GraphNodeRef<'_>>,
    node: NodeId,
    caps: &Caps,
    downstream: MetaRequests,
    forwarded: Option<AllocationParams>,
) -> Option<AllocationParams> {
    match vg.element(node) {
        Some(GraphNodeRef::Element(elem)) => {
            upstream_proposal(elem.as_ref(), caps, downstream, forwarded)
        }
        _ => None,
    }
}

/// Fold the domains an element declared it can take into the proposal it hands
/// its producer. Without this an element that accepts one domain but proposes
/// nothing leaves its producer free to pick any domain, and the mismatch only
/// surfaces as an `UnsupportedDomain` on the first frame; the declaration used
/// to reach nothing but the converter auto-plug. The all-domains default (what
/// an element that never thought about memory reports) narrows nothing, so a
/// graph of such elements cascades exactly as before.
fn narrow_to_input_domains(
    proposal: Option<AllocationParams>,
    accepts: DomainSet,
) -> Option<AllocationParams> {
    if accepts == DomainSet::ALL {
        return proposal;
    }
    let narrowed = match &proposal {
        Some(p) => p.accepts.intersect(accepts),
        None => accepts,
    };
    // An element whose own proposal contradicts its declaration is
    // self-inconsistent: keep the explicit proposal, so the producer-side
    // reconcile reports the conflict rather than this silently picking a side.
    let Some(domain) = narrowed.preferred() else {
        return proposal;
    };
    Some(AllocationParams {
        domain,
        accepts: narrowed,
        ..proposal.unwrap_or_default()
    })
}

/// The metadata demand an edge's stored proposal carries, empty when there is
/// none.
fn edge_meta_requests(proposal: Option<&AllocationParams>) -> MetaRequests {
    proposal.map(|p| p.meta_requests).unwrap_or_default()
}

/// The set of memory domains a node accepts on its inputs, for folding into the
/// proposal it hands upstream. A node without an element (a structural tee)
/// requires nothing.
fn node_input_domains(vg: &ValidatedGraph<GraphNodeRef<'_>>, node: NodeId) -> DomainSet {
    vg.element(node)
        .map(|n| n.input_domains())
        .unwrap_or(DomainSet::ALL)
}

/// The set of memory domains a node can emit, for reconciling a
/// downstream allocation proposal against the producer's real capability.
/// Missing nodes report a System singleton (the conservative default).
fn node_output_domains(
    vg: &ValidatedGraph<GraphNodeRef<'_>>,
    node: NodeId,
) -> crate::memory::DomainSet {
    vg.element(node)
        .map(|n| n.output_domains())
        .unwrap_or(crate::memory::DomainSet::only(
            crate::memory::MemoryDomainKind::System,
        ))
}

/// Apply a downstream-derived allocation proposal to a transform's own pool.
fn element_configure_alloc(
    vg: &mut ValidatedGraph<GraphNodeRef<'_>>,
    node: NodeId,
    params: &AllocationParams,
) {
    if let Some(GraphNodeRef::Element(elem)) = vg.element_mut(node) {
        elem.configure_allocation(params);
    }
}

/// A node's latency contribution. `None` for tee nodes.
fn element_latency(vg: &ValidatedGraph<GraphNodeRef<'_>>, node: NodeId) -> Option<LatencyReport> {
    match vg.element(node) {
        Some(GraphNodeRef::Source(src)) => Some(src.latency()),
        Some(GraphNodeRef::FanoutSource(src)) => Some(src.latency()),
        Some(GraphNodeRef::Element(elem)) => Some(elem.latency()),
        Some(GraphNodeRef::Muxer(mux)) => Some(mux.latency()),
        Some(GraphNodeRef::Demux(demux)) => Some(demux.latency()),
        Some(GraphNodeRef::Duplex(session)) => Some(session.latency()),
        _ => None,
    }
}

/// How often the runner reads the elected clock's health. Coarse on purpose:
/// losing a grandmaster is a seconds-scale event, and the check costs a lock on
/// the clock.
const CLOCK_HEALTH_PERIOD_NS: u64 = 1_000_000_000;

/// Watch the elected clock and re-elect when it loses the reference it
/// disciplines to. Runs alongside the graph's arms, sleeping on the same
/// timer the fan-in arms tick on so it stays executor-agnostic, and posts
/// [`BusMessage::ClockLost`] on each healthy -> unhealthy edge. It then elects
/// again over the candidates that are still healthy and retargets `elected`, which
/// is what every sink's [`ClockSync`] reads through. With no healthy candidate
/// left the pipeline keeps the clock it has: it still tells time, it is just no
/// longer disciplined, and a later re-lock is picked up by the same check.
///
/// Never returns; the runner drops it once the arms have finished.
async fn clock_health_monitor(
    candidates: Vec<ClockCandidate>,
    elected: alloc::sync::Arc<ElectedClock>,
    bus: BusHandle,
    ticker: &dyn DynAsyncClock,
) -> core::convert::Infallible {
    let mut was_healthy = true;
    loop {
        let deadline = ticker.now_ns().saturating_add(CLOCK_HEALTH_PERIOD_NS);
        ticker.sleep_until_ns(deadline).await;
        let healthy = elected.healthy();
        if healthy || !was_healthy {
            was_healthy = healthy;
            continue;
        }
        was_healthy = false;
        bus.try_post(BusMessage::ClockLost);
        if let Some(c) = elect_clock(
            candidates
                .iter()
                .filter(|c| c.clock.healthy())
                .cloned()
                .map(Some),
        ) {
            elected.swap(c.clock.clone());
            was_healthy = elected.healthy();
        }
    }
}

/// Fold the graph's declared latency the way a latency query travels: along a
/// path each element's contribution sums, a fan-in waits for its slowest input
/// branch, and the run reports the slowest of its sinks.
#[derive(Debug)]
struct LatencyFold {
    paths: LatencyPaths,
    // a demux only knows what it holds once media flows, so its arm re-folds mid-run
    state: spin::Mutex<LatencyFoldState>,
    sink_clock_sync: Option<ClockSync>,
}

#[derive(Debug)]
struct LatencyPaths {
    topo: Vec<NodeId>,
    upstream_nodes: Vec<Vec<NodeId>>,
    upstream_floors: Vec<u64>,
    terminals: Vec<NodeId>,
}

#[derive(Debug)]
struct LatencyFoldState {
    reports: Vec<LatencyReport>,
    // scratch, so a re-fold from an arm does not allocate
    upstream: Vec<LatencyReport>,
    aggregate: LatencyReport,
}

impl LatencyFold {
    fn new(vg: &ValidatedGraph<GraphNodeRef<'_>>, topo: &[NodeId]) -> Self {
        let node_count = vg.node_count();
        let mut upstream_nodes = alloc::vec![Vec::new(); node_count];
        let mut upstream_floors = alloc::vec![0; node_count];
        let mut reports = alloc::vec![LatencyReport::ZERO; node_count];
        for &node in topo {
            let index = node.0 as usize;
            upstream_nodes[index] = vg
                .in_edges(node)
                .iter()
                .map(|&edge| vg.edge(edge).src.node)
                .collect();
            upstream_floors[index] = min_upstream_latency(vg, node);
            reports[index] = element_latency(vg, node).unwrap_or(LatencyReport::ZERO);
        }
        let paths = LatencyPaths {
            topo: topo.to_vec(),
            upstream_nodes,
            upstream_floors,
            terminals: topo
                .iter()
                .copied()
                .filter(|&node| vg.out_edges(node).is_empty())
                .collect(),
        };
        let mut upstream = alloc::vec![LatencyReport::ZERO; node_count];
        let aggregate = paths.fold(&reports, &mut upstream);
        Self {
            paths,
            state: spin::Mutex::new(LatencyFoldState {
                reports,
                upstream,
                aggregate,
            }),
            sink_clock_sync: None,
        }
    }

    fn aggregate(&self) -> LatencyReport {
        self.state.lock().aggregate
    }

    fn path_latency(&self, node: NodeId) -> LatencyReport {
        self.state.lock().upstream[node.0 as usize]
    }

    fn publisher(fold: &alloc::sync::Arc<Self>, node: NodeId) -> LatencyPublisher {
        LatencyPublisher {
            node,
            published: fold.state.lock().reports[node.0 as usize],
            fold: fold.clone(),
        }
    }

    fn publish(&self, node: NodeId, report: LatencyReport) {
        let mut guard = self.state.lock();
        let state = &mut *guard;
        state.reports[node.0 as usize] = report;
        state.aggregate = self.paths.fold(&state.reports, &mut state.upstream);
        // under the lock, so two arms re-folding at once cannot store the older result last
        if let Some(sync) = &self.sink_clock_sync {
            sync.set_path_latency_min_ns(state.aggregate.min_ns);
        }
    }
}

impl LatencyPaths {
    fn fold(&self, reports: &[LatencyReport], upstream: &mut [LatencyReport]) -> LatencyReport {
        for &node in &self.topo {
            let index = node.0 as usize;
            let mut incoming = self.upstream_nodes[index]
                .iter()
                .map(|&src| upstream[src.0 as usize])
                .reduce(LatencyReport::join_branches)
                .unwrap_or(LatencyReport::ZERO);
            incoming.min_ns = incoming.min_ns.max(self.upstream_floors[index]);
            upstream[index] = incoming.combine(reports[index]);
        }
        self.terminals
            .iter()
            .map(|&node| upstream[node.0 as usize])
            .reduce(LatencyReport::join_branches)
            .unwrap_or(LatencyReport::ZERO)
    }
}

// the folded latency of the path into one element, its own included, refolded when a source reports a change mid-run
#[derive(Debug, Clone)]
pub struct PathLatency {
    fold: alloc::sync::Arc<LatencyFold>,
    node: NodeId,
}

impl PathLatency {
    pub fn current(&self) -> LatencyReport {
        self.fold.path_latency(self.node)
    }
}

pub(crate) struct LatencyPublisher {
    node: NodeId,
    published: LatencyReport,
    fold: alloc::sync::Arc<LatencyFold>,
}

impl LatencyPublisher {
    fn observe(&mut self, report: LatencyReport) {
        if report == self.published {
            return;
        }
        self.published = report;
        self.fold.publish(self.node, report);
    }
}

/// The floor a fan-in puts under its branches' folded minimum. Zero everywhere
/// else: only a fan-in can be handed a branch aggregate to raise.
fn min_upstream_latency(vg: &ValidatedGraph<GraphNodeRef<'_>>, node: NodeId) -> u64 {
    match vg.element(node) {
        Some(GraphNodeRef::Muxer(mux)) => mux.min_upstream_latency_ns(),
        _ => 0,
    }
}

/// A node's offered clock for the pipeline clock election.
fn element_clock(vg: &ValidatedGraph<GraphNodeRef<'_>>, node: NodeId) -> Option<ClockCandidate> {
    match vg.element(node) {
        Some(GraphNodeRef::Source(src)) => src.provide_clock(),
        Some(GraphNodeRef::Element(elem)) => elem.provide_clock(),
        _ => None,
    }
}

/// Join two allocation proposals at a tee's input. Both branches consume the
/// one upstream producer, so the result is the most-restrictive per-parameter
/// intersection ([`AllocationParams::join`]): the larger size, count, and
/// alignment, with a matching memory domain. Divergent domains are an empty
/// intersection and fail loud with [`G2gError::AllocationConflict`] (no single
/// pool can satisfy, say, a CUDA branch and a D3D11 branch at once).
/// A branch that proposes nothing still counts as a branch that requested
/// nothing, so a demand needing every consumer dies against it; and a join left
/// carrying neither pool constraints nor demand collapses back to `None`, so a
/// died-out request leaves the cascade exactly as it found it.
fn join_alloc(
    a: Option<AllocationParams>,
    b: Option<AllocationParams>,
) -> Result<Option<AllocationParams>, G2gError> {
    let joined = match (a, b) {
        (Some(x), Some(y)) => Some(x.join(y)?),
        (Some(x), None) => {
            let meta_requests = x.meta_requests.join_branches(MetaRequests::new());
            Some(x.with_meta_requests(meta_requests))
        }
        (None, Some(y)) => {
            let meta_requests = y.meta_requests.join_branches(MetaRequests::new());
            Some(y.with_meta_requests(meta_requests))
        }
        (None, None) => None,
    };
    Ok(joined.filter(|p| p.constrains_pool() || !p.meta_requests.is_empty()))
}

/// Re-solve one muxer input pad against the boundary's new caps (MX-1).
fn solve_mux_input_dyn(
    new_caps: &Caps,
    mux: &dyn DynMultiInputElement,
    pad: usize,
) -> Result<Caps, G2gError> {
    let mux_c = mux.caps_constraint_as_input(pad);
    // a demuxer states an unknown framerate or geometry as a wildcard, which fixation refuses
    if matches!(mux_c, CapsConstraint::AcceptsAny) {
        return Ok(new_caps.clone());
    }
    let src_c = CapsConstraint::Produces(CapsSet::one(new_caps.clone()));
    let links = solve_linear(&[&src_c, &mux_c]).map_err(|_| G2gError::CapsMismatch)?;
    links.last().cloned().ok_or(G2gError::CapsMismatch)
}

/// Re-derive the merged muxer output from its current per-input config (MX-2).
fn solve_mux_output_dyn(mux: &dyn DynMultiInputElement) -> Result<Caps, G2gError> {
    let mux_c = mux
        .caps_constraint_for_output()
        .map_err(|_| G2gError::CapsMismatch)?;
    // a followed pad's caps were accepted as they came, and an unknown framerate there is a wildcard fixation refuses
    let followed_caps = match (&mux_c, mux.output_follows_input()) {
        (CapsConstraint::Produces(set), Some(_)) => match set.alternatives() {
            [caps] => Some(caps.clone()),
            _ => None,
        },
        _ => None,
    };
    if let Some(caps) = followed_caps {
        return Ok(caps);
    }
    let sink_c = CapsConstraint::AcceptsAny;
    let links = solve_linear(&[&mux_c, &sink_c]).map_err(|_| G2gError::CapsMismatch)?;
    links.last().cloned().ok_or(G2gError::CapsMismatch)
}

/// Everything a source arm needs besides its element, so a mutable run can
/// build one for a replacement with a different opening segment.
#[allow(missing_debug_implementations)]
pub(crate) struct SourceArmIo {
    pub(crate) out_tx: LinkSender,
    pub(crate) bus: Option<BusHandle>,
    pub(crate) progress: Option<PipelineProgress>,
    /// The segment this source's timestamps are measured against. `Segment::new()`
    /// for the source a run starts with; a replacement gets one whose `base`
    /// continues the running time its predecessor reached.
    pub(crate) segment: Segment,
    pub(crate) log_name: ElementLogName,
    pub(crate) probe: Probe,
    pub(crate) run_end: RunEndRequest,
    pub(crate) latency: Option<LatencyPublisher>,
}

pub(crate) fn traced_source_probe(
    log_name: &ElementLogName,
    visit_recorder: Option<&alloc::sync::Arc<dyn VisitRecorder>>,
) -> Probe {
    visit_recorder
        .map(|recorder| ElementProbe::recording(log_name.clone(), None, Some(recorder.clone())))
}

// a source span runs from the end of its previous push to the end of this one
pub(crate) struct SourceFrameSpans<'o, S: ?Sized> {
    output: &'o mut S,
    probe: Probe,
    span_start_ns: Option<u64>,
    pushing_stamp: Option<FrameStamp>,
    pushed_frames: u64,
    latency: Option<LatencyPublisher>,
}

impl<'o, S: ?Sized> SourceFrameSpans<'o, S> {
    pub(crate) fn new(output: &'o mut S, probe: Probe) -> Self {
        Self {
            output,
            span_start_ns: probe.as_ref().and_then(|_| ElementProbe::mark()),
            probe,
            pushing_stamp: None,
            pushed_frames: 0,
            latency: None,
        }
    }

    fn with_latency(mut self, latency: Option<LatencyPublisher>) -> Self {
        self.latency = latency;
        self
    }

    // an output that takes the packet on its first poll leaves the slot empty on the later ones
    fn start_poll(&mut self, packet: &Option<PipelinePacket>) {
        if let Some(stamp) = packet.as_ref().and_then(frame_stamp) {
            self.pushing_stamp = Some(stamp);
        }
    }

    fn finish_poll(&mut self, outcome: &core::task::Poll<Result<PushOutcome, G2gError>>) {
        if !matches!(outcome, core::task::Poll::Ready(Ok(_))) {
            return;
        }
        let Some(stamp) = self.pushing_stamp.take() else {
            return;
        };
        self.pushed_frames += 1;
        let Some(probe) = &self.probe else {
            return;
        };
        probe.record_frame_processed(stamp, 0, self.span_start_ns);
        self.span_start_ns = ElementProbe::mark();
    }
}

impl<S: OutputSink + ?Sized> OutputSink for SourceFrameSpans<'_, S> {
    fn begin_push(&mut self) {
        self.pushing_stamp = None;
        self.output.begin_push();
    }

    fn latency_changed(&mut self, latency: LatencyReport) {
        if let Some(publisher) = &mut self.latency {
            publisher.observe(latency);
        }
    }

    fn poll_push(
        &mut self,
        cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.start_poll(packet);
        let outcome = self.output.poll_push(cx, packet);
        self.finish_poll(&outcome);
        outcome
    }
}

impl<S: MultiOutputSink + ?Sized> MultiOutputSink for SourceFrameSpans<'_, S> {
    fn begin_push_to(&mut self, port: usize) {
        self.pushing_stamp = None;
        self.output.begin_push_to(port);
    }

    fn poll_push_to(
        &mut self,
        cx: &mut core::task::Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.start_poll(packet);
        let outcome = self.output.poll_push_to(cx, port, packet);
        self.finish_poll(&outcome);
        outcome
    }

    fn poll_port_ready(
        &mut self,
        cx: &mut core::task::Context<'_>,
        port: usize,
    ) -> core::task::Poll<Result<(), G2gError>> {
        self.output.poll_port_ready(cx, port)
    }

    fn port_count(&self) -> usize {
        self.output.port_count()
    }

    fn add_port(&mut self, caps: &Caps) -> Option<usize> {
        self.output.add_port(caps)
    }
}

pub fn publish_duration(
    progress: Option<&PipelineProgress>,
    bus: Option<&BusHandle>,
    duration_ns: u64,
) {
    let changed = progress
        .map(|p| p.publish_duration(duration_ns))
        .unwrap_or(true);
    if let (true, Some(bus)) = (changed, bus) {
        bus.try_post(BusMessage::DurationChanged { duration_ns });
    }
}

pub(crate) async fn run_source(
    src: &mut dyn DynSourceLoop,
    io: SourceArmIo,
) -> Result<u64, G2gError> {
    let SourceArmIo {
        out_tx,
        bus,
        progress,
        segment,
        log_name,
        probe,
        run_end,
        latency,
    } = io;
    // M206: announce the stream start before any data, one per source, so an
    // application can bracket each stream's lifetime (StreamStart .. Eos).
    if let Some(b) = &bus {
        b.try_post(BusMessage::StreamStart);
    }
    // M203: publish the source's duration (if it knows one) before producing,
    // so a `DURATION` query is answerable from the first poll, and push-notify a
    // change on the bus. Polled once here; a source that discovers its length
    // mid-stream is a follow-up (it would publish through the handle directly).
    if let Some(duration_ns) = src.query_duration() {
        publish_duration(progress.as_ref(), bus.as_ref(), duration_ns);
    }
    let mut adapter = SenderSink::new(out_tx);
    adapter.log_pushes_as(log_name);
    // M81: open the stream with a SEGMENT ahead of the source's data, so every
    // downstream branch maps timestamps to running time from the first frame.
    let _ = adapter.push(PipelinePacket::Segment(segment)).await?;
    adapter.set_push_wait_probe(probe.clone());
    let mut spans = SourceFrameSpans::new(&mut adapter, probe).with_latency(latency);
    let ended = select2(src.run(&mut spans), run_end.requested()).await;
    match ended {
        Either::Left(result) => result,
        Either::Right(()) => {
            let _ = spans.push(PipelinePacket::Eos).await?;
            Ok(spans.pushed_frames)
        }
    }
}

/// An interior transform arm. Besides forwarding data, it (D4) selects on a β
/// `ArmDirective` channel alongside its data link so an upstream re-cascade
/// reaches it while parked on data, and on a mid-stream `CapsChanged` it steers
/// its forwarded output toward a downstream-acceptable shape using its
/// `downstream_feasible` snapshot (Caps-α), failing loud via a reverse
/// reconfigure if downstream positively rejects every output it can produce.
/// Everything a transform arm needs besides its element. Opaque on
/// purpose: only the runner can build one, so the `drive_transform_arm` hook
/// on `DynAsyncElement` stays implementable only through the blanket impl.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct TransformArmIo {
    pub(crate) in_rx: LinkReceiver,
    pub(crate) out_tx: LinkSender,
    pub(crate) arm_rx: Receiver<ArmDirective>,
    pub(crate) coord: GraphCoordHandle,
    pub(crate) node: NodeId,
    pub(crate) in_caps: Caps,
    pub(crate) out_caps: Caps,
    pub(crate) downstream_feasible: Option<CapsSet>,
    pub(crate) mode: BranchMode,
    pub(crate) bus: Option<BusHandle>,
    pub(crate) probe: Probe,
    pub(crate) control: Option<ArmController>,
    /// Where a live property set / get waits for this arm's next packet
    /// boundary. `None` unless the run was asked for a mutator.
    pub(crate) properties: Option<PropertyMailbox>,
    // set when a seek can restart the stream after its Eos, the arm then ends only when its input closes
    pub(crate) flush_count: Option<ArmFlushCount>,
    pub(crate) keep_after_eos: bool,
    // `None` for a spliced element, which takes no part in the latency fold
    pub(crate) latency: Option<LatencyPublisher>,
}

/// As [`TransformArmIo`], for the sink arm.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct SinkArmIo {
    pub(crate) in_rx: LinkReceiver,
    pub(crate) arm_rx: Receiver<ArmDirective>,
    pub(crate) coord: GraphCoordHandle,
    pub(crate) node: NodeId,
    pub(crate) mode: BranchMode,
    pub(crate) bus: Option<BusHandle>,
    pub(crate) state: Option<StateController>,
    pub(crate) progress: Option<PipelineProgress>,
    pub(crate) probe: Probe,
    pub(crate) control: Option<ArmController>,
    pub(crate) properties: Option<PropertyMailbox>,
    // set when a seek can restart the stream after its Eos, the arm then ends only when its input closes
    pub(crate) stream_end: Option<SinkEndReport>,
    pub(crate) run_end: RunEndRequest,
}

impl SinkArmIo {
    /// A sink arm run outside a graph: no β coordinator, no control program, no
    /// live properties. A caps change it cannot re-solve fails the run.
    pub(crate) fn standalone(in_rx: LinkReceiver, probe: Probe) -> Self {
        Self {
            in_rx,
            arm_rx: dead_directives(),
            coord: GraphCoordHandle::detached(),
            node: NodeId(0),
            mode: BranchMode::Reconfigure,
            bus: None,
            state: None,
            progress: None,
            probe,
            control: None,
            properties: None,
            stream_end: None,
            run_end: RunEndRequest::default(),
        }
    }
}

/// Monomorphized over the element type by the `drive_transform_arm` blanket
/// hook, so the per-frame `process` future is the element's own
/// unboxed state machine, not a `Box<dyn Future>`.
#[doc(hidden)]
pub async fn transform_arm<E: AsyncElement>(
    mut elem: E,
    io: TransformArmIo,
) -> Result<u64, G2gError> {
    transform_arm_on(&mut elem, io).await
}

// an element that took a seek while handling the Eos, or asked its byte source for one, plays on from that seek
fn stream_continues_after_eos(
    flush_count: &Option<ArmFlushCount>,
    seeks_before: Option<u64>,
) -> bool {
    flush_count
        .as_ref()
        .zip(seeks_before)
        .is_some_and(|(flush_count, before)| {
            flush_count.seeks_taken() > before || flush_count.eos_is_stale()
        })
}

// As `transform_arm` on a borrowed element, so the caller still has it when the arm ends.
pub(crate) async fn transform_arm_on<E: AsyncElement>(
    elem: &mut E,
    io: TransformArmIo,
) -> Result<u64, G2gError> {
    let TransformArmIo {
        in_rx,
        out_tx,
        arm_rx,
        coord,
        node,
        in_caps,
        mut out_caps,
        downstream_feasible,
        mode,
        bus,
        probe,
        control,
        properties,
        mut flush_count,
        keep_after_eos,
        mut latency,
    } = io;
    let mut adapter = SenderSink::new(out_tx);
    // M947: charge time spent blocked on the downstream link to this element's
    // push-wait, not to its `process()` compute.
    adapter.set_push_wait_probe(probe.clone());
    // M175: relay a downstream QoS report (seen on this transform's output link)
    // onto its input link, so it reaches the source/decoder one hop at a time
    // through any number of generic transforms, not just the sink's direct
    // upstream. The element's `process` is unaffected. M720 extends the same
    // hop to keyframe requests and bitrate targets when the element does not
    // consume them itself, so a PLI / BWE estimate crosses a parser between
    // the encoder and a WebRTC sink. M997 does the same for QoS: an element
    // that sheds work on a report (a decoder skipping non-reference frames)
    // observes it instead. A pyelement both observes and relays it
    // (`relays_qos`).
    if elem.relays_qos() {
        adapter.relay_qos_to(in_rx.qos_slot(), elem.handles_qos());
    }
    adapter.relay_reconfigure_to(
        in_rx.reconfigure_slot(),
        ReconfigureAnswered {
            keyframe: elem.handles_keyframe_requests(),
            orientation: elem.handles_orientation(),
        },
    );
    if !elem.handles_bitrate_requests() {
        adapter.relay_bitrate_to(in_rx.bitrate_slot());
    }
    let mut control_open = true;
    let mut at_eos = false;
    let mut last_buffer_bucket: Option<u8> = None;
    let mut timeline = TimelineTracker::new(in_caps);
    loop {
        // M843: interior links report their fill too, so an application can see
        // *where* a pipeline is starved or backed up, not just at the sink.
        let input_fill = sample_fill(bus.as_ref(), &probe, &in_rx);
        report_buffering(bus.as_ref(), &probe, input_fill, &mut last_buffer_bucket);
        let packet = if control_open {
            match adapter
                .await_input(select2(arm_rx.recv(), in_rx.recv()), at_eos)
                .await
            {
                Either::Left(Some(ArmDirective::Recascade(params))) => {
                    // β: absorb the downstream proposal, re-derive our own from
                    // our output caps, and report it so the cascade continues to
                    // our upstream neighbour.
                    elem.configure_allocation(&params);
                    let downstream = params.meta_requests;
                    let forwarded = elem.output_domain_follows_input().then_some(params);
                    let proposal = upstream_proposal(&*elem, &out_caps, downstream, forwarded);
                    coord
                        .report(Recascade {
                            node,
                            route: RecascadeRoute::Upstream,
                            proposal,
                        })
                        .await;
                    continue;
                }
                Either::Left(Some(ArmDirective::ProducerAllocation(params))) => {
                    // M839: an upstream muxer settled a new pool on our input
                    // link. Absorb it and stay quiet: re-proposing here would
                    // walk straight back into the boundary it came from.
                    elem.configure_allocation(&params);
                    continue;
                }
                Either::Left(None) => {
                    control_open = false;
                    continue;
                }
                Either::Right(packet) => packet,
            }
        } else {
            adapter.await_input(in_rx.recv(), at_eos).await
        };
        if let (Some(probe), Some(packet)) = (&probe, &packet) {
            log_received(probe.log_name(), packet);
        }
        if let Some(packet) = &packet {
            timeline.before(elem, packet, &mut adapter).await?;
        }
        match packet {
            Some(PipelinePacket::Eos)
                if flush_count
                    .as_ref()
                    .is_some_and(ArmFlushCount::eos_is_stale) => {}
            Some(PipelinePacket::Eos) => {
                let seeks_before = flush_count.as_ref().map(ArmFlushCount::seeks_taken);
                elem.process(PipelinePacket::Eos, &mut adapter).await?;
                // M909: skip our push when the element's catch-all arm already
                // forwarded the sentinel, so the sink sees exactly one `Eos`.
                if !adapter.eos_forwarded()
                    && !stream_continues_after_eos(&flush_count, seeks_before)
                {
                    adapter.push(PipelinePacket::Eos).await?;
                }
                if flush_count.is_some() || keep_after_eos {
                    at_eos = true;
                    continue;
                }
                // Drop our report handle so the coordinator can wind down once
                // every arm exits, then drain any tail-end re-cascade directive
                // still in flight (a β triggered by the final pre-EOS frames).
                // Dropping before the drain decouples wind-down from the drain,
                // so no arm blocks holding the last handle.
                drop(coord);
                // M1132: a remove is lifting this element out and has parked its
                // producer, so no other arm can end and the coordinator cannot
                // close this channel: waiting on it here would never return.
                if !adapter.drain_requested() {
                    while let Some(directive) = arm_rx.recv().await {
                        elem.configure_allocation(directive.params());
                    }
                }
                return Ok(0);
            }
            Some(PipelinePacket::CapsChanged(new_caps)) => {
                // Caps-α: derive the forwarded output from this element's
                // constraint steered by the downstream feasibility snapshot.
                // `Defer` keeps the prior behavior (forward the incoming caps);
                // `Infeasible` fails the run loud (no producer renegotiates).
                let (forward_caps, output_resolved) = {
                    let constraint = elem.caps_constraint_as_transform();
                    match resolve_forward_output_preferred(
                        &constraint,
                        &new_caps,
                        downstream_feasible.as_ref(),
                        Some(&out_caps),
                        elem.caps_preferences().as_ref(),
                    ) {
                        ForwardResolve::Fixed(caps) => (caps, true),
                        ForwardResolve::Defer => (new_caps.clone(), false),
                        ForwardResolve::Infeasible(failure) => {
                            // A genuinely infeasible re-solve: the refined caps
                            // have no solution against the downstream chain, and
                            // no runtime producer renegotiates its output caps, so
                            // there is nothing to reverse-reconfigure into. A tee
                            // branch (`FailLoud`) and a single-producer chain
                            // (`Reconfigure`) both fail the run loud, naming the
                            // conflict, rather than flowing stale caps; `Drop` (a
                            // tee) ends this branch while its siblings continue.
                            match mode {
                                BranchMode::FailLoud | BranchMode::Reconfigure => {
                                    report_runtime_caps_conflict(&new_caps);
                                    report_nego_failure(bus.as_ref(), failure);
                                    return Err(G2gError::CapsMismatch);
                                }
                                BranchMode::Drop => {
                                    report_nego_failure(bus.as_ref(), failure);
                                    return Ok(0);
                                }
                            }
                        }
                    }
                };
                let instance = probe.as_deref().map(|p| p.name());
                log_caps_forward(instance, &new_caps, &forward_caps, output_resolved);
                match log_caps_rejected(instance, &new_caps, elem.configure_pipeline(&new_caps))? {
                    ConfigureOutcome::Accepted => {
                        // M188: re-resolve a caps-driven transform's output target
                        // on the mid-stream change too (matches startup, line ~421
                        // / the linear coordinator arm). No-op for property-driven
                        // or passthrough elements. Skipped on a Defer: there
                        // `forward_caps` is the incoming INPUT caps, not this
                        // element's output, and `configure_output`'s contract is
                        // output caps only (a strict transform rightly rejects
                        // an input-shaped set, e.g. OpusDec fed `audio/x-opus`).
                        if output_resolved {
                            log_caps_rejected(
                                instance,
                                &forward_caps,
                                elem.configure_output(&forward_caps),
                            )?;
                        }
                        realloc_local_dyn(&mut *elem as &mut dyn DynAsyncElement, &forward_caps);
                        // On a Defer `forward_caps` is the incoming INPUT caps:
                        // keep the last known real output as the shape to steer
                        // future re-solves (and allocation proposals) by.
                        if output_resolved {
                            out_caps = forward_caps.clone();
                        }
                        elem.process(PipelinePacket::CapsChanged(forward_caps), &mut adapter)
                            .await?;
                    }
                    ConfigureOutcome::ReFixate(counter) => {
                        in_rx.request_reconfigure(Reconfigure::Propose(counter));
                    }
                }
            }
            Some(packet) => {
                if matches!(packet, PipelinePacket::Flush | PipelinePacket::DataFrame(_)) {
                    at_eos = false;
                }

                if let (Some(flush_count), PipelinePacket::Flush) = (&mut flush_count, &packet) {
                    flush_count.flushed();
                }
                // M759: if this element opts into metadata auto-application,
                // derive the propagated set from this input frame and stash it on
                // the adapter, which attaches it to fresh (meta-empty) outputs.
                // Recomputed per input frame: exact for a 1-in-1-out transform,
                // most-recent-input association for a pipelined one. Cloning the
                // set is cheap (Arc refcount bumps); an empty result clears the
                // stash so a Drop verdict never leaks a stale set.
                #[cfg(feature = "metadata")]
                if let (Some(t), PipelinePacket::DataFrame(frame)) =
                    (elem.meta_transform(), &packet)
                {
                    if frame.meta.is_empty() {
                        adapter.set_meta_stash(None);
                    } else {
                        let mut propagated = frame.meta.clone();
                        propagated.propagate(t);
                        adapter.set_meta_stash((!propagated.is_empty()).then_some(propagated));
                    }
                }
                // M399: time the data-frame `process()` and sample input fill;
                // control packets (segment/flush) are excluded so the histogram
                // reflects real per-frame work, not cheap signalling.
                let stamp = frame_stamp(&packet);
                let timed = probe.as_deref().filter(|_| stamp.is_some());
                // One clock read times the frame's queue residency and its process start.
                let t0 = timed.and_then(|_| ElementProbe::mark());
                let mut wait_ns = 0;
                if let Some(p) = timed {
                    p.record_fill(input_fill.unwrap_or_default());
                    // Queue-residency of this frame on the input link (M684).
                    if let Some(t) = t0.and_then(|now| in_rx.pop_transit_at(now)) {
                        p.record_transit(t);
                        wait_ns = t;
                    }
                }
                // M882: animated properties are sampled at this frame's PTS, so
                // the element processes it under the values that frame's time
                // calls for.
                // M1175: a live property set / get lands here, between packets,
                // so the element is only ever touched by its own arm.
                drain_properties(properties.as_ref(), &mut *elem as &mut dyn DynAsyncElement);
                apply_control(
                    control.as_ref(),
                    &mut *elem as &mut dyn DynAsyncElement,
                    &packet,
                    &probe,
                )?;
                elem.process(packet, &mut adapter).await?;
                if let (Some(p), Some(stamp)) = (timed, stamp) {
                    // M851: this frame's own wait + work, joined across stages
                    // by sequence id at snapshot time. M951: the push-wait the
                    // call just banked is charged to this visit too, so the
                    // journey's work segment is compute.
                    p.record_frame_processed(stamp, wait_ns, t0);
                }
                // M1036: renegotiation a transform originates rather than
                // relays (a decoder that read a new resolution out of the
                // bitstream); store it on the input link, where the upstream
                // producer observes it as `PushOutcome::Reconfigure`.
                if let Some(reconf) = elem.take_reconfigure() {
                    in_rx.request_reconfigure(reconf);
                }
                // decoders learn their reorder depth from the stream
                if let Some(latency) = &mut latency {
                    latency.observe(elem.latency());
                }
            }
            // M1132: a remove closed this element's input to lift it out, so it
            // is handed an `Eos` and whatever it was holding internally reaches
            // the consumer, ahead of the first frame that bypasses it. The
            // adapter swallows the marker itself: an end of stream crossing here
            // would end a run that is carrying on.
            None => {
                if adapter.drain_requested() {
                    adapter.strip_terminal();
                    elem.process(PipelinePacket::Eos, &mut adapter).await?;
                }
                return Ok(0);
            }
        }
    }
}

/// A sink arm. On a mid-stream `CapsChanged` (D4) it re-solves its input against
/// its declared constraint; on accept it re-derives its own pool and reports the
/// proposal so the β cascade walks one hop upstream. A re-solve failure surfaces
/// loud as a reverse reconfigure into the boundary that emitted the change.
/// It also selects on the β control channel, so the pool an upstream muxer
/// settles on for its merged output reaches the element that reads it.
/// Monomorphized over the element type by the `drive_sink_arm` blanket hook;
/// see [`transform_arm`].
#[doc(hidden)]
pub async fn sink_arm<E: AsyncElement>(mut elem: E, io: SinkArmIo) -> Result<u64, G2gError> {
    sink_arm_on(&mut elem, io).await
}

// As `sink_arm` on a borrowed element, so the caller still has it when the arm ends.
pub(crate) async fn sink_arm_on<E: AsyncElement>(
    elem: &mut E,
    io: SinkArmIo,
) -> Result<u64, G2gError> {
    let probe = io.probe.clone();
    let result = sink_arm_loop(elem, io).await;
    // A paced sink's presented / dropped counters, read here (after the loop
    // ended, on any exit) so the snapshot taken once every arm joined sees a
    // settled value.
    if let (Some(p), Some(stats)) = (&probe, elem.presentation_stats()) {
        p.set_presentation(stats);
    }
    result
}

async fn sink_arm_loop<E: AsyncElement>(elem: &mut E, io: SinkArmIo) -> Result<u64, G2gError> {
    let SinkArmIo {
        in_rx,
        arm_rx,
        coord,
        node,
        mode,
        bus,
        state,
        progress,
        probe,
        control,
        properties,
        stream_end,
        run_end,
    } = io;
    // once the user closes the window, the frames still in flight have nowhere to go
    let mut window_closed = false;
    let plays_audio = elem.metadata().classification.starts_with("Sink/Audio");
    let mut null = NullSink;
    let mut consumed = 0u64;
    let mut prerolled_self = false;
    let mut last_buffer_bucket: Option<u8> = None;
    // M203: the segment in force, so a buffer's PTS maps to stream-time position.
    let mut current_segment: Option<Segment> = None;
    let sink_position = progress
        .as_ref()
        .map(PipelineProgress::sink_position)
        .and_then(|position| elem.adopt_position(position));
    // M360 re-preroll: generation this arm last prerolled at, and whether it is
    // draining stale pre-seek frames (paused flushing seek) until the `Flush`.
    let mut preroll_gen = state.as_ref().map_or(0, |sc| sc.preroll_generation());
    let mut flushing = false;
    // M839: while the coordinator lives, race the data link against the β control
    // channel; once it closes, degrade to data-only so the closed arm can't spin.
    let mut control_open = true;
    #[cfg(feature = "metadata")]
    let mut frame_identity = crate::frame_identity::FrameIdentityTracker::new();
    loop {
        // M78 flow gate: below `Playing` the sink parks here, so it stops
        // draining its edge and backpressure stalls the DAG upstream. Non-live
        // `Paused` admits this sink's one preroll buffer; `Null` ends the arm.
        if let Some(sc) = &state {
            if !sc.is_playing() && sc.flow_gate(prerolled_self, preroll_gen).await == Flow::Stop {
                return Ok(consumed);
            }
            // M360: a `request_repreroll` (paused flushing seek) bumped the
            // generation; re-arm preroll and drain stale pre-seek frames until
            // the `Flush`, so the post-flush target is the new visible preroll.
            let gen = sc.preroll_generation();
            if gen != preroll_gen {
                preroll_gen = gen;
                prerolled_self = false;
                flushing = true;
            }
        }
        // M87 buffering: sample the input link's fill and post a `Buffering`
        // report when it crosses a quartile band. The first iteration samples
        // an as-yet-unfilled link, so a `bus` always sees at least one report.
        let input_fill = sample_fill(bus.as_ref(), &probe, &in_rx);
        report_buffering(bus.as_ref(), &probe, input_fill, &mut last_buffer_bucket);
        let packet = if control_open {
            match select2(arm_rx.recv(), in_rx.recv()).await {
                // M839: a producer upstream (a muxer) settled a new pool on this
                // sink's input link. Absorb it; a sink is the end of the walk, so
                // it has nothing to report onward.
                Either::Left(Some(directive)) => {
                    elem.configure_allocation(directive.params());
                    continue;
                }
                Either::Left(None) => {
                    control_open = false;
                    continue;
                }
                Either::Right(packet) => packet,
            }
        } else {
            in_rx.recv().await
        };
        if let (Some(probe), Some(packet)) = (&probe, &packet) {
            log_received(probe.log_name(), packet);
        }
        window_closed |= plays_audio && run_end.is_requested();
        match packet {
            Some(PipelinePacket::Eos) if window_closed => return Ok(consumed),
            Some(PipelinePacket::DataFrame(_)) if window_closed => {
                in_rx.pop_transit_ns();
            }
            Some(_) if window_closed => {}
            // M360: discard stale pre-seek buffers while draining toward the
            // `Flush`; control packets fall through (the `Flush` ends drain).
            Some(PipelinePacket::DataFrame(_)) if flushing => {
                // The stamp goes too, or the next frame reads it.
                in_rx.pop_transit_ns();
                continue;
            }
            Some(PipelinePacket::DataFrame(_))
                if stream_end
                    .as_ref()
                    .is_some_and(SinkEndReport::awaits_seek_flush) =>
            {
                in_rx.pop_transit_ns();
                continue;
            }
            Some(PipelinePacket::Eos)
                if flushing
                    || stream_end
                        .as_ref()
                        .is_some_and(SinkEndReport::awaits_seek_flush) => {}
            Some(PipelinePacket::Eos) => {
                match elem.process(PipelinePacket::Eos, &mut null).await {
                    Err(G2gError::WindowClosed) => return Ok(consumed),
                    result => result?,
                }
                #[cfg(feature = "metadata")]
                post_frame_identity(bus.as_ref(), &probe, frame_identity.finish());
                // Count this sink toward preroll only if it never took a real
                // preroll buffer (an empty stream). Without the guard a sink
                // that already prerolled double-decrements the shared counter
                // and completes the pipeline preroll prematurely.
                if !prerolled_self {
                    if let Some(sc) = &state {
                        sc.notify_prerolled();
                    }
                }
                let Some(stream_end) = &stream_end else {
                    return Ok(consumed);
                };
                prerolled_self = true;
                stream_end.ended();
            }
            Some(PipelinePacket::CapsChanged(new_caps)) => {
                // A sink that rejects the refined caps has no solution: no
                // runtime producer renegotiates its output caps, so a tee branch
                // (`FailLoud`) and a single-producer chain (`Reconfigure`) both
                // fail the run loud rather than flowing stale caps; `Drop` (a
                // tee) ends this branch while its siblings continue.
                let sink_caps =
                    match re_solve_downstream_dyn_sink(&new_caps, &*elem as &dyn DynAsyncElement) {
                        Ok(caps) => caps,
                        Err(failure) => match mode {
                            BranchMode::FailLoud | BranchMode::Reconfigure => {
                                report_runtime_caps_conflict(&new_caps);
                                report_nego_failure(bus.as_ref(), failure);
                                return Err(G2gError::CapsMismatch);
                            }
                            BranchMode::Drop => {
                                report_nego_failure(bus.as_ref(), failure);
                                return Ok(consumed);
                            }
                        },
                    };
                let instance = probe.as_deref().map(|p| p.name());
                log_caps_forward(instance, &new_caps, &sink_caps, true);
                match log_caps_rejected(instance, &sink_caps, elem.configure_pipeline(&sink_caps))?
                {
                    ConfigureOutcome::Accepted => {
                        let proposal =
                            upstream_proposal(&*elem, &sink_caps, MetaRequests::new(), None);
                        if let Some(p) = &proposal {
                            elem.configure_allocation(p);
                        }
                        coord
                            .report(Recascade {
                                node,
                                route: RecascadeRoute::Upstream,
                                proposal,
                            })
                            .await;
                        elem.process(PipelinePacket::CapsChanged(sink_caps), &mut null)
                            .await?;
                    }
                    ConfigureOutcome::ReFixate(counter) => {
                        in_rx.request_reconfigure(Reconfigure::Propose(counter));
                    }
                }
            }
            // M360: the `Flush` ends the re-preroll drain; the next (post-flush)
            // DataFrame becomes the new visible preroll.
            Some(PipelinePacket::Flush) => {
                flushing = false;
                if let Some(position) = &sink_position {
                    position.forget();
                }
                // a sink waiting for packets takes the Flush before the paused gate sees the new generation
                if let Some(sc) = &state {
                    let gen = sc.preroll_generation();
                    if gen != preroll_gen {
                        preroll_gen = gen;
                        prerolled_self = false;
                    }
                }
                if let Some(stream_end) = &stream_end {
                    stream_end.flushed();
                }
                elem.process(PipelinePacket::Flush, &mut null).await?;
                #[cfg(feature = "metadata")]
                frame_identity.restart();
            }
            Some(packet) => {
                // M203: follow the segment and publish each buffer's stream-time
                // position, so an application POSITION poll is answerable. The
                // sink is the position authority, as in GStreamer (segment + last
                // buffer). Inspect before `process` moves the packet.
                match &packet {
                    PipelinePacket::Segment(seg) => current_segment = Some(*seg),
                    PipelinePacket::DataFrame(frame) => {
                        if let Some(position) = &sink_position {
                            position.set_at_pts(current_segment.as_ref(), frame.timing.pts_ns);
                        }
                    }
                    _ => {}
                }
                let stamp = frame_stamp(&packet);
                let is_buffer = stamp.is_some();
                if is_buffer {
                    consumed += 1;
                }
                // M399: time the data-frame `process()` and sample input fill.
                let timed = probe.as_deref().filter(|_| is_buffer);
                // One clock read times the frame's queue residency and its process start.
                let t0 = timed.and_then(|_| ElementProbe::mark());
                let mut wait_ns = 0;
                if let Some(p) = timed {
                    p.record_fill(input_fill.unwrap_or_default());
                    // Queue-residency of this frame on the input link (M684).
                    if let Some(t) = t0.and_then(|now| in_rx.pop_transit_at(now)) {
                        p.record_transit(t);
                        wait_ns = t;
                    }
                }
                // M882: sample the animated properties at this frame's PTS.
                // M1175: as in the transform arm.
                drain_properties(properties.as_ref(), &mut *elem as &mut dyn DynAsyncElement);
                apply_control(
                    control.as_ref(),
                    &mut *elem as &mut dyn DynAsyncElement,
                    &packet,
                    &probe,
                )?;
                #[cfg(feature = "metadata")]
                let capture_unix_ns = frame_capture_unix_ns(&packet);
                match elem.process(packet, &mut null).await {
                    Err(G2gError::WindowClosed) => {
                        run_end.request();
                        window_closed = true;
                        continue;
                    }
                    result => result?,
                }
                if let (Some(p), Some(stamp)) = (timed, stamp) {
                    // M851: the last hop of a frame's journey. A sink pushes
                    // nowhere, so the banked wait is always 0 here.
                    p.record_frame_processed(stamp, wait_ns, t0);
                }
                #[cfg(feature = "metadata")]
                if let Some(capture_unix_ns) = capture_unix_ns {
                    let present_unix_ns = crate::metrics::unix_time_ns();
                    let report = frame_identity.observe(capture_unix_ns, present_unix_ns);
                    post_frame_identity(bus.as_ref(), &probe, report);
                }
                // M175 upstream QoS: a sink reports a late drop or its periodic
                // lateness. Store the report on this sink's input link, where
                // the upstream transform relays it one hop further (or the source
                // observes it directly as `PushOutcome::Qos`).
                if let Some(qos) = elem.take_qos() {
                    in_rx.request_qos(qos);
                }
                // Keyframe-request / renegotiation a sink originates (WebRTC PLI);
                // store it on the input link, where the upstream encoder/transform
                // observes it as `PushOutcome::Reconfigure`.
                if let Some(reconf) = elem.take_reconfigure() {
                    in_rx.request_reconfigure(reconf);
                }
                // Target bitrate (WebRTC BWE) up the reverse channel to the encoder.
                if let Some(bps) = elem.take_bitrate() {
                    in_rx.request_bitrate(bps);
                }
                // M78: the first buffer in non-live `Paused` is this sink's
                // preroll frame; mark this arm prerolled so the gate flips to a
                // hold, and report it so the pipeline preroll aggregates toward
                // a single `AsyncDone`.
                if is_buffer && !prerolled_self {
                    prerolled_self = true;
                    if let Some(sc) = &state {
                        sc.notify_prerolled();
                    }
                }
            }
            None => return Ok(consumed),
        }
    }
}

/// `adds` is where a [`GraphMutator::add_branch`] hands this tee a new port
/// (`None` unless the run was asked for a mutator): a port joins before the
/// next packet, and one the mutator retired leaves on its first failed push.
async fn tee_arm(
    in_rx: LinkReceiver,
    out_txs: Vec<LinkSender>,
    branch_drop: bool,
    adds: Option<Receiver<LinkSender>>,
    mut flush_count: Option<ArmFlushCount>,
) -> Result<u64, G2gError> {
    let mut senders: Vec<SenderSink> = out_txs.into_iter().map(SenderSink::new).collect();
    // A branch sink's QoS report walks on past the tee onto its input link
    // (M1242), as `transform_arm` relays it past a transform.
    for sender in senders.iter_mut() {
        sender.relay_qos_to(in_rx.qos_slot(), false);
    }
    let mutable = adds.is_some();
    loop {
        if let Some(adds) = &adds {
            while let Some(port) = adds.try_recv() {
                let mut sender = SenderSink::new(port);
                sender.relay_qos_to(in_rx.qos_slot(), false);
                senders.push(sender);
            }
        }
        match in_rx.recv().await {
            Some(PipelinePacket::Eos)
                if flush_count
                    .as_ref()
                    .is_some_and(ArmFlushCount::eos_is_stale) => {}
            Some(PipelinePacket::Eos) => {
                for s in senders.iter_mut() {
                    match s.push(PipelinePacket::Eos).await {
                        Ok(_) => {}
                        // A dropped branch (`AllowBranchDrop`) or a retired port
                        // has closed its channel; skip it. Under `FailLoud` a
                        // closed branch is a genuine error and propagates.
                        Err(G2gError::Shutdown) if branch_drop || s.retired() => {}
                        Err(e) => return Err(e),
                    }
                }
                if flush_count.is_none() {
                    return Ok(0);
                }
            }
            Some(packet) => {
                if let (Some(flush_count), PipelinePacket::Flush) = (&mut flush_count, &packet) {
                    flush_count.flushed();
                }
                if branch_drop || mutable {
                    broadcast_drop_closed(&mut senders, packet, branch_drop).await?;
                    // Every branch has dropped: the fan-out has no consumers left,
                    // so this tee is done. A mutable tee stays, since a branch
                    // can still be attached; meanwhile it drops what it is fed.
                    if senders.is_empty() && !mutable {
                        return Ok(0);
                    }
                } else {
                    broadcast(&mut senders, packet).await?;
                }
            }
            None => return Ok(0),
        }
    }
}

/// Broadcast like [`broadcast`], but a branch whose receiver has closed is
/// removed from `senders` instead of failing the fan-out: any closed branch
/// under `branch_drop` (a dropped `AllowBranchDrop` branch), else only a port
/// the mutator retired. A genuine downstream error still surfaces through that
/// branch arm's own result, so swallowing the closed channel here is safe.
async fn broadcast_drop_closed(
    senders: &mut Vec<SenderSink>,
    packet: PipelinePacket,
    branch_drop: bool,
) -> Result<(), G2gError> {
    let dead = broadcast_tolerating(senders, packet, |s| branch_drop || s.retired()).await?;
    // Remove dead senders high-index-first so earlier indices stay valid.
    for &i in dead.iter().rev() {
        senders.remove(i);
    }
    Ok(())
}

/// Everything a demux arm needs besides its element, the fan-out mirror
/// of [`TransformArmIo`]. Opaque on purpose: only the runner can build one, so
/// the `drive_demux_arm` hook stays implementable only through the blanket impl.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct DemuxArmIo {
    pub(crate) in_rx: LinkReceiver,
    pub(crate) out_txs: Vec<LinkSender>,
    pub(crate) probe: Probe,
    pub(crate) latency: LatencyPublisher,
    pub(crate) flush_count: Option<ArmFlushCount>,
    pub(crate) bus: Option<BusHandle>,
    pub(crate) progress: Option<PipelineProgress>,
    pub(crate) properties: Option<PropertyMailbox>,
}

/// The demux arm: drain the single input edge and let the routing element
/// dispatch each packet to a chosen output port (the transpose of `muxer_arm`).
/// Mirrors the `run_source_fanout` router loop: a packet goes to
/// `MultiOutputElement::process`, which calls `push_to(port, ..)`; on `Eos` the
/// element flushes first, then the arm closes every branch with its own `Eos`
/// (the runner owns the per-branch end, like the tee arm).
///
/// Monomorphized over the element type by the `drive_demux_arm` blanket hook,
/// so the per-packet `process` future is the element's own unboxed
/// state machine; see [`transform_arm`].
pub(crate) async fn demux_arm<E: MultiOutputElement>(
    mut demux: E,
    io: DemuxArmIo,
) -> Result<u64, G2gError> {
    let DemuxArmIo {
        in_rx,
        out_txs,
        probe,
        mut latency,
        mut flush_count,
        bus,
        progress,
        properties,
    } = io;
    let mut published_duration_ns = None;
    let branch_count = out_txs.len();
    let mut senders: Vec<SenderSink> = out_txs.into_iter().map(SenderSink::new).collect();
    // A branch sink's QoS report walks on past the demux onto its input link
    // (M1242), as `transform_arm` relays it past a transform.
    for sender in senders.iter_mut() {
        sender.relay_qos_to(in_rx.qos_slot(), false);
    }
    let mut multi = MultiSenderSink::new(senders);
    multi.set_push_wait_probe(probe.clone());
    loop {
        // demuxers learn the length only after parsing stream bytes
        let duration_ns = demux.query_duration();
        if let Some(ns) = duration_ns.filter(|_| duration_ns != published_duration_ns) {
            publish_duration(progress.as_ref(), bus.as_ref(), ns);
            published_duration_ns = duration_ns;
        }
        let packet = in_rx.recv().await;
        if let (Some(probe), Some(packet)) = (&probe, &packet) {
            log_received(probe.log_name(), packet);
        }
        drain_properties(
            properties.as_ref(),
            &mut demux as &mut dyn DynMultiOutputElement,
        );
        match packet {
            Some(PipelinePacket::Eos)
                if flush_count
                    .as_ref()
                    .is_some_and(ArmFlushCount::eos_is_stale) => {}
            Some(PipelinePacket::Eos) => {
                let seeks_before = flush_count.as_ref().map(ArmFlushCount::seeks_taken);
                demux.process(PipelinePacket::Eos, &mut multi).await?;
                let stream_continues = stream_continues_after_eos(&flush_count, seeks_before);
                for port in 0..branch_count {
                    // A demux that forwards Eos itself already ended this
                    // port; a second Eos behind it breaks the one-terminal
                    // contract the drain machinery relies on.
                    if !multi.eos_forwarded(port) && !stream_continues {
                        multi.push_to(port, PipelinePacket::Eos).await?;
                    }
                }
                if flush_count.is_none() {
                    return Ok(0);
                }
            }
            Some(packet) => {
                if let (Some(flush_count), PipelinePacket::Flush) = (&mut flush_count, &packet) {
                    flush_count.flushed();
                }
                // M694: time the data-frame `process()` and sample input fill;
                // control packets are excluded so the histogram reflects real work.
                let stamp = frame_stamp(&packet);
                let timed = probe.as_deref().filter(|_| stamp.is_some());
                let t0 = timed.and_then(|_| ElementProbe::mark());
                let mut wait_ns = 0;
                if let Some(p) = timed {
                    p.record_fill(in_rx.fill_percent());
                    if let Some(t) = t0.and_then(|now| in_rx.pop_transit_at(now)) {
                        p.record_transit(t);
                        wait_ns = t;
                    }
                }
                demux.process(packet, &mut multi).await?;
                if let (Some(p), Some(stamp)) = (timed, stamp) {
                    p.record_frame_processed(stamp, wait_ns, t0);
                }
                latency.observe(demux.latency());
            }
            None => return Ok(0),
        }
    }
}

/// Send `packet` to every tee branch. The frame's memory is made shareable once
/// (a zero-copy refcount handle), so the per-branch clones below are
/// refcount bumps, not deep copies; the original is then moved into the last
/// branch. A fan-out of `n` makes zero byte copies of a `System` / GPU frame.
pub(crate) async fn broadcast(
    senders: &mut [SenderSink],
    packet: PipelinePacket,
) -> Result<(), G2gError> {
    broadcast_tolerating(senders, packet, |_| false)
        .await
        .map(|_| ())
}

// Returns the branches that had closed and that `tolerate_closed` let off.
async fn broadcast_tolerating(
    senders: &mut [SenderSink],
    mut packet: PipelinePacket,
    tolerate_closed: impl Fn(&SenderSink) -> bool,
) -> Result<Vec<usize>, G2gError> {
    if let PipelinePacket::DataFrame(frame) = &mut packet {
        frame.domain.make_shareable();
    }
    let mut closed = Vec::new();
    let Some((last, others)) = senders.split_last_mut() else {
        return Ok(closed);
    };
    for (index, sender) in others.iter_mut().enumerate() {
        if !push_to_branch(sender, packet.share(), &tolerate_closed).await? {
            closed.push(index);
        }
    }
    if !push_to_branch(last, packet, &tolerate_closed).await? {
        closed.push(others.len());
    }
    Ok(closed)
}

// `false` when the branch had closed and `tolerate_closed` let it off.
async fn push_to_branch(
    sender: &mut SenderSink,
    packet: PipelinePacket,
    tolerate_closed: &impl Fn(&SenderSink) -> bool,
) -> Result<bool, G2gError> {
    match sender.push(packet).await {
        Ok(_) => Ok(true),
        Err(G2gError::Shutdown) if tolerate_closed(sender) => Ok(false),
        Err(e) => Err(e),
    }
}

/// What woke a parked muxer arm: a β directive, a packet on a pad, or an input
/// to attach. A closed channel in any of the three reads as `None`.
enum MuxerWake {
    Directive(Option<ArmDirective>),
    Pad(usize, Option<PipelinePacket>),
    Add(Option<PadAdd>),
}

/// Park a muxer arm on everything that can wake it. Data and control keep the
/// bias they had over each other; an input to attach ranks last.
async fn muxer_park(
    control: Option<&Receiver<ArmDirective>>,
    pad_rxs: &[(usize, LinkReceiver)],
    open: &[bool],
    next: usize,
    adds: Option<&Receiver<PadAdd>>,
) -> MuxerWake {
    let control = async {
        match control {
            Some(rx) => rx.recv().await,
            None => core::future::pending().await,
        }
    };
    let adds = async {
        match adds {
            Some(rx) => rx.recv().await,
            None => core::future::pending().await,
        }
    };
    match select2(select2(control, muxer_recv_any(pad_rxs, open, next)), adds).await {
        Either::Left(Either::Left(directive)) => MuxerWake::Directive(directive),
        Either::Left(Either::Right((slot, packet))) => MuxerWake::Pad(slot, packet),
        Either::Right(add) => MuxerWake::Add(add),
    }
}

/// Negotiate a runtime input against the muxer's pad: the source's produce set
/// against the pad constraint, then the element's own veto, then the pad is
/// configured. Mirrors the dynamic aggregator's attach.
fn negotiate_runtime_pad(
    mux: &mut dyn DynMultiInputElement,
    pad: usize,
    produced: &CapsSet,
) -> Result<Caps, G2gError> {
    let fixated = {
        let constraint = mux.caps_constraint_as_input(pad);
        let fixated = select_branch_caps(produced, &constraint)?;
        // select_branch_caps falls back to the source's own caps when the pad
        // accepts none of its alternatives, so check the pad again.
        if !constraint.accepts(&fixated) {
            return Err(G2gError::CapsMismatch);
        }
        fixated
    };
    if !mux.accepts_runtime_input(pad, &fixated) {
        return Err(G2gError::InputRefused);
    }
    mux.configure_pipeline(pad, &fixated)?.reject_refixate()?;
    Ok(fixated)
}

/// Take a runtime input into a muxer arm: negotiate it, open its pad, and
/// answer the mutator. A refusal is answered too and leaves the arm as it was,
/// so it returns whether a pad was opened. The merged output may shift with
/// the new pad, announced downstream as a mid-stream pad change is.
async fn admit_runtime_pad<E: MultiInputElement>(
    mux: &mut E,
    add: PadAdd,
    pad_rxs: &mut Vec<(usize, LinkReceiver)>,
    open: &mut Vec<bool>,
    current_output: &mut Caps,
    out: &mut SenderSink,
) -> Result<bool, G2gError> {
    let PadAdd {
        pad,
        produced,
        pad_rx,
        reply,
    } = add;
    let fixated = match negotiate_runtime_pad(mux as &mut dyn DynMultiInputElement, pad, &produced)
    {
        Ok(caps) => caps,
        Err(e) => {
            let _ = reply.try_send(Err(e));
            return Ok(false);
        }
    };
    out.relay_qos_to(pad_rx.qos_slot(), false);
    pad_rxs.push((pad, pad_rx));
    open.push(true);
    let new_output = solve_mux_output_dyn(mux as &dyn DynMultiInputElement)?;
    if new_output != *current_output {
        *current_output = new_output.clone();
        out.push(PipelinePacket::CapsChanged(new_output)).await?;
    }
    let _ = reply.try_send(Ok(fixated));
    Ok(true)
}

// the inputs of `node` that share a source
fn source_groups<N>(vg: &ValidatedGraph<N>, node: NodeId) -> Vec<SourceGroup> {
    let mut groups: Vec<SourceGroup> = Vec::new();
    for (slot, &edge) in vg.in_edges(node).iter().enumerate() {
        let mut upstream = alloc::vec![vg.edge(edge).src.node];
        let mut next = 0;
        while let Some(&reached) = upstream.get(next) {
            next += 1;
            for &edge in vg.in_edges(reached) {
                let source = vg.edge(edge).src.node;
                if !upstream.contains(&source) {
                    upstream.push(source);
                }
            }
        }
        let mut joined = SourceGroup {
            slots: alloc::vec![slot],
            upstream,
            is_paused: false,
            is_awaited: false,
        };
        groups.retain_mut(|group| {
            let shares_a_source = group.contains_any(&joined.upstream);
            if shares_a_source {
                joined.slots.append(&mut group.slots);
                joined.upstream.append(&mut group.upstream);
            }
            !shares_a_source
        });
        groups.push(joined);
    }
    groups
}

/// The inputs of one fan-in that a common source feeds. They are paused together, since a
/// source that waits on one of its branches sends nothing on the others.
#[derive(Debug)]
struct SourceGroup {
    slots: Vec<usize>,
    upstream: Vec<NodeId>,
    is_paused: bool,
    // the element reads one of its inputs on
    is_awaited: bool,
}

impl SourceGroup {
    fn contains_any(&self, nodes: &[NodeId]) -> bool {
        self.upstream.iter().any(|node| nodes.contains(node))
    }
}

/// The source groups of every fan-in of a graph. A paused source can be the one another
/// fan-in waits for, so a pause that closes a circle of such waits is not made.
#[derive(Debug, Default)]
struct PausedSources {
    by_fan_in: spin::Mutex<Vec<Vec<SourceGroup>>>,
}

// whether a source of `paused` has to send before the groups `fan_in` waits for go on
fn waits_for_itself(by_fan_in: &[Vec<SourceGroup>], fan_in: usize, paused: usize) -> bool {
    let awaited_by = |fan_in: usize| {
        let groups = by_fan_in[fan_in].iter().filter(|group| group.is_awaited);
        groups.flat_map(|group| group.upstream.iter().copied())
    };
    let mut reached: Vec<NodeId> = awaited_by(fan_in).collect();
    let mut followed = alloc::vec![false; by_fan_in.len()];
    followed[fan_in] = true;
    while let Some(next) = (0..by_fan_in.len()).find(|&other| {
        let mut paused = by_fan_in[other].iter().filter(|group| group.is_paused);
        !followed[other] && paused.any(|group| group.contains_any(&reached))
    }) {
        followed[next] = true;
        reached.extend(awaited_by(next));
    }
    by_fan_in[fan_in][paused].contains_any(&reached)
}

/// Which inputs a fan-in arm reads from, by slot.
#[derive(Debug)]
pub(crate) struct ReadableInputs {
    paused_sources: alloc::sync::Arc<PausedSources>,
    fan_in: usize,
    grouped_slots: usize,
    has_paused: bool,
    allowed: Vec<bool>,
    readable: Vec<bool>,
}

impl ReadableInputs {
    fn new(paused_sources: &alloc::sync::Arc<PausedSources>, groups: Vec<SourceGroup>) -> Self {
        let grouped_slots = groups.iter().map(|group| group.slots.len()).sum();
        let mut by_fan_in = paused_sources.by_fan_in.lock();
        by_fan_in.push(groups);
        Self {
            paused_sources: paused_sources.clone(),
            fan_in: by_fan_in.len() - 1,
            grouped_slots,
            has_paused: false,
            allowed: Vec::new(),
            readable: Vec::new(),
        }
    }

    /// The open inputs `may_read` allows and those that share a source with one of them, or
    /// every open input when none is allowed and no tick can change that. A source that another
    /// fan-in needs before this one can go on is read too.
    fn select(&mut self, open: &[bool], ticks: bool, may_read: impl Fn(usize) -> bool) -> &[bool] {
        self.allowed.clear();
        self.allowed
            .extend((0..open.len()).map(|slot| open[slot] && may_read(slot)));
        let all_paused = !self.allowed.contains(&true);
        self.readable.clear();
        self.readable.extend_from_slice(open);
        if self.allowed == open || (all_paused && !ticks) {
            self.resume();
            return &self.readable;
        }
        let mut by_fan_in = self.paused_sources.by_fan_in.lock();
        for group in &mut by_fan_in[self.fan_in] {
            group.is_paused = false;
            group.is_awaited = group.slots.iter().any(|&slot| self.allowed[slot]);
        }
        self.has_paused = true;
        for index in 0..by_fan_in[self.fan_in].len() {
            let group = &by_fan_in[self.fan_in][index];
            let has_ended = !group.slots.iter().any(|&slot| open[slot]);
            if has_ended || group.is_awaited || waits_for_itself(&by_fan_in, self.fan_in, index) {
                continue;
            }
            let group = &mut by_fan_in[self.fan_in][index];
            group.is_paused = true;
            for &slot in &group.slots {
                self.readable[slot] = false;
            }
        }
        // an input attached mid-run has a source of its own
        self.readable[self.grouped_slots..].copy_from_slice(&self.allowed[self.grouped_slots..]);
        &self.readable
    }

    fn resume(&mut self) {
        if !core::mem::take(&mut self.has_paused) {
            return;
        }
        let mut by_fan_in = self.paused_sources.by_fan_in.lock();
        for group in &mut by_fan_in[self.fan_in] {
            group.is_paused = false;
        }
    }
}

impl Drop for ReadableInputs {
    fn drop(&mut self) {
        self.resume();
    }
}

// Round-robin from `start`, so one busy input cannot starve the others.
fn muxer_try_recv(
    pad_rxs: &[(usize, LinkReceiver)],
    open: &[bool],
    start: usize,
) -> Option<(usize, PipelinePacket)> {
    let count = pad_rxs.len();
    (0..count)
        .map(|k| (start + k) % count)
        .filter(|&slot| open[slot])
        .find_map(|slot| pad_rxs[slot].1.try_recv().map(|packet| (slot, packet)))
}

/// Block until some open input pad delivers a packet (or closes), scanning
/// round-robin from `start` so the wake-up path stays fair too. Returns the
/// pad's slot index (into `pad_rxs`) and its packet; `None` means that pad's
/// channel closed without an `Eos` (an upstream error), treated as an end. All
/// receivers register the same task waker, so a push on any one wakes us.
async fn muxer_recv_any(
    pad_rxs: &[(usize, LinkReceiver)],
    open: &[bool],
    start: usize,
) -> (usize, Option<PipelinePacket>) {
    let n = pad_rxs.len();
    core::future::poll_fn(|cx| {
        for k in 0..n {
            let slot = (start + k) % n;
            if !open[slot] {
                continue;
            }
            // `RecvFuture` holds only a `&Receiver`, so it is `Unpin`; polling it
            // parks our waker on that channel when pending.
            let mut f = pad_rxs[slot].1.recv();
            if let core::task::Poll::Ready(v) = core::future::Future::poll(Pin::new(&mut f), cx) {
                return core::task::Poll::Ready((slot, v));
            }
        }
        core::task::Poll::Pending
    })
    .await
}

/// Pair each of a terminal fan-in's input-edge receivers with its pad index, and
/// clone each pad's reverse-signal channel from the session before it moves into
/// the arm. `in_rxs` is in the node's `in_edges` order, so it aligns with the pad
/// indices read from those same edges.
fn fanin_sink_pads<'a>(
    vg: &ValidatedGraph<GraphNodeRef<'a>>,
    node: NodeId,
    in_rxs: Vec<LinkReceiver>,
    reverse_channel: impl Fn(usize) -> Option<ReverseChannel>,
) -> (Vec<(usize, LinkReceiver)>, Vec<Option<ReverseChannel>>) {
    let pads: Vec<usize> = vg
        .in_edges(node)
        .iter()
        .map(|&eid| vg.edge(eid).dst.index as usize)
        .collect();
    let reverse: Vec<Option<ReverseChannel>> =
        pads.iter().map(|&pad| reverse_channel(pad)).collect();
    let pad_rxs: Vec<(usize, LinkReceiver)> = in_rxs
        .into_iter()
        .zip(pads)
        .map(|(rx, pad)| (pad, rx))
        .collect();
    (pad_rxs, reverse)
}

/// Relay each terminal fan-in input's pending reverse signal (WebRTC PLI / BWE)
/// onto that pad's edge, so it reaches the upstream encoder as a [`PushOutcome`]
/// on its next push, the same one-hop route a linked sink's reverse channel takes.
/// `reverse` is aligned with `pad_rxs` by slot.
fn relay_reverse(pad_rxs: &[(usize, LinkReceiver)], reverse: &[Option<ReverseChannel>]) {
    for (slot, (_pad, in_rx)) in pad_rxs.iter().enumerate() {
        let Some(rc) = &reverse[slot] else { continue };
        match rc.take() {
            Some(PushOutcome::Reconfigure(r)) => in_rx.request_reconfigure(r),
            Some(PushOutcome::Bitrate(bps)) => in_rx.request_bitrate(bps),
            _ => {}
        }
    }
}

/// Order a fan-out node's output senders by each out-edge's source pad index, so
/// `push_to(port)` reaches the branch linked to that port. Out-edges arrive in
/// insertion order, which only matches the port order when the graph happened
/// to be linked port-first (launch lines do, builders need not).
fn out_txs_by_port<'a>(
    vg: &ValidatedGraph<GraphNodeRef<'a>>,
    node: NodeId,
    out_txs: Vec<LinkSender>,
) -> Vec<LinkSender> {
    let mut indexed: Vec<(usize, LinkSender)> = vg
        .out_edges(node)
        .iter()
        .map(|&oe| vg.edge(oe).src.index as usize)
        .zip(out_txs)
        .collect();
    indexed.sort_by_key(|(port, _)| *port);
    indexed.into_iter().map(|(_, tx)| tx).collect()
}

/// Drive a terminal fan-out source (a 0-in / N-out [`MultiOutputSource`], e.g.
/// a WebRTC session receiving several tracks) over the DAG's per-edge channels:
/// the element pushes to each port itself and owes every port an `Eos`
/// (its `run` contract), so the arm opens the stream as [`run_source`] does and
/// then runs it to completion.
async fn fanout_src_arm<'a>(
    mut source: Box<dyn DynMultiOutputSource + 'a>,
    mut sinks: MultiSenderSink,
    bus: Option<BusHandle>,
    probe: Probe,
) -> Result<u64, G2gError> {
    if let Some(b) = &bus {
        b.try_post(BusMessage::StreamStart);
    }
    for port in 0..sinks.port_count() {
        sinks
            .push_to(port, PipelinePacket::Segment(Segment::new()))
            .await?;
    }
    sinks.set_push_wait_probe(probe.clone());
    source
        .run(&mut SourceFrameSpans::new(&mut sinks, probe))
        .await
}

struct DuplexPads {
    pad_rxs: Vec<(usize, LinkReceiver)>,
    reverse: Vec<Option<ReverseChannel>>,
    open: Vec<bool>,
    next: usize,
}

impl DuplexInbound for DuplexPads {
    fn recv(&mut self) -> BoxFuture<'_, Option<(usize, PipelinePacket)>> {
        Box::pin(async move {
            relay_reverse(&self.pad_rxs, &self.reverse);
            let (slot, packet) = match muxer_try_recv(&self.pad_rxs, &self.open, self.next) {
                Some(picked) => picked,
                None => {
                    if !self.open.contains(&true) {
                        return None;
                    }
                    let (slot, maybe) = muxer_recv_any(&self.pad_rxs, &self.open, self.next).await;
                    // A closed channel with no `Eos` is an upstream end.
                    (slot, maybe.unwrap_or(PipelinePacket::Eos))
                }
            };
            self.next = (slot + 1) % self.pad_rxs.len();
            if matches!(packet, PipelinePacket::Eos) {
                self.open[slot] = false;
            }
            Some((self.pad_rxs[slot].0, packet))
        })
    }
}

struct DuplexArmIo {
    inbound: DuplexPads,
    ports: MultiSenderSink,
    probe: Probe,
    run_end: RunEndRequest,
}

async fn duplex_arm<'a>(
    mut session: Box<dyn DynMultiDuplexSession + 'a>,
    io: DuplexArmIo,
) -> Result<u64, G2gError> {
    let DuplexArmIo {
        mut inbound,
        mut ports,
        probe,
        run_end,
    } = io;
    for port in 0..ports.port_count() {
        ports
            .push_to(port, PipelinePacket::Segment(Segment::new()))
            .await?;
    }
    ports.set_push_wait_probe(probe.clone());
    let received = session
        .run(&mut inbound, &mut SourceFrameSpans::new(&mut ports, probe))
        .await?;
    // sources pushing into a dropped receiver fail the run with `Shutdown`
    run_end.request();
    while inbound.recv().await.is_some() {}
    Ok(received)
}

/// Everything a terminal fan-in arm needs besides its element.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct FaninSinkArmIo {
    pub(crate) pad_rxs: Vec<(usize, LinkReceiver)>,
    pub(crate) readable_inputs: ReadableInputs,
    pub(crate) reverse: Vec<Option<ReverseChannel>>,
    pub(crate) probe: Probe,
}

/// Drive a terminal fan-in element (an N-input [`MultiInputElement`] with no
/// downstream output, e.g. a WebRTC session) the `run_fanin_session` way but over
/// the DAG's per-edge channels. Drains the input edges round-robin (fairness, so a
/// fast layer cannot starve a slow one), calls `session.process(pad, ..)` serially,
/// delivers a per-input `Eos` so the session can flush that track, and ends once
/// every input has ended. Per-input reverse signals (`session.reverse_channel(pad)`)
/// are relayed onto each pad's edge, so a per-layer PLI reaches the encoder feeding
/// it (`Reconfigure::ForceKeyframe` through that arm), the analog of the
/// `TaggingSink` reverse routing in the standalone fan-in session runner.
///
/// Monomorphized over the element type by the `drive_fanin_sink_arm` hook,
/// so the per-packet `process` future is unboxed; see [`transform_arm`].
pub(crate) async fn fanin_sink_arm<E: MultiInputElement>(
    mut session: E,
    io: FaninSinkArmIo,
) -> Result<u64, G2gError> {
    let FaninSinkArmIo {
        pad_rxs,
        mut readable_inputs,
        reverse,
        probe,
    } = io;
    let mut null = NullSink;
    let input_count = pad_rxs.len();
    let mut open = alloc::vec![true; input_count];
    let mut ended = 0usize;
    let mut consumed = 0u64;
    let mut next = 0usize;
    loop {
        relay_reverse(&pad_rxs, &reverse);
        let readable =
            readable_inputs.select(&open, false, |slot| session.may_read_input(pad_rxs[slot].0));
        // Round-robin try-drain across the input edges, then block on any.
        let picked = muxer_try_recv(&pad_rxs, readable, next);
        let (slot, packet) = match picked {
            Some((slot, packet)) => {
                next = (slot + 1) % input_count;
                (slot, packet)
            }
            None => {
                if !open.iter().any(|&o| o) {
                    return Ok(consumed);
                }
                let (slot, maybe) = muxer_recv_any(&pad_rxs, readable, next).await;
                next = (slot + 1) % input_count;
                // A closed channel with no `Eos` is an upstream end.
                (slot, maybe.unwrap_or(PipelinePacket::Eos))
            }
        };
        let pad = pad_rxs[slot].0;
        if let Some(probe) = &probe {
            log_received(probe.log_name(), &packet);
        }
        match packet {
            PipelinePacket::Eos => {
                session.process(pad, PipelinePacket::Eos, &mut null).await?;
                open[slot] = false;
                ended += 1;
                if ended == input_count {
                    return Ok(consumed);
                }
            }
            PipelinePacket::CapsChanged(new_caps) => {
                // Mid-stream re-solve (M724): re-configure the changed pad
                // before the session sees the new caps. A counter-fixation
                // travels back up this pad's edge like a sink's would.
                let instance = probe.as_deref().map(|p| p.name());
                match log_caps_rejected(
                    instance,
                    &new_caps,
                    session.configure_pipeline(pad, &new_caps),
                )? {
                    ConfigureOutcome::Accepted => {
                        session
                            .process(pad, PipelinePacket::CapsChanged(new_caps), &mut null)
                            .await?;
                    }
                    ConfigureOutcome::ReFixate(counter) => {
                        pad_rxs[slot]
                            .1
                            .request_reconfigure(Reconfigure::Propose(counter));
                    }
                }
            }
            packet => {
                let stamp = frame_stamp(&packet);
                let timed = probe.as_deref().filter(|_| stamp.is_some());
                if stamp.is_some() {
                    consumed += 1;
                }
                let t0 = ElementProbe::mark();
                let mut wait_ns = 0;
                if let Some(p) = timed {
                    p.record_fill(pad_rxs[slot].1.fill_percent());
                    if let Some(t) = t0.and_then(|now| pad_rxs[slot].1.pop_transit_at(now)) {
                        p.record_transit(t);
                        wait_ns = t;
                    }
                }
                session.process(pad, packet, &mut null).await?;
                if let (Some(p), Some(stamp)) = (timed, stamp) {
                    p.record_frame_processed(stamp, wait_ns, t0);
                }
                // The session may have raised a reverse signal for this track
                // during `process`; relay it up its pad now.
                relay_reverse(&pad_rxs, &reverse);
            }
        }
    }
}

/// Maximum times a muxer may re-derive its merged-output allocation while
/// settling one mid-stream change. Each round re-derives the output pool,
/// absorbs it, and re-cascades the input pads whose demand moved. Well-behaved
/// elements settle in a couple of rounds (the last confirms nothing moved); a
/// mutually-constraining pair of pads that keeps flipping the output never
/// settles, so this stops it with `AllocationConflict` instead of looping
/// forever. Reset on each new stimulus (a pad `CapsChanged`, a consumer demand).
const MAX_RECASCADE_ROUNDS: u32 = 8;

/// One input pad's β state inside a muxer arm.
#[derive(Debug)]
struct MuxPad {
    /// This slot's pad index on the element (`pad_rxs` order).
    pad: usize,
    /// The input edge of this pad, `None` when no arm feeds its branch
    /// (nothing interruptible to re-cascade into).
    upstream_edge: Option<usize>,
    /// The pad's negotiated caps, refreshed by the MX-1 re-solve.
    caps: Caps,
    /// The demand last cascaded up this branch, so an unchanged one is not
    /// re-sent.
    alloc: Option<AllocationParams>,
}

/// Walks a β allocation change *through* a multi-input boundary.
///
/// A muxer is where the node-keyed walk used to stop: a change arriving on one
/// input pad has no single continuation, since the merged output is derived from
/// every pad and any pool it settles on can constrain the others. This carries the
/// per-pad state that gives it one. A change on a pad (a mid-stream `CapsChanged`,
/// or a consumer's demand re-cascading into the output) moves that pad's demand;
/// the merged-output pool is then re-derived from all pads, absorbed by the
/// element, and pushed to the consumer arms; the pads are re-queried and only
/// those whose demand actually moved re-cascade up their own branch.
///
/// Convergence: the output derivation is walked to a fixed point, and `rounds`
/// bounds it at [`MAX_RECASCADE_ROUNDS`] per stimulus. A well-behaved element
/// settles in a couple of rounds (the last confirms nothing moved); a mutually-
/// constraining pair of pads that keeps flipping the output fails loud with
/// `AllocationConflict` instead of looping forever.
#[derive(Debug)]
pub(crate) struct MuxBeta {
    node: NodeId,
    coord: GraphCoordHandle,
    pads: Vec<MuxPad>,
    /// Arms reading the merged output, resolved through structural tees.
    consumers: Vec<NodeId>,
    /// The pool last derived for the merged output.
    out_alloc: Option<AllocationParams>,
    consumer_demand: Option<AllocationParams>,
    /// Output re-derivations since the last new stimulus.
    rounds: u32,
}

impl MuxBeta {
    /// Baseline from the startup solve: what the muxer proposes per pad (exactly
    /// what the reverse-topo cascade stored on each input edge) and for its
    /// output, so the first mid-stream round re-cascades only what moved.
    fn seed(&mut self, mux: &(dyn DynMultiInputElement + '_), out_caps: &Caps) {
        for i in 0..self.pads.len() {
            self.pads[i].alloc = self.pad_demand(mux, i);
        }
        self.out_alloc = mux.propose_allocation_for_output(out_caps);
    }

    fn carries_video(&self, slot: usize) -> bool {
        let caps = self.pads.get(slot).map(|pad| &pad.caps);
        matches!(
            caps,
            Some(Caps::RawVideo { .. } | Caps::CompressedVideo { .. })
        )
    }

    fn pad_demand(
        &self,
        mux: &(dyn DynMultiInputElement + '_),
        slot: usize,
    ) -> Option<AllocationParams> {
        let pad = self.pads[slot].pad;
        let forwarded = self
            .consumer_demand
            .clone()
            .filter(|_| mux.output_domain_follows_input() == Some(pad));
        mux.propose_allocation_for_input(pad, &self.pads[slot].caps)
            .or(forwarded)
    }

    /// A mid-stream `CapsChanged` fixated new caps on one pad.
    async fn pad_changed<'m>(
        &mut self,
        mux: &'m mut (dyn DynMultiInputElement + 'm),
        slot: usize,
        caps: Caps,
        out_caps: &Caps,
    ) -> Result<(), G2gError> {
        // An input attached mid-run has no pad here: it takes no part in the
        // allocation cascade, like a spliced element.
        let Some(pad) = self.pads.get_mut(slot) else {
            return Ok(());
        };
        pad.caps = caps;
        self.rounds = 0;
        self.refresh_pads(mux).await;
        self.settle_output(mux, out_caps).await
    }

    /// A consumer's demand re-cascaded into the merged output: absorb it, then
    /// carry it across the boundary onto the input pads.
    async fn output_demand<'m>(
        &mut self,
        mux: &'m mut (dyn DynMultiInputElement + 'm),
        params: AllocationParams,
        out_caps: &Caps,
    ) -> Result<(), G2gError> {
        self.rounds = 0;
        mux.configure_allocation_for_output(&params);
        self.consumer_demand = Some(params);
        self.refresh_pads(mux).await;
        self.settle_output(mux, out_caps).await
    }

    /// Re-query every pad's demand and re-cascade the ones that moved, so an
    /// input the change does not reach keeps the allocation it already has.
    async fn refresh_pads(&mut self, mux: &(dyn DynMultiInputElement + '_)) {
        for i in 0..self.pads.len() {
            let want = self.pad_demand(mux, i);
            if want == self.pads[i].alloc {
                continue;
            }
            self.pads[i].alloc = want.clone();
            if let (Some(edge), Some(p)) = (self.pads[i].upstream_edge, want) {
                self.coord
                    .report(Recascade {
                        node: self.node,
                        route: RecascadeRoute::Pad(edge),
                        proposal: Some(p),
                    })
                    .await;
            }
        }
    }

    /// Re-derive the merged-output pool until it stops moving, absorbing each
    /// answer (so the pads can react to it) and telling the consumer arms.
    async fn settle_output<'m>(
        &mut self,
        mux: &'m mut (dyn DynMultiInputElement + 'm),
        out_caps: &Caps,
    ) -> Result<(), G2gError> {
        loop {
            let derived = mux.propose_allocation_for_output(out_caps);
            if derived == self.out_alloc {
                return Ok(());
            }
            self.rounds += 1;
            if self.rounds > MAX_RECASCADE_ROUNDS {
                return Err(G2gError::AllocationConflict);
            }
            self.out_alloc = derived.clone();
            if let Some(p) = derived {
                mux.configure_allocation_for_output(&p);
                for &c in &self.consumers {
                    self.coord
                        .report(Recascade {
                            node: self.node,
                            route: RecascadeRoute::Consumer(c),
                            proposal: Some(p.clone()),
                        })
                        .await;
                }
            }
            self.refresh_pads(mux).await;
        }
    }
}

/// Apply a β directive that reached a muxer arm: a consumer's demand on
/// the merged output, which crosses the boundary onto the input pads. A muxer is
/// never a `ProducerAllocation` target, since that notice names one input pad and
/// the downstream-facing route cannot express which.
async fn apply_mux_directive<'m>(
    mux: &'m mut (dyn DynMultiInputElement + 'm),
    beta: &mut MuxBeta,
    directive: ArmDirective,
    out_caps: &Caps,
) -> Result<(), G2gError> {
    match directive {
        ArmDirective::Recascade(p) => beta.output_demand(mux, p, out_caps).await,
        ArmDirective::ProducerAllocation(_) => Ok(()),
    }
}

/// A fan-in arm's deadline tick: the clock to sleep on, the period the
/// element declared via
/// [`tick_interval_ns`](DynMultiInputElement::tick_interval_ns), and the next
/// deadline. Both [`muxer_arm`] and [`muxer_arm_pts`] drive it the same way, so
/// they share it: [`fire_if_due`](Self::fire_if_due) once per loop iteration for
/// the busy case, [`park_or_tick`] for the parked one.
struct ArmTick<'a> {
    clock: &'a dyn DynAsyncClock,
    period_ns: u64,
    next_ns: u64,
    // Kept across parks while its deadline holds, so a park allocates no sleep.
    sleep: Option<(u64, crate::element::BoxFuture<'a, ()>)>,
}

impl<'a> ArmTick<'a> {
    /// Ticking needs both halves: a clock to sleep on and an element that asked.
    fn new(
        ticker: Option<&'a dyn DynAsyncClock>,
        mux: &(dyn DynMultiInputElement + '_),
    ) -> Option<Self> {
        let (clock, period_ns) = ticker.zip(mux.tick_interval_ns())?;
        Some(Self {
            clock,
            period_ns,
            next_ns: clock.now_ns().saturating_add(period_ns),
            sleep: None,
        })
    }

    /// Deliver one tick, then snap the next deadline forward from now rather than
    /// adding a period to a deadline already in the past, so a slow element does
    /// not build up a backlog of ticks to fire.
    async fn fire<E: MultiInputElement>(
        &mut self,
        mux: &mut E,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        mux.process(0, PipelinePacket::Tick, out).await?;
        self.next_ns = self.clock.now_ns().saturating_add(self.period_ns);
        Ok(())
    }

    /// The busy path: a live pad can spin an arm's drain loop forever without
    /// ever parking below, so the deadline is checked per iteration too.
    async fn fire_if_due<E: MultiInputElement>(
        &mut self,
        mux: &mut E,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.clock.now_ns() >= self.next_ns {
            self.fire(mux, out).await?;
        }
        Ok(())
    }
}

/// Race an arm's parked wait (data + β control) against its tick deadline, so a
/// fan-in whose inputs have all gone quiet still gets its tick. `None` means the
/// deadline won and a tick fired, so the caller loops. Data and control stay
/// biased ahead of the tick: a packet already waiting is handled first.
async fn park_or_tick<T, E: MultiInputElement>(
    park: impl core::future::Future<Output = T>,
    tick: Option<&mut ArmTick<'_>>,
    mux: &mut E,
    out: &mut dyn OutputSink,
) -> Result<Option<T>, G2gError> {
    let Some(tick) = tick else {
        return Ok(Some(park.await));
    };
    let deadline_ns = tick.next_ns;
    let sleep = match &mut tick.sleep {
        Some((sleep_deadline_ns, sleep)) if *sleep_deadline_ns == deadline_ns => sleep,
        slot => {
            let sleep = tick.clock.sleep_until_ns(deadline_ns);
            &mut slot.insert((deadline_ns, sleep)).1
        }
    };
    match select2(park, sleep.as_mut()).await {
        Either::Left(v) => Ok(Some(v)),
        Either::Right(()) => {
            tick.sleep = None;
            tick.fire(mux, out).await?;
            Ok(None)
        }
    }
}

/// Everything a muxer arm needs besides its element and its ticker.
/// Split from the ticker so the cooperative arm (which borrows the graph's
/// clock) and the thread-per-arm one (which owns a shared handle) carry the
/// same payload.
#[allow(missing_debug_implementations)]
pub(crate) struct MuxerArmParts {
    pub(crate) pad_rxs: Vec<(usize, LinkReceiver)>,
    pub(crate) readable_inputs: ReadableInputs,
    /// The reverse QoS slot of every input link, so a downstream report is
    /// relayed onto each of them.
    pub(crate) input_qos: Vec<QosSlot>,
    pub(crate) out_tx: LinkSender,
    pub(crate) input_count: usize,
    pub(crate) current_output: Caps,
    pub(crate) beta: Box<MuxBeta>,
    pub(crate) arm_rx: Receiver<ArmDirective>,
    pub(crate) probe: Probe,
    pub(crate) control: Option<ArmController>,
    pub(crate) properties: Option<PropertyMailbox>,
    /// Where a [`GraphMutator::add_input`] reaches this arm. `None` unless the
    /// run was asked for a mutator.
    pub(crate) pad_adds: Option<Receiver<PadAdd>>,
}

/// A muxer arm's input, as the cooperative runner builds it. Opaque on purpose,
/// like [`TransformArmIo`]: only the runner can build one, so `drive_muxer_arm`
/// stays implementable only through the blanket impl.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct MuxerArmIo<'a> {
    pub(crate) parts: MuxerArmParts,
    pub(crate) ticker: Option<&'a dyn DynAsyncClock>,
}

/// As [`MuxerArmIo`], for the thread-per-arm runner: a builder closure that
/// crosses onto a worker thread must own everything it carries, so the ticker
/// is the shared handle rather than a borrow.
#[cfg(all(feature = "std", feature = "multi-thread"))]
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct MuxerArmOwnedTickIo {
    pub(crate) parts: MuxerArmParts,
    pub(crate) ticker: Option<alloc::sync::Arc<dyn DynAsyncClock + Send + Sync>>,
}

/// Admit every input queued for attach so far, so a busy muxer takes one as
/// promptly as a parked one. Returns how many joined.
async fn admit_queued_pads<E: MultiInputElement>(
    mux: &mut E,
    pad_adds: Option<&Receiver<PadAdd>>,
    pad_rxs: &mut Vec<(usize, LinkReceiver)>,
    open: &mut Vec<bool>,
    current_output: &mut Caps,
    adapter: &mut SenderSink,
) -> Result<usize, G2gError> {
    let Some(adds) = pad_adds else {
        return Ok(0);
    };
    let mut admitted = 0;
    while let Some(add) = adds.try_recv() {
        if admit_runtime_pad(mux, add, pad_rxs, open, current_output, adapter).await? {
            admitted += 1;
        }
    }
    Ok(admitted)
}

/// What a parked muxer arm does once [`settle_wake`] has handled its wake.
enum WokenMuxer {
    /// A packet arrived on this pad slot, or `None` when its channel closed.
    Pad(usize, Option<PipelinePacket>),
    /// A runtime input joined.
    Admitted,
    /// A directive or a closed control or attach channel was handled.
    Settled,
}

/// Handle a parked muxer arm's wake: apply a β directive, admit an input, or
/// note a closed channel, and hand pad data back to the arm.
#[allow(clippy::too_many_arguments)]
async fn settle_wake<E: MultiInputElement>(
    wake: MuxerWake,
    mux: &mut E,
    beta: &mut MuxBeta,
    control_open: &mut bool,
    pad_adds: &mut Option<Receiver<PadAdd>>,
    pad_rxs: &mut Vec<(usize, LinkReceiver)>,
    open: &mut Vec<bool>,
    current_output: &mut Caps,
    adapter: &mut SenderSink,
) -> Result<WokenMuxer, G2gError> {
    match wake {
        MuxerWake::Directive(Some(directive)) => {
            apply_mux_directive(
                &mut *mux as &mut dyn DynMultiInputElement,
                beta,
                directive,
                current_output,
            )
            .await?;
            Ok(WokenMuxer::Settled)
        }
        MuxerWake::Directive(None) => {
            *control_open = false;
            Ok(WokenMuxer::Settled)
        }
        MuxerWake::Add(Some(add)) => {
            if admit_runtime_pad(mux, add, pad_rxs, open, current_output, adapter).await? {
                Ok(WokenMuxer::Admitted)
            } else {
                Ok(WokenMuxer::Settled)
            }
        }
        MuxerWake::Add(None) => {
            *pad_adds = None;
            Ok(WokenMuxer::Settled)
        }
        MuxerWake::Pad(slot, maybe) => Ok(WokenMuxer::Pad(slot, maybe)),
    }
}

/// An input's `CapsChanged` on a muxer arm. MX-1: re-solve the input against its
/// pad constraint and reconfigure the pad; the input-side change is consumed,
/// not forwarded as if it were the merged output. MX-2: emit one downstream
/// `CapsChanged` only when the merged output actually shifts. MX-1β:
/// walk the allocation change through this boundary.
#[allow(clippy::too_many_arguments)]
async fn apply_pad_caps<E: MultiInputElement>(
    mux: &mut E,
    beta: &mut MuxBeta,
    pad: usize,
    slot: usize,
    new_caps: &Caps,
    probe: &Probe,
    current_output: &mut Caps,
    adapter: &mut SenderSink,
) -> Result<(), G2gError> {
    let input_caps = solve_mux_input_dyn(new_caps, &*mux as &dyn DynMultiInputElement, pad)?;
    log_caps_rejected(
        probe.as_deref().map(|p| p.name()),
        &input_caps,
        mux.configure_pipeline(pad, &input_caps),
    )?
    .reject_refixate()?;
    let new_output = solve_mux_output_dyn(&*mux as &dyn DynMultiInputElement)?;
    if new_output != *current_output {
        *current_output = new_output.clone();
        // an element that holds frames sends the change after the frames that came before it
        if mux.forwards_caps_changes() {
            mux.process(pad, PipelinePacket::CapsChanged(new_output), adapter)
                .await?;
        } else {
            adapter
                .push(PipelinePacket::CapsChanged(new_output))
                .await?;
        }
    }
    beta.pad_changed(
        &mut *mux as &mut dyn DynMultiInputElement,
        slot,
        input_caps,
        current_output,
    )
    .await
}

/// The muxer arm: drain the per-input channels round-robin, combine each input's
/// packets via `process(pad, ..)`, and emit a single `Eos` once every input has
/// ended. Round-robin draining keeps a fast input from starving a slow one (a
/// frozen overlay and a hung EOS aggregation). The per-input `Eos` is delivered
/// to the element first (so a stateful muxer can flush) but the element must not
/// forward it; the runner owns the merged one.
///
/// When `ticker` is set and the element declares a
/// [`tick_interval_ns`](DynMultiInputElement::tick_interval_ns), the arm also
/// delivers [`PipelinePacket::Tick`] on that period, so a fan-in element whose
/// output cadence is its own (zero-order-hold over a stalled pad) emits without a
/// packet arriving. The deadline is checked on both paths: once per loop iteration
/// for the busy case (packets flowing on one pad while another is stalled never
/// park the arm), and raced against the parked `recv` otherwise.
///
/// Monomorphized over the element type by the `drive_muxer_arm` blanket hook,
/// so the per-packet `process` future is the element's own unboxed
/// state machine; see [`transform_arm`].
pub(crate) async fn muxer_arm<E: MultiInputElement>(
    mut mux: E,
    io: MuxerArmIo<'_>,
) -> Result<u64, G2gError> {
    let MuxerArmIo {
        parts:
            MuxerArmParts {
                mut pad_rxs,
                mut readable_inputs,
                input_qos,
                out_tx,
                mut input_count,
                mut current_output,
                mut beta,
                arm_rx,
                probe,
                control,
                properties,
                mut pad_adds,
            },
        ticker,
    } = io;
    let mut adapter = SenderSink::new(out_tx);
    adapter.set_push_wait_probe(probe.clone());
    // A downstream QoS report walks on past the muxer onto every input link
    // (M1242), so each producer sheds load.
    for slot in input_qos {
        adapter.relay_qos_to(slot, false);
    }
    let mut open = alloc::vec![true; input_count];
    let mut ended = 0usize;
    // Cursor for round-robin fairness across both the try-drain and block paths.
    let mut next = 0usize;
    let mut control_open = true;
    let mut tick = ArmTick::new(ticker, &mux as &dyn DynMultiInputElement);
    beta.seed(&mux as &dyn DynMultiInputElement, &current_output);
    loop {
        // An input attached mid-run joins before the next packet is picked.
        input_count += admit_queued_pads(
            &mut mux,
            pad_adds.as_ref(),
            &mut pad_rxs,
            &mut open,
            &mut current_output,
            &mut adapter,
        )
        .await?;
        // M839: a consumer's demand on the merged output arrives here. Checked
        // before the data drain so a busy muxer still applies it promptly.
        while let Some(directive) = arm_rx.try_recv() {
            apply_mux_directive(
                &mut mux as &mut dyn DynMultiInputElement,
                &mut beta,
                directive,
                &current_output,
            )
            .await?;
        }
        // Deadline reached while packets keep this arm busy (a live overlay pad
        // spinning the drain loop below without ever parking).
        if let Some(t) = tick.as_mut() {
            t.fire_if_due(&mut mux, &mut adapter).await?;
        }
        let readable = readable_inputs.select(&open, tick.is_some(), |slot| {
            mux.may_read_input(pad_rxs[slot].0)
        });
        // Take one buffered packet, scanning round-robin from `next`, so no
        // single input can monopolize the muxer while others have data waiting.
        let picked = muxer_try_recv(&pad_rxs, readable, next);
        let (slot, packet) = match picked {
            Some((slot, packet)) => {
                next = (slot + 1) % input_count;
                (slot, packet)
            }
            None => {
                if !open.iter().any(|&o| o) {
                    return Ok(0);
                }
                // Race the β control channel and the input adds against the
                // pads, so a directive or an attach reaches this arm while it
                // is parked waiting for data.
                let park = muxer_park(
                    control_open.then_some(&arm_rx),
                    &pad_rxs,
                    readable,
                    next,
                    pad_adds.as_ref(),
                );
                // M875: the tick deadline joins the race; a fired tick loops.
                let Some(parked) =
                    park_or_tick(park, tick.as_mut(), &mut mux, &mut adapter).await?
                else {
                    continue;
                };
                let woken = settle_wake(
                    parked,
                    &mut mux,
                    &mut beta,
                    &mut control_open,
                    &mut pad_adds,
                    &mut pad_rxs,
                    &mut open,
                    &mut current_output,
                    &mut adapter,
                )
                .await?;
                let (slot, maybe) = match woken {
                    WokenMuxer::Pad(slot, maybe) => (slot, maybe),
                    WokenMuxer::Admitted => {
                        input_count += 1;
                        continue;
                    }
                    WokenMuxer::Settled => continue,
                };
                next = (slot + 1) % input_count;
                // A closed channel with no `Eos` is an upstream end; fold it into
                // the same end-of-input path so aggregation still completes.
                (slot, maybe.unwrap_or(PipelinePacket::Eos))
            }
        };
        let pad = pad_rxs[slot].0;
        if let Some(probe) = &probe {
            log_received(probe.log_name(), &packet);
        }
        match packet {
            PipelinePacket::Eos => {
                mux.process(pad, PipelinePacket::Eos, &mut adapter).await?;
                open[slot] = false;
                ended += 1;
                if ended == input_count {
                    adapter.push(PipelinePacket::Eos).await?;
                    return Ok(0);
                }
            }
            PipelinePacket::CapsChanged(new_caps) => {
                apply_pad_caps(
                    &mut mux,
                    &mut beta,
                    pad,
                    slot,
                    &new_caps,
                    &probe,
                    &mut current_output,
                    &mut adapter,
                )
                .await?;
            }
            packet => {
                // M694: time the data-frame `process()` and sample this pad's
                // input fill and queue residency.
                let stamp = frame_stamp(&packet);
                let transit_ns = stamp.and_then(|_| pad_rxs[slot].1.pop_transit_ns());
                let timed = probe.as_deref().filter(|_| stamp.is_some());
                if let Some(p) = timed {
                    p.record_fill(pad_rxs[slot].1.fill_percent());
                    if let Some(t) = transit_ns {
                        p.record_transit(t);
                    }
                }
                // M882: sample the animated properties at this frame's PTS.
                // M1175: as in the transform arm.
                drain_properties(
                    properties.as_ref(),
                    &mut mux as &mut dyn DynMultiInputElement,
                );
                apply_control(
                    control.as_ref(),
                    &mut mux as &mut dyn DynMultiInputElement,
                    &packet,
                    &probe,
                )?;
                let t0 = ElementProbe::mark();
                mux.process(pad, packet, &mut adapter).await?;
                if let (Some(p), Some(stamp)) = (timed, stamp) {
                    p.record_frame_processed(stamp, transit_ns.unwrap_or(0), t0);
                }
            }
        }
    }
}

// what the PTS-ordered arm queues for an input
enum MergedItem {
    // with the stamp its producer queued it at
    Frame(Frame, Option<u64>),
    Segment {
        segment: Segment,
        // false when it corrects the segment the frames ahead of it are under
        opens_timeline: bool,
    },
    Control(PipelinePacket),
}

impl MergedItem {
    // `None` for an item without a turn, which leaves once the frames ahead of it have
    fn pts_ns(&self) -> Option<i128> {
        match self {
            Self::Frame(frame, _) => Some(i128::from(frame.timing.pts_ns)),
            Self::Segment { .. } | Self::Control(_) => None,
        }
    }
}

// the segments an input's queued frames are under, and how far its `Gap`s reach
struct InputTimeline {
    // from the segment of the frame at the head of the queue to that of the next frame to arrive, `None` before the first
    segments: VecDeque<Option<OpenedSegment>>,
    // on the timeline of the next frame to arrive
    quiet_until_ns: i128,
    // a sparse input that sent nothing for `LONGEST_SILENCE_NS`, so the merge goes on without it
    is_silent: bool,
}

impl InputTimeline {
    fn new() -> Self {
        Self {
            segments: VecDeque::from([None]),
            quiet_until_ns: 0,
            is_silent: false,
        }
    }

    fn releasing(&self) -> Option<OpenedSegment> {
        *self.segments.front().expect("the queue is never empty")
    }

    // an input without a segment is on the timeline of the followed one
    fn shift_onto(&self, followed: Option<OpenedSegment>) -> i128 {
        self.releasing()
            .zip(followed)
            .map_or(0, |(segment, followed)| segment.shift_onto(&followed))
    }

    // whether `segment` opens a timeline of its own
    fn arrive(&mut self, segment: Segment) -> bool {
        let arriving = self.segments.back_mut().expect("the queue is never empty");
        if let Some(last) = arriving {
            if last.take_lowered(segment) {
                return false;
            }
            self.quiet_until_ns += last.running_time_at_zero() - segment.running_time_at_zero();
        }
        self.segments.push_back(Some(OpenedSegment::new(segment)));
        true
    }

    fn release_next(&mut self) {
        self.segments.pop_front();
    }

    fn note_gap(&mut self, pts_ns: u64, duration_ns: u64) {
        let end_ns = i128::from(pts_ns) + i128::from(duration_ns);
        self.quiet_until_ns = self.quiet_until_ns.max(end_ns);
        self.is_silent = false;
    }
}

// how long the merge by timestamp waits for a sparse input while another one is paused
const LONGEST_SILENCE_NS: u64 = 1_000_000_000;

async fn unless_past<T>(
    deadline: Option<(&dyn DynAsyncClock, u64)>,
    wake: impl core::future::Future<Output = T>,
) -> Option<T> {
    let Some((clock, deadline_ns)) = deadline else {
        return Some(wake.await);
    };
    match select2(wake, clock.sleep_until_ns(deadline_ns)).await {
        Either::Left(woken) => Some(woken),
        Either::Right(()) => None,
    }
}

/// The PTS-ordered muxer arm (the opt-in alternative to [`muxer_arm`], selected
/// by [`DynMultiInputElement::input_pts_ordered`]): buffer each input's
/// `DataFrame`s in an [`InputAggregator`] and release the globally-earliest-PTS
/// one only once every still-open input has a head queued or a `Gap` past it, so
/// `process(pad, ..)` sees frames in non-decreasing PTS across all pads, and of
/// frames with one PTS that of the pad the output follows last. The other pads'
/// timestamps are shifted onto that pad's timeline where their `Segment`s differ.
/// Every other packet keeps its place among its input's frames, except a `Flush`,
/// which drops them. The runner does the time-ordered interleave a multi-camera
/// grid / PTS-synchronized compositor would otherwise hand-roll. `Eos` (per-input
/// flush + aggregation) and `CapsChanged` (MX-1 / MX-2) are otherwise handled as in
/// [`muxer_arm`].
///
/// A video input with [`MOST_PICTURES_AHEAD`] packets queued is paused, like one the
/// element pauses with `may_read_input`. While one is paused the arm waits
/// `LONGEST_SILENCE_NS` for an [`input_is_sparse`](MultiInputElement::input_is_sparse)
/// input, and then releases frames without it.
///
/// The deadline tick works as in [`muxer_arm`] (busy check per iteration plus the
/// parked race, via [`ArmTick`]), except that it comes after the merged-`Eos`
/// exit and after the aggregator's release round: an arm on its way out ticks no
/// more, and a tick never jumps ahead of a frame already safe to emit in PTS
/// order.
///
/// Monomorphized over the element type like [`muxer_arm`].
pub(crate) async fn muxer_arm_pts<E: MultiInputElement>(
    mut mux: E,
    io: MuxerArmIo<'_>,
) -> Result<u64, G2gError> {
    let MuxerArmIo {
        parts:
            MuxerArmParts {
                mut pad_rxs,
                mut readable_inputs,
                input_qos,
                out_tx,
                mut input_count,
                mut current_output,
                mut beta,
                arm_rx,
                probe,
                control,
                properties,
                mut pad_adds,
            },
        ticker,
    } = io;
    let mut adapter = SenderSink::new(out_tx);
    adapter.set_push_wait_probe(probe.clone());
    // A downstream QoS report walks on past the muxer onto every input link
    // (M1242), so each producer sheds load.
    for slot in input_qos {
        adapter.relay_qos_to(slot, false);
    }
    let mut open = alloc::vec![true; input_count];
    // each item with its slot
    let mut agg: InputAggregator<(MergedItem, usize)> = InputAggregator::new(input_count);
    let mut timelines: Vec<InputTimeline> = Vec::new();
    timelines.resize_with(input_count, InputTimeline::new);
    let mut flushes = JointRestart::new(input_count);
    // Round-robin wake cursor, so a fast input does not bias the block path.
    let mut next = 0usize;
    let mut control_open = true;
    let mut tick = ArmTick::new(ticker, &mux as &dyn DynMultiInputElement);
    let mut silence_ends_ns: Option<u64> = None;
    beta.seed(&mux as &dyn DynMultiInputElement, &current_output);
    loop {
        // An input attached mid-run joins before the next release round, as in
        // `muxer_arm`; the aggregator grows a queue for it.
        let admitted = admit_queued_pads(
            &mut mux,
            pad_adds.as_ref(),
            &mut pad_rxs,
            &mut open,
            &mut current_output,
            &mut adapter,
        )
        .await?;
        input_count += admitted;
        for _ in 0..admitted {
            agg.add_input();
            flushes.add_input();
        }
        timelines.resize_with(input_count, InputTimeline::new);
        let followed_slot = MultiInputElement::output_follows_input(&mux)
            .and_then(|pad| pad_rxs.iter().position(|(slot_pad, _)| *slot_pad == pad));
        if flushes.is_settled() {
            flushes.reset();
        }
        // Release every frame now safe to emit, in global PTS order: the
        // aggregator yields the earliest only once every still-contributing input
        // has a head or a `Gap` past it, so no later input can still deliver
        // something earlier. What an input sent before its part of a seek is not merged
        // with what another sent after its own, so nothing leaves between the first
        // `Flush` and the last.
        while !flushes.is_waiting() {
            let followed = followed_slot.and_then(|slot| timelines[slot].releasing());
            let shift_ns = |slot: usize| timelines[slot].shift_onto(followed);
            let every_empty_input_quiet_until_ns = (0..input_count)
                .filter(|&slot| open[slot] && agg.queued(slot) == 0 && !timelines[slot].is_silent)
                .map(|slot| timelines[slot].quiet_until_ns + shift_ns(slot))
                .min()
                .unwrap_or(i128::MAX);
            let earliest = agg.take_earliest_or_due_by(
                |(item, slot)| {
                    let pts_ns = item.pts_ns().map(|pts_ns| pts_ns + shift_ns(*slot));
                    (pts_ns, Some(*slot) == followed_slot)
                },
                |(item, slot)| {
                    item.pts_ns().is_none_or(|pts_ns| {
                        pts_ns + shift_ns(*slot) < every_empty_input_quiet_until_ns
                    })
                },
            );
            let Some((slot, (item, _))) = earliest else {
                break;
            };
            let pad = pad_rxs[slot].0;
            let (mut frame, sent_ns) = match item {
                MergedItem::Frame(frame, sent_ns) => (frame, sent_ns),
                MergedItem::Segment {
                    segment,
                    opens_timeline,
                } => {
                    if opens_timeline {
                        timelines[slot].release_next();
                    }
                    mux.process(pad, PipelinePacket::Segment(segment), &mut adapter)
                        .await?;
                    continue;
                }
                MergedItem::Control(PipelinePacket::CapsChanged(new_caps)) => {
                    apply_pad_caps(
                        &mut mux,
                        &mut beta,
                        pad,
                        slot,
                        &new_caps,
                        &probe,
                        &mut current_output,
                        &mut adapter,
                    )
                    .await?;
                    continue;
                }
                MergedItem::Control(mut packet) => {
                    if let PipelinePacket::Gap { pts_ns, .. } = &mut packet {
                        *pts_ns = shifted_ns(*pts_ns, shift_ns(slot));
                    }
                    mux.process(pad, packet, &mut adapter).await?;
                    continue;
                }
            };
            let shift_ns = shift_ns(slot);
            let timing = &mut frame.timing;
            if let Some(pts_ns) = timing.pts() {
                timing.pts_ns = shifted_ns(pts_ns, shift_ns);
                let before_zero_ns = u64::try_from(-(i128::from(pts_ns) + shift_ns)).unwrap_or(0);
                if before_zero_ns > 0 && timing.duration_ns > 0 {
                    // over before the followed input's segment began, as a cue past the end of a loop is
                    if timing.duration_ns <= before_zero_ns {
                        continue;
                    }
                    timing.duration_ns -= before_zero_ns;
                }
            }
            if let Some(dts_ns) = timing.dts() {
                timing.dts_ns = shifted_ns(dts_ns, shift_ns);
            }
            // M694: released frames are all DataFrames; time each `process()` and
            // sample this pad's input fill.
            if let Some(p) = probe.as_deref() {
                p.record_fill(pad_rxs[slot].1.fill_percent());
            }
            // M882: sampled in release (PTS) order, so the animation follows the
            // ordered stream rather than pad arrival.
            // M1175: as in the transform arm.
            drain_properties(
                properties.as_ref(),
                &mut mux as &mut dyn DynMultiInputElement,
            );
            apply_control_at(
                control.as_ref(),
                &mut mux as &mut dyn DynMultiInputElement,
                frame.timing.pts_ns,
                &probe,
            )?;
            let stamp = FrameStamp::of(&frame);
            let t0 = ElementProbe::mark();
            mux.process(pad, PipelinePacket::DataFrame(frame), &mut adapter)
                .await?;
            if let Some(p) = probe.as_deref() {
                // the wait covers the input link and the aggregator queue
                let wait_ns = t0
                    .zip(sent_ns)
                    .map_or(0, |(enter, sent)| enter.saturating_sub(sent));
                p.record_frame_processed(stamp, wait_ns, t0);
            }
        }
        // Once every input has ended, the loop above has drained the aggregator
        // (ended+empty inputs drop out of the round); emit the single merged Eos.
        if !open.iter().any(|&o| o) {
            adapter.push(PipelinePacket::Eos).await?;
            return Ok(0);
        }
        // Deadline reached while frames keep arriving on one pad (the arm never
        // parks below).
        if let Some(t) = tick.as_mut() {
            t.fire_if_due(&mut mux, &mut adapter).await?;
        }
        // M839: a consumer's demand on the merged output, applied here too so a
        // busy muxer that never parks below still sees it.
        while let Some(directive) = arm_rx.try_recv() {
            apply_mux_directive(
                &mut mux as &mut dyn DynMultiInputElement,
                &mut beta,
                directive,
                &current_output,
            )
            .await?;
        }
        // the merge waits for an input with nothing queued, so that one is always read
        let readable = readable_inputs.select(&open, tick.is_some(), |slot| {
            let is_full = agg.queued(slot) >= MOST_PICTURES_AHEAD && beta.carries_video(slot);
            // `JointRestart` takes more frames than the limit to settle a lone `Flush`
            agg.queued(slot) == 0
                || flushes.is_waiting()
                || (!is_full && mux.may_read_input(pad_rxs[slot].0))
        });
        let one_is_paused = (0..input_count).any(|slot| open[slot] && !readable[slot]);
        let waits_for_sparse = |timelines: &[InputTimeline], slot: usize| {
            open[slot]
                && agg.queued(slot) == 0
                && !timelines[slot].is_silent
                && mux.input_is_sparse(pad_rxs[slot].0)
        };
        let is_held_up =
            one_is_paused && (0..input_count).any(|slot| waits_for_sparse(&timelines, slot));
        let silence = ticker.filter(|_| is_held_up).map(|clock| {
            let end_ns = clock.now_ns().saturating_add(LONGEST_SILENCE_NS);
            (clock, *silence_ends_ns.get_or_insert(end_ns))
        });
        if silence.is_none() {
            silence_ends_ns = None;
        }
        if silence.is_some_and(|(clock, end_ns)| clock.now_ns() >= end_ns) {
            for slot in 0..input_count {
                timelines[slot].is_silent |= waits_for_sparse(&timelines, slot);
            }
            silence_ends_ns = None;
            continue;
        }
        // A packet already waiting is taken without building the park below.
        let (slot, maybe) = if let Some((slot, packet)) = muxer_try_recv(&pad_rxs, readable, next) {
            (slot, Some(packet))
        } else {
            // Make progress: block for the next packet from any still-open input,
            // racing the β control channel (M839) so a consumer's demand on the
            // merged output reaches this arm while it waits, and the tick deadline so
            // a quiet fan-in still gets its tick.
            let park = muxer_park(
                control_open.then_some(&arm_rx),
                &pad_rxs,
                readable,
                next,
                pad_adds.as_ref(),
            );
            let park = unless_past(silence, park);
            let parked = park_or_tick(park, tick.as_mut(), &mut mux, &mut adapter).await?;
            let Some(parked) = parked.flatten() else {
                continue;
            };
            let woken = settle_wake(
                parked,
                &mut mux,
                &mut beta,
                &mut control_open,
                &mut pad_adds,
                &mut pad_rxs,
                &mut open,
                &mut current_output,
                &mut adapter,
            )
            .await?;
            match woken {
                WokenMuxer::Pad(slot, maybe) => (slot, maybe),
                WokenMuxer::Admitted => {
                    input_count += 1;
                    agg.add_input();
                    flushes.add_input();
                    continue;
                }
                WokenMuxer::Settled => continue,
            }
        };
        next = (slot + 1) % input_count;
        let pad = pad_rxs[slot].0;
        // A closed channel with no `Eos` is an upstream end (as in `muxer_arm`).
        let packet = maybe.unwrap_or(PipelinePacket::Eos);
        if let Some(probe) = &probe {
            log_received(probe.log_name(), &packet);
        }
        match packet {
            PipelinePacket::DataFrame(frame) => {
                let sent_ns = pad_rxs[slot].1.pop_sent_ns();
                if let (Some(p), Some(sent)) = (probe.as_deref(), sent_ns) {
                    p.record_transit(crate::metrics::monotonic_ns().saturating_sub(sent));
                }
                flushes.note_frame(slot);
                agg.push(slot, (MergedItem::Frame(frame, sent_ns), slot));
            }
            // released in its place, after the frames that came before it
            PipelinePacket::Segment(segment) => {
                let opens_timeline = timelines[slot].arrive(segment);
                let item = MergedItem::Segment {
                    segment,
                    opens_timeline,
                };
                agg.push(slot, (item, slot));
            }
            PipelinePacket::Flush => {
                while let Some((item, _)) = agg.take_round_latest(slot) {
                    match item {
                        // caps and tags stand after a flush
                        MergedItem::Control(PipelinePacket::CapsChanged(new_caps)) => {
                            apply_pad_caps(
                                &mut mux,
                                &mut beta,
                                pad,
                                slot,
                                &new_caps,
                                &probe,
                                &mut current_output,
                                &mut adapter,
                            )
                            .await?;
                        }
                        MergedItem::Control(tags @ PipelinePacket::Tags { .. }) => {
                            mux.process(pad, tags, &mut adapter).await?;
                        }
                        _ => {}
                    }
                }
                timelines[slot] = InputTimeline::new();
                flushes.note_restart(slot);
                mux.process(pad, PipelinePacket::Flush, &mut adapter)
                    .await?;
            }
            // Every other packet reaches the element, as on the single-input path and
            // in `muxer_arm`, in its place among the frames of its input.
            packet => {
                match &packet {
                    PipelinePacket::Eos => {
                        open[slot] = false;
                        agg.mark_ended(slot);
                        flushes.note_end(slot);
                    }
                    PipelinePacket::Gap {
                        pts_ns,
                        duration_ns,
                    } => {
                        timelines[slot].note_gap(*pts_ns, *duration_ns);
                        flushes.note_frame(slot);
                    }
                    _ => {}
                }
                agg.push(slot, (MergedItem::Control(packet), slot));
            }
        }
    }
}

/// Owning-ticker shim for the thread-per-arm runner: both fan-in arms take
/// their ticker as a borrow, but a builder closure that crosses onto a worker
/// thread must own everything it carries. This future owns the shared clock for its
/// whole life and lends it to the arm it drives, so the arms' signatures stay as
/// the cooperative runner needs them. [`MultiInputElement::input_pts_ordered`]
/// picks the arm, the same choice `drive_muxer_arm` makes on the cooperative path.
#[cfg(all(feature = "std", feature = "multi-thread"))]
pub(crate) async fn muxer_arm_owned_tick<E: MultiInputElement>(
    mux: E,
    io: MuxerArmOwnedTickIo,
) -> Result<u64, G2gError> {
    let MuxerArmOwnedTickIo { parts, ticker } = io;
    let tick: Option<&dyn DynAsyncClock> = ticker.as_deref().map(|c| c as &dyn DynAsyncClock);
    let io = MuxerArmIo {
        parts,
        ticker: tick,
    };
    if MultiInputElement::input_pts_ordered(&mux) {
        muxer_arm_pts(mux, io).await
    } else {
        muxer_arm(mux, io).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameTiming;

    fn system_frame(bytes: &[u8], seq: u64) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            bytes.to_vec(),
            FrameTiming {
                pts_ns: 7,
                ..FrameTiming::default()
            },
            seq,
        ))
    }

    #[test]
    fn buffering_bucket_bands_fill_into_quartiles() {
        // Empty, quarter steps, and full map to distinct bands; values within a
        // band collapse so the sink posts only on a level transition.
        assert_eq!(buffering_bucket(0), 0);
        assert_eq!(buffering_bucket(24), 0);
        assert_eq!(buffering_bucket(25), 1);
        assert_eq!(buffering_bucket(50), 2);
        assert_eq!(buffering_bucket(75), 3);
        assert_eq!(buffering_bucket(100), 4);
    }

    #[test]
    fn clones_system_frame_bytes_and_timing() {
        let original = system_frame(&[1, 2, 3, 4], 9);
        let cloned = original.share();
        let (PipelinePacket::DataFrame(a), PipelinePacket::DataFrame(b)) = (&original, &cloned)
        else {
            panic!("expected data frames");
        };
        let Some(sa) = a.domain.as_system_slice() else {
            panic!()
        };
        let Some(sb) = b.domain.as_system_slice() else {
            panic!()
        };
        assert_eq!(sa, sb, "bytes copied");
        assert_ne!(sb.as_ptr(), sa.as_ptr(), "distinct allocation");
        assert_eq!(b.timing, a.timing);
        assert_eq!(b.sequence, 9);
    }

    #[test]
    fn clones_control_packets() {
        assert!(matches!(PipelinePacket::Eos.share(), PipelinePacket::Eos));
        assert!(matches!(
            PipelinePacket::Flush.share(),
            PipelinePacket::Flush
        ));
    }

    #[cfg(feature = "metadata")]
    #[test]
    fn tee_clone_carries_analytics_meta() {
        use crate::meta::{AnalyticsMeta, BBox, ObjectDetection};
        // A detector attaches analytics; the tee clone must carry it onto the
        // sibling (video) branch so a downstream overlay can read it.
        let PipelinePacket::DataFrame(mut original) = system_frame(&[0, 0, 0, 0], 1) else {
            panic!("data frame");
        };
        let mut a = AnalyticsMeta::new();
        a.add_detection(ObjectDetection {
            bbox: BBox {
                x: 0.1,
                y: 0.1,
                w: 0.2,
                h: 0.2,
            },
            label: 5,
            confidence: 0.9,
        });
        original.meta.attach(a);

        let cloned = PipelinePacket::DataFrame(original).share();
        let PipelinePacket::DataFrame(b) = cloned else {
            panic!("data frame")
        };
        let meta = b
            .meta
            .get::<AnalyticsMeta>()
            .expect("meta carried to tee branch");
        assert_eq!(meta.detections().count(), 1);
        assert_eq!(meta.detections().next().unwrap().label, 5);
    }
}
