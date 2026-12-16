// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Seek request channel and segment-done back-channel.
//!
//! A cloneable handle carrying a pending [`Seek`] from the application to a
//! seek-aware source. The app calls [`SeekController::seek`] and gets a
//! [`SeekTicket`] that resolves to the seek's [`SeekOutcome`]; the source's run
//! loop calls [`SeekController::take_seek`] between frames, which answers the
//! ticket, and on a flushing seek emits `Flush`, repositions, emits the post-flush
//! [`Segment`](crate::segment::Segment), and resumes from the new position.
//!
//! Seeks travel upstream to the source in GStreamer; here the app holds the
//! controller and a clone lives in the source, so a seek reaches the producer
//! without a back-reference. The latest request wins: an app scrubbing fast
//! only needs the final target, so a new `seek` replaces any prior unhandled
//! one. A producing source polls between frames; a source parked at the end of
//! the stream waits in [`wait_event`](SeekController::wait_event), which a
//! `seek` wakes.
//!
//! ## Segment seeks
//!
//! A [`SeekFlags::SEGMENT`](crate::segment::SeekFlags::SEGMENT) seek asks the
//! source to play `[start, stop]` and, on reaching `stop`, report
//! **segment-done** instead of running to `Eos`, so the app can loop seamlessly
//! with a non-flushing accumulating seek (gapless, see
//! [`Segment::accumulate_seek`](crate::segment::Segment::accumulate_seek)). g2g
//! has no `PipelinePacket` for this (the GStreamer `SEGMENT_DONE` event/message);
//! it would force a new control packet through every element's exhaustive match.
//! Instead the controller carries it back on the same app<->source channel that
//! already exists: the source calls [`notify_segment_done`](Self::notify_segment_done)
//! at `stop`, the app observes [`segment_done_count`](Self::segment_done_count) /
//! [`take_segment_done`](Self::take_segment_done) and either re-arms a loop seek
//! or calls [`shutdown`](Self::shutdown) to end the loop. An app that attached a
//! bus ([`set_bus`](Self::set_bus)) also gets each completion as
//! [`BusMessage::SegmentDone`] at the same moment. A segment-looping
//! source that is idle between loops waits in `wait_event` and checks
//! [`is_shutdown`](Self::is_shutdown) so it can emit `Eos` and terminate.

use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use alloc::sync::Arc;

use spin::Mutex;

use alloc::vec::Vec;

use crate::bus::{BusHandle, BusMessage};
#[cfg(feature = "std")]
use crate::element::DynAsyncElement;
use crate::error::G2gError;
#[cfg(feature = "std")]
use crate::graph::{Graph, NodeId};
use crate::log::{ClockTime, Target, RUNTIME_CATEGORY};
#[cfg(feature = "std")]
use crate::runtime::{DynSourceLoop, GraphNode, GraphNodeRef};
use crate::segment::{Seek, SeekType};
use crate::{OutputSink, PipelinePacket};

/// Source -> app segment-done state. `count` is monotonic so the app can detect
/// a *new* completion (e.g. spin until it advances); `fresh` is the take-once
/// flag for [`take_segment_done`](SeekController::take_segment_done).
#[derive(Debug, Default, Clone, Copy)]
struct SegmentDone {
    /// Number of `SEGMENT` segments the source has completed (monotonic).
    count: u64,
    /// Stream-time position (ns) where the most recent segment ended.
    position_ns: u64,
    /// Set by `notify_segment_done`, cleared by `take_segment_done`.
    fresh: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekOutcome {
    Served,
    Refused(SeekRefusal),
    // a later seek replaced it before the element took it
    Superseded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeekRefusal {
    NonFlushing,
    // the live window a seek can reach, in stream time
    OutsideLiveWindow { start_ns: u64, stop_ns: u64 },
    NoLiveWindow,
    // an edge counted back from the end, on a stream whose duration the element does not know
    UnknownDuration,
    // the pipeline the seek was handed to holds no element that can seek
    NothingSeekable,
}

impl core::fmt::Display for SeekRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFlushing => write!(f, "the element serves only flushing seeks"),
            Self::OutsideLiveWindow { start_ns, stop_ns } => write!(
                f,
                "the target is outside the live window {} to {}",
                ClockTime(*start_ns),
                ClockTime(*stop_ns)
            ),
            Self::NoLiveWindow => write!(f, "the live stream lists no window to seek in"),
            Self::UnknownDuration => write!(
                f,
                "the element knows no duration to count an end-relative edge from"
            ),
            Self::NothingSeekable => write!(f, "the pipeline holds nothing that can seek"),
        }
    }
}

// the element that serves only flushing seeks passes this to `take_seek`
pub fn flushing_only(seek: Seek) -> Result<Seek, SeekRefusal> {
    if seek.is_flush() {
        Ok(seek)
    } else {
        Err(SeekRefusal::NonFlushing)
    }
}

#[derive(Debug, Default)]
struct TicketSlot {
    outcome: Mutex<Option<SeekOutcome>>,
    wakers: Mutex<Vec<Waker>>,
}

#[derive(Debug, Clone, Default)]
pub struct SeekTicket {
    slot: Arc<TicketSlot>,
}

impl SeekTicket {
    pub fn outcome(&self) -> Option<SeekOutcome> {
        *self.slot.outcome.lock()
    }

    pub fn wait(&self) -> WaitOutcome<'_> {
        WaitOutcome { ticket: self }
    }

    fn answer(&self, outcome: SeekOutcome) {
        *self.slot.outcome.lock() = Some(outcome);
        let wakers = core::mem::take(&mut *self.slot.wakers.lock());
        for waker in wakers {
            waker.wake();
        }
    }
}

#[derive(Debug)]
#[must_use]
pub struct PendingSeekAnswer {
    controller: SeekController,
    ticket: Option<SeekTicket>,
    flush: bool,
    id: u32,
}

impl PendingSeekAnswer {
    // the application's seek this answers, the same on every element the seek reached
    pub fn id(&self) -> u32 {
        self.id
    }

    pub fn answer(mut self, outcome: SeekOutcome) {
        let mut counts = self.controller.inner.seek_counts.lock();
        if self.flush {
            counts.flushing_seeks_in_flight -= 1;
        }
        if outcome == SeekOutcome::Served {
            counts.seeks_taken += 1;
            counts.flushing_seeks_taken += u64::from(self.flush);
        }
        drop(counts);
        if let Some(ticket) = self.ticket.take() {
            ticket.answer(outcome);
        }
    }
}

impl Drop for PendingSeekAnswer {
    fn drop(&mut self) {
        if self.ticket.is_some() && self.flush {
            self.controller
                .inner
                .seek_counts
                .lock()
                .flushing_seeks_in_flight -= 1;
        }
    }
}

#[derive(Debug)]
pub struct WaitOutcome<'a> {
    ticket: &'a SeekTicket,
}

impl Future for WaitOutcome<'_> {
    type Output = SeekOutcome;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<SeekOutcome> {
        if let Some(outcome) = self.ticket.outcome() {
            return Poll::Ready(outcome);
        }
        // registered before the second check, so an answer between the two still wakes this
        {
            let mut wakers = self.ticket.slot.wakers.lock();
            if !wakers.iter().any(|waker| waker.will_wake(cx.waker())) {
                wakers.push(cx.waker().clone());
            }
        }
        match self.ticket.outcome() {
            Some(outcome) => Poll::Ready(outcome),
            None => Poll::Pending,
        }
    }
}

#[derive(Debug)]
struct PendingSeek {
    seek: Seek,
    ticket: SeekTicket,
    id: u32,
}

#[derive(Debug, Default)]
struct SeekInner {
    pending: Mutex<Option<PendingSeek>>,
    next_seek_id: AtomicU32,
    // the last seek another process relayed here, which arrives once per socket to that process
    last_relayed: Mutex<Option<(u32, SeekTicket)>>,
    /// Segment-done back-channel (source -> app), the `SEGMENT_DONE` analog.
    segment_done: Mutex<SegmentDone>,
    /// App -> source stop request: ends a segment-looping source idling between
    /// loop seeks. Latches once set (a run is torn down, not resumed).
    shutdown: AtomicBool,
    /// Total length of the stream the seek positions address, once the source
    /// knows it. Latest-set wins.
    stream_len: Mutex<Option<u64>>,
    /// Pipeline bus, when the app attached one, so a segment-done also reaches
    /// it as [`BusMessage::SegmentDone`]. `None` leaves the back-channel the
    /// only route.
    bus: Mutex<Option<BusHandle>>,
    /// Waker a source parked in [`SeekController::wait_event`] registered, woken
    /// by `seek` / `shutdown` so an idle segment-looping source resumes without
    /// busy-polling. `None` when no source is parked.
    waker: Mutex<Option<Waker>>,
    seek_counts: Mutex<SeekCounts>,
    takes_seeks_after_end: AtomicBool,
    // the byte source a demuxer repositions, it stops and seeks after the end with this controller
    upstream: Mutex<Option<SeekController>>,
    // tag bytes the elements between a demuxer and its byte source dropped from the head of the stream
    relayed_leading_bytes: AtomicU64,
    // the controllers of the pipeline's other seekable elements, each sent every seek made on this one
    followers: Vec<SeekController>,
    run_held_open: AtomicBool,
    run_end_waker: Mutex<Option<Waker>>,
}

#[derive(Debug, Default, Clone, Copy)]
struct SeekCounts {
    seeks_taken: u64,
    flushing_seeks_taken: u64,
    // taken with `take_seek_deferred` and not yet answered
    flushing_seeks_in_flight: u64,
    // the flushing seek count at which every sink took the end of the stream
    stream_ended_at: Option<u64>,
}

/// Cloneable seek channel. Every clone shares one pending-seek slot, one
/// segment-done back-channel, and one shutdown flag.
#[derive(Debug, Clone, Default)]
pub struct SeekController {
    inner: Arc<SeekInner>,
}

impl SeekController {
    /// A controller with no pending seek.
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(feature = "std")]
    fn with_followers(count: usize) -> Self {
        Self {
            inner: Arc::new(SeekInner {
                followers: (0..count).map(|_| Self::new()).collect(),
                ..SeekInner::default()
            }),
        }
    }

    /// Application side: request a seek. Replaces any prior unhandled request
    /// (latest-wins), whose ticket resolves to [`SeekOutcome::Superseded`].
    pub fn seek(&self, seek: Seek) -> SeekTicket {
        let id = self.inner.next_seek_id.fetch_add(1, Ordering::SeqCst);
        self.seek_with_id(id, seek)
    }

    fn seek_with_id(&self, id: u32, seek: Seek) -> SeekTicket {
        let ticket = SeekTicket::default();
        let replaced = self.inner.pending.lock().replace(PendingSeek {
            seek,
            ticket: ticket.clone(),
            id,
        });
        if let Some(replaced) = replaced {
            replaced.ticket.answer(SeekOutcome::Superseded);
        }
        self.wake();
        for follower in &self.inner.followers {
            follower.seek_with_id(id, seek);
        }
        ticket
    }

    // a copy of the last relayed seek, `id` included, shares its ticket instead of seeking again
    pub fn seek_relayed(&self, id: u32, seek: Seek) -> SeekTicket {
        let mut last_relayed = self.inner.last_relayed.lock();
        if let Some((_, ticket)) = last_relayed.as_ref().filter(|(last, _)| *last == id) {
            return ticket.clone();
        }
        let ticket = self.seek(seek);
        *last_relayed = Some((id, ticket.clone()));
        ticket
    }

    // `accept` returns the seek to apply or why the element cannot serve it, a refused seek leaves playback running
    pub fn take_seek(
        &self,
        accept: impl FnOnce(Seek) -> Result<Seek, SeekRefusal>,
    ) -> Option<Seek> {
        let mut pending = self.inner.pending.lock();
        let PendingSeek { seek, ticket, .. } = pending.take()?;
        let seek = self.past_relayed_leading_bytes(seek);
        let accepted = accept(seek);
        if let Ok(seek) = &accepted {
            // `flushing_seeks_requested` reads the pending slot and the counts together under this lock
            let mut counts = self.inner.seek_counts.lock();
            counts.seeks_taken += 1;
            if seek.is_flush() {
                counts.flushing_seeks_taken += 1;
            }
        }
        drop(pending);
        match accepted {
            Ok(seek) => {
                ticket.answer(SeekOutcome::Served);
                Some(seek)
            }
            Err(refusal) => {
                crate::g2g_error!(
                    Target::category(RUNTIME_CATEGORY),
                    "refused the seek to {}: {refusal}",
                    ClockTime(seek.start)
                );
                ticket.answer(SeekOutcome::Refused(refusal));
                None
            }
        }
    }

    // for an element that hands the seek on and learns later whether it was served
    pub fn take_seek_deferred(&self) -> Option<(Seek, PendingSeekAnswer)> {
        let mut pending = self.inner.pending.lock();
        let PendingSeek { seek, ticket, id } = pending.take()?;
        let seek = self.past_relayed_leading_bytes(seek);
        if seek.is_flush() {
            self.inner.seek_counts.lock().flushing_seeks_in_flight += 1;
        }
        drop(pending);
        let answer = PendingSeekAnswer {
            controller: self.clone(),
            ticket: Some(ticket),
            flush: seek.is_flush(),
            id,
        };
        Some((seek, answer))
    }

    // the requester addresses the stream behind the dropped head, the byte source addresses the whole file
    fn past_relayed_leading_bytes(&self, seek: Seek) -> Seek {
        let dropped = self.inner.relayed_leading_bytes.load(Ordering::SeqCst);
        let shift = |seek_type: SeekType, position: u64| match seek_type {
            SeekType::Set => position.saturating_add(dropped),
            SeekType::None | SeekType::End => position,
        };
        Seek {
            start: shift(seek.start_type, seek.start),
            stop: shift(seek.stop_type, seek.stop),
            ..seek
        }
    }

    // an element between a demuxer and its byte source dropped `count` bytes from the head of the stream
    pub fn relay_dropped_leading_bytes(&self, count: u64) {
        self.inner
            .relayed_leading_bytes
            .fetch_add(count, Ordering::SeqCst);
    }

    /// Whether a seek is currently pending (not yet taken).
    pub fn has_pending(&self) -> bool {
        self.inner.pending.lock().is_some()
    }

    /// Source side: publish the total length of the stream, in the same unit as
    /// the seek positions on this controller (bytes for a demuxer-to-byte-source
    /// controller), when the source knows it (e.g. the file size). Latest-set
    /// wins.
    pub fn set_stream_len(&self, len: u64) {
        *self.inner.stream_len.lock() = Some(len);
    }

    /// Consumer side: the total stream length the source published, or `None`
    /// when it has not (or cannot). A seeking consumer bounds a guessed offset
    /// with it so a guess cannot land past the end.
    pub fn stream_len(&self) -> Option<u64> {
        let dropped = self.inner.relayed_leading_bytes.load(Ordering::SeqCst);
        self.inner
            .stream_len
            .lock()
            .map(|len| len.saturating_sub(dropped))
    }

    /// Application side: attach the pipeline bus, so every segment-done is also
    /// posted as [`BusMessage::SegmentDone`]. The app that owns both the
    /// controller and the bus wires them together; the back-channel works the
    /// same either way.
    pub fn set_bus(&self, bus: BusHandle) {
        *self.inner.bus.lock() = Some(bus);
    }

    /// Source side: report that a `SEGMENT` segment finished at stream-time
    /// `position_ns` (the `SEGMENT_DONE` signal). Bumps the completion count,
    /// arms [`take_segment_done`](Self::take_segment_done), and posts
    /// [`BusMessage::SegmentDone`] when a bus is attached.
    pub fn notify_segment_done(&self, position_ns: u64) {
        {
            let mut d = self.inner.segment_done.lock();
            d.count = d.count.saturating_add(1);
            d.position_ns = position_ns;
            d.fresh = true;
        }
        if let Some(bus) = self.inner.bus.lock().as_ref() {
            bus.try_post(BusMessage::SegmentDone { position_ns });
        }
    }

    /// Application side: take the stream-time position of the most recent
    /// segment-done, or `None` if none is unconsumed since the last take. The
    /// app reacts by re-arming a (typically non-flushing) loop seek.
    pub fn take_segment_done(&self) -> Option<u64> {
        let mut d = self.inner.segment_done.lock();
        if d.fresh {
            d.fresh = false;
            Some(d.position_ns)
        } else {
            None
        }
    }

    /// Application side: total `SEGMENT` segments the source has completed
    /// (monotonic). Lets the app wait for the next completion without consuming
    /// the take-once slot.
    pub fn segment_done_count(&self) -> u64 {
        self.inner.segment_done.lock().count
    }

    /// Application side: ask a segment-looping source to stop and emit `Eos`.
    /// Latching: a torn-down run is not resumed.
    pub fn shutdown(&self) {
        self.inner.shutdown.store(true, Ordering::SeqCst);
        self.wake();
        if let Some(upstream) = self.upstream() {
            upstream.shutdown();
        }
        for follower in &self.inner.followers {
            follower.shutdown();
        }
    }

    /// Source side: whether the app has requested shutdown.
    pub fn is_shutdown(&self) -> bool {
        self.inner.shutdown.load(Ordering::SeqCst)
    }

    /// Source side: park until a seek is pending or shutdown is requested, then
    /// resolve. The wakeful idle for a segment-looping source between loops (the
    /// poll-free analog of pausing the source task): `seek` / `shutdown` wake the
    /// registered waker. The caller re-checks `take_seek` / `is_shutdown`
    /// after it resolves (a spurious early resolve is harmless, just a re-poll).
    pub fn wait_event(&self) -> WaitEvent<'_> {
        WaitEvent { ctl: self }
    }

    // true once a seek is pending, false when the app shut the run down first
    pub async fn wait_for_seek(&self) -> bool {
        while !self.has_pending() {
            if self.is_shutdown() {
                return false;
            }
            self.wait_event().await;
        }
        true
    }

    // a source that holds this controller then parks after its Eos instead of returning
    pub fn takes_seeks_after_end(&self) -> bool {
        self.inner.takes_seeks_after_end.load(Ordering::SeqCst)
    }

    #[cfg(feature = "std")]
    pub fn enable_seeks_after_end(&self) {
        self.inner
            .takes_seeks_after_end
            .store(true, Ordering::SeqCst);
        if let Some(upstream) = self.upstream() {
            upstream.enable_seeks_after_end();
        }
        for follower in &self.inner.followers {
            follower.enable_seeks_after_end();
        }
    }

    // the run stays up after every sink took the end of the stream, until let_run_end
    pub fn keep_run_open(&self) {
        self.inner.run_held_open.store(true, Ordering::SeqCst);
    }

    pub fn let_run_end(&self) {
        self.inner.run_held_open.store(false, Ordering::SeqCst);
        self.wake_run_end();
    }

    #[cfg(feature = "std")]
    pub(crate) fn run_held_open(&self) -> bool {
        self.inner.run_held_open.load(Ordering::SeqCst)
    }

    // every sink took the end of the stream of the latest flushing seek, and no seek is pending
    pub fn stream_ended(&self) -> bool {
        let counts = *self.inner.seek_counts.lock();
        counts.stream_ended_at == Some(counts.flushing_seeks_taken) && !self.has_pending()
    }

    #[cfg(feature = "std")]
    pub(crate) fn seeks_taken(&self) -> u64 {
        self.inner.seek_counts.lock().seeks_taken
    }

    #[cfg(feature = "std")]
    pub(crate) fn flushing_seeks_taken(&self) -> u64 {
        self.inner.seek_counts.lock().flushing_seeks_taken
    }

    // the flushing seeks taken, plus one still pending, each answered by a Flush from the source
    #[cfg(feature = "std")]
    pub(crate) fn flushing_seeks_requested(&self) -> u64 {
        let pending = self.inner.pending.lock();
        let pending_flush = pending
            .as_ref()
            .is_some_and(|pending| pending.seek.is_flush());
        let counts = *self.inner.seek_counts.lock();
        counts.flushing_seeks_taken + counts.flushing_seeks_in_flight + u64::from(pending_flush)
    }

    // this controller and its followers, in the order of `SeekTargets::all`
    #[cfg(feature = "std")]
    pub(crate) fn target_controllers(&self) -> impl Iterator<Item = &SeekController> {
        core::iter::once(self).chain(self.inner.followers.iter())
    }

    #[cfg(feature = "std")]
    pub(crate) fn mark_stream_ended(&self, flushing_seeks_taken: u64) {
        self.inner.seek_counts.lock().stream_ended_at = Some(flushing_seeks_taken);
    }

    #[cfg(feature = "std")]
    pub(crate) fn register_run_end_waker(&self, waker: &Waker) {
        *self.inner.run_end_waker.lock() = Some(waker.clone());
    }

    pub(crate) fn wake_run_end(&self) {
        if let Some(waker) = self.inner.run_end_waker.lock().take() {
            waker.wake();
        }
    }

    pub(crate) fn upstream(&self) -> Option<SeekController> {
        self.inner.upstream.lock().clone()
    }

    /// Resolve any parked [`wait_event`](Self::wait_event).
    fn wake(&self) {
        if let Some(w) = self.inner.waker.lock().take() {
            w.wake();
        }
    }

    /// Whether a seek is pending or shutdown is set (the `wait_event` ready
    /// condition).
    fn has_event(&self) -> bool {
        self.has_pending() || self.is_shutdown()
    }
}

/// Future returned by [`SeekController::wait_event`]. Resolves when a seek is
/// pending or shutdown is requested.
#[derive(Debug)]
pub struct WaitEvent<'a> {
    ctl: &'a SeekController,
}

impl Future for WaitEvent<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.ctl.has_event() {
            return Poll::Ready(());
        }
        // Register before the final check so a `seek` / `shutdown` that lands in
        // the gap still wakes us (it either sees the waker, or we see its state).
        *self.ctl.inner.waker.lock() = Some(cx.waker().clone());
        if self.ctl.has_event() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

// true when a seek arrived after the Eos, the source then serves it and carries on
pub async fn eos_then_wait_for_seek(
    controller: Option<&SeekController>,
    out: &mut dyn OutputSink,
) -> Result<bool, G2gError> {
    out.push(PipelinePacket::Eos).await?;
    match controller.filter(|controller| controller.takes_seeks_after_end()) {
        Some(controller) => Ok(controller.wait_for_seek().await),
        None => Ok(false),
    }
}

// gst's `GstFormat` names for the two units a seek position comes in
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekFormat {
    Time,
    Bytes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElementSeekRoute {
    // from the whole stream it holds, so its upstream never repositions
    Buffered,
    // by byte-seeking the source that feeds it
    UpstreamBytes,
    // passes a byte stream through with bytes dropped from its head, so a demuxer behind it byte-seeks the source in front of it
    ByteRelay,
}

#[cfg(feature = "std")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttachSeekError {
    NothingSeekable,
}

#[cfg(feature = "std")]
impl core::fmt::Display for AttachSeekError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NothingSeekable => write!(
                f,
                "nothing in the pipeline can seek: a seek needs an MP4 file source \
                 (uridecodebin uri=file://...mp4), qtdemux, or a demuxer fed by a filesrc or httpsrc directly or through id3demux"
            ),
        }
    }
}

#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub(crate) enum SeekableNode {
    TimeSource(NodeId),
    BufferedElement(NodeId),
    Demuxer {
        demuxer: NodeId,
        byte_source: NodeId,
    },
}

#[cfg(feature = "std")]
impl SeekableNode {
    pub(crate) fn time_node(self) -> NodeId {
        match self {
            Self::TimeSource(node) | Self::BufferedElement(node) => node,
            Self::Demuxer { demuxer, .. } => demuxer,
        }
    }
}

#[cfg(feature = "std")]
pub(crate) fn upstream_node<N>(graph: &Graph<N>, node: NodeId) -> Option<NodeId> {
    Some(
        graph
            .edges()
            .iter()
            .find(|edge| edge.dst.node == node)?
            .src
            .node,
    )
}

#[cfg(feature = "std")]
fn element_seek_route(graph: &Graph<GraphNodeRef<'_>>, node: NodeId) -> Option<ElementSeekRoute> {
    match graph.element(node)? {
        GraphNodeRef::Element(element) => element.seek_route(),
        GraphNodeRef::Demux(demux) => demux.seek_route(),
        _ => None,
    }
}

#[cfg(feature = "std")]
fn seekable_node(graph: &Graph<GraphNodeRef<'_>>, node: NodeId) -> Option<SeekableNode> {
    if let GraphNodeRef::Source(source) = graph.element(node)? {
        return (source.seek_format() == Some(SeekFormat::Time))
            .then_some(SeekableNode::TimeSource(node));
    }
    match element_seek_route(graph, node)? {
        ElementSeekRoute::Buffered => Some(SeekableNode::BufferedElement(node)),
        ElementSeekRoute::UpstreamBytes => {
            let mut byte_source = upstream_node(graph, node)?;
            while element_seek_route(graph, byte_source) == Some(ElementSeekRoute::ByteRelay) {
                byte_source = upstream_node(graph, byte_source)?;
            }
            match graph.element(byte_source)? {
                GraphNodeRef::Source(source) if source.seek_format() == Some(SeekFormat::Bytes) => {
                    Some(SeekableNode::Demuxer {
                        demuxer: node,
                        byte_source,
                    })
                }
                _ => None,
            }
        }
        ElementSeekRoute::ByteRelay => None,
    }
}

#[cfg(feature = "std")]
fn source_mut(graph: &mut Graph<GraphNode>, node: NodeId) -> &mut (dyn DynSourceLoop + 'static) {
    match graph.element_mut(node) {
        Some(GraphNodeRef::Source(source)) => source.as_mut(),
        _ => unreachable!("seekable_node found a source here"),
    }
}

#[cfg(feature = "std")]
fn element_mut(graph: &mut Graph<GraphNode>, node: NodeId) -> &mut (dyn DynAsyncElement + 'static) {
    match graph.element_mut(node) {
        Some(GraphNodeRef::Element(element)) => element.as_mut(),
        _ => unreachable!("seekable_node found an element here"),
    }
}

#[cfg(feature = "std")]
pub fn attach_seek(
    graph: &mut Graph<GraphNode>,
    first_seek: Seek,
) -> Result<(SeekController, SeekTicket), AttachSeekError> {
    let targets = seek_targets(graph)?;
    let app = SeekController::with_followers(targets.followers.len());
    // queued before the elements get their controllers, so it lands before the first frame
    let ticket = app.seek(first_seek);
    give_controllers(graph, &targets, &app);
    Ok((app, ticket))
}

// the application seeks through the controller once the run is under way
#[cfg(feature = "std")]
pub fn attach_seek_controller(
    graph: &mut Graph<GraphNode>,
) -> Result<SeekController, AttachSeekError> {
    let targets = seek_targets(graph)?;
    let app = SeekController::with_followers(targets.followers.len());
    give_controllers(graph, &targets, &app);
    Ok(app)
}

// every element a pipeline seek repositions, as gst sends it to every source
#[cfg(feature = "std")]
#[derive(Debug)]
pub(crate) struct SeekTargets {
    // answers the app's seek ticket, the followers take the same seek on their own controllers
    pub(crate) leader: SeekableNode,
    pub(crate) followers: Vec<SeekableNode>,
}

#[cfg(feature = "std")]
impl SeekTargets {
    pub(crate) fn all(&self) -> impl Iterator<Item = SeekableNode> + '_ {
        core::iter::once(self.leader).chain(self.followers.iter().copied())
    }
}

#[cfg(feature = "std")]
pub(crate) fn seek_targets(
    graph: &Graph<GraphNodeRef<'_>>,
) -> Result<SeekTargets, AttachSeekError> {
    // a buffering element holds the whole stream, so the time source feeding it never repositions
    let feeds_buffered = |source: NodeId| {
        graph.edges().iter().any(|edge| {
            edge.src.node == source
                && matches!(
                    seekable_node(graph, edge.dst.node),
                    Some(SeekableNode::BufferedElement(_))
                )
        })
    };
    let mut seekable = (0..graph.node_count())
        .filter_map(|index| seekable_node(graph, NodeId(index as u32)))
        .filter(
            |node| !matches!(*node, SeekableNode::TimeSource(source) if feeds_buffered(source)),
        );
    let leader = seekable.next().ok_or(AttachSeekError::NothingSeekable)?;
    Ok(SeekTargets {
        leader,
        followers: seekable.collect(),
    })
}

#[cfg(feature = "std")]
fn give_controllers(graph: &mut Graph<GraphNode>, targets: &SeekTargets, app: &SeekController) {
    give_controller(graph, targets.leader, app);
    for (follower, controller) in targets.followers.iter().zip(&app.inner.followers) {
        give_controller(graph, *follower, controller);
    }
    for index in 0..graph.node_count() {
        if let Some(GraphNodeRef::Element(element)) = graph.element_mut(NodeId(index as u32)) {
            element.relay_seeks(app.clone());
        }
    }
}

#[cfg(feature = "std")]
fn give_controller(graph: &mut Graph<GraphNode>, target: SeekableNode, app: &SeekController) {
    match target {
        SeekableNode::TimeSource(node) => source_mut(graph, node).set_seek(app.clone()),
        SeekableNode::BufferedElement(node) => match graph.element_mut(node) {
            Some(GraphNodeRef::Element(element)) => element.set_buffered_seek(app.clone()),
            Some(GraphNodeRef::Demux(demux)) => demux.set_buffered_seek(app.clone()),
            _ => unreachable!("seekable_node found an element or a demux here"),
        },
        SeekableNode::Demuxer {
            demuxer,
            byte_source,
        } => {
            let upstream = SeekController::new();
            *app.inner.upstream.lock() = Some(upstream.clone());
            source_mut(graph, byte_source).set_seek(upstream.clone());
            let mut relay = upstream_node(graph, demuxer);
            while let Some(node) = relay.filter(|node| *node != byte_source) {
                element_mut(graph, node).set_byte_relay(upstream.clone());
                relay = upstream_node(graph, node);
            }
            match graph.element_mut(demuxer) {
                Some(GraphNodeRef::Element(element)) => element.set_seek(app.clone(), upstream),
                Some(GraphNodeRef::Demux(demux)) => demux.set_seek(app.clone(), upstream),
                _ => unreachable!("seekable_node found an element or a demux here"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{Seek, SeekFlags, SeekType};

    #[test]
    fn a_taken_seek_is_served_and_clears_the_slot() {
        let c = SeekController::new();
        assert!(!c.has_pending());
        assert_eq!(c.take_seek(Ok), None);

        let ticket = c.seek(Seek::flush_to(5_000));
        assert!(c.has_pending());
        assert_eq!(
            ticket.outcome(),
            None,
            "unanswered until the element takes it"
        );
        let s = c.take_seek(Ok).expect("a seek was pending");
        assert_eq!(s.start, 5_000);
        assert!(s.is_flush());
        assert_eq!(ticket.outcome(), Some(SeekOutcome::Served));
        assert!(!c.has_pending());
        assert_eq!(c.take_seek(Ok), None);
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_deferred_seek_counts_as_requested_until_it_is_answered() {
        let c = SeekController::new();
        let ticket = c.seek(Seek::flush_to(5_000));
        let (seek, answer) = c.take_seek_deferred().expect("a seek was pending");
        assert_eq!(seek.start, 5_000);
        assert_eq!(ticket.outcome(), None);
        assert_eq!(c.flushing_seeks_requested(), 1);
        assert_eq!(c.flushing_seeks_taken(), 0);
        answer.answer(SeekOutcome::Refused(SeekRefusal::UnknownDuration));
        assert_eq!(
            ticket.outcome(),
            Some(SeekOutcome::Refused(SeekRefusal::UnknownDuration))
        );
        assert_eq!(c.flushing_seeks_requested(), 0);

        let ticket = c.seek(Seek::flush_to(6_000));
        let (_, answer) = c.take_seek_deferred().expect("a seek was pending");
        answer.answer(SeekOutcome::Served);
        assert_eq!(ticket.outcome(), Some(SeekOutcome::Served));
        assert_eq!(c.flushing_seeks_taken(), 1);
        assert_eq!(c.flushing_seeks_requested(), 1);

        c.seek(Seek::flush_to(7_000));
        drop(c.take_seek_deferred());
        assert_eq!(c.flushing_seeks_requested(), 1);
    }

    #[test]
    fn latest_seek_wins_and_supersedes_the_earlier_one() {
        let c = SeekController::new();
        let first = c.seek(Seek::flush_to(1_000));
        let second = c.seek(Seek {
            rate: 1.0,
            flags: SeekFlags::FLUSH,
            start_type: SeekType::Set,
            start: 9_000,
            stop_type: SeekType::None,
            stop: 0,
        });
        assert_eq!(first.outcome(), Some(SeekOutcome::Superseded));
        assert_eq!(c.take_seek(Ok).map(|s| s.start), Some(9_000));
        assert_eq!(second.outcome(), Some(SeekOutcome::Served));
    }

    #[test]
    fn a_refused_seek_is_answered_and_not_returned() {
        let c = SeekController::new();
        let ticket = c.seek(Seek {
            flags: SeekFlags::NONE,
            ..Seek::flush_to(2_000)
        });
        assert_eq!(c.take_seek(flushing_only), None);
        assert_eq!(
            ticket.outcome(),
            Some(SeekOutcome::Refused(SeekRefusal::NonFlushing))
        );
        assert!(!c.has_pending(), "a refused seek is not retried");
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_seek_reaches_every_follower_and_the_leader_answers_it() {
        let leader = SeekController::with_followers(2);
        let seek = Seek::flush_to(1_000);
        let ticket = leader.seek(seek);
        for follower in &leader.inner.followers {
            assert_eq!(follower.take_seek(Ok), Some(seek));
        }
        assert_eq!(
            ticket.outcome(),
            None,
            "unanswered until the leader takes it"
        );
        assert_eq!(leader.take_seek(Ok), Some(seek));
        assert_eq!(ticket.outcome(), Some(SeekOutcome::Served));
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_shutdown_reaches_the_followers() {
        let leader = SeekController::with_followers(1);
        leader.shutdown();
        assert!(leader.inner.followers[0].is_shutdown());
    }

    #[test]
    fn a_relayed_head_shifts_absolute_byte_positions_and_shortens_the_stream() {
        let demuxer_side = SeekController::new();
        let source_side = demuxer_side.clone();
        source_side.set_stream_len(10_000);
        demuxer_side.relay_dropped_leading_bytes(300);
        demuxer_side.relay_dropped_leading_bytes(20);
        assert_eq!(demuxer_side.stream_len(), Some(9_680));
        demuxer_side.seek(Seek {
            stop_type: SeekType::Set,
            stop: 2_000,
            ..Seek::flush_to(0)
        });
        let taken = source_side.take_seek(Ok).expect("a seek was pending");
        assert_eq!((taken.start, taken.stop), (320, 2_320));
        demuxer_side.seek(Seek {
            start_type: SeekType::End,
            ..Seek::flush_to(100)
        });
        let from_the_end = source_side.take_seek(Ok).expect("a seek was pending");
        assert_eq!(
            from_the_end.start, 100,
            "an offset from the end is unchanged"
        );
    }

    #[test]
    fn clones_share_one_slot() {
        let app = SeekController::new();
        let src = app.clone();
        app.seek(Seek::flush_to(42));
        // The source-side clone observes the app-side request.
        assert_eq!(src.take_seek(Ok).map(|s| s.start), Some(42));
        assert!(!app.has_pending());
    }

    #[test]
    fn stream_len_is_published_source_side() {
        let app = SeekController::new();
        let src = app.clone();
        assert_eq!(app.stream_len(), None, "unknown until the source says");
        src.set_stream_len(1_234);
        assert_eq!(app.stream_len(), Some(1_234));
        // Latest-set wins (a re-opened / grown stream).
        src.set_stream_len(2_000);
        assert_eq!(app.stream_len(), Some(2_000));
    }

    #[test]
    fn segment_done_counts_and_takes_once() {
        let app = SeekController::new();
        let src = app.clone();
        assert_eq!(app.segment_done_count(), 0);
        assert_eq!(app.take_segment_done(), None);

        // Source reports a completed segment; the app sees the count advance and
        // can take the position exactly once.
        src.notify_segment_done(5_000);
        assert_eq!(app.segment_done_count(), 1);
        assert_eq!(app.take_segment_done(), Some(5_000));
        assert_eq!(app.take_segment_done(), None, "take is once per notify");

        // A second completion bumps the monotonic count and re-arms the take.
        src.notify_segment_done(10_000);
        assert_eq!(app.segment_done_count(), 2);
        assert_eq!(app.take_segment_done(), Some(10_000));
    }

    #[test]
    fn segment_done_posts_to_an_attached_bus_only() {
        use crate::bus::{Bus, BusMessage};

        // No bus attached: the back-channel still works, nothing is posted.
        let unattached = SeekController::new();
        unattached.notify_segment_done(1_000);
        assert_eq!(unattached.segment_done_count(), 1);

        let (bus, handle) = Bus::new(4);
        let app = SeekController::new();
        app.set_bus(handle);
        let src = app.clone();

        src.notify_segment_done(5_000);
        src.notify_segment_done(9_000);
        assert_eq!(
            bus.try_recv(),
            Some(BusMessage::SegmentDone { position_ns: 5_000 })
        );
        assert_eq!(
            bus.try_recv(),
            Some(BusMessage::SegmentDone { position_ns: 9_000 })
        );
        assert_eq!(bus.try_recv(), None, "one message per completed segment");
    }

    #[test]
    fn an_answer_wakes_every_waiter_of_a_relayed_seek() {
        struct CountWakes(AtomicU64);
        impl alloc::task::Wake for CountWakes {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let controller = SeekController::new();
        let tickets = [(); 2].map(|()| controller.seek_relayed(1, Seek::flush_to(1)));
        let wakes = [(); 2].map(|()| Arc::new(CountWakes(AtomicU64::new(0))));
        for (ticket, wakes) in tickets.iter().zip(&wakes) {
            let waker = Waker::from(wakes.clone());
            let mut waiting = core::pin::pin!(ticket.wait());
            let mut cx = Context::from_waker(&waker);
            assert!(waiting.as_mut().poll(&mut cx).is_pending());
        }
        controller.take_seek(Ok);
        assert_eq!(wakes.map(|wakes| wakes.0.load(Ordering::SeqCst)), [1, 1]);
    }

    #[test]
    fn shutdown_latches_and_is_visible_to_the_source() {
        let app = SeekController::new();
        let src = app.clone();
        assert!(!src.is_shutdown());
        app.shutdown();
        assert!(src.is_shutdown());
        // Latching: it stays set (a run is torn down, not resumed).
        assert!(src.is_shutdown());
    }

    // `block_on` parks a thread, so it exists only on the std runtime.
    #[cfg(feature = "std")]
    #[test]
    fn wait_event_resolves_and_wakes() {
        use crate::runtime::block_on;
        // Already-pending: resolves immediately.
        let c = SeekController::new();
        c.seek(Seek::flush_to(1));
        block_on(c.wait_event());

        // A wake from `seek` resolves a previously-pending wait, and a wake from
        // `shutdown` resolves the idle case. Drive a parked wait by polling it
        // once (Pending), then satisfying it and polling again (Ready).
        let c2 = SeekController::new();
        let mut cx = Context::from_waker(Waker::noop());
        let mut fut = core::pin::pin!(c2.wait_event());
        assert!(fut.as_mut().poll(&mut cx).is_pending(), "no event yet");
        c2.shutdown();
        assert!(
            fut.as_mut().poll(&mut cx).is_ready(),
            "shutdown resolves the wait"
        );
    }
}
