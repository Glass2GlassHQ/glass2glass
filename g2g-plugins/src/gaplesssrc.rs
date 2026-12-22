// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Gapless playback source: concatenates a playlist of sources into one
//! continuous, monotonically-timed stream, the analog of GStreamer playbin's
//! `about-to-finish` + next-`uri` gapless playback.
//!
//! `GaplessSrc` wraps a current [`DynSourceLoop`] and a shared
//! [`GaplessController`]. It plays the current item, and when nothing is queued
//! behind it posts **about-to-finish** so the app can enqueue the next item
//! *during* playback (a seamless swap). On the current item's EOS it pulls the
//! next from the queue, rebases that item's timestamps onto the running timeline
//! (the previous item's end becomes the new item's zero), and continues, so the
//! downstream decode chain is reused without a flush or a gap. The inner items'
//! EOS packets are swallowed; the only terminal `Eos` is emitted once the app
//! [`finish`](GaplessController::finish)es the playlist and the queue drains.
//!
//! Scope (v1): the concatenated items must share a codec (the decode chain is
//! reused), the read-side analog of GStreamer reusing one decodebin across URIs.
//! A per-item caps refinement (e.g. a resolution change) still flows downstream
//! via the inner source's `CapsChanged`. An instant (flushing) switch that
//! preempts the current item is also supported
//! ([`GaplessController::switch_now`], the `instant-uri` analog); an audio/video
//! offset is a follow-up.
//!
//! ```text
//! GaplessSrc(clip1) ! h264parse ! decoder ! sink     // app enqueues clip2, clip3, ... ; then finish()
//! ```

use core::fmt;
use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;

use g2g_core::query::LatencyReport;
use g2g_core::runtime::{
    select2, DynSourceLoop, Either, GaplessController, GraphNode, Registry, SourceLoop, UriError,
    UriSource,
};
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, Frame, G2gError, Graph, OutputSink, PipelinePacket,
    PushOutcome,
};

use crate::audioframe::framed_duration_ns;

/// A source that plays a playlist of sources back-to-back as one gapless stream.
/// See the module docs. Driven by any runner that accepts a [`SourceLoop`].
///
/// # Example
///
/// ```no_run
/// use g2g_core::runtime::GaplessController;
/// use g2g_plugins::gaplesssrc::GaplessSrc;
/// use g2g_plugins::videotestsrc::VideoTestSrc;
///
/// let ctl = GaplessController::new();
/// let source = GaplessSrc::new(Box::new(VideoTestSrc::new(320, 240, 30, 60)), ctl.clone());
/// ctl.enqueue(Box::new(VideoTestSrc::new(320, 240, 30, 60)));
/// ctl.finish();
/// ```
pub struct GaplessSrc {
    /// The item currently negotiated / about to play. The first item is set at
    /// construction (and configured by [`configure_pipeline`](SourceLoop::configure_pipeline));
    /// `run` takes it and then pulls successors from the controller.
    current: Option<Box<dyn DynSourceLoop>>,
    /// The app <-> source playlist + about-to-finish channel.
    ctl: GaplessController,
    configured: bool,
}

impl fmt::Debug for GaplessSrc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GaplessSrc")
            .field("has_current", &self.current.is_some())
            .field("configured", &self.configured)
            .field("ctl", &self.ctl)
            .finish()
    }
}

impl GaplessSrc {
    /// Build a gapless source playing `first`, then the items the app enqueues on
    /// `ctl` (the app keeps a clone of `ctl` to `enqueue` successors and `finish`
    /// the playlist). `first` is negotiated + configured through the normal
    /// `SourceLoop` startup; enqueued successors are negotiated + configured by
    /// `GaplessSrc` itself before each plays.
    pub fn new(first: Box<dyn DynSourceLoop>, ctl: GaplessController) -> Self {
        Self {
            current: Some(first),
            ctl,
            configured: false,
        }
    }
}

impl SourceLoop for GaplessSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = Pin<Box<dyn Future<Output = Result<Caps, G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        Box::pin(async move {
            let src = self.current.as_mut().ok_or(G2gError::NotConfigured)?;
            src.intercept_caps().await
        })
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let src = self.current.as_mut().ok_or(G2gError::NotConfigured)?;
        let outcome = src.configure_pipeline(absolute_caps)?;
        self.configured = true;
        Ok(outcome)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let mut total = 0u64;
            // Running-time offset added to each item's timestamps so the playlist
            // is one monotonic timeline (the previous item's end is the next
            // item's zero). The first item plays at offset 0.
            let mut offset = 0u64;
            let mut current = self.current.take();
            // The first item is already configured (configure_pipeline above);
            // every successor pulled from the queue needs its own negotiate +
            // configure before it can run.
            let mut needs_config = false;

            while let Some(mut src) = current.take() {
                if needs_config {
                    let caps = src.intercept_caps().await?;
                    src.configure_pipeline(&caps)?;
                }
                // Nothing queued behind this item (and no instant switch pending):
                // signal about-to-finish now so the app has this item's whole
                // playback to enqueue the next one (the swap is then gap-free).
                if !self.ctl.has_next() && !self.ctl.is_finished() && !self.ctl.has_instant() {
                    self.ctl.notify_about_to_finish();
                }

                // Play the item, but let an instant switch (M384) preempt it: race
                // its `run` against `wait_instant`. If the switch wins, `select2`
                // drops the `run` future, cancelling the inner source mid-stream
                // (its remaining frames are abandoned, the instant-uri contract).
                // The adapter is scoped so its borrow on `out` ends before the
                // flush / next-item handling below reuses `out`; `frames` and
                // `end` are copied out (the inner's own count is lost when a
                // preemption drops its run future mid-stream).
                let (preempted, frames, end) = {
                    let mut adapter = ShiftSink::new(&mut *out, offset);
                    let preempted =
                        match select2(src.run(&mut adapter), self.ctl.wait_instant()).await {
                            Either::Left(res) => {
                                res?; // propagate a run error
                                false
                            }
                            Either::Right(()) => true,
                        };
                    (preempted, adapter.frames, adapter.max_end)
                };
                total = total.saturating_add(frames);
                if !preempted {
                    // Advance the offset past this item's end (max emitted
                    // PTS+duration), so the next item starts where it stopped.
                    offset = end;
                }

                if preempted {
                    // Instant switch: flush the chain and reset the timeline, then
                    // play the requested source at offset 0.
                    out.push(PipelinePacket::Flush).await?;
                    offset = 0;
                    current = self.ctl.take_instant();
                    needs_config = true;
                    continue;
                }

                // Clean end: pick the next item. An instant switch still wins (a
                // flush + reset), else the gapless queue, else park until the app
                // enqueues, switches, or finishes the playlist.
                let mut flush = false;
                current = loop {
                    if let Some(s) = self.ctl.take_instant() {
                        flush = true;
                        break Some(s);
                    }
                    if let Some(next) = self.ctl.take_next() {
                        break Some(next);
                    }
                    if self.ctl.is_finished() {
                        break None;
                    }
                    self.ctl.wait_event().await;
                };
                if flush {
                    out.push(PipelinePacket::Flush).await?;
                    offset = 0;
                }
                needs_config = true;
            }

            out.push(PipelinePacket::Eos).await?;
            Ok(total)
        })
    }
}

/// An [`OutputSink`] adapter wrapping the real downstream output for one run of
/// an inner source (a playlist item here, one life of a restarted source in
/// `fallbacksrc`): it shifts each `DataFrame`'s PTS/DTS by `offset` (so
/// successive runs concatenate onto one timeline), tracks the highest end time
/// reached (`max_end`, the next run's offset), and swallows the inner `Eos` (the
/// outer stream ends only when its owner says so). Caps / flush / segment packets
/// pass through unchanged.
pub(crate) struct ShiftSink<'o> {
    out: &'o mut dyn OutputSink,
    offset: u64,
    /// Highest `pts + duration` forwarded so far (seeded with `offset`, so an
    /// empty item leaves the offset unchanged).
    pub(crate) max_end: u64,
    /// `DataFrame`s forwarded for this item, so the owner counts frames even
    /// when a preemption drops the inner source's run future (losing its count).
    pub(crate) frames: u64,
    /// Whether the packet in the caller's slot has already been shifted and
    /// counted, so a re-poll under inner backpressure never shifts twice.
    shifted: bool,
}

impl<'o> ShiftSink<'o> {
    /// Forward to `out` with every timestamp moved up by `offset`.
    pub(crate) fn new(out: &'o mut dyn OutputSink, offset: u64) -> Self {
        Self {
            out,
            offset,
            max_end: offset,
            frames: 0,
            shifted: false,
        }
    }
}

/// What the shift rule did to one packet leaving an inner source's run.
pub(crate) enum Shifted {
    /// A `DataFrame`, moved onto the outer timeline, whose end time is this.
    Frame(u64),
    /// The inner run's `Eos`, swallowed: only its owner ends the outer stream.
    Swallowed,
    /// A caps refinement, segment or flush, forwarded unchanged.
    Passed,
}

// a playlist item or a restarted source starts its own timeline at zero
pub(crate) const INNER_TIMELINE_START: u64 = 0;

#[derive(Debug, Default)]
pub(crate) struct FrameEnds {
    // smallest gap between neighbouring frames, the duration of a frame that declares none
    spacing_ns: Option<u64>,
    previous_pts_ns: Option<u64>,
}

impl FrameEnds {
    pub(crate) fn start_stream(&mut self) {
        self.previous_pts_ns = None;
    }

    pub(crate) fn end_of(&mut self, frame: &Frame, caps: Option<&Caps>) -> u64 {
        let pts_ns = frame.timing.pts_ns;
        if let Some(previous) = self.previous_pts_ns.replace(pts_ns) {
            let gap = pts_ns.abs_diff(previous);
            if gap > 0 {
                self.spacing_ns = Some(self.spacing_ns.map_or(gap, |spacing| spacing.min(gap)));
            }
        }
        // the last PES of an MPEG-TS audio stream can have fewer frames than the ones before it
        let framed_ns = match (caps, frame.domain.as_system_slice()) {
            (Some(Caps::Audio { format, .. }), Some(unit)) => framed_duration_ns(*format, unit),
            _ => None,
        };
        let duration_ns = match frame.timing.duration_ns {
            0 => framed_ns.or(self.spacing_ns).unwrap_or_default(),
            declared => declared,
        };
        pts_ns.saturating_add(duration_ns)
    }
}

/// Move one packet onto the outer timeline in place, inner time `origin`
/// landing at `offset`: the rule [`ShiftSink`], `fallbacksrc`'s multi-output
/// sibling and `splitmuxsrc` share.
pub(crate) fn shift_packet(
    packet: &mut Option<PipelinePacket>,
    origin: u64,
    offset: u64,
) -> Shifted {
    match packet.take().expect("poll_push without a packet") {
        PipelinePacket::DataFrame(mut f) => {
            f.timing.pts_ns = f
                .timing
                .pts_ns
                .saturating_add(offset)
                .saturating_sub(origin);
            f.timing
                .map_dts(|dts_ns| dts_ns.saturating_add(offset).saturating_sub(origin));
            let end = f.timing.pts_ns.saturating_add(f.timing.duration_ns);
            *packet = Some(PipelinePacket::DataFrame(f));
            Shifted::Frame(end)
        }
        PipelinePacket::Eos => Shifted::Swallowed,
        other => {
            *packet = Some(other);
            Shifted::Passed
        }
    }
}

impl OutputSink for ShiftSink<'_> {
    fn begin_push(&mut self) {
        self.shifted = false;
        self.out.begin_push();
    }

    fn latency_changed(&mut self, latency: LatencyReport) {
        self.out.latency_changed(latency);
    }

    fn poll_push(
        &mut self,
        cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if !self.shifted {
            match shift_packet(packet, INNER_TIMELINE_START, self.offset) {
                Shifted::Frame(end) => {
                    if end > self.max_end {
                        self.max_end = end;
                    }
                    self.frames = self.frames.saturating_add(1);
                }
                Shifted::Swallowed => return core::task::Poll::Ready(Ok(PushOutcome::Accepted)),
                Shifted::Passed => {}
            }
            self.shifted = true;
        }
        self.out.poll_push(cx, packet)
    }
}

/// Why [`gapless_playbin`] could not assemble a graph.
#[derive(Debug)]
pub enum GaplessPlaybinError {
    /// The playlist was empty (a gapless source needs at least a first item).
    EmptyPlaylist,
    /// A URI could not be turned into a source, or its decode chain could not be
    /// plugged (wraps the [`UriError`], whose `Decode` variant carries the chain
    /// failure).
    Uri(UriError),
}

impl From<UriError> for GaplessPlaybinError {
    fn from(e: UriError) -> Self {
        GaplessPlaybinError::Uri(e)
    }
}

/// Build a gapless-playback graph from a playlist of URIs, the convenience
/// over hand-wiring a [`GaplessSrc`]. Constructs the first URI's source, wraps it
/// in a `GaplessSrc`, enqueues the remaining URIs' sources on a shared
/// [`GaplessController`], and auto-plugs one decode chain (reused across items) to
/// `sink`. Returns the runnable `GaplessSrc -> decode -> sink` graph plus the
/// controller, so the caller can `enqueue` more items, `switch_now`, and
/// must `finish()` the playlist when no more will be added (else the source parks
/// after the last item rather than emitting `Eos`).
///
/// All `uris` must decode-compatibly (same codec): the decode chain is plugged
/// once from the first item's caps and reused, the gapless contract (a per-item
/// caps refinement still flows via `CapsChanged`). `target` is the usual shape
/// predicate (`is_raw_video` / `is_raw_audio`).
pub fn gapless_playbin<Sk: AsyncElement + 'static>(
    reg: &Registry,
    uris: &[&str],
    sink: Sk,
    target: &dyn Fn(&Caps) -> bool,
    max_depth: usize,
) -> Result<(Graph<GraphNode>, GaplessController), GaplessPlaybinError> {
    let (first, rest) = uris
        .split_first()
        .ok_or(GaplessPlaybinError::EmptyPlaylist)?;
    let first = reg.build_uri_source(first)?;
    let mut has_clean_aperture = first.has_clean_aperture;
    let ctl = GaplessController::new();
    for uri in rest {
        let next = reg.build_uri_source(uri)?;
        has_clean_aperture |= next.has_clean_aperture;
        ctl.enqueue(next.source);
    }
    // one decode chain plays every item, and `videocrop` leaves a frame with no crop rectangle whole
    let gapless = UriSource {
        source: Box::new(GaplessSrc::new(first.source, ctl.clone())),
        caps: first.caps,
        has_clean_aperture,
    };
    let graph = reg.build_source_decodebin(gapless, sink, target, max_depth)?;
    Ok((graph, ctl))
}
