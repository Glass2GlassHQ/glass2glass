// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared seek helper for byte-stream demuxers.
//!
//! A demuxer (`tsdemux`, `fmp4demux`, `mkvdemux`, `flvdemux`, `oggdemux`) is a
//! transform fed a byte stream by an upstream source; unlike [`Mp4Src`] it has no
//! random access of its own. It becomes seek-aware by driving its upstream byte
//! source: on an app time seek (its own [`SeekController`]) it asks the source
//! (typically [`FileSrc`], holding a clone of the upstream controller) to
//! reposition by byte offset, then re-syncs from the returned `Flush`.
//!
//! Completeness over speed: the byte-seek target is the file start (offset `0`),
//! so any container seeks correctly without an index, by re-scanning decoded
//! units up to the target time. (An index-derived byte offset is a later
//! performance refinement, not a correctness gap.)
//!
//! Lifecycle, per demuxer `process`:
//! - [`poll_request`](DemuxSeek::poll_request) at the top: a pending flushing
//!   time seek triggers an upstream byte-seek to `0` and enters `AwaitingFlush`.
//! - [`dropping_input`](DemuxSeek::dropping_input): while awaiting the flush, the
//!   demuxer ignores input (the in-flight pre-seek bytes) rather than emit stale
//!   units.
//! - [`on_flush`](DemuxSeek::on_flush) when the source's `Flush` arrives: the
//!   demuxer resets its parser and the helper enters `Discarding`. The demuxer
//!   forwards that `Flush` for a flushing seek only.
//! - [`admit`](DemuxSeek::admit) per decoded unit: keeps the units from the last
//!   keyframe at or before the target and, once a unit at or after the target
//!   arrives, hands them back with a segment start at the target, as `Mp4Src`
//!   does, so the decoder drops the frames before it. Then it goes idle. A
//!   non-flushing seek's segment carries running time on from the position
//!   reached, as gst's demuxers do in pull mode.
//!
//! [`Mp4Src`]: crate::mp4src
//! [`FileSrc`]: crate::filesrc
//! [`SeekController`]: g2g_core::runtime::SeekController

use alloc::vec::Vec;
use core::iter::Chain;

use g2g_core::log::{ClockTime, Target};
use g2g_core::runtime::{SeekController, SeekRefusal};
use g2g_core::{
    stream_time_ns, AudioFormat, Caps, Frame, G2gError, MultiOutputSink, OutputSink,
    PipelinePacket, Seek, SeekFlags, SeekType, Segment,
};

use crate::pcmclip::{presentation_after, shifted_by, within_presentation};

// a stream without a keyframe for this many units releases them early, the segment still clips them
const KEPT_UNITS_MAX: usize = 1024;

// ffmpeg's muxers write a track up to max_interleave_delta, 10 s, behind the others
const MAX_INTERLEAVE_NS: u64 = 10_000_000_000;

const LOG_CATEGORY: &str = "demuxseek";

// stream time counts from the stream start, as seek targets do, so a position read back seeks to itself
pub(crate) fn with_stream_time(segment: Segment, stream_start_ns: u64) -> Segment {
    Segment {
        time: stream_time_ns(segment.start).saturating_sub(stream_time_ns(stream_start_ns)),
        ..segment
    }
}

pub(crate) fn segment_from(start_pts_ns: u64, stream_start_ns: u64) -> Segment {
    with_stream_time(
        Segment::for_flush_seek(&Seek::flush_to(start_pts_ns), None),
        stream_start_ns,
    )
}

// a non-flushing seek carries running time on from `position_ns`, the end of what went out, held at the segment stop
pub(crate) fn segment_after_seek(current: Segment, position_ns: u64, seek: &Seek) -> Segment {
    if seek.is_flush() {
        return Segment::for_flush_seek(seek, None);
    }
    let position = current
        .stop
        .map_or(position_ns, |stop| position_ns.min(stop));
    Segment {
        position,
        ..current
    }
    .accumulate_seek(seek, None)
}

// the segment every port of a fan-out demuxer opens with, so the ports share one running-time origin
#[derive(Debug)]
pub(crate) struct SharedSegment {
    start_ns: Option<u64>,
    sent: Vec<bool>,
    presented: Vec<Segment>,
    // every port opens with a seek's segment, and no unit lowers it
    seek_segment: Option<Segment>,
}

impl SharedSegment {
    pub(crate) fn new(ports: usize) -> Self {
        Self {
            start_ns: None,
            sent: alloc::vec![false; ports],
            presented: alloc::vec![Segment::new(); ports],
            seek_segment: None,
        }
    }

    pub(crate) fn restart_at(&mut self, seek_segment: Segment) {
        self.seek_segment = Some(seek_segment);
        self.sent.fill(false);
    }

    // a unit presenting before the start lowers it on every opened port first, as matroskademux does
    pub(crate) async fn send_before_unit(
        &mut self,
        port: usize,
        opening_start_ns: u64,
        pts_ns: Option<u64>,
        priming_ns: u64,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seek_segment) = self.seek_segment {
            if !self.sent[port] {
                self.sent[port] = true;
                let presented = shifted_by(seek_segment, i128::from(priming_ns));
                out.push_to(port, PipelinePacket::Segment(presented))
                    .await?;
            }
            return Ok(());
        }
        if let (Some(start_ns), Some(pts_ns)) = (self.start_ns, pts_ns) {
            if pts_ns < start_ns {
                self.start_ns = Some(pts_ns);
                let lowered = Segment::for_flush_seek(&Seek::flush_to(pts_ns), None);
                for opened_port in (0..self.sent.len()).filter(|&port| self.sent[port]) {
                    let presented = within_presentation(lowered, &self.presented[opened_port]);
                    out.push_to(opened_port, PipelinePacket::Segment(presented))
                        .await?;
                }
            }
        }
        if self.sent[port] {
            return Ok(());
        }
        self.sent[port] = true;
        self.presented[port] = presentation_after(pts_ns.unwrap_or(opening_start_ns), priming_ns);
        let start_ns = *self.start_ns.get_or_insert(opening_start_ns);
        let opening = Segment::for_flush_seek(&Seek::flush_to(start_ns), None);
        let presented = within_presentation(opening, &self.presented[port]);
        out.push_to(port, PipelinePacket::Segment(presented))
            .await?;
        Ok(())
    }
}

// gst_segment_do_seek counts an end-relative edge back from the duration, and refuses one without it
fn edges_from_stream_start(seek: Seek, duration_ns: Option<u64>) -> Result<Seek, SeekRefusal> {
    let from_stream_start = |edge_type: SeekType, edge_ns: u64| match edge_type {
        SeekType::End => duration_ns
            .map(|duration_ns| (SeekType::Set, duration_ns.saturating_sub(edge_ns)))
            .ok_or(SeekRefusal::UnknownDuration),
        edge_type => Ok((edge_type, edge_ns)),
    };
    let (start_type, start) = from_stream_start(seek.start_type, seek.start)?;
    let (stop_type, stop) = from_stream_start(seek.stop_type, seek.stop)?;
    Ok(Seek {
        start_type,
        start,
        stop_type,
        stop,
        ..seek
    })
}

#[derive(Debug)]
pub(crate) struct Admitted<U> {
    // set when a seek completes: the caller sends it before the units
    pub(crate) segment: Option<Segment>,
    units: Chain<alloc::vec::IntoIter<U>, core::option::IntoIter<U>>,
}

impl<U> Admitted<U> {
    pub(crate) fn emit(unit: U) -> Self {
        Self::release(None, Vec::new(), Some(unit))
    }

    fn empty() -> Self {
        Self::release(None, Vec::new(), None)
    }

    fn release(segment: Option<Segment>, kept: Vec<U>, unit: Option<U>) -> Self {
        Self {
            segment,
            units: kept.into_iter().chain(unit),
        }
    }
}

impl<U> Iterator for Admitted<U> {
    type Item = U;

    fn next(&mut self) -> Option<U> {
        self.units.next()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Phase {
    #[default]
    Idle,
    /// Upstream byte-seek requested; drop input until the source's `Flush`.
    AwaitingFlush {
        target: SeekTarget,
    },
    /// Re-syncing after the flush; keep the units from the last keyframe at or
    /// before the target until a unit at or after it arrives.
    Discarding {
        target: SeekTarget,
    },
    // a unit passed the segment stop, input drops until the source ends, `end_flush_pending` while its seek to the end is unserved
    PastStop {
        end_flush_pending: bool,
    },
    // a SEGMENT seek reached its stop and posted segment-done, input drops until the app's next seek
    SegmentDone,
}

// the segment the stream runs under since the last flush
#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum StreamSegment {
    #[default]
    Unsent,
    // a unit presenting before this start, or before the stream start, lowers both, as matroskademux does
    AtStreamStart {
        start_ns: u64,
        sent: Segment,
    },
    // a seek's segment, or one kept across a source restart
    Fixed,
}

// a seek target counts from the stream's first pts, as ffmpeg -ss counts from the start time
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeekTarget {
    Pts(u64),
    // taken before the stream's first unit, so the pts is known only once that unit arrives
    FromStreamStart(u64),
}

// how far ahead of a seek target decoding starts for the output to match an uninterrupted decode
pub(crate) fn decoder_preroll_ns(caps: &Caps) -> u64 {
    let Caps::Audio { format, .. } = caps else {
        return 0;
    };
    match format {
        // libopus halves the difference with each 20 ms, RFC 7845 asks for at least 80 ms
        AudioFormat::Opus => 500_000_000,
        // each packet overlaps the one before it, libvorbis writes packets of up to 2048 samples
        AudioFormat::Vorbis => 200_000_000,
        _ => 0,
    }
}

pub(crate) trait SeekUnit {
    // 0 when the container has none
    fn duration_ns(&self) -> u64;
}

impl SeekUnit for Frame {
    fn duration_ns(&self) -> u64 {
        self.timing.duration_ns
    }
}

#[derive(Debug)]
struct PortDiscard<U> {
    // empty until the port's first keyframe after the flush, since nothing before it decodes
    kept: Vec<U>,
    reached_target: bool,
    passed_stop: bool,
    latest_pts_ns: Option<u64>,
    shortest_step_ns: Option<u64>,
}

impl<U: SeekUnit> PortDiscard<U> {
    // a unit whose container has no duration lasts as long as the shortest one before it
    fn lasts_ns(&self, unit: &U) -> u64 {
        Some(unit.duration_ns())
            .filter(|&duration_ns| duration_ns > 0)
            .or(self.shortest_step_ns)
            .unwrap_or(0)
    }

    fn note_pts(&mut self, pts_ns: u64) {
        if let Some(latest_ns) = self.latest_pts_ns {
            let step_ns = Some(latest_ns.abs_diff(pts_ns)).filter(|step_ns| *step_ns > 0);
            self.shortest_step_ns = self.shortest_step_ns.into_iter().chain(step_ns).min();
        }
        self.latest_pts_ns = self.latest_pts_ns.max(Some(pts_ns));
    }
}

/// Seek state a demuxer embeds, generic over the demuxer's decoded unit. Inert
/// (`Idle`, zero controllers) unless [`with`](DemuxSeek::with) wired it, so a
/// demuxer with no seek controller pays nothing.
#[derive(Debug)]
pub(crate) struct DemuxSeek<U> {
    /// App -> demuxer time seeks.
    app: Option<SeekController>,
    /// Demuxer -> upstream byte source (e.g. `FileSrc`) byte-offset seeks.
    upstream: Option<SeekController>,
    phase: Phase,
    /// Whether the in-flight seek resolved to a real byte offset (an index hit,
    /// `poll_request_indexed`) rather than a re-scan from `0`. The caller reads it
    /// in its `Flush` handler to decide whether to keep mid-stream parser state
    /// (a mid-segment landing) or fully reset (a from-start re-scan).
    keep_state: bool,
    // by output port, each port re-syncs on its own keyframes
    ports: Vec<PortDiscard<U>>,
    port_count: usize,
    prerolls_ns: Vec<u64>,
    // set once the first port reaches the seek target, the other ports discard up to it until they reach it too
    reached_target_ns: Option<u64>,
    stream_start_ns: Option<u64>,
    started_tracks: Vec<u64>,
    segment: StreamSegment,
    // whether the seek in flight flushes downstream, set when a seek is taken
    seek_flushes: bool,
    // the stop edge of the seek in flight, counted from the stream start as its start is
    seek_stop: (SeekType, u64),
    seek_rate: f64,
    // whether the last seek taken was a SEGMENT seek, which ends in segment-done instead of Eos
    segment_mode: bool,
    // the last segment out, the runner's opening one until this sends its own, and the latest end of a unit out under it
    sent_segment: Segment,
    position_ns: Option<u64>,
    duration_ns: Option<u64>,
    // the latest pts in the stream, read from its tail, which with the stream start gives the duration
    stream_end_ns: Option<u64>,
}

impl<U> Default for DemuxSeek<U> {
    fn default() -> Self {
        Self {
            app: None,
            upstream: None,
            phase: Phase::Idle,
            keep_state: false,
            ports: Vec::new(),
            port_count: 1,
            prerolls_ns: Vec::new(),
            reached_target_ns: None,
            stream_start_ns: None,
            started_tracks: Vec::new(),
            segment: StreamSegment::Unsent,
            seek_flushes: true,
            seek_stop: (SeekType::None, 0),
            seek_rate: 1.0,
            segment_mode: false,
            sent_segment: Segment::new(),
            position_ns: None,
            duration_ns: None,
            stream_end_ns: None,
        }
    }
}

impl<U: SeekUnit> DemuxSeek<U> {
    pub(crate) fn for_ports(port_count: usize) -> Self {
        Self {
            port_count,
            ..Self::default()
        }
    }

    /// Wire the app-facing time-seek controller and the upstream byte-seek
    /// controller (the source's). Both are needed to seek.
    pub(crate) fn with(&mut self, app: SeekController, upstream: SeekController) {
        self.app = Some(app);
        self.upstream = Some(upstream);
        // a seek queued before the run reaches the source before its first chunk
        self.poll_request();
    }

    pub(crate) fn set_preroll_ns(&mut self, port: usize, preroll_ns: u64) {
        if self.prerolls_ns.len() <= port {
            self.prerolls_ns.resize(port + 1, 0);
        }
        self.prerolls_ns[port] = preroll_ns;
    }

    // where a landing has to be for every port to have its preroll
    pub(crate) fn decode_start_ns(&self, target_pts_ns: u64) -> u64 {
        let longest_ns = self.prerolls_ns.iter().copied().max().unwrap_or(0);
        target_pts_ns.saturating_sub(longest_ns)
    }

    pub(crate) fn set_duration(&mut self, duration_ns: Option<u64>) {
        self.duration_ns = duration_ns;
    }

    pub(crate) fn set_stream_end_ns(&mut self, stream_end_ns: Option<u64>) {
        self.stream_end_ns = stream_end_ns;
    }

    pub(crate) fn duration_ns(&self) -> Option<u64> {
        self.duration_ns
            .or_else(|| Some(self.stream_end_ns?.saturating_sub(self.stream_start_ns?)))
    }

    /// Poll for a pending time seek, re-scanning from the file start
    /// (offset `0`): correct for any container without an index. A no-op without
    /// both controllers. (The default; [`poll_request_indexed`](Self::poll_request_indexed)
    /// adds an index fast path.)
    pub(crate) fn poll_request(&mut self) -> bool {
        self.poll_request_indexed(|_| None)
    }

    /// Like [`poll_request`](Self::poll_request), but `resolve(decode_start_ns)` may
    /// return an upstream byte offset from an index (e.g. Matroska `Cues`) to seek
    /// directly to the target region. `Some(offset)` seeks there and marks the
    /// seek state-preserving ([`keeps_state`](Self::keeps_state)) since the landing
    /// is mid-stream; `None` falls back to a re-scan from `0` (full reset).
    pub(crate) fn poll_request_indexed(
        &mut self,
        resolve: impl FnOnce(u64) -> Option<u64>,
    ) -> bool {
        let stream_ended = matches!(self.phase, Phase::PastStop { .. } | Phase::SegmentDone);
        if (self.phase != Phase::Idle && !stream_ended) || self.upstream.is_none() {
            return false;
        }
        let Some(seek) = self.take_app_seek() else {
            return false;
        };
        // an index lookup needs the target as a pts, which the stream's first unit fixes
        let Some(stream_start_ns) = self.stream_start_ns else {
            self.await_flush(SeekTarget::FromStreamStart(seek.start), 0, false);
            return true;
        };
        let target_pts_ns = seek.start.saturating_add(stream_start_ns);
        match resolve(self.decode_start_ns(target_pts_ns)) {
            Some(offset) => self.begin_seek_at(target_pts_ns, offset, true),
            None => self.begin_seek_at(target_pts_ns, 0, false),
        }
        true
    }

    // the source waits behind this element's input until the app loops the segment or shuts the run down
    pub(crate) async fn hold_at_segment_end(&self) {
        if self.phase == Phase::SegmentDone {
            self.wait_for_seek_or_shutdown().await;
        }
    }

    // for a caller that repositions before the seek proper, as mkvdemux fetching its Cues does
    pub(crate) fn seek_upstream(&self, offset: u64) {
        if let Some(upstream) = &self.upstream {
            upstream.seek(Seek::flush_to(offset));
        }
    }

    pub(crate) fn take_app_seek(&mut self) -> Option<Seek> {
        let duration_ns = self.duration_ns();
        let seek = self
            .app
            .as_ref()?
            .take_seek(|seek| edges_from_stream_start(seek, duration_ns))?;
        self.seek_flushes = seek.is_flush();
        self.seek_stop = (seek.stop_type, seek.stop);
        self.seek_rate = if seek.is_reverse() {
            g2g_core::g2g_warn!(
                Target::category(LOG_CATEGORY),
                "a byte-stream demuxer cannot play in reverse, the seek at rate {} plays forward",
                seek.rate
            );
            1.0
        } else {
            seek.rate
        };
        self.segment_mode = seek.flags.contains(SeekFlags::SEGMENT);
        // the seek ends the wait at a segment end, also for a caller that repositions first
        self.phase = Phase::Idle;
        Some(seek)
    }

    // takes the pts of a unit of any track, the first one is where seek targets count from
    pub(crate) fn note_stream_start(&mut self, pts_ns: u64) {
        self.stream_start_ns.get_or_insert(pts_ns);
    }

    // ffmpeg's start time is the earliest track's first pts, and a file can carry that track second
    pub(crate) fn note_track_unit(&mut self, track: u64, pts_ns: u64) {
        if self.started_tracks.contains(&track) {
            return;
        }
        self.started_tracks.push(track);
        self.stream_start_ns = Some(
            self.stream_start_ns
                .map_or(pts_ns, |start| start.min(pts_ns)),
        );
    }

    // open-GOP B frames arrive after the keyframe they precede, and lower the start as they lower an opening segment
    pub(crate) fn lower_seek_stream_start(&mut self, pts_ns: u64) {
        if !self.seeks_from_stream_start() {
            return;
        }
        self.stream_start_ns = Some(
            self.stream_start_ns
                .map_or(pts_ns, |start| start.min(pts_ns)),
        );
    }

    // a seek taken before the first unit waits for the caller to report the stream start
    pub(crate) fn awaits_stream_start(&self) -> bool {
        self.stream_start_ns.is_none() && self.seeks_from_stream_start()
    }

    fn seeks_from_stream_start(&self) -> bool {
        matches!(
            self.phase,
            Phase::Discarding {
                target: SeekTarget::FromStreamStart(_)
            }
        )
    }

    pub(crate) fn stream_start_ns(&self) -> Option<u64> {
        self.stream_start_ns
    }

    // the segment a stream opens with, at its first unit or after a flush that was not a seek
    pub(crate) fn opening_segment(&mut self, start_pts_ns: u64) -> Option<Segment> {
        if self.segment != StreamSegment::Unsent {
            return None;
        }
        let stream_start_ns = *self.stream_start_ns.get_or_insert(start_pts_ns);
        let sent = segment_from(start_pts_ns, stream_start_ns);
        self.segment = StreamSegment::AtStreamStart {
            start_ns: start_pts_ns,
            sent,
        };
        self.sent_segment = sent;
        Some(sent)
    }

    // the stream after a source restart keeps the segment it had, and nothing lowers it
    pub(crate) fn keep_segment(&mut self) {
        self.segment = StreamSegment::Fixed;
    }

    // the segment to send before a unit presenting before the segment's start, or after another track lowered the stream start, none if unchanged
    pub(crate) fn lowered_segment(&mut self, pts_ns: u64) -> Option<Segment> {
        let StreamSegment::AtStreamStart { start_ns, sent } = self.segment else {
            return None;
        };
        let stream_start_ns = self
            .stream_start_ns
            .expect("the opening segment set the stream start")
            .min(pts_ns);
        let start_ns = start_ns.min(pts_ns);
        self.stream_start_ns = Some(stream_start_ns);
        let lowered = Segment {
            rate: sent.rate,
            stop: sent.stop,
            ..segment_from(start_ns, stream_start_ns)
        };
        self.segment = StreamSegment::AtStreamStart {
            start_ns,
            sent: lowered,
        };
        self.sent_segment = lowered;
        (lowered != sent).then_some(lowered)
    }

    /// The upstream stream length in bytes, when the source published one, so a
    /// caller guessing a byte offset can keep it below the end.
    pub(crate) fn upstream_len(&self) -> Option<u64> {
        self.upstream.as_ref().and_then(|c| c.stream_len())
    }

    // `None` outside a seek, and before the stream's first unit fixes the target
    pub(crate) fn target_pts_ns(&self) -> Option<u64> {
        match self.phase {
            Phase::AwaitingFlush {
                target: SeekTarget::Pts(target_ns),
            }
            | Phase::Discarding {
                target: SeekTarget::Pts(target_ns),
            } => Some(target_ns),
            _ => None,
        }
    }

    /// Whether the in-flight seek landed mid-stream via an index hit (so the
    /// caller keeps its parser's stream state) rather than re-scanning from `0`.
    pub(crate) fn keeps_state(&self) -> bool {
        self.keep_state
    }

    /// Whether a seek is in flight (awaiting its flush or discarding to the
    /// target). The caller skips starting a new one until this clears.
    pub(crate) fn is_seeking(&self) -> bool {
        matches!(
            self.phase,
            Phase::AwaitingFlush { .. } | Phase::Discarding { .. }
        )
    }

    /// Begin an indexed seek to an already-resolved byte `offset` for the pts
    /// `target_pts_ns`, when the caller consumed the app seek itself (the multi-hop
    /// Matroska `Cues` prefetch: the `Cues` are fetched first, then this seeks to
    /// the target Cluster). Issues the upstream byte-seek, marks the seek
    /// state-preserving, and awaits its flush (so `admit` then re-syncs to the target).
    pub(crate) fn begin_indexed_seek(&mut self, target_pts_ns: u64, offset: u64) {
        self.begin_seek_at(target_pts_ns, offset, true);
    }

    /// Begin (or restart) a byte-seek to `offset` for the pts `target_pts_ns` the
    /// caller resolved itself. `keep_state` marks the landing mid-stream
    /// ([`keeps_state`](Self::keeps_state)); `false` is a re-scan from the file
    /// start, the fallback when a resolved offset turns out not to serve the
    /// target (the Ogg proportional guess).
    pub(crate) fn begin_seek_at(&mut self, target_pts_ns: u64, offset: u64, keep_state: bool) {
        self.await_flush(SeekTarget::Pts(target_pts_ns), offset, keep_state);
    }

    fn await_flush(&mut self, target: SeekTarget, offset: u64, keep_state: bool) {
        g2g_core::g2g_debug!(
            Target::category(LOG_CATEGORY),
            "seeking to {target:?} from byte {offset}, dropping input until the flush"
        );
        if let Some(upstream) = &self.upstream {
            upstream.seek(Seek::flush_to(offset));
        }
        self.keep_state = keep_state;
        self.forget_kept_units();
        self.phase = Phase::AwaitingFlush { target };
    }

    // true for an Eos the stream goes on after: one before the flush of a seek already taken, or one a SEGMENT loop seek answers
    pub(crate) async fn eos_before_flush(
        &mut self,
        awaiting_flush: bool,
    ) -> Result<bool, G2gError> {
        // a source parked at its end still serves the seek to the end, and its flush and Eos follow
        if let Phase::PastStop { end_flush_pending } = self.phase {
            return Ok(end_flush_pending && self.takes_seeks_after_end());
        }
        // a SEGMENT seek whose stop lies past the last unit ends here, gst posts segment-done at the end of the stream
        let segment_end_ns = self.sent_segment.stop.or(self.position_ns);
        if let (Phase::Idle, true, false, Some(segment_end_ns)) = (
            self.phase,
            self.segment_mode,
            awaiting_flush,
            segment_end_ns,
        ) {
            if self.takes_seeks_after_end() {
                self.end_segment(segment_end_ns);
            }
        }
        if self.phase == Phase::SegmentDone {
            // a parked source restarts for the app's loop seek, after a shutdown the stream ends here
            self.wait_for_seek_or_shutdown().await;
            return Ok(self.poll_request());
        }
        if !awaiting_flush {
            return Ok(false);
        }
        if self.takes_seeks_after_end() {
            return Ok(true);
        }
        g2g_core::g2g_error!(
            Target::category(LOG_CATEGORY),
            "the stream ended before its source repositioned for the seek, the seek is not served"
        );
        Err(G2gError::SeekRefused)
    }

    pub(crate) fn app_seek_pending(&self) -> bool {
        self.app.as_ref().is_some_and(SeekController::has_pending)
    }

    // the run keeps the source parked after the end of the stream, so a seek can still restart it
    pub(crate) fn takes_seeks_after_end(&self) -> bool {
        self.app
            .as_ref()
            .is_some_and(SeekController::takes_seeks_after_end)
    }

    // nothing reaches the demuxer after the end, so it waits here for the app's seek or the run's end
    pub(crate) async fn wait_for_seek_or_shutdown(&self) {
        if let Some(app) = &self.app {
            app.wait_for_seek().await;
        }
    }

    // the source stays parked after the end only when a seek can restart it, so the stream ends here first
    pub(crate) async fn end_and_wait_for_seek(
        &mut self,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if !self.takes_seeks_after_end() {
            return Ok(());
        }
        out.push(PipelinePacket::Eos).await?;
        self.wait_for_seek_or_shutdown().await;
        self.poll_request();
        Ok(())
    }

    pub(crate) async fn end_ports_and_wait_for_seek(
        &self,
        port_count: usize,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if !self.takes_seeks_after_end() {
            return Ok(());
        }
        for port in 0..port_count {
            out.push_to(port, PipelinePacket::Eos).await?;
        }
        self.wait_for_seek_or_shutdown().await;
        Ok(())
    }

    /// Whether the demuxer should ignore input now (awaiting the upstream flush,
    /// so the in-flight pre-seek bytes must not produce output).
    pub(crate) fn dropping_input(&self) -> bool {
        matches!(
            self.phase,
            Phase::AwaitingFlush { .. } | Phase::PastStop { .. } | Phase::SegmentDone
        )
    }

    /// Handle a `Flush` packet, after which the caller resets its parser. The
    /// upstream flush we asked for advances to discarding. Returns whether the
    /// caller forwards the `Flush` downstream, which a non-flushing seek's
    /// upstream flush is not, so playback carries on through it.
    pub(crate) fn on_flush(&mut self) -> bool {
        let mut forward = true;
        if let Phase::AwaitingFlush { target } = self.phase {
            g2g_core::g2g_debug!(
                Target::category(LOG_CATEGORY),
                "flushed, discarding units before {target:?}"
            );
            self.phase = Phase::Discarding { target };
            forward = self.seek_flushes;
        }
        if let Phase::PastStop { .. } = self.phase {
            self.phase = Phase::PastStop {
                end_flush_pending: false,
            };
            forward = false;
        }
        self.forget_kept_units();
        self.segment = StreamSegment::Unsent;
        forward
    }

    fn forget_kept_units(&mut self) {
        self.ports.clear();
        self.reached_target_ns = None;
    }

    fn port_discard(&mut self, port: usize) -> &mut PortDiscard<U> {
        if self.ports.len() <= port {
            self.ports.resize_with(port + 1, || PortDiscard {
                kept: Vec::new(),
                reached_target: false,
                passed_stop: false,
                latest_pts_ns: None,
                shortest_step_ns: None,
            });
        }
        &mut self.ports[port]
    }

    fn port_target_ns(&self, port: usize) -> Option<u64> {
        let reached = self
            .ports
            .get(port)
            .is_some_and(|discard| discard.reached_target);
        self.reached_target_ns
            .filter(|_| !reached && self.phase == Phase::Idle)
    }

    /// Classify a decoded `unit` of output `port` by its `pts_ns` and whether it
    /// is a keyframe. Idle emits it. While discarding, a keyframe at or before
    /// the target restarts the port's kept units, and the port's first unit at or
    /// after the target releases them. The first port to get there also releases
    /// the segment start, after which the helper is idle.
    pub(crate) fn admit(
        &mut self,
        port: usize,
        pts_ns: u64,
        keyframe: bool,
        unit: U,
    ) -> Admitted<U> {
        self.admit_reordered(port, pts_ns, pts_ns, keyframe, unit)
    }

    // for a unit that can decode ahead of ones presenting before it
    pub(crate) fn admit_reordered(
        &mut self,
        port: usize,
        pts_ns: u64,
        dts_ns: u64,
        keyframe: bool,
        unit: U,
    ) -> Admitted<U> {
        let seek_target_ns = self.discard_target_ns(pts_ns);
        let Some(target_ns) = seek_target_ns.or_else(|| self.port_target_ns(port)) else {
            return self.pass(port, pts_ns, dts_ns, unit);
        };
        let preroll_ns = self.prerolls_ns.get(port).copied().unwrap_or(0);
        let decode_start_ns = target_ns.saturating_sub(preroll_ns);
        let discard = self.port_discard(port);
        discard.note_pts(pts_ns);
        let kept = &mut discard.kept;
        if keyframe && pts_ns <= decode_start_ns {
            kept.clear();
        } else if kept.is_empty() && !keyframe {
            return Admitted::empty();
        }
        if pts_ns < target_ns && kept.len() < KEPT_UNITS_MAX {
            kept.push(unit);
            return Admitted::empty();
        }
        if seek_target_ns.is_some() {
            return self.reach_target(port, target_ns, pts_ns, unit);
        }
        let discard = self.port_discard(port);
        discard.reached_target = true;
        Admitted::release(None, core::mem::take(&mut discard.kept), Some(unit))
    }

    // no unit follows the last one, which plays when the target is ahead of its end
    pub(crate) fn admit_last_unit(&mut self, port: usize, end_ns: u64) -> Admitted<U> {
        let target_ns = self.discard_target_ns(end_ns);
        let Some(target_ns) = target_ns.filter(|target_ns| *target_ns < end_ns) else {
            return Admitted::empty();
        };
        match self.port_discard(port).kept.pop() {
            Some(last) => {
                let admitted = self.reach_target(port, target_ns, target_ns, last);
                self.position_ns = Some(end_ns);
                admitted
            }
            None => Admitted::empty(),
        }
    }

    // At the end of the stream, for each port: what it kept plays when the target is ahead of its last unit's end.
    pub(crate) fn admit_end(&mut self, port: usize) -> Admitted<U> {
        let discard = self.port_discard(port);
        let (Some(last), Some(latest_pts_ns)) = (discard.kept.last(), discard.latest_pts_ns) else {
            return Admitted::empty();
        };
        let end_ns = latest_pts_ns.saturating_add(discard.lasts_ns(last));
        if matches!(self.phase, Phase::Discarding { .. }) {
            return self.admit_last_unit(port, end_ns);
        }
        let covers_target = self
            .port_target_ns(port)
            .is_some_and(|target_ns| target_ns < end_ns);
        if !covers_target {
            return Admitted::empty();
        }
        Admitted::release(None, self.release_kept(port, end_ns), None)
    }

    // a port with no unit up to `until_ns` reaches the target without one, so what it kept goes out
    pub(crate) fn release_kept(&mut self, port: usize, until_ns: u64) -> Vec<U> {
        if !self
            .port_target_ns(port)
            .is_some_and(|target_ns| until_ns >= target_ns)
        {
            return Vec::new();
        }
        let discard = self.port_discard(port);
        discard.reached_target = true;
        core::mem::take(&mut discard.kept)
    }

    // for a stream of units that each decode once the decoder has seen the `preroll` units before them
    pub(crate) fn admit_with_preroll(
        &mut self,
        pts_ns: u64,
        preroll: usize,
        unit: U,
    ) -> Admitted<U> {
        let Some(target_ns) = self.discard_target_ns(pts_ns) else {
            return self.pass(0, pts_ns, pts_ns, unit);
        };
        if pts_ns >= target_ns {
            return self.reach_target(0, target_ns, pts_ns, unit);
        }
        // the last unit before the target can hold it, so it stays with the units it needs
        let kept = &mut self.port_discard(0).kept;
        kept.push(unit);
        let unneeded = kept.len().saturating_sub(preroll + 1);
        kept.drain(..unneeded);
        Admitted::empty()
    }

    // for a buffer of samples cut anywhere, which holds the target when it ends after it
    pub(crate) fn admit_samples(&mut self, pts_ns: u64, end_ns: u64, unit: U) -> Admitted<U> {
        let Some(target_ns) = self.discard_target_ns(pts_ns) else {
            return self.pass(0, pts_ns, pts_ns, unit);
        };
        if end_ns <= target_ns {
            return Admitted::empty();
        }
        self.reach_target(0, target_ns, pts_ns, unit)
    }

    // the pts a seek in flight discards up to, `pts_ns` is the stream start when nothing set it yet
    pub(crate) fn discard_target_ns(&mut self, pts_ns: u64) -> Option<u64> {
        let stream_start_ns = *self.stream_start_ns.get_or_insert(pts_ns);
        match self.phase {
            Phase::Idle
            | Phase::AwaitingFlush { .. }
            | Phase::PastStop { .. }
            | Phase::SegmentDone => None,
            Phase::Discarding {
                target: SeekTarget::Pts(target_ns),
            } => Some(target_ns),
            Phase::Discarding {
                target: SeekTarget::FromStreamStart(target_ns),
            } => Some(target_ns.saturating_add(stream_start_ns)),
        }
    }

    // a unit outside a seek goes out, except one parsed from the bytes before the flush
    fn pass(&mut self, port: usize, pts_ns: u64, dts_ns: u64, unit: U) -> Admitted<U> {
        if self.dropping_input() {
            return Admitted::empty();
        }
        let stop_ns = self.sent_segment.stop.unwrap_or(u64::MAX);
        if dts_ns > stop_ns {
            self.port_discard(port).passed_stop = true;
            let passed = self.ports.iter().filter(|port| port.passed_stop).count();
            // a sparse or shorter track can have no unit past the stop
            if passed < self.port_count && dts_ns - stop_ns <= MAX_INTERLEAVE_NS {
                return Admitted::empty();
            }
            if self.segment_mode {
                self.end_segment(stop_ns);
            } else {
                self.end_at_stop(dts_ns);
            }
            return Admitted::empty();
        }
        let discard = self.port_discard(port);
        discard.note_pts(pts_ns);
        let end_ns = pts_ns.saturating_add(discard.lasts_ns(&unit));
        self.position_ns = self.position_ns.max(Some(end_ns));
        Admitted::emit(unit)
    }

    // a seek to the end makes the source flush and end the stream, so the demuxer ends through its Eos path
    fn end_at_stop(&mut self, dts_ns: u64) {
        let stream_len = self.upstream_len();
        g2g_core::g2g_debug!(
            Target::category(LOG_CATEGORY),
            "a unit at {} passed the segment stop, ending the stream",
            ClockTime(dts_ns)
        );
        // without a length the source reads on to its end, and the dropped units cost only the reads
        if let (Some(upstream), Some(stream_len)) = (&self.upstream, stream_len) {
            upstream.seek(Seek::flush_to(stream_len));
        }
        self.keep_state = false;
        self.forget_kept_units();
        self.phase = Phase::PastStop {
            end_flush_pending: stream_len.is_some(),
        };
    }

    // the next loop's running time counts on from `end_pts_ns`, so a gapless loop advances by the whole span
    fn end_segment(&mut self, end_pts_ns: u64) {
        let stream_start_ns = self
            .stream_start_ns
            .expect("a unit out before the segment end set the stream start");
        let position_ns = end_pts_ns.saturating_sub(stream_start_ns);
        g2g_core::g2g_debug!(
            Target::category(LOG_CATEGORY),
            "the segment ended at {}, posting segment-done",
            ClockTime(position_ns)
        );
        if let Some(app) = &self.app {
            app.notify_segment_done(position_ns);
        }
        self.position_ns = Some(end_pts_ns);
        self.forget_kept_units();
        self.phase = Phase::SegmentDone;
    }

    fn reach_target(&mut self, port: usize, target_ns: u64, pts_ns: u64, unit: U) -> Admitted<U> {
        let stream_start_ns = self
            .stream_start_ns
            .expect("discard_target_ns set the stream start");
        g2g_core::g2g_debug!(
            Target::category(LOG_CATEGORY),
            "reached the seek target at {}, releasing {} units from the first one it needs",
            ClockTime(target_ns),
            self.port_discard(port).kept.len() + 1
        );
        let (stop_type, stop) = match self.seek_stop {
            (SeekType::Set, stop_ns) => (SeekType::Set, stop_ns.saturating_add(stream_start_ns)),
            (stop_type, stop_ns) => (stop_type, stop_ns),
        };
        let target = Seek {
            flags: if self.seek_flushes {
                SeekFlags::FLUSH
            } else {
                SeekFlags::NONE
            },
            rate: self.seek_rate,
            stop_type,
            stop,
            ..Seek::flush_to(target_ns)
        };
        let segment = match self.position_ns {
            Some(position_ns) => segment_after_seek(self.sent_segment, position_ns, &target),
            // nothing went out before this seek, so running time starts at 0 either way
            None => Segment::for_flush_seek(&target, None),
        };
        let segment = with_stream_time(segment, stream_start_ns);
        // a seek to 0 before the first unit opens the stream as playback does, so a B frame presenting earlier lowers it
        let opens_the_stream = self.phase
            == Phase::Discarding {
                target: SeekTarget::FromStreamStart(0),
            };
        self.phase = Phase::Idle;
        self.segment = if opens_the_stream {
            StreamSegment::AtStreamStart {
                start_ns: target_ns,
                sent: segment,
            }
        } else {
            StreamSegment::Fixed
        };
        self.sent_segment = segment;
        let lasts_ns = self.port_discard(port).lasts_ns(&unit);
        self.position_ns = Some(pts_ns.saturating_add(lasts_ns));
        self.reached_target_ns = Some(target_ns);
        let discard = self.port_discard(port);
        discard.reached_target = true;
        Admitted::release(
            Some(segment),
            core::mem::take(&mut discard.kept),
            Some(unit),
        )
    }
}

// ffmpeg reads this much from the end of a file first for its timestamps
const TAIL_READ_LEN: u64 = 250_000;

// the last bytes of a stream, read through a byte seek before playback starts, for a duration the container stores nowhere
#[derive(Debug, Default)]
pub(crate) enum TailRead {
    #[default]
    Unstarted,
    // the seek to the tail is in flight, input before its Flush is dropped
    Seeking,
    Reading(Vec<u8>),
    // the seek back to byte 0 is in flight
    Returning,
    Done,
}

impl TailRead {
    // true when the bytes belong to the tail read, so the demuxer does not parse them
    pub(crate) fn takes_bytes<U: SeekUnit>(&mut self, seek: &DemuxSeek<U>, bytes: &[u8]) -> bool {
        match self {
            Self::Unstarted => {
                let Some(stream_len) = seek.upstream_len().filter(|_| seek.takes_seeks_after_end())
                else {
                    *self = Self::Done;
                    return false;
                };
                self.seek_from(seek, stream_len.saturating_sub(TAIL_READ_LEN));
                true
            }
            Self::Seeking | Self::Returning => true,
            Self::Reading(tail) => {
                tail.extend_from_slice(bytes);
                true
            }
            Self::Done => false,
        }
    }

    pub(crate) fn seek_from<U: SeekUnit>(&mut self, seek: &DemuxSeek<U>, offset: u64) {
        seek.seek_upstream(offset);
        *self = Self::Seeking;
    }

    // true for the Flush that answers one of this read's seeks
    pub(crate) fn takes_flush(&mut self) -> bool {
        match self {
            Self::Seeking => *self = Self::Reading(Vec::new()),
            Self::Returning => *self = Self::Done,
            Self::Unstarted | Self::Reading(_) | Self::Done => return false,
        }
        true
    }

    // the tail, at the Eos that ends its read, once the source is asked to seek back to byte 0
    pub(crate) fn take_tail<U: SeekUnit>(&mut self, seek: &DemuxSeek<U>) -> Option<Vec<u8>> {
        let tail = self.finish_read()?;
        seek.seek_upstream(0);
        *self = Self::Returning;
        Some(tail)
    }

    // finish the read without repositioning, for a caller that will consult the tail first
    pub(crate) fn finish_read(&mut self) -> Option<Vec<u8>> {
        let Self::Reading(tail) = self else {
            return None;
        };
        let tail = core::mem::take(tail);
        *self = Self::Done;
        Some(tail)
    }

    pub(crate) fn in_flight(&self) -> bool {
        matches!(self, Self::Seeking | Self::Reading(_) | Self::Returning)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use g2g_core::runtime::{block_on, SeekController, SeekOutcome};

    const TARGET_NS: u64 = 5_000;

    impl SeekUnit for u64 {
        fn duration_ns(&self) -> u64 {
            0
        }
    }

    fn units(admitted: Admitted<u64>) -> (Option<u64>, Vec<u64>) {
        (
            admitted.segment.map(|segment| segment.start),
            admitted.collect(),
        )
    }

    fn discarding_to_target(stream_start_ns: u64) -> DemuxSeek<u64> {
        let app = SeekController::new();
        let mut s = DemuxSeek::default();
        s.with(app.clone(), SeekController::new());
        s.note_stream_start(stream_start_ns);
        app.seek(Seek::flush_to(TARGET_NS));
        assert!(s.poll_request(), "a pending flushing seek starts the cycle");
        assert!(s.on_flush());
        s
    }

    #[test]
    fn an_eos_before_the_flush_of_a_taken_seek_fails() {
        let app = SeekController::new();
        let mut s: DemuxSeek<u64> = DemuxSeek::default();
        s.with(app.clone(), SeekController::new());
        assert_eq!(block_on(s.eos_before_flush(s.dropping_input())), Ok(false));
        app.seek(Seek::flush_to(TARGET_NS));
        assert!(s.poll_request());
        assert_eq!(
            block_on(s.eos_before_flush(s.dropping_input())),
            Err(G2gError::SeekRefused),
            "a source that ended at this Eos never repositions"
        );
    }

    #[test]
    fn a_target_inside_the_last_unit_is_reached_at_the_end() {
        const LAST_PTS_NS: u64 = TARGET_NS - 10;
        for (end_ns, reached) in [(TARGET_NS + 10, true), (TARGET_NS, false)] {
            let app = SeekController::new();
            let mut s = DemuxSeek::default();
            s.with(app.clone(), SeekController::new());
            s.note_stream_start(0);
            app.seek(Seek::flush_to(TARGET_NS));
            assert!(s.poll_request());
            assert!(s.on_flush());
            assert_eq!(
                units(s.admit(0, LAST_PTS_NS, true, LAST_PTS_NS)),
                (None, vec![])
            );
            let expected = if reached {
                (Some(TARGET_NS), vec![LAST_PTS_NS])
            } else {
                (None, vec![])
            };
            assert_eq!(units(s.admit_last_unit(0, end_ns)), expected);
        }
    }

    #[test]
    fn a_unit_past_the_seek_stop_seeks_the_source_to_its_end() {
        const STREAM_START_NS: u64 = 1_000;
        const STOP_NS: u64 = 8_000;
        const STREAM_LEN: u64 = 4_096;
        let app = SeekController::new();
        let upstream = SeekController::new();
        upstream.set_stream_len(STREAM_LEN);
        let mut s = DemuxSeek::default();
        s.with(app.clone(), upstream.clone());
        s.note_stream_start(STREAM_START_NS);
        app.seek(Seek {
            stop_type: SeekType::Set,
            stop: STOP_NS,
            ..Seek::flush_to(TARGET_NS)
        });
        assert!(s.poll_request());
        assert_eq!(upstream.take_seek(Ok).map(|seek| seek.start), Some(0));
        assert!(s.on_flush());

        let target_pts_ns = TARGET_NS + STREAM_START_NS;
        let stop_pts_ns = STOP_NS + STREAM_START_NS;
        let reached = s.admit(0, target_pts_ns, true, target_pts_ns);
        assert_eq!(
            reached.segment.and_then(|segment| segment.stop),
            Some(stop_pts_ns)
        );
        assert_eq!(
            units(s.admit(0, stop_pts_ns, false, stop_pts_ns)).1,
            vec![stop_pts_ns]
        );
        assert_eq!(units(s.admit(0, stop_pts_ns + 1, false, 0)), (None, vec![]));
        assert!(s.dropping_input());
        assert!(!s.is_seeking(), "a new seek can start after the stop");
        assert_eq!(
            upstream.take_seek(Ok).map(|seek| seek.start),
            Some(STREAM_LEN)
        );
        assert_eq!(
            block_on(s.eos_before_flush(s.dropping_input())),
            Ok(false),
            "a source that ended first ends the stream"
        );
        assert!(
            !s.on_flush(),
            "the flush of the seek to the end stays upstream"
        );
    }

    #[test]
    fn a_segment_seek_posts_segment_done_at_its_stop_and_takes_the_loop_seek() {
        const STOP_NS: u64 = 8_000;
        let app = SeekController::new();
        let upstream = SeekController::new();
        upstream.set_stream_len(4_096);
        let mut s = DemuxSeek::default();
        s.with(app.clone(), upstream.clone());
        s.note_stream_start(0);
        let segment_seek = |flags: SeekFlags| Seek {
            flags: flags | SeekFlags::SEGMENT,
            stop_type: SeekType::Set,
            stop: STOP_NS,
            ..Seek::flush_to(TARGET_NS)
        };
        app.seek(segment_seek(SeekFlags::FLUSH));
        assert!(s.poll_request());
        upstream.take_seek(Ok);
        assert!(s.on_flush());
        assert!(s.admit(0, TARGET_NS, true, TARGET_NS).segment.is_some());
        assert_eq!(units(s.admit(0, STOP_NS + 1, false, 0)), (None, vec![]));
        assert_eq!(app.take_segment_done(), Some(STOP_NS));
        assert!(s.dropping_input());
        assert!(
            !upstream.has_pending(),
            "the source is held, not sent to its end"
        );

        app.seek(segment_seek(SeekFlags::NONE));
        block_on(s.hold_at_segment_end());
        assert!(s.poll_request(), "the loop seek restarts the source");
        assert_eq!(upstream.take_seek(Ok).map(|seek| seek.start), Some(0));
        assert!(
            !s.on_flush(),
            "a non-flushing loop keeps its flush upstream"
        );
    }

    #[test]
    fn a_segment_ends_once_every_port_decodes_past_its_stop() {
        const STOP_NS: u64 = 8_000;
        const FRAME_NS: u64 = 100;
        const VIDEO: usize = 0;
        const AUDIO: usize = 1;
        let segment_out = || {
            let app = SeekController::new();
            let mut s = DemuxSeek::for_ports(2);
            s.with(app.clone(), SeekController::new());
            s.note_stream_start(0);
            app.seek(Seek {
                flags: SeekFlags::FLUSH | SeekFlags::SEGMENT,
                stop_type: SeekType::Set,
                stop: STOP_NS,
                ..Seek::flush_to(TARGET_NS)
            });
            assert!(s.poll_request());
            assert!(s.on_flush());
            assert_eq!(units(s.admit(VIDEO, TARGET_NS, true, 0)).1, vec![0]);
            assert_eq!(units(s.admit(AUDIO, TARGET_NS, true, 1)).1, vec![1]);
            (s, app)
        };

        let (mut s, app) = segment_out();
        let after_stop = STOP_NS + 2 * FRAME_NS;
        // shown after the stop, and the picture shown before the stop decodes from it
        let reference = s.admit_reordered(VIDEO, after_stop, STOP_NS - FRAME_NS, false, 2);
        assert_eq!(units(reference).1, vec![2]);
        let last_shown = s.admit_reordered(VIDEO, STOP_NS - FRAME_NS, STOP_NS, false, 3);
        assert_eq!(units(last_shown).1, vec![3]);
        assert_eq!(units(s.admit(VIDEO, after_stop, false, 4)), (None, vec![]));
        assert_eq!(app.take_segment_done(), None, "the sound goes on");
        assert_eq!(units(s.admit(AUDIO, STOP_NS, true, 5)).1, vec![5]);
        assert_eq!(units(s.admit(AUDIO, after_stop, true, 6)), (None, vec![]));
        assert_eq!(app.take_segment_done(), Some(STOP_NS));

        // a port with nothing past the stop does not hold the segment open for long
        let (mut s, app) = segment_out();
        let interleaved = STOP_NS + MAX_INTERLEAVE_NS;
        assert_eq!(units(s.admit(VIDEO, interleaved, true, 7)), (None, vec![]));
        assert_eq!(app.take_segment_done(), None);
        assert_eq!(
            units(s.admit(VIDEO, interleaved + 1, true, 8)),
            (None, vec![])
        );
        assert_eq!(app.take_segment_done(), Some(STOP_NS));
    }

    #[test]
    fn an_edge_counted_from_the_end_is_refused() {
        let app = SeekController::new();
        let mut s: DemuxSeek<u64> = DemuxSeek::default();
        s.with(app.clone(), SeekController::new());
        let ticket = app.seek(Seek {
            stop_type: SeekType::End,
            ..Seek::flush_to(TARGET_NS)
        });
        assert!(!s.poll_request());
        assert_eq!(
            ticket.outcome(),
            Some(SeekOutcome::Refused(SeekRefusal::UnknownDuration))
        );
    }

    #[test]
    fn idle_admits_everything() {
        let mut s = DemuxSeek::default();
        assert_eq!(units(s.admit(0, 0, false, 1)), (None, vec![1]));
        assert_eq!(units(s.admit(0, 1000, true, 2)), (None, vec![2]));
        assert!(!s.dropping_input());
    }

    #[test]
    fn full_seek_cycle_releases_from_the_keyframe_before_the_target() {
        let app = SeekController::new();
        let upstream = SeekController::new();
        let upstream_src = upstream.clone();
        let mut s = DemuxSeek::default();
        s.with(app.clone(), upstream);

        app.seek(Seek::flush_to(TARGET_NS));
        assert!(s.poll_request(), "a pending flushing seek starts the cycle");
        // The upstream source sees a byte-seek to offset 0.
        assert_eq!(upstream_src.take_seek(Ok).map(|k| k.start), Some(0));
        // Awaiting the flush: input is dropped and units are not emitted.
        assert!(s.dropping_input());
        assert_eq!(units(s.admit(0, 0, true, 0)), (None, vec![]));

        assert!(s.on_flush());
        assert!(!s.dropping_input());
        assert_eq!(units(s.admit(0, 0, true, 0)), (None, vec![]));
        assert_eq!(units(s.admit(0, 1_000, false, 1_000)), (None, vec![]));
        // a later keyframe before the target restarts the kept units
        assert_eq!(units(s.admit(0, 4_000, true, 4_000)), (None, vec![]));
        assert_eq!(units(s.admit(0, 4_500, false, 4_500)), (None, vec![]));
        assert_eq!(
            units(s.admit(0, 6_000, false, 6_000)),
            (Some(TARGET_NS), vec![4_000, 4_500, 6_000]),
            "the first unit at or after the target releases the kept ones"
        );
        // reordered B frames below the target follow in decode order, the segment clips them
        assert_eq!(units(s.admit(0, 4_800, false, 4_800)), (None, vec![4_800]));
    }

    #[test]
    fn units_before_the_first_keyframe_never_go_out() {
        let mut s = discarding_to_target(0);
        assert_eq!(units(s.admit(0, 1_000, false, 1_000)), (None, vec![]));
        assert_eq!(units(s.admit(0, 6_000, false, 6_000)), (None, vec![]));
        assert_eq!(
            units(s.admit(0, 7_000, true, 7_000)),
            (Some(TARGET_NS), vec![7_000]),
            "a landing past the target resumes on its first keyframe"
        );
    }

    #[test]
    fn the_unit_holding_the_target_goes_out_with_the_units_it_needs() {
        let mut s = discarding_to_target(0);
        for (pts, preroll) in [(1_000, 0), (2_000, 0), (3_000, 1), (4_000, 1)] {
            assert_eq!(
                units(s.admit_with_preroll(pts, preroll, pts)),
                (None, vec![])
            );
        }
        assert_eq!(
            units(s.admit_with_preroll(TARGET_NS + 500, 0, TARGET_NS + 500)),
            (Some(TARGET_NS), vec![3_000, 4_000, TARGET_NS + 500]),
            "the unit at 4000 holds the target and needs the one before it"
        );
        assert_eq!(
            units(s.admit_with_preroll(6_000, 0, 6_000)),
            (None, vec![6_000])
        );
    }

    #[test]
    fn a_keyframe_on_the_target_starts_there() {
        let mut s = discarding_to_target(0);
        assert_eq!(units(s.admit(0, 0, true, 0)), (None, vec![]));
        assert_eq!(
            units(s.admit(0, TARGET_NS, true, TARGET_NS)),
            (Some(TARGET_NS), vec![TARGET_NS])
        );
    }

    #[test]
    fn a_long_run_without_keyframes_releases_early() {
        let mut s = discarding_to_target(0);
        assert_eq!(units(s.admit(0, 0, true, 0)), (None, vec![]));
        for unit in 1..KEPT_UNITS_MAX as u64 {
            assert_eq!(units(s.admit(0, 1, false, unit)), (None, vec![]));
        }
        let (segment_start, released) = units(s.admit(0, 1, false, KEPT_UNITS_MAX as u64));
        assert_eq!(segment_start, Some(TARGET_NS));
        assert_eq!(released, (0..=KEPT_UNITS_MAX as u64).collect::<Vec<_>>());
    }

    #[test]
    fn the_target_counts_from_the_first_unit() {
        const STREAM_START_NS: u64 = 1_000;
        let mut s = discarding_to_target(STREAM_START_NS);
        // a later unit does not move the start
        s.note_stream_start(0);
        assert_eq!(units(s.admit(0, STREAM_START_NS, true, 0)), (None, vec![]));
        assert_eq!(
            units(s.admit(0, TARGET_NS, false, 1)),
            (None, vec![]),
            "the target pts is the start plus the seek time"
        );
        assert_eq!(
            units(s.admit(0, TARGET_NS + STREAM_START_NS, false, 2)),
            (Some(TARGET_NS + STREAM_START_NS), vec![0, 1, 2])
        );
    }

    #[test]
    fn segments_count_stream_time_from_the_stream_start() {
        const STREAM_START_NS: u64 = 1_000;
        let mut s = discarding_to_target(STREAM_START_NS);
        s.admit(0, STREAM_START_NS, true, 0);
        let resume = s
            .admit(0, TARGET_NS + STREAM_START_NS, false, 1)
            .segment
            .expect("the seek resumes");
        assert_eq!(resume.to_stream_time(resume.start), Some(TARGET_NS));
        assert_eq!(s.opening_segment(TARGET_NS), None, "the seek opened it");

        s.on_flush();
        let opening = s
            .opening_segment(STREAM_START_NS)
            .expect("a flush reopens the stream");
        assert_eq!(opening.to_stream_time(STREAM_START_NS), Some(0));
        assert_eq!(s.opening_segment(STREAM_START_NS), None);
    }

    #[test]
    fn a_unit_before_the_opening_lowers_it() {
        const OPENING_NS: u64 = 1_000;
        const EARLIER_NS: u64 = 400;
        let mut s: DemuxSeek<u64> = DemuxSeek::default();
        s.note_stream_start(OPENING_NS);
        s.opening_segment(OPENING_NS).expect("the first unit opens");
        assert_eq!(s.lowered_segment(OPENING_NS + 1), None);

        let lowered = s
            .lowered_segment(EARLIER_NS)
            .expect("an earlier unit lowers it");
        assert_eq!(lowered.start, EARLIER_NS);
        assert_eq!(lowered.to_stream_time(EARLIER_NS), Some(0));
        assert_eq!(
            s.stream_start_ns(),
            Some(EARLIER_NS),
            "seek targets count from the lowered start"
        );
    }

    #[test]
    fn an_earlier_second_track_moves_the_seek_target() {
        const VIDEO_START_NS: u64 = 1_000;
        const AUDIO_START_NS: u64 = 400;
        const VIDEO: u64 = 0;
        const AUDIO: u64 = 1;
        let app = SeekController::new();
        let mut s = DemuxSeek::default();
        s.with(app.clone(), SeekController::new());
        app.seek(Seek::flush_to(TARGET_NS));
        assert!(s.poll_request());
        s.on_flush();

        s.note_track_unit(VIDEO, VIDEO_START_NS);
        assert_eq!(units(s.admit(0, VIDEO_START_NS, true, 0)), (None, vec![]));
        s.note_track_unit(AUDIO, AUDIO_START_NS);
        // a later unit of a started track does not move the start
        s.note_track_unit(AUDIO, 0);
        assert_eq!(
            units(s.admit(0, TARGET_NS + VIDEO_START_NS - 1, false, 1)),
            (Some(TARGET_NS + AUDIO_START_NS), vec![0, 1],),
            "the target counts from the audio's start"
        );
    }

    #[test]
    fn an_earlier_second_track_lowers_the_opening() {
        const VIDEO_START_NS: u64 = 1_000;
        const AUDIO_START_NS: u64 = 400;
        let mut s: DemuxSeek<u64> = DemuxSeek::default();
        s.note_track_unit(0, VIDEO_START_NS);
        let opening = s
            .opening_segment(VIDEO_START_NS)
            .expect("the first unit opens");
        assert_eq!(opening.to_stream_time(VIDEO_START_NS), Some(0));
        s.note_track_unit(1, AUDIO_START_NS);

        let lowered = s
            .lowered_segment(VIDEO_START_NS + 1)
            .expect("the audio's start moves stream time");
        assert_eq!(lowered.start, VIDEO_START_NS);
        assert_eq!(
            lowered.to_stream_time(VIDEO_START_NS),
            Some(VIDEO_START_NS - AUDIO_START_NS)
        );
        assert_eq!(s.lowered_segment(VIDEO_START_NS + 2), None);
    }

    #[test]
    fn a_seek_or_restart_segment_is_never_lowered() {
        const STREAM_START_NS: u64 = 1_000;
        let mut s = discarding_to_target(STREAM_START_NS);
        s.admit(0, STREAM_START_NS, true, 0);
        s.admit(0, TARGET_NS + STREAM_START_NS, false, 1)
            .segment
            .expect("the seek resumes");
        assert_eq!(s.lowered_segment(0), None, "the seek's segment stays");

        s.on_flush();
        s.keep_segment();
        assert_eq!(s.opening_segment(STREAM_START_NS), None);
        assert_eq!(s.lowered_segment(0), None, "the restart's segment stays");
    }

    #[test]
    fn an_index_lookup_waits_for_the_stream_start() {
        const STREAM_START_NS: u64 = 1_000;
        const INDEXED_OFFSET: u64 = 4_096;
        let app = SeekController::new();
        let upstream = SeekController::new();
        let mut s: DemuxSeek<u64> = DemuxSeek::default();
        s.with(app.clone(), upstream.clone());

        app.seek(Seek::flush_to(TARGET_NS));
        assert!(s.poll_request_indexed(|_| panic!("no pts to look up yet")));
        assert_eq!(upstream.take_seek(Ok).map(|seek| seek.start), Some(0));
        assert!(!s.keeps_state(), "a re-scan from the file start");
        s.on_flush();
        s.admit(0, STREAM_START_NS, true, 0);
        s.admit(0, TARGET_NS + STREAM_START_NS, true, 1);

        let mut looked_up = None;
        app.seek(Seek::flush_to(TARGET_NS));
        assert!(s.poll_request_indexed(|target_pts_ns| {
            looked_up = Some(target_pts_ns);
            Some(INDEXED_OFFSET)
        }));
        assert_eq!(looked_up, Some(TARGET_NS + STREAM_START_NS));
        assert_eq!(
            upstream.take_seek(Ok).map(|seek| seek.start),
            Some(INDEXED_OFFSET)
        );
        assert!(s.keeps_state());
    }

    #[test]
    fn idle_flush_resets_without_seeking() {
        let mut s = DemuxSeek::default();
        // A plain flush (no seek pending) still asks the caller to reset, but
        // stays idle so normal emission continues.
        assert!(s.on_flush());
        assert_eq!(units(s.admit(0, 0, false, 0)), (None, vec![0]));
    }
}
