// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Seek requests and the playback segment.
//!
//! The pure, `no_std` foundation of the seek track: a [`Seek`] request
//! (`seek(rate, start, stop, flags)`, the GStreamer seek-event analog) and a
//! [`Segment`] (the `GstSegment` analog, TIME format, nanoseconds) carrying the
//! `rate` / `start` / `stop` / `base` / `time` decomposition plus the
//! **running-time** and **stream-time** conversions that AV sync and trick-play
//! depend on. This milestone is data + math only; wiring a `Segment` into the
//! packet stream and a `Seekable` source into the runner (flush-and-resume) is
//! the next milestone.
//!
//! Two timelines, mirroring GStreamer:
//! - **running time** is pipeline-clock time. It is direction- and rate-aware:
//!   playing twice as fast (`rate == 2.0`) advances running time half as much
//!   per buffer, and reverse playback (`rate < 0`) measures from `stop` down.
//!   This is the timeline a sink compares against the clock to schedule.
//! - **stream time** is the position within the media, scaled by
//!   `applied_rate` (the rate already baked into the buffers). Direction-
//!   agnostic: it answers "how far into the asset is this?" for seeking and UI.

use core::num::NonZeroU32;
use core::ops::Range;

use crate::time::{ns_to_ticks, ticks_to_ns};

/// Absolute value of an `f64` without pulling in `std` (`f64::abs` is a `std`
/// method; the `no_std` core has no libm). Used for the rate magnitude.
fn fabs(x: f64) -> f64 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

/// What a seek's `start` / `stop` value means, mirroring `GstSeekType`.
// Closed set: intentionally exhaustive (not #[non_exhaustive]); see STABILITY.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeekType {
    /// Leave this edge of the segment unchanged.
    None,
    /// Set this edge to the absolute value carried by the [`Seek`].
    Set,
    /// Set this edge relative to the end of the stream (the value is an offset
    /// back from the duration; `0` means the very end).
    End,
}

/// Seek modifier flags, a subset of `GstSeekFlags`. A bitset over a `u32` so
/// flags compose with `|` and are queried with [`SeekFlags::contains`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeekFlags(u32);

impl SeekFlags {
    /// No flags.
    pub const NONE: SeekFlags = SeekFlags(0);
    /// Flush the pipeline (discard in-flight data) before repositioning. The
    /// common interactive-seek case; without it the seek accumulates after the
    /// current data drains.
    pub const FLUSH: SeekFlags = SeekFlags(1 << 0);
    /// Seek to the exact position rather than the nearest cheap point.
    pub const ACCURATE: SeekFlags = SeekFlags(1 << 1);
    /// Snap to a key unit (keyframe) at or around the target.
    pub const KEY_UNIT: SeekFlags = SeekFlags(1 << 2);
    /// Emit a `SEGMENT`-done at `stop` instead of running to `Eos` (segment
    /// playback / looping).
    pub const SEGMENT: SeekFlags = SeekFlags(1 << 3);
    /// Trick mode: allow dropping non-key frames for fast scrub.
    pub const TRICKMODE: SeekFlags = SeekFlags(1 << 4);
    /// With `KEY_UNIT`, snap to the key unit at or before the target.
    pub const SNAP_BEFORE: SeekFlags = SeekFlags(1 << 5);
    /// With `KEY_UNIT`, snap to the key unit at or after the target.
    pub const SNAP_AFTER: SeekFlags = SeekFlags(1 << 6);

    /// Whether every flag in `other` is set.
    pub fn contains(self, other: SeekFlags) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The raw bits.
    pub fn bits(self) -> u32 {
        self.0
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn from_known_bits(bits: u32) -> Option<SeekFlags> {
        let known = (1 << 7) - 1;
        (bits & !known == 0).then_some(SeekFlags(bits))
    }
}

impl core::ops::BitOr for SeekFlags {
    type Output = SeekFlags;
    fn bitor(self, rhs: SeekFlags) -> SeekFlags {
        SeekFlags(self.0 | rhs.0)
    }
}

/// A seek request: change the playback `rate` and/or reposition the
/// `[start, stop]` window. The GStreamer seek-event analog. Times are
/// nanoseconds on the stream timeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seek {
    /// Playback rate. `1.0` is normal; `> 1.0` faster, `0 < r < 1` slower,
    /// `< 0` reverse. Must be non-zero.
    pub rate: f64,
    /// Modifier flags.
    pub flags: SeekFlags,
    /// How to interpret `start`.
    pub start_type: SeekType,
    /// New segment start (ns), interpreted per `start_type`.
    pub start: u64,
    /// How to interpret `stop`.
    pub stop_type: SeekType,
    /// New segment stop (ns), interpreted per `stop_type`.
    pub stop: u64,
}

impl Seek {
    /// A flushing seek to an absolute `position` (ns) at normal rate, leaving
    /// `stop` unchanged. The everyday "scrub to here" request.
    pub fn flush_to(position: u64) -> Seek {
        Seek {
            rate: 1.0,
            flags: SeekFlags::FLUSH,
            start_type: SeekType::Set,
            start: position,
            stop_type: SeekType::None,
            stop: 0,
        }
    }

    /// A flushing **reverse** seek over `[start, stop]` (ns) at rate `-1.0`:
    /// playback runs from `stop` down to `start`. The source emits frames in
    /// descending PTS order; the sink maps them to ascending running time
    /// (measured from `stop`, see [`Segment::to_running_time`]). A reverse
    /// segment needs a finite `stop` to measure from, so both edges are `Set`.
    pub fn reverse(start: u64, stop: u64) -> Seek {
        Seek {
            rate: -1.0,
            flags: SeekFlags::FLUSH,
            start_type: SeekType::Set,
            start,
            stop_type: SeekType::Set,
            stop,
        }
    }

    /// Whether this is a flushing seek.
    pub fn is_flush(self) -> bool {
        self.flags.contains(SeekFlags::FLUSH)
    }

    /// Whether playback is reverse (`rate < 0`).
    pub fn is_reverse(self) -> bool {
        self.rate < 0.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeptSamples {
    // indices of per-channel samples, not of interleaved values
    pub range: Range<usize>,
    pub pts_ns: u64,
}

// a stream time at or after the stream start, held at the largest one an i64 holds
pub fn stream_time_ns(ns: u64) -> i64 {
    i64::try_from(ns).unwrap_or(i64::MAX)
}

/// A playback segment (the `GstSegment` analog, TIME format). Describes the
/// portion of the stream currently being played, the rate, and the mapping
/// onto the pipeline running-time clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// Playback rate (sign carries direction).
    pub rate: f64,
    /// Rate already applied to the buffers (scales stream time). Usually `1.0`.
    pub applied_rate: f64,
    /// Running time of the segment's playback start. Accumulates across
    /// non-flushing seeks; resets on a flushing seek.
    pub base: u64,
    /// Earliest valid stream timestamp in the segment (ns).
    pub start: u64,
    /// Latest valid stream timestamp (ns), or `None` for an open-ended segment.
    pub stop: Option<u64>,
    /// Stream time of the segment start (ns), below zero when the segment opens
    /// before the stream start, as a stream whose first DTS precedes its first PTS does.
    pub time: i64,
    /// Current playback position within the segment (ns).
    pub position: u64,
    /// Trick mode: only key units (keyframes) are to be presented, the rest
    /// dropped (the `GST_SEGMENT_FLAG_TRICKMODE_KEY_UNITS` analog). Set from a
    /// seek's `TRICKMODE` flag; a sink honoring it presents only frames whose
    /// [`FrameTiming::keyframe`](crate::frame::FrameTiming) is set.
    pub key_units_only: bool,
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct OpenedSegment {
    opened: Segment,
    // a demuxer lowers the start, which reaches each of its ports at another moment
    lowered: Segment,
}

impl OpenedSegment {
    pub fn new(segment: Segment) -> Self {
        Self {
            opened: segment,
            lowered: segment,
        }
    }

    // whether `segment` only lowered the start of this one
    pub fn take_lowered(&mut self, segment: Segment) -> bool {
        let is_lowered = segment.lowers_start_of(&self.lowered);
        if is_lowered {
            self.lowered = segment;
        }
        is_lowered
    }

    pub fn start_ns(&self) -> u64 {
        self.lowered.start
    }

    pub(crate) fn running_time_at_zero(&self) -> i128 {
        self.lowered.running_time_at_zero()
    }

    // what puts a timestamp under this segment on the timeline of `followed`
    pub fn shift_onto(&self, followed: &Self) -> i128 {
        let of_one_demuxer = [self.opened, self.lowered].into_iter().any(|segment| {
            [followed.opened, followed.lowered]
                .into_iter()
                .any(|other| segment.running_time_at_zero() == other.running_time_at_zero())
        });
        if of_one_demuxer {
            return 0;
        }
        self.running_time_at_zero() - followed.running_time_at_zero()
    }
}

#[cfg(all(feature = "std", feature = "runtime"))]
pub(crate) fn shifted_ns(ns: u64, shift_ns: i128) -> u64 {
    u64::try_from((i128::from(ns) + shift_ns).max(0)).unwrap_or(u64::MAX)
}

impl Segment {
    /// An open-ended, normal-rate segment starting at `0`.
    pub fn new() -> Segment {
        Segment {
            rate: 1.0,
            applied_rate: 1.0,
            base: 0,
            start: 0,
            stop: None,
            time: 0,
            position: 0,
            key_units_only: false,
        }
    }

    /// Whether `ts` (ns, stream timeline) lies within `[start, stop]`.
    pub fn contains(&self, ts: u64) -> bool {
        ts >= self.start && self.stop.is_none_or(|stop| ts <= stop)
    }

    // the stop is exclusive, like an edit list's end
    pub fn presents(&self, pts_ns: u64) -> bool {
        pts_ns == crate::frame::FrameTiming::PTS_NONE
            || (pts_ns >= self.start && self.stop.is_none_or(|stop| pts_ns < stop))
    }

    // the samples of the frame at `pts_ns` that lie inside the segment, the stop exclusive
    pub fn kept_samples(
        &self,
        pts_ns: u64,
        sample_count: usize,
        sample_rate: NonZeroU32,
    ) -> Option<KeptSamples> {
        if pts_ns == crate::frame::FrameTiming::PTS_NONE {
            return (sample_count > 0).then_some(KeptSamples {
                range: 0..sample_count,
                pts_ns,
            });
        }
        let rate = sample_rate.get();
        let samples_until = |edge_ns: u64| {
            let samples = ns_to_ticks(edge_ns.saturating_sub(pts_ns), rate);
            usize::try_from(samples).map_or(sample_count, |samples| samples.min(sample_count))
        };
        let first = samples_until(self.start);
        let end = self.stop.map_or(sample_count, samples_until);
        (first < end).then(|| KeptSamples {
            range: first..end,
            pts_ns: pts_ns.saturating_add(ticks_to_ns(first as u64, rate)),
        })
    }

    /// Map a stream timestamp to **running time** (pipeline-clock ns), or
    /// `None` if `ts` is outside the segment (or the segment is reverse with no
    /// `stop` to measure from). Rate- and direction-aware:
    /// - forward (`rate > 0`): `base + (ts - start) / |rate|`
    /// - reverse (`rate < 0`): `base + (stop - ts) / |rate|`
    pub fn to_running_time(&self, ts: u64) -> Option<u64> {
        if !self.contains(ts) {
            return None;
        }
        let abs_rate = fabs(self.rate);
        if abs_rate == 0.0 {
            return None;
        }
        let span = if self.rate < 0.0 {
            // Reverse needs a finite stop to measure down from.
            self.stop?.checked_sub(ts)?
        } else {
            ts.checked_sub(self.start)?
        };
        let scaled = (span as f64 / abs_rate) as u64;
        Some(self.base.saturating_add(scaled))
    }

    // a demuxer lowers the start of a stream's segment when a later unit presents earlier
    pub(crate) fn lowers_start_of(&self, last: &Segment) -> bool {
        let continued = Segment {
            start: last.start,
            time: last.time,
            position: last.position,
            ..*self
        };
        self.start <= last.start && continued == *last
    }

    // at normal rate, for the segments of streams that play together
    pub(crate) fn running_time_at_zero(&self) -> i128 {
        i128::from(self.base) - i128::from(self.start)
    }

    /// Map a stream timestamp to **stream time** (ns), or `None` if `ts` is
    /// outside the segment or before the stream start. Direction-agnostic,
    /// scaled by `applied_rate`: `time + (ts - start) * |applied_rate|`.
    pub fn to_stream_time(&self, ts: u64) -> Option<u64> {
        if !self.contains(ts) {
            return None;
        }
        let span = ts.checked_sub(self.start)?;
        let scaled = (span as f64 * fabs(self.applied_rate)) as i64;
        u64::try_from(self.time.saturating_add(scaled)).ok()
    }

    /// Clip a buffer's `[b_start, b_stop]` (ns, stream timeline) to the
    /// segment, returning the visible sub-range, or `None` if the buffer falls
    /// entirely outside. `b_stop` is exclusive-ish (a `None` open buffer end is
    /// clipped to the segment `stop`). The GStreamer `gst_segment_clip` analog.
    pub fn clip(&self, b_start: u64, b_stop: Option<u64>) -> Option<(u64, Option<u64>)> {
        // Fully after the segment stop?
        if let Some(seg_stop) = self.stop {
            if b_start >= seg_stop {
                return None;
            }
        }
        // Fully before the segment start?
        if let Some(bs) = b_stop {
            if bs <= self.start {
                return None;
            }
        }
        let out_start = b_start.max(self.start);
        let out_stop = match (b_stop, self.stop) {
            (Some(bs), Some(ss)) => Some(bs.min(ss)),
            (Some(bs), None) => Some(bs),
            (None, Some(ss)) => Some(ss),
            (None, None) => None,
        };
        Some((out_start, out_stop))
    }

    /// Build the fresh segment produced by applying a **flushing** `seek` from
    /// a stream of total `duration` ns (used to resolve `SeekType::End`). The
    /// flushing case resets `base` to `0` (running time restarts after a
    /// flush). `SeekType::None` leaves that edge at its default (`start`
    /// unchanged from `0`, `stop` open). For the non-flushing (accumulating)
    /// seek, which keeps the running-time clock advancing, see
    /// [`accumulate_seek`](Self::accumulate_seek).
    pub fn for_flush_seek(seek: &Seek, duration: Option<u64>) -> Segment {
        // A flushing seek restarts the running-time clock: base = 0. No prior
        // segment is threaded here, so `None` edges resolve to the default
        // (start 0, stop open) as documented above.
        Segment::from_seek(seek, duration, 0, 0, None)
    }

    /// Build the segment produced by a **non-flushing (accumulating)** seek
    /// applied to `self` (the segment in effect when the seek arrives). Unlike a
    /// flushing seek, the running-time clock is NOT reset: the new segment's
    /// `base` is the running time playback has already reached in `self` (its
    /// `base` plus the time elapsed to `self.position`), so downstream running
    /// time stays monotonic across the seek. This is the gapless / segment-seek
    /// case (looping, playlists), the `gst_segment_do_seek` non-flush path. If
    /// `self.position` is somehow outside `self`, `base` falls back to `self.base`
    /// (no negative jump). A `SeekType::None` edge keeps `self`'s current
    /// `start` / `stop` (the "leave this edge unchanged" contract).
    pub fn accumulate_seek(&self, seek: &Seek, duration: Option<u64>) -> Segment {
        let base = self.to_running_time(self.position).unwrap_or(self.base);
        Segment::from_seek(seek, duration, base, self.start, self.stop)
    }

    /// Shared construction for [`for_flush_seek`](Self::for_flush_seek) and
    /// [`accumulate_seek`](Self::accumulate_seek): resolve the seek's edges
    /// (`End` relative to `duration`, `None` keeping the prior edge `prev_start`
    /// / `prev_stop`) and place the segment at running-time `base`.
    fn from_seek(
        seek: &Seek,
        duration: Option<u64>,
        base: u64,
        prev_start: u64,
        prev_stop: Option<u64>,
    ) -> Segment {
        let start = match seek.start_type {
            SeekType::None => prev_start,
            SeekType::Set => seek.start,
            SeekType::End => duration.unwrap_or(0).saturating_sub(seek.start),
        };
        let stop = match seek.stop_type {
            SeekType::None => prev_stop,
            SeekType::Set => Some(seek.stop),
            SeekType::End => Some(duration.unwrap_or(0).saturating_sub(seek.stop)),
        };
        Segment {
            rate: seek.rate,
            applied_rate: 1.0,
            base,
            start,
            stop,
            time: stream_time_ns(start),
            position: start,
            // Trick-mode seeks ask the sink to present key units only.
            key_units_only: seek.flags.contains(SeekFlags::TRICKMODE),
        }
    }
}

impl Default for Segment {
    fn default() -> Self {
        Segment::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_compose_and_query() {
        let f = SeekFlags::FLUSH | SeekFlags::KEY_UNIT;
        assert!(f.contains(SeekFlags::FLUSH));
        assert!(f.contains(SeekFlags::KEY_UNIT));
        assert!(!f.contains(SeekFlags::ACCURATE));
        // contains is subset, so it holds for NONE and for the exact set.
        assert!(f.contains(SeekFlags::NONE));
        assert!(f.contains(SeekFlags::FLUSH | SeekFlags::KEY_UNIT));
    }

    #[test]
    fn flush_to_builds_a_flushing_forward_seek() {
        let s = Seek::flush_to(5_000);
        assert!(s.is_flush());
        assert!(!s.is_reverse());
        assert_eq!(s.start_type, SeekType::Set);
        assert_eq!(s.start, 5_000);
        assert_eq!(s.stop_type, SeekType::None);
    }

    #[test]
    fn running_time_forward_normal_rate() {
        let seg = Segment {
            start: 1_000,
            base: 100,
            ..Segment::new()
        };
        // base + (ts - start) / 1.0
        assert_eq!(seg.to_running_time(1_000), Some(100));
        assert_eq!(seg.to_running_time(3_000), Some(2_100));
        // Before the segment start: outside.
        assert_eq!(seg.to_running_time(500), None);
    }

    #[test]
    fn running_time_scales_with_rate() {
        // 2x: running time advances half as fast.
        let fast = Segment {
            rate: 2.0,
            ..Segment::new()
        };
        assert_eq!(fast.to_running_time(2_000), Some(1_000));
        // 0.5x: running time advances twice as fast.
        let slow = Segment {
            rate: 0.5,
            ..Segment::new()
        };
        assert_eq!(slow.to_running_time(2_000), Some(4_000));
    }

    #[test]
    fn running_time_reverse_measures_from_stop() {
        let seg = Segment {
            rate: -1.0,
            start: 0,
            stop: Some(10_000),
            base: 0,
            ..Segment::new()
        };
        // At stop, running time is base (0); earlier positions are later in
        // running time.
        assert_eq!(seg.to_running_time(10_000), Some(0));
        assert_eq!(seg.to_running_time(6_000), Some(4_000));
        // Outside the segment.
        assert_eq!(seg.to_running_time(11_000), None);
        // Reverse with no stop cannot be measured.
        let open = Segment {
            rate: -1.0,
            stop: None,
            ..Segment::new()
        };
        assert_eq!(open.to_running_time(1_000), None);
    }

    #[test]
    fn stream_time_uses_applied_rate_and_is_direction_agnostic() {
        let seg = Segment {
            start: 1_000,
            time: 50_000,
            applied_rate: 2.0,
            ..Segment::new()
        };
        // time + (ts - start) * |applied_rate|
        assert_eq!(seg.to_stream_time(1_000), Some(50_000));
        assert_eq!(seg.to_stream_time(2_000), Some(52_000));
        assert_eq!(seg.to_stream_time(500), None);
    }

    #[test]
    fn a_segment_opening_before_the_stream_start_reads_zero_there() {
        const OPENING_NS: u64 = 1_000;
        const STREAM_START_NS: u64 = 1_080;
        let seg = Segment {
            start: OPENING_NS,
            time: stream_time_ns(OPENING_NS) - stream_time_ns(STREAM_START_NS),
            ..Segment::new()
        };
        assert_eq!(seg.to_stream_time(STREAM_START_NS), Some(0));
        assert_eq!(
            seg.to_stream_time(OPENING_NS),
            None,
            "before the stream start"
        );
    }

    #[test]
    fn presents_keeps_start_and_drops_stop() {
        let seg = Segment {
            start: 1_000,
            stop: Some(5_000),
            ..Segment::new()
        };
        assert!(!seg.presents(999));
        assert!(seg.presents(1_000));
        assert!(seg.presents(4_999));
        assert!(!seg.presents(5_000));
        assert!(seg.presents(crate::frame::FrameTiming::PTS_NONE));
        assert!(Segment::new().presents(u64::MAX - 1));
    }

    #[test]
    fn kept_samples_trims_the_frames_across_the_edges() {
        const RATE_HZ: u32 = 48_000;
        let rate = NonZeroU32::new(RATE_HZ).unwrap();
        let samples_ns = |samples: u64| ticks_to_ns(samples, RATE_HZ);
        let seg = Segment {
            start: samples_ns(1_500),
            stop: Some(samples_ns(4_000)),
            ..Segment::new()
        };
        let kept = |frame_start: u64| seg.kept_samples(samples_ns(frame_start), 1_024, rate);
        assert_eq!(kept(0), None, "wholly before the start");
        assert_eq!(
            kept(1_024),
            Some(KeptSamples {
                range: 476..1_024,
                pts_ns: seg.start,
            })
        );
        assert_eq!(
            kept(2_048),
            Some(KeptSamples {
                range: 0..1_024,
                pts_ns: samples_ns(2_048),
            })
        );
        assert_eq!(
            kept(3_072),
            Some(KeptSamples {
                range: 0..928,
                pts_ns: samples_ns(3_072),
            })
        );
        assert_eq!(kept(4_000), None, "the stop is exclusive");
        assert_eq!(
            seg.kept_samples(crate::frame::FrameTiming::PTS_NONE, 1_024, rate),
            Some(KeptSamples {
                range: 0..1_024,
                pts_ns: crate::frame::FrameTiming::PTS_NONE,
            })
        );
        assert_eq!(Segment::new().kept_samples(0, 0, rate), None);
    }

    #[test]
    fn clip_trims_to_segment_bounds() {
        let seg = Segment {
            start: 1_000,
            stop: Some(5_000),
            ..Segment::new()
        };
        // Fully inside: unchanged.
        assert_eq!(seg.clip(2_000, Some(3_000)), Some((2_000, Some(3_000))));
        // Straddles the start: trimmed up to start.
        assert_eq!(seg.clip(500, Some(2_000)), Some((1_000, Some(2_000))));
        // Straddles the stop: trimmed down to stop.
        assert_eq!(seg.clip(4_000, Some(9_000)), Some((4_000, Some(5_000))));
        // Open buffer end clips to segment stop.
        assert_eq!(seg.clip(2_000, None), Some((2_000, Some(5_000))));
        // Fully before / fully after: dropped.
        assert_eq!(seg.clip(0, Some(1_000)), None);
        assert_eq!(seg.clip(5_000, Some(6_000)), None);
    }

    #[test]
    fn flush_seek_builds_reset_segment() {
        // Set start, open stop, 2x rate.
        let seek = Seek {
            rate: 2.0,
            flags: SeekFlags::FLUSH,
            start_type: SeekType::Set,
            start: 3_000,
            stop_type: SeekType::None,
            stop: 0,
        };
        let seg = Segment::for_flush_seek(&seek, Some(100_000));
        assert_eq!(seg.rate, 2.0);
        assert_eq!(seg.start, 3_000);
        assert_eq!(seg.stop, None);
        assert_eq!(seg.base, 0, "flushing seek restarts running time");
        assert_eq!(seg.time, 3_000);
        assert_eq!(seg.position, 3_000);

        // SeekType::End resolves against the duration.
        let to_end = Seek {
            rate: 1.0,
            flags: SeekFlags::FLUSH,
            start_type: SeekType::End,
            start: 10_000, // 10us back from the end
            stop_type: SeekType::None,
            stop: 0,
        };
        let seg = Segment::for_flush_seek(&to_end, Some(100_000));
        assert_eq!(seg.start, 90_000);
    }

    #[test]
    fn accumulate_seek_advances_base_by_running_time_reached() {
        // An open-ended normal-rate segment that has played up to position 3_000
        // (running time 3_000, since base=0, start=0, rate=1).
        let current = Segment {
            position: 3_000,
            ..Segment::new()
        };
        assert_eq!(current.to_running_time(current.position), Some(3_000));

        // A non-flushing seek to 8_000: running time must NOT reset.
        let seek = Seek {
            rate: 1.0,
            flags: SeekFlags::NONE,
            start_type: SeekType::Set,
            start: 8_000,
            stop_type: SeekType::None,
            stop: 0,
        };
        let seg = current.accumulate_seek(&seek, None);
        assert_eq!(seg.start, 8_000, "repositioned to the target");
        assert_eq!(
            seg.base, 3_000,
            "base accumulates the running time already played"
        );
        // The first post-seek frame (pts == target) continues at running time
        // 3_000, monotonic with the pre-seek timeline (gapless).
        assert_eq!(seg.to_running_time(8_000), Some(3_000));
    }

    #[test]
    fn accumulate_seek_none_edge_keeps_current_bounds() {
        // A bounded segment [10_000, 100_000): a seek that only repositions
        // start (stop_type None) must keep the existing stop, not open it.
        let current = Segment {
            start: 10_000,
            stop: Some(100_000),
            position: 20_000,
            ..Segment::new()
        };
        let move_start = Seek {
            rate: 1.0,
            flags: SeekFlags::NONE,
            start_type: SeekType::Set,
            start: 50_000,
            stop_type: SeekType::None,
            stop: 0,
        };
        let seg = current.accumulate_seek(&move_start, None);
        assert_eq!(seg.start, 50_000);
        assert_eq!(
            seg.stop,
            Some(100_000),
            "None stop keeps the current segment's stop"
        );

        // Symmetrically, a None start keeps the current start.
        let move_stop = Seek {
            rate: 1.0,
            flags: SeekFlags::NONE,
            start_type: SeekType::None,
            start: 0,
            stop_type: SeekType::Set,
            stop: 80_000,
        };
        let seg2 = current.accumulate_seek(&move_stop, None);
        assert_eq!(
            seg2.start, 10_000,
            "None start keeps the current segment's start"
        );
        assert_eq!(seg2.stop, Some(80_000));
    }

    #[test]
    fn reverse_seek_builds_a_descending_segment_with_ascending_running_time() {
        let seek = Seek::reverse(0, 100_000);
        assert!(seek.is_reverse());
        assert!(seek.is_flush());
        let seg = Segment::for_flush_seek(&seek, None);
        assert_eq!(seg.rate, -1.0);
        assert_eq!(seg.start, 0);
        assert_eq!(seg.stop, Some(100_000));
        // Reverse: the highest PTS plays first (running time 0), the lowest last.
        assert_eq!(seg.to_running_time(100_000), Some(0));
        assert_eq!(seg.to_running_time(75_000), Some(25_000));
        assert_eq!(seg.to_running_time(0), Some(100_000));
        // Outside the range is clipped.
        assert_eq!(seg.to_running_time(150_000), None);
    }

    #[test]
    fn accumulate_seek_keeps_running_time_monotonic_across_a_segment() {
        // Play [0, 5_000), reach the end (position 5_000, running time 5_000),
        // then a non-flushing segment seek loops back to 0.
        let current = Segment {
            start: 0,
            stop: Some(5_000),
            position: 5_000,
            ..Segment::new()
        };
        let loop_back = Seek {
            rate: 1.0,
            flags: SeekFlags::NONE,
            start_type: SeekType::Set,
            start: 0,
            stop_type: SeekType::Set,
            stop: 5_000,
        };
        let seg = current.accumulate_seek(&loop_back, None);
        assert_eq!(
            seg.base, 5_000,
            "the second loop iteration starts at running time 5_000"
        );
        // Frame at stream-time 0 in the new iteration maps to running time 5_000,
        // and stream-time 2_500 to 7_500: the running-time line never goes back.
        assert_eq!(seg.to_running_time(0), Some(5_000));
        assert_eq!(seg.to_running_time(2_500), Some(7_500));
    }
}
