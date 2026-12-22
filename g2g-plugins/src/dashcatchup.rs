// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::ClockSync;

use crate::adaptiveseek::AdaptiveTimeline;
use crate::mpd::{Mpd, Period, PlaybackRates};

// the rates in the examples of DASH-IF's Low-Latency Modes for DASH
const DEFAULT_PLAYBACK_RATES: PlaybackRates = PlaybackRates {
    min: 0.96,
    max: 1.04,
};
const LATENCY_TOLERANCE_NS: i64 = 20_000_000;
// a faster rate leaves at least this much time between a segment's arrival and its presentation
const MIN_READY_AHEAD_NS: i64 = 100_000_000;

// where the MPD puts the media of one Period on the encoder's clock, and how far behind it to play
#[derive(Debug, Clone, Copy)]
pub(crate) struct LatencyTarget {
    // the unix time at which the encoder had the first media of the Period
    period_produced_unix: f64,
    target_ns: i64,
    rates: PlaybackRates,
}

impl LatencyTarget {
    pub(crate) fn of(mpd: &Mpd, period: &Period, target_secs: f64) -> Option<Self> {
        let reference_id = mpd
            .service_latency
            .as_ref()
            .and_then(|latency| latency.reference_id);
        let referenced_unix = period.adaptation_sets.iter().find_map(|set| {
            let reference = set
                .producer_reference_times
                .iter()
                .find(|reference| Some(reference.id) == reference_id)?;
            let representation = set.representations.first()?;
            let media_secs =
                reference.presentation_time as f64 / f64::from(representation.timescale().max(1));
            let offset_secs = representation.presentation_time_offset_ns() as f64 / 1e9;
            Some(reference.wall_clock_unix - (media_secs - offset_secs))
        });
        let nominal_unix = || Some(mpd.availability_start_unix? + period.start_secs);
        Some(Self {
            period_produced_unix: referenced_unix.or_else(nominal_unix)?,
            target_ns: (target_secs * 1e9) as i64,
            rates: mpd.playback_rates.unwrap_or(DEFAULT_PLAYBACK_RATES),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct UpcomingSegment {
    pub(crate) period_start_ns: u64,
    pub(crate) period_time_ns: u64,
    pub(crate) duration_ns: u64,
}

impl UpcomingSegment {
    fn presentation_ns(self) -> u64 {
        self.period_start_ns.saturating_add(self.period_time_ns)
    }
}

// the playback rate that brings a live presentation to its target latency
#[derive(Debug)]
pub(crate) struct LatencyControl {
    clock_sync: ClockSync,
    // how long before its presentation the last segment fetched had arrived
    ready_ahead_ns: Option<i64>,
}

impl LatencyControl {
    pub(crate) fn new(clock_sync: ClockSync) -> Self {
        Self {
            clock_sync,
            ready_ahead_ns: None,
        }
    }

    // None until the pipeline plays and the presentation has a timeline
    fn until_presented_ns(&self, timeline: &AdaptiveTimeline, presentation_ns: u64) -> Option<i64> {
        if self.clock_sync.awaits_play_edge() {
            return None;
        }
        let deadline_ns = self
            .clock_sync
            .base_time()
            .saturating_add(timeline.running_ns(presentation_ns)?)
            .saturating_add(self.clock_sync.deadline_latency_ns())
            .saturating_add(self.clock_sync.paused_total_ns());
        Some(deadline_ns.wrapping_sub(self.clock_sync.now_ns()) as i64)
    }

    // `chunked_ns` is how much of the segment was available before its last chunk
    pub(crate) fn segment_arrived(
        &mut self,
        timeline: &AdaptiveTimeline,
        segment: UpcomingSegment,
        chunked_ns: u64,
    ) {
        let last_chunk_ns = chunked_ns.min(segment.duration_ns);
        self.ready_ahead_ns = self.until_presented_ns(
            timeline,
            segment.presentation_ns().saturating_add(last_chunk_ns),
        );
    }

    pub(crate) fn latency_ns(
        &self,
        timeline: &AdaptiveTimeline,
        target: LatencyTarget,
        segment: UpcomingSegment,
        server_now_unix: f64,
    ) -> Option<i64> {
        let until_presented_ns = self.until_presented_ns(timeline, segment.presentation_ns())?;
        let produced_unix = target.period_produced_unix + segment.period_time_ns as f64 / 1e9;
        Some(((server_now_unix - produced_unix) * 1e9) as i64 + until_presented_ns)
    }

    pub(crate) fn rate(
        &self,
        target: LatencyTarget,
        segment: UpcomingSegment,
        latency_ns: i64,
    ) -> f64 {
        let removable_ns = self
            .ready_ahead_ns
            .map_or(0, |ready_ns| (ready_ns - MIN_READY_AHEAD_NS).max(0));
        let excess_ns = (latency_ns - target.target_ns).min(removable_ns);
        if excess_ns.abs() < LATENCY_TOLERANCE_NS || segment.duration_ns == 0 {
            return 1.0;
        }
        let duration_ns = segment.duration_ns as f64;
        let presented_in_ns = duration_ns - excess_ns as f64;
        if presented_in_ns <= 0.0 {
            return target.rates.max;
        }
        (duration_ns / presented_in_ns).clamp(target.rates.min, target.rates.max)
    }
}
