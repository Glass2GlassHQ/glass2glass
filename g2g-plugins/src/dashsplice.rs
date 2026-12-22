// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::time::ticks_to_ns;

use crate::mpegts::PES_CLOCK_HZ;
use crate::scte35::{splice_command, splice_time_ns, SpliceCommand};

// a frame stamped by a coarser clock than the cue starts a few ticks to either side of its splice time
pub(crate) const SPLICE_TOLERANCE_NS: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MediaTime {
    pub(crate) ticks: u64,
    pub(crate) timescale: u32,
}

impl MediaTime {
    pub(crate) const ZERO: Self = Self {
        ticks: 0,
        timescale: 1,
    };

    pub(crate) fn ticks_in(self, timescale: u32) -> u64 {
        (u128::from(self.ticks) * u128::from(timescale) / u128::from(self.timescale)) as u64
    }

    pub(crate) fn as_ns(self) -> u64 {
        ticks_to_ns(self.ticks, self.timescale)
    }

    pub(crate) fn as_secs(self) -> f64 {
        self.ticks as f64 / f64::from(self.timescale)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplicePoint {
    // `None` for a time_signal
    event_id: Option<u32>,
    media_ns: u64,
}

// splice times on the MPD's timeline, which is the tracks' media timeline
#[derive(Debug)]
pub(crate) struct SpliceSchedule {
    // the input whose keyframes decide where a Period starts, the first one a cue arrives on
    pub(crate) lead_input: Option<usize>,
    // soonest first
    points: Vec<SplicePoint>,
    // never empty
    period_starts: Vec<MediaTime>,
    // a cue is sent several times ahead of its splice, and once per rendition
    seen_sections: Vec<Vec<u8>>,
}

impl Default for SpliceSchedule {
    fn default() -> Self {
        Self {
            lead_input: None,
            points: Vec::new(),
            period_starts: Vec::from([MediaTime::ZERO]),
            seen_sections: Vec::new(),
        }
    }
}

impl SpliceSchedule {
    // `cue_pts_ns` and the section's times are pipeline time, and `media_lag_ns` is how far the media timeline runs behind it
    pub(crate) fn add_cue(&mut self, section: &[u8], cue_pts_ns: u64, media_lag_ns: i128) {
        if self.seen_sections.iter().any(|seen| seen == section) {
            return;
        }
        let Some(command) = splice_command(section) else {
            return;
        };
        self.seen_sections.push(section.to_vec());
        match command {
            SpliceCommand::Cancel { event_id } => {
                self.points.retain(|point| point.event_id != Some(event_id));
            }
            SpliceCommand::Splice {
                event_id,
                pts,
                break_duration,
            } => {
                let splice_ns = pts.map_or(cue_pts_ns, |pts| splice_time_ns(pts, cue_pts_ns));
                let media_ns = u64::try_from(i128::from(splice_ns) - media_lag_ns).unwrap_or(0);
                if event_id.is_some() {
                    self.points.retain(|point| point.event_id != event_id);
                }
                self.points.push(SplicePoint { event_id, media_ns });
                if let Some(ended) = break_duration.filter(|ended| ended.auto_return) {
                    self.points.push(SplicePoint {
                        event_id,
                        media_ns: media_ns.saturating_add(ticks_to_ns(ended.ticks, PES_CLOCK_HZ)),
                    });
                }
                self.drop_points_up_to_last_period();
                self.points.sort_by_key(|point| point.media_ns);
            }
        }
    }

    fn drop_points_up_to_last_period(&mut self) {
        let started = self.last_period_start().as_ns() + SPLICE_TOLERANCE_NS;
        self.points.retain(|point| point.media_ns > started);
    }

    fn last_period_start(&self) -> MediaTime {
        *self
            .period_starts
            .last()
            .expect("period_starts is never empty")
    }

    pub(crate) fn next_splice_ns(&self) -> Option<u64> {
        self.points.first().map(|point| point.media_ns)
    }

    pub(crate) fn cancel_all(&mut self) {
        self.points.clear();
    }

    pub(crate) fn start_period(&mut self, start: MediaTime) {
        self.period_starts.push(start);
        self.drop_points_up_to_last_period();
    }

    pub(crate) fn period_count(&self) -> usize {
        self.period_starts.len()
    }

    pub(crate) fn period_start(&self, period: usize) -> Option<MediaTime> {
        self.period_starts.get(period).copied()
    }
}
