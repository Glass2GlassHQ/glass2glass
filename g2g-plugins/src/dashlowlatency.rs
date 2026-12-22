// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::dashsplice::MediaTime;
use crate::mpd::SegmentTemplate;

// every segment of a low-latency Representation starts a whole number of durations after the first
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SegmentGrid {
    start_ticks: u64,
    duration_ticks: u64,
    longest_chunk_ticks: u64,
}

#[derive(Debug, Default)]
pub(crate) struct ChunkedTrack {
    // wall clock of media time zero, had every chunk arrived at the instant its last sample ended
    media_zero_unix: Option<f64>,
    longest_chunk_ticks: u64,
    // measured on the first segment
    pub(crate) grid: Option<SegmentGrid>,
}

impl ChunkedTrack {
    pub(crate) fn chunk_arrived(
        &mut self,
        arrived_unix: f64,
        end_ticks: u64,
        duration_ticks: u64,
        timescale: u32,
    ) {
        self.media_zero_unix
            .get_or_insert(arrived_unix - end_ticks as f64 / f64::from(timescale));
        self.longest_chunk_ticks = self.longest_chunk_ticks.max(duration_ticks);
    }

    pub(crate) fn segment_closed(&mut self, start_ticks: u64, duration_ticks: u64) {
        self.grid.get_or_insert(SegmentGrid {
            start_ticks,
            duration_ticks,
            longest_chunk_ticks: self.longest_chunk_ticks,
        });
    }
}

impl SegmentGrid {
    pub(crate) fn is_chunked(&self) -> bool {
        self.longest_chunk_ticks < self.duration_ticks
    }

    // DASH-IF IOP: a segment starts at most half of @duration away from where @duration puts it
    pub(crate) fn allows(
        &self,
        presentation_start: MediaTime,
        segments_before: u64,
        start_ticks: u64,
        timescale: u32,
    ) -> bool {
        let expected_ticks = presentation_start.as_secs() * f64::from(timescale)
            + segments_before as f64 * self.duration_ticks as f64;
        (start_ticks as f64 - expected_ticks).abs() <= self.duration_ticks as f64 / 2.0
    }

    pub(crate) fn start_ticks(&self, segments_before: u64) -> u64 {
        self.start_ticks
            .saturating_add(segments_before.saturating_mul(self.duration_ticks))
    }

    // a segment can be requested once its first chunk exists, rounded to a later millisecond
    fn availability_time_offset_secs(&self, timescale: u32) -> f64 {
        let ahead_ticks = self.duration_ticks - self.longest_chunk_ticks;
        (ahead_ticks as f64 / f64::from(timescale) * 1000.0).floor() / 1000.0
    }

    pub(crate) fn segment_template(
        &self,
        listed: SegmentTemplate,
        first_number: u64,
    ) -> SegmentTemplate {
        SegmentTemplate {
            start_number: first_number,
            duration: self.duration_ticks,
            availability_time_offset: Some(self.availability_time_offset_secs(listed.timescale)),
            availability_time_complete: false,
            timeline: alloc::vec::Vec::new(),
            ..listed
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LowLatencyPresentation {
    // the media time the Period starts at
    pub(crate) start: MediaTime,
    pub(crate) availability_start_unix: f64,
}

// `None` until a track has a whole segment
pub(crate) fn low_latency_presentation<'a>(
    tracks: impl Iterator<Item = (&'a ChunkedTrack, u32)>,
) -> Option<LowLatencyPresentation> {
    tracks
        .filter_map(|(track, timescale)| {
            Some(LowLatencyPresentation {
                start: MediaTime {
                    ticks: track.grid?.start_ticks,
                    timescale,
                },
                availability_start_unix: track.media_zero_unix?,
            })
        })
        .reduce(|a, b| LowLatencyPresentation {
            start: if b.start.as_secs() < a.start.as_secs() {
                b.start
            } else {
                a.start
            },
            // the track that arrives last decides when every segment exists
            availability_start_unix: a.availability_start_unix.max(b.availability_start_unix),
        })
        .map(|media| LowLatencyPresentation {
            availability_start_unix: media.availability_start_unix + media.start.as_secs(),
            ..media
        })
}
