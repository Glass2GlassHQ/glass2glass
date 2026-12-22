// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;

use crate::dashsplice::MediaTime;
use crate::mpd::{Representation, SegmentSource, SegmentTemplate};

// every segment of a low-latency Representation starts a whole number of durations after the first of its Period
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SegmentGrid {
    first_number: u64,
    start_ticks: u64,
    duration_ticks: u64,
    pub(crate) longest_chunk_ticks: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ListedSegment {
    pub(crate) period: usize,
    pub(crate) number: u64,
    pub(crate) start_ticks: u64,
    pub(crate) duration_ticks: u64,
    pub(crate) size_bytes: u64,
}

#[derive(Debug, Default)]
pub(crate) struct ChunkedTrack {
    // wall clock of media time zero, had every chunk arrived at the instant its last sample ended
    pub(crate) media_zero_unix: Option<f64>,
    longest_chunk_ticks: u64,
    // by Period, measured on its first segment
    grids: BTreeMap<usize, SegmentGrid>,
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

    pub(crate) fn segment_closed(&mut self, segment: &ListedSegment) {
        self.grids.entry(segment.period).or_insert(SegmentGrid {
            first_number: segment.number,
            start_ticks: segment.start_ticks,
            duration_ticks: segment.duration_ticks,
            longest_chunk_ticks: self.longest_chunk_ticks,
        });
    }

    // `None` until the Period has a whole segment
    pub(crate) fn grid(&self, period: usize) -> Option<&SegmentGrid> {
        self.grids.get(&period)
    }
}

impl SegmentGrid {
    pub(crate) fn is_chunked(&self) -> bool {
        self.longest_chunk_ticks < self.duration_ticks
    }

    // where @duration puts a segment
    fn expected_ticks(&self, period_start: MediaTime, number: u64, timescale: u32) -> f64 {
        period_start.as_secs() * f64::from(timescale)
            + (number - self.first_number) as f64 * self.duration_ticks as f64
    }

    // DASH-IF IOP: a segment starts at most half of @duration away from where @duration puts it
    pub(crate) fn allows(
        &self,
        period_start: MediaTime,
        segment: &ListedSegment,
        timescale: u32,
    ) -> bool {
        let expected_ticks = self.expected_ticks(period_start, segment.number, timescale);
        (segment.start_ticks as f64 - expected_ticks).abs() <= self.duration_ticks as f64 / 2.0
    }

    // the last instant `allows` takes, rounded down
    pub(crate) fn latest_start_ns(
        &self,
        period_start: MediaTime,
        number: u64,
        timescale: u32,
    ) -> u64 {
        let latest_ticks =
            self.expected_ticks(period_start, number, timescale) + self.duration_ticks as f64 / 2.0;
        (latest_ticks / f64::from(timescale) * 1_000_000_000.0) as u64
    }

    pub(crate) fn start_ticks(&self, number: u64) -> u64 {
        self.start_ticks
            .saturating_add((number - self.first_number).saturating_mul(self.duration_ticks))
    }

    // a segment can be requested once its first chunk exists, rounded to a later millisecond
    fn availability_time_offset_secs(&self, timescale: u32) -> f64 {
        let ahead_ticks = self.duration_ticks - self.longest_chunk_ticks;
        (ahead_ticks as f64 / f64::from(timescale) * 1000.0).floor() / 1000.0
    }

    pub(crate) fn chunked_template(&self, listed: SegmentTemplate) -> SegmentTemplate {
        SegmentTemplate {
            availability_time_offset: Some(self.availability_time_offset_secs(listed.timescale)),
            availability_time_complete: false,
            ..listed
        }
    }

    // for a Period that is still growing
    pub(crate) fn open_template(&self, listed: SegmentTemplate) -> SegmentTemplate {
        SegmentTemplate {
            start_number: self.first_number,
            duration: self.duration_ticks,
            timeline: alloc::vec::Vec::new(),
            ..self.chunked_template(listed)
        }
    }
}

// DASH-IF Low-Latency Modes for DASH, 9.X.4.5: the offset is the same for every Representation of a set
pub(crate) fn share_availability_time_offset(representations: &mut [Representation]) {
    let mut offsets: alloc::vec::Vec<&mut f64> = representations
        .iter_mut()
        .filter_map(|representation| match &mut representation.source {
            SegmentSource::Template(template) => template.availability_time_offset.as_mut(),
            _ => None,
        })
        .collect();
    let Some(smallest) = offsets.iter().map(|offset| **offset).reduce(f64::min) else {
        return;
    };
    for offset in &mut offsets {
        **offset = smallest;
    }
}
