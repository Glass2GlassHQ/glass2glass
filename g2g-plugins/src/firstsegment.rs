// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{FrameTiming, OpenedSegment, Segment};

// moves the frames behind a stream's later `Segment`s onto the timeline of its first one, by running time
#[derive(Debug, Clone, Default)]
pub(crate) struct FirstSegmentTimeline {
    first: Option<OpenedSegment>,
    // `None` while the first one is in force
    later: Option<OpenedSegment>,
    has_frames: bool,
}

impl FirstSegmentTimeline {
    pub(crate) fn note_segment(&mut self, segment: Segment) {
        if !self.has_frames {
            self.first = Some(OpenedSegment::new(segment));
            return;
        }
        let in_force = self
            .later
            .as_mut()
            .unwrap_or(self.first.get_or_insert(OpenedSegment::new(Segment::new())));
        if !in_force.take_lowered(segment) {
            self.later = Some(OpenedSegment::new(segment));
        }
    }

    pub(crate) fn move_to_first_segment(&mut self, timing: &mut FrameTiming) {
        let Some(pts_ns) = timing.pts() else {
            return;
        };
        self.has_frames = true;
        let shift_ns = self
            .later
            .zip(self.first)
            .map_or(0, |(later, first)| later.shift_onto(&first));
        timing.pts_ns = u64::try_from((i128::from(pts_ns) + shift_ns).max(0)).unwrap_or(u64::MAX);
    }
}
