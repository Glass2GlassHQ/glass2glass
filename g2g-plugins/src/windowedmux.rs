// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;

use g2g_core::{FrameTiming, OpenedSegment, Segment};

// what puts a timestamp under `own` on the timeline of `followed`, 0 for a stream that has sent no segment
pub(crate) fn shift_onto(own: Option<OpenedSegment>, followed: Option<&OpenedSegment>) -> i128 {
    own.zip(followed)
        .map_or(0, |(own, followed)| own.shift_onto(followed))
}

// returns whether `segment` opens a new timeline, and does not only lower the start of the one in force
pub(crate) fn follow_segment(in_force: &mut Option<OpenedSegment>, segment: Segment) -> bool {
    let only_lowered = in_force
        .as_mut()
        .is_some_and(|in_force| in_force.take_lowered(segment));
    if !only_lowered {
        *in_force = Some(OpenedSegment::new(segment));
    }
    !only_lowered
}

#[derive(Debug)]
pub(crate) struct QueuedPayload<T> {
    pub(crate) timing: FrameTiming,
    pub(crate) segment: Option<OpenedSegment>,
    pub(crate) payload: T,
}

impl<T> QueuedPayload<T> {
    pub(crate) fn pts_under(&self, followed: Option<&OpenedSegment>) -> i128 {
        i128::from(self.timing.pts_ns) + shift_onto(self.segment, followed)
    }
}

// on the timeline of the segment its input is in
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuietPeriod {
    pub(crate) start_ns: i128,
    pub(crate) end_ns: i128,
}

impl QuietPeriod {
    fn shifted_by(self, shift_ns: i128) -> Self {
        Self {
            start_ns: self.start_ns + shift_ns,
            end_ns: self.end_ns + shift_ns,
        }
    }
}

#[derive(Debug)]
pub(crate) struct MuxInput<T> {
    pub(crate) queue: VecDeque<QueuedPayload<T>>,
    segment: Option<OpenedSegment>,
    quiet: Option<QuietPeriod>,
    pub(crate) ended: bool,
}

impl<T> Default for MuxInput<T> {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            segment: None,
            quiet: None,
            ended: false,
        }
    }
}

impl<T> MuxInput<T> {
    pub(crate) fn push(&mut self, timing: FrameTiming, payload: T) {
        self.queue.push_back(QueuedPayload {
            timing,
            segment: self.segment,
            payload,
        });
    }

    // `end_ns` is on the timeline of `followed`
    pub(crate) fn has_nothing_more_before(
        &self,
        end_ns: i128,
        followed: Option<&OpenedSegment>,
    ) -> bool {
        self.ended
            || self
                .queue
                .back()
                .is_some_and(|queued| queued.pts_under(followed) >= end_ns)
            || self
                .quiet_under(followed)
                .is_some_and(|quiet| quiet.end_ns >= end_ns)
    }

    pub(crate) fn note_gap(&mut self, pts_ns: u64, duration_ns: u64) {
        let start_ns = i128::from(pts_ns);
        let end_ns = i128::from(pts_ns.saturating_add(duration_ns));
        self.quiet = Some(match self.quiet {
            Some(last) => QuietPeriod {
                start_ns: if start_ns <= last.end_ns {
                    last.start_ns
                } else {
                    start_ns
                },
                end_ns: last.end_ns.max(end_ns),
            },
            None => QuietPeriod { start_ns, end_ns },
        });
    }

    pub(crate) fn quiet_under(&self, followed: Option<&OpenedSegment>) -> Option<QuietPeriod> {
        let shift_ns = shift_onto(self.segment, followed);
        self.quiet.map(|quiet| quiet.shifted_by(shift_ns))
    }
}

#[cfg(feature = "std")]
impl<T> MuxInput<T> {
    pub(crate) fn note_segment(&mut self, segment: Segment) {
        let last = self.segment;
        if follow_segment(&mut self.segment, segment) {
            let shift_ns = shift_onto(last, self.segment.as_ref());
            self.quiet = self.quiet.map(|quiet| quiet.shifted_by(shift_ns));
        }
    }

    pub(crate) fn segment(&self) -> Option<OpenedSegment> {
        self.segment
    }

    // a graph with a muxer reads nothing more from an input after its Eos
    pub(crate) fn flush(&mut self) {
        *self = Self {
            ended: self.ended,
            ..Self::default()
        };
    }
}

// the first frame's pts and the wall time it arrived at
#[derive(Clone, Copy, Debug)]
pub(crate) struct LiveAnchor {
    pub(crate) pts_ns: u64,
    pub(crate) segment: Option<OpenedSegment>,
    pub(crate) wall_ns: u64,
}

impl LiveAnchor {
    // `end_ns` is on the timeline of `segment`
    pub(crate) fn deadline_passed(
        &self,
        end_ns: i128,
        segment: Option<OpenedSegment>,
        latency_ns: u64,
        now_ns: u64,
    ) -> bool {
        let end_ns = end_ns + shift_onto(segment, self.segment.as_ref());
        let after_anchor_ns = (end_ns - i128::from(self.pts_ns)).max(0);
        i128::from(now_ns) >= i128::from(self.wall_ns) + after_anchor_ns + i128::from(latency_ns)
    }
}
