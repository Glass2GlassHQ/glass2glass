// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;

use g2g_core::FrameTiming;

#[derive(Debug)]
pub(crate) struct QueuedPayload<T> {
    pub(crate) timing: FrameTiming,
    pub(crate) payload: T,
}

#[derive(Debug)]
pub(crate) struct MuxInput<T> {
    pub(crate) queue: VecDeque<QueuedPayload<T>>,
    gap_until_ns: Option<u64>,
    pub(crate) ended: bool,
}

impl<T> Default for MuxInput<T> {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            gap_until_ns: None,
            ended: false,
        }
    }
}

impl<T> MuxInput<T> {
    pub(crate) fn has_nothing_more_before(&self, end_ns: u64) -> bool {
        self.ended
            || self.queue.back().is_some_and(|q| q.timing.pts_ns >= end_ns)
            || self.gap_until_ns.is_some_and(|gap_end| gap_end >= end_ns)
    }

    pub(crate) fn note_gap(&mut self, pts_ns: u64, duration_ns: u64) {
        let gap_end_ns = pts_ns.saturating_add(duration_ns);
        self.gap_until_ns = Some(
            self.gap_until_ns
                .map_or(gap_end_ns, |end| end.max(gap_end_ns)),
        );
    }
}

// the first frame's pts and the wall time it arrived at
#[derive(Clone, Copy, Debug)]
pub(crate) struct LiveAnchor {
    pub(crate) pts_ns: u64,
    pub(crate) wall_ns: u64,
}

impl LiveAnchor {
    pub(crate) fn deadline_passed(&self, end_ns: u64, latency_ns: u64, now_ns: u64) -> bool {
        let due_ns = self.wall_ns + end_ns.saturating_sub(self.pts_ns) + latency_ns;
        now_ns >= due_ns
    }
}
