// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[derive(Debug, Clone, Copy)]
struct TimedFrame {
    pts_ns: u64,
    timestamp_ns: u64,
}

// the timestamps a sender puts on its packets, which count from the first frame
#[derive(Debug, Default)]
pub(crate) struct SendTimestamps {
    first_sent_at_ns: Option<u64>,
    first_timed_frame: Option<TimedFrame>,
    last_ns: u64,
}

impl SendTimestamps {
    pub(crate) fn advance(&mut self, pts_ns: Option<u64>, now_ns: u64) {
        let since_first_ns = now_ns - *self.first_sent_at_ns.get_or_insert(now_ns);
        let from_pts_ns = pts_ns.map(|pts_ns| {
            let first = *self.first_timed_frame.get_or_insert(TimedFrame {
                pts_ns,
                timestamp_ns: since_first_ns,
            });
            first.timestamp_ns + pts_ns.saturating_sub(first.pts_ns)
        });
        // byte sources stamp every frame 0, and srt and rist receivers recover no loss between packets with one timestamp
        self.last_ns = from_pts_ns
            .filter(|&timestamp_ns| timestamp_ns > self.last_ns)
            .unwrap_or(self.last_ns.max(since_first_ns));
    }

    pub(crate) fn last_ns(&self) -> u64 {
        self.last_ns
    }

    #[cfg(feature = "srt")]
    pub(crate) fn ahead_ns(&self, now_ns: u64) -> u64 {
        let since_first_ns = now_ns - self.first_sent_at_ns.unwrap_or(now_ns);
        self.last_ns.saturating_sub(since_first_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn timestamps_follow_the_pts_or_the_clock_when_it_stands_still() {
        const MS: u64 = 1_000_000;
        const CONNECTED_AT_MS: u64 = 5_000;
        let timestamps_ms = |frames: &[(Option<u64>, u64)]| -> Vec<u64> {
            let mut timestamps = SendTimestamps::default();
            frames
                .iter()
                .map(|&(pts_ms, sent_ms)| {
                    timestamps.advance(pts_ms.map(|ms| ms * MS), (CONNECTED_AT_MS + sent_ms) * MS);
                    timestamps.last_ns() / MS
                })
                .collect()
        };
        let untimed = [(Some(0), 0), (Some(0), 30), (None, 50)];
        assert_eq!(timestamps_ms(&untimed), [0, 30, 50]);
        let faster_than_real_time = [(Some(700), 0), (Some(740), 1), (Some(780), 2)];
        assert_eq!(timestamps_ms(&faster_than_real_time), [0, 40, 80]);
        // pts 40 is a frame shown before the reference frame sent ahead of it
        let reordered = [
            (Some(0), 0),
            (Some(120), 40),
            (Some(40), 80),
            (Some(160), 120),
        ];
        assert_eq!(timestamps_ms(&reordered), [0, 120, 120, 160]);
        let timed_after_untimed = [(None, 0), (Some(9_000), 20), (Some(9_040), 60)];
        assert_eq!(timestamps_ms(&timed_after_untimed), [0, 20, 60]);
    }
}
