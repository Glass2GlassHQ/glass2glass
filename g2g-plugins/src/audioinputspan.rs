// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::time::ticks_to_ns;
use g2g_core::FrameTiming;

// GstAudioEncoder's default `tolerance`, past which it drains and takes the input's timestamp
const TOLERANCE_NS: u64 = 40_000_000;

// the unbroken run of PCM an audio encoder has taken, whose output times are counted from its first sample
#[derive(Debug, Clone, Copy)]
pub(crate) struct AudioInputSpan {
    pub(crate) first_pts_ns: u64,
    pub(crate) samples: u64,
    pub(crate) sample_rate: u32,
}

impl AudioInputSpan {
    pub(crate) fn new(first_pts_ns: u64, sample_rate: u32) -> Self {
        Self {
            first_pts_ns,
            samples: 0,
            sample_rate,
        }
    }

    pub(crate) fn breaks_at(&self, timing: &FrameTiming) -> bool {
        let expected_ns = self
            .first_pts_ns
            .saturating_add(ticks_to_ns(self.samples, self.sample_rate));
        // byte sources stamp every buffer 0
        timing
            .pts()
            .filter(|pts| *pts != 0)
            .is_some_and(|pts| pts.abs_diff(expected_ns) > TOLERANCE_NS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_continues_and_a_gap_either_way_breaks() {
        const FIRST_NS: u64 = 1_000_000_000;
        const END_NS: u64 = 2_000_000_000;
        let mut span = AudioInputSpan::new(FIRST_NS, 48_000);
        span.samples += 48_000;
        for (pts_ns, breaks) in [
            (END_NS, false),
            (END_NS + TOLERANCE_NS, false),
            (END_NS - TOLERANCE_NS, false),
            (0, false),
            (FrameTiming::PTS_NONE, false),
            (END_NS + TOLERANCE_NS + 1, true),
            (END_NS - TOLERANCE_NS - 1, true),
        ] {
            let timing = FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            };
            assert_eq!(span.breaks_at(&timing), breaks, "{pts_ns}");
        }
    }
}
