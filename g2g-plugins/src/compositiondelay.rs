// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;

use g2g_core::time::ticks_to_ns;
use g2g_core::{FrameTiming, VideoCodec};

use crate::mpegts::PES_CLOCK_HZ;
use crate::video_pts_synth::{frame_period_90khz, sps_geometry};

// the frames a track opened with before one carried a decode time
#[derive(Debug, Clone, Default)]
pub(crate) struct OpeningFrames {
    untimed: u64,
    first_dts_ns: Option<u64>,
}

impl OpeningFrames {
    pub(crate) fn note_frame(&mut self, timing: &FrameTiming) {
        if self.first_dts_ns.is_some() {
            return;
        }
        self.first_dts_ns = timing.dts();
        if self.first_dts_ns.is_none() {
            self.untimed += 1;
        }
    }

    pub(crate) fn may_still_be_timed(&self, reorder_depth: u64) -> bool {
        self.first_dts_ns.is_none() && self.untimed <= reorder_depth
    }

    pub(crate) fn composition_delay(&self, reorder: StreamReorder) -> CompositionDelay {
        let Some(first_dts_ns) = self
            .first_dts_ns
            .filter(|_| (1..=reorder.depth).contains(&self.untimed))
        else {
            return CompositionDelay::default();
        };
        let decode_ns = |frame: u64| {
            ticks_to_ns(
                frame.saturating_mul(reorder.frame_period_90khz),
                PES_CLOCK_HZ,
            )
        };
        let untimed_ns = decode_ns(self.untimed);
        let opening_ns = first_dts_ns.saturating_sub(untimed_ns);
        CompositionDelay {
            delay_ns: untimed_ns.saturating_sub(first_dts_ns),
            opening_dts_ns: (0..self.untimed)
                .map(|frame| opening_ns.saturating_add(decode_ns(frame)))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamReorder {
    pub(crate) depth: u64,
    frame_period_90khz: u64,
}

impl StreamReorder {
    pub(crate) fn declared(codec: VideoCodec, parameter_sets: &[&[u8]]) -> Option<Self> {
        let sps = sps_geometry(codec, parameter_sets)?;
        Some(Self {
            depth: u64::from(sps.declared_reorder_frames?),
            frame_period_90khz: frame_period_90khz(sps.framerate?)?,
        })
    }
}

// moves a track later so the frames that decode ahead of its first presented one decode at 0 or after
#[derive(Debug, Clone, Default)]
pub(crate) struct CompositionDelay {
    pub(crate) delay_ns: u64,
    opening_dts_ns: VecDeque<u64>,
}

impl CompositionDelay {
    pub(crate) fn apply(&mut self, timing: &mut FrameTiming) {
        let delay_ns = self.delay_ns;
        match self.opening_dts_ns.pop_front() {
            Some(dts_ns) => timing.dts_ns = dts_ns,
            None => timing.map_dts(|dts_ns| dts_ns.saturating_add(delay_ns)),
        }
        timing.pts_ns = timing.pts_ns.saturating_add(delay_ns);
    }
}
