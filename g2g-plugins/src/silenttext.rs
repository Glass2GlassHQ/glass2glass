// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::frame::PipelinePacket;

use crate::demuxseek::{DemuxSeek, SeekUnit};

// how far each text port of a fan-out demuxer has been covered by cues and by `Gap`s
#[derive(Debug)]
pub(crate) struct SilentTextPorts {
    covered_until_ns: Vec<Option<u64>>,
}

impl SilentTextPorts {
    pub(crate) fn new(ports: usize) -> Self {
        Self {
            covered_until_ns: alloc::vec![None; ports],
        }
    }

    pub(crate) fn note_unit(&mut self, port: usize, pts_ns: u64) {
        let covered = &mut self.covered_until_ns[port];
        *covered = Some(covered.map_or(pts_ns, |until_ns| until_ns.max(pts_ns)));
    }

    pub(crate) fn restart(&mut self) {
        self.covered_until_ns.fill(None);
    }

    // the cues a seek kept for the port, then the `Gap` to send, none while the port is covered that far
    pub(crate) fn silent_until<U: SeekUnit>(
        &mut self,
        port: usize,
        until_ns: u64,
        seek: &mut DemuxSeek<U>,
    ) -> Option<(Vec<U>, PipelinePacket)> {
        if seek.is_seeking() || seek.dropping_input() {
            return None;
        }
        let from_ns = self.covered_until_ns[port]
            .or(seek.stream_start_ns())
            .unwrap_or(0);
        if until_ns <= from_ns {
            return None;
        }
        self.covered_until_ns[port] = Some(until_ns);
        let gap = PipelinePacket::Gap {
            pts_ns: from_ns,
            duration_ns: until_ns - from_ns,
        };
        Some((seek.release_kept(port, until_ns), gap))
    }
}
