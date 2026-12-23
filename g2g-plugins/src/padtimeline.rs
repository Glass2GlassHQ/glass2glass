// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::ops::Range;

use g2g_core::{G2gError, Segment};

#[derive(Debug)]
struct Run {
    start: u64,
    bytes: Vec<u8>,
}

// the queued audio of one fan-in input, placed by running time
#[derive(Debug, Default)]
pub(crate) struct PadTimeline {
    pub(crate) segment: Option<Segment>,
    // positions are in samples of the output timeline, and a hole between runs is silence
    runs: VecDeque<Run>,
    pub(crate) end: u64,
}

impl PadTimeline {
    pub(crate) fn running_time(&self, pts_ns: u64) -> Option<u64> {
        match &self.segment {
            Some(segment) => segment.to_running_time(pts_ns),
            None => Some(pts_ns),
        }
    }

    // running time where a `Gap` ends
    pub(crate) fn gap_end(&self, pts_ns: u64, duration_ns: u64) -> Option<u64> {
        let stop_ns = self.segment.and_then(|segment| segment.stop);
        let end_ns = pts_ns.saturating_add(duration_ns);
        self.running_time(end_ns.min(stop_ns.unwrap_or(u64::MAX)))
    }

    pub(crate) fn first_queued(&self) -> Option<u64> {
        self.runs.front().map(|run| run.start)
    }

    // samples before `output_position` or `end` are already output or already queued, so they are cut off
    pub(crate) fn queue(
        &mut self,
        start: u64,
        bytes: &[u8],
        bytes_per_sample: usize,
        output_position: u64,
    ) {
        let earliest = self.end.max(output_position);
        let late_samples = earliest.saturating_sub(start);
        let late_bytes = usize::try_from(late_samples)
            .unwrap_or(usize::MAX)
            .saturating_mul(bytes_per_sample);
        let Some(bytes) = bytes.get(late_bytes..).filter(|bytes| !bytes.is_empty()) else {
            return;
        };
        let start = start.max(earliest);
        self.end = start + (bytes.len() / bytes_per_sample) as u64;
        self.runs.push_back(Run {
            start,
            bytes: bytes.to_vec(),
        });
    }

    // calls `write` with each piece of audio in `block` and its first sample, counted from the start of the block
    pub(crate) fn take_block(
        &mut self,
        block: Range<u64>,
        bytes_per_sample: usize,
        mut write: impl FnMut(usize, &[u8]) -> Result<(), G2gError>,
    ) -> Result<(), G2gError> {
        while let Some(run) = self.runs.front() {
            let run_end = run.start + (run.bytes.len() / bytes_per_sample) as u64;
            let (start, end) = (run.start.max(block.start), run_end.min(block.end));
            if start < end {
                let byte_at = |sample: u64| (sample - run.start) as usize * bytes_per_sample;
                write(
                    (start - block.start) as usize,
                    &run.bytes[byte_at(start)..byte_at(end)],
                )?;
            }
            if run_end > block.end {
                break;
            }
            self.runs.pop_front();
        }
        Ok(())
    }
}
