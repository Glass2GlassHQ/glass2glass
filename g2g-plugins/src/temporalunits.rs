// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! The bytes of an AV1 or AV2 stream on their way into temporal units.

use alloc::vec::Vec;

use g2g_core::{FrameTiming, G2gError};

pub(crate) type TimedTemporalUnit = (Vec<u8>, FrameTiming);

#[derive(Debug, Default)]
pub(crate) struct PendingUnits {
    // starts on a unit start whenever it is not empty
    pub(crate) bytes: Vec<u8>,
    // offset of the first OBU in `bytes` not yet complete
    pub(crate) walked: usize,
    // each unit start in `bytes` and the timing of the buffer it completed in
    pub(crate) starts: Vec<(usize, FrameTiming)>,
}

impl PendingUnits {
    pub(crate) fn last_start(&self) -> usize {
        self.starts.last().map_or(0, |&(start, _)| start)
    }

    /// Take the units left at the end of the stream, an error inside an OBU.
    pub(crate) fn finish(&mut self) -> Result<Vec<TimedTemporalUnit>, G2gError> {
        if self.walked != self.bytes.len() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(self.split_off(self.bytes.len()))
    }

    /// Take the units that end by `complete_through`.
    pub(crate) fn split_off(&mut self, complete_through: usize) -> Vec<TimedTemporalUnit> {
        let complete_count = self
            .starts
            .partition_point(|&(start, _)| start < complete_through);
        let complete_starts: Vec<(usize, FrameTiming)> =
            self.starts.drain(..complete_count).collect();
        let retained = self.bytes.split_off(complete_through);
        let complete = core::mem::replace(&mut self.bytes, retained);
        for (start, _) in &mut self.starts {
            *start -= complete_through;
        }
        self.walked -= complete_through;
        let ends = complete_starts
            .iter()
            .skip(1)
            .map(|&(start, _)| start)
            .chain([complete.len()]);
        complete_starts
            .iter()
            .zip(ends)
            .map(|(&(start, timing), end)| (complete[start..end].to_vec(), timing))
            .collect()
    }
}
