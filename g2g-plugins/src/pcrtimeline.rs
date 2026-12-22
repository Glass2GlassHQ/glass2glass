// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::mpegts::{SYSTEM_CLOCK_HZ, SYSTEM_CLOCK_TICKS_PER_90KHZ};

pub(crate) const NANOS_PER_SECOND: u64 = 1_000_000_000;
// the PCR's 33-bit base times its extension values
const PCR_MODULUS: u64 = (1 << 33) * SYSTEM_CLOCK_TICKS_PER_90KHZ;
// gst mpegtslivesrc: a PCR further than 15 s from the last one starts a new timeline
const PCR_WRAP_TOLERANCE: u64 = 15 * SYSTEM_CLOCK_HZ as u64;

// the wrap count that puts `raw` within the tolerance of the last unwrapped PCR, none on a jump
pub(crate) fn unwrap_pcr(raw: u64, last: u64) -> Option<u64> {
    let wraps = last / PCR_MODULUS;
    [wraps.checked_sub(1), Some(wraps), wraps.checked_add(1)]
        .into_iter()
        .flatten()
        .map(|wrap| wrap * PCR_MODULUS + raw)
        .find(|candidate| candidate.abs_diff(last) <= PCR_WRAP_TOLERANCE)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PcrTimeline {
    pub(crate) anchor_pcr: u64,
    pub(crate) anchor_clock_ns: u64,
    pub(crate) last_pcr: u64,
}

impl PcrTimeline {
    pub(crate) fn clock_ns(&self, pcr: u64) -> i128 {
        let offset_27mhz = i128::from(pcr) - i128::from(self.anchor_pcr);
        i128::from(self.anchor_clock_ns)
            + offset_27mhz * i128::from(NANOS_PER_SECOND) / SYSTEM_CLOCK_HZ as i128
    }
}
