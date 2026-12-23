// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// gst's audio base classes weigh the newest skew 1/32
const SKEW_AVERAGE_WEIGHT: i128 = 32;

#[derive(Debug, Default)]
pub(crate) struct SkewAverage {
    average_ns: i128,
}

impl SkewAverage {
    // the whole average, once it passes half the tolerance
    pub(crate) fn correction(&mut self, skew_ns: i128, tolerance_ns: u64) -> Option<i128> {
        let average = ((SKEW_AVERAGE_WEIGHT - 1) * self.average_ns + skew_ns) / SKEW_AVERAGE_WEIGHT;
        let corrects = average.abs() > i128::from(tolerance_ns / 2);
        self.average_ns = if corrects { 0 } else { average };
        corrects.then_some(average)
    }
}
