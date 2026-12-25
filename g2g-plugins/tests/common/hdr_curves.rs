// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

pub(crate) const CODE_MAX: i32 = 255;

/// Reference white (ITU-R BT.2408), the light both sides call 1.0.
pub(crate) const REFERENCE_WHITE_NITS: f64 = 203.0;

// PQ (SMPTE ST 2084).
const PQ_PEAK_NITS: f64 = 10_000.0;
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

// HLG (ARIB STD-B67 / BT.2100).
const HLG_A: f64 = 0.178_832_77;
const HLG_B: f64 = 0.284_668_92;
const HLG_C: f64 = 0.559_910_73;
pub(crate) const HLG_DISPLAY_PEAK_NITS: f64 = 1000.0;
pub(crate) const HLG_SYSTEM_GAMMA: f64 = 1.2;

// BT.709's OETF.
pub(crate) const BT709_SLOPE: f64 = 4.5;
pub(crate) const BT709_LINEAR_BREAK: f64 = 0.018;
pub(crate) const BT709_ALPHA: f64 = 1.099;
pub(crate) const BT709_EXPONENT: f64 = 0.45;

/// PQ's EOTF: signal in 0..1 to cd/m2.
pub(crate) fn pq_to_nits(signal: f64) -> f64 {
    let encoded = signal.clamp(0.0, 1.0).powf(1.0 / PQ_M2);
    let numerator = (encoded - PQ_C1).max(0.0);
    (numerator / (PQ_C2 - PQ_C3 * encoded)).powf(1.0 / PQ_M1) * PQ_PEAK_NITS
}

/// PQ's inverse EOTF: cd/m2 to signal in 0..1.
pub(crate) fn nits_to_pq(nits: f64) -> f64 {
    let light = (nits / PQ_PEAK_NITS).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * light) / (1.0 + PQ_C3 * light)).powf(PQ_M2)
}

/// HLG's inverse OETF: signal in 0..1 to scene light in 0..1.
pub(crate) fn hlg_to_scene(signal: f64) -> f64 {
    match signal <= 0.5 {
        true => signal * signal / 3.0,
        false => (((signal - HLG_C) / HLG_A).exp() + HLG_B) / 12.0,
    }
}

/// The BT.2390 EETF: cd/m2 in, reference-white-relative light out.
pub(crate) fn tone_map(nits: f64, peak_nits: f64) -> f64 {
    let peak_signal = nits_to_pq(peak_nits);
    let maximum_luminance = nits_to_pq(REFERENCE_WHITE_NITS) / peak_signal;
    let knee_start = 1.5 * maximum_luminance - 0.5;
    if knee_start >= 1.0 {
        return nits / REFERENCE_WHITE_NITS;
    }
    let signal = nits_to_pq(nits) / peak_signal;
    if signal < knee_start {
        return nits / REFERENCE_WHITE_NITS;
    }
    let t = ((signal - knee_start) / (1.0 - knee_start)).min(1.0);
    let (square, cube) = (t * t, t * t * t);
    let rolled = (2.0 * cube - 3.0 * square + 1.0) * knee_start
        + (cube - 2.0 * square + t) * (1.0 - knee_start)
        + (-2.0 * cube + 3.0 * square) * maximum_luminance;
    pq_to_nits(rolled * peak_signal) / REFERENCE_WHITE_NITS
}

/// BT.709's OETF, to the 8-bit code the element writes.
pub(crate) fn bt709_code(linear: f64) -> i32 {
    let linear = linear.clamp(0.0, 1.0);
    let signal = match linear <= BT709_LINEAR_BREAK {
        true => BT709_SLOPE * linear,
        false => BT709_ALPHA * linear.powf(BT709_EXPONENT) - (BT709_ALPHA - 1.0),
    };
    (signal * f64::from(CODE_MAX)).round() as i32
}
