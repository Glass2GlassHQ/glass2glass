// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use super::hdr_curves::{
    bt709_code, hlg_to_scene, pq_to_nits, tone_map, HLG_DISPLAY_PEAK_NITS, HLG_SYSTEM_GAMMA,
    REFERENCE_WHITE_NITS,
};

// BT.2020 non-constant luminance weights
const RED_WEIGHT: f64 = 0.2627;
const GREEN_WEIGHT: f64 = 0.6780;
const BLUE_WEIGHT: f64 = 0.0593;

// ITU-R BT.2407's linear BT.2020 to BT.709 matrix
const BT2020_TO_BT709: [[f64; 3]; 3] = [
    [1.6605, -0.5876, -0.0728],
    [-0.1246, 1.1329, -0.0083],
    [-0.0182, -0.1006, 1.1187],
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum HdrTransfer {
    Pq { peak_nits: f64 },
    Hlg,
}

fn clamped(rgb: [f64; 3]) -> [f64; 3] {
    rgb.map(|channel| channel.clamp(0.0, 1.0))
}

/// Limited range BT.2020 Y'CbCr codes of `bits` depth to R'G'B' in 0..1.
pub(crate) fn bt2020_rgb([y, cb, cr]: [u16; 3], bits: u32) -> [f64; 3] {
    let step = f64::from(1u32 << (bits - 8));
    let luma = (f64::from(y) - 16.0 * step) / (219.0 * step);
    let cb = (f64::from(cb) - 128.0 * step) / (224.0 * step);
    let cr = (f64::from(cr) - 128.0 * step) / (224.0 * step);
    let red = luma + 2.0 * (1.0 - RED_WEIGHT) * cr;
    let blue = luma + 2.0 * (1.0 - BLUE_WEIGHT) * cb;
    let green = (luma - RED_WEIGHT * red - BLUE_WEIGHT * blue) / GREEN_WEIGHT;
    clamped([red, green, blue])
}

/// Nonlinear BT.2020 HDR R'G'B' to the 8-bit BT.709 codes an SDR target shows.
pub(crate) fn sdr_codes(signal: [f64; 3], transfer: HdrTransfer) -> [i32; 3] {
    let (nits, peak_nits) = match transfer {
        HdrTransfer::Pq { peak_nits } => (signal.map(pq_to_nits), peak_nits),
        HdrTransfer::Hlg => {
            let scene = signal.map(hlg_to_scene);
            let luminance =
                RED_WEIGHT * scene[0] + GREEN_WEIGHT * scene[1] + BLUE_WEIGHT * scene[2];
            let gain = HLG_DISPLAY_PEAK_NITS * luminance.powf(HLG_SYSTEM_GAMMA - 1.0);
            (scene.map(|light| light * gain), HLG_DISPLAY_PEAK_NITS)
        }
    };
    let brightest = nits[0].max(nits[1]).max(nits[2]);
    if brightest == 0.0 {
        return [0; 3];
    }
    let gain = tone_map(brightest, peak_nits) * REFERENCE_WHITE_NITS / brightest;
    let toned = nits.map(|light| light * gain / REFERENCE_WHITE_NITS);
    BT2020_TO_BT709.map(|row| bt709_code(row[0] * toned[0] + row[1] * toned[1] + row[2] * toned[2]))
}
