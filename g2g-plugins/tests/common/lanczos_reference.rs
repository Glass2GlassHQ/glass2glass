// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::f64::consts::PI;
use std::vec::Vec;

const LOBES: f64 = 3.0;
const RGBA_BYTES: usize = 4;
const BLACK: [u8; 4] = [0, 0, 0, 255];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScaleCase {
    pub(crate) source: (u32, u32),
    pub(crate) target: (u32, u32),
    // the picture's place in the target, x, y, width and height
    pub(crate) picture: (u32, u32, u32, u32),
}

pub(crate) const UPSCALE_BETWEEN_SIDE_BARS: ScaleCase = ScaleCase {
    source: (24, 16),
    target: (80, 40),
    picture: (10, 0, 60, 40),
};
// 3.2 times smaller, where bilinear skips source pixels
pub(crate) const DOWNSCALE_BETWEEN_BARS_ABOVE_AND_BELOW: ScaleCase = ScaleCase {
    source: (48, 32),
    target: (15, 14),
    picture: (0, 2, 15, 10),
};

// hard edges and single-pixel detail in three unrelated channels
pub(crate) fn detailed_codes((width, height): (u32, u32)) -> Vec<[u8; 3]> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| {
            let ramp = x * 255 / width;
            let blocks = if (x / 5 + y / 3) % 2 == 0 { 30 } else { 220 };
            let scattered = (x * 97 + y * 61 + x * y * 13) % 256;
            [ramp, blocks, scattered].map(|code| code as u8)
        })
        .collect()
}

pub(crate) fn opaque_rgba(codes: &[[u8; 3]]) -> Vec<u8> {
    codes
        .iter()
        .flat_map(|&[red, green, blue]| [red, green, blue, 255])
        .collect()
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

// the source samples one output sample sums, with the kernel widened to the scale factor of a downscale
fn weights(output: u32, output_length: u32, source_length: u32) -> Vec<(usize, f64)> {
    let ratio = f64::from(source_length) / f64::from(output_length);
    let stretch = ratio.max(1.0);
    let center = (f64::from(output) + 0.5) * ratio - 0.5;
    let reach = LOBES * stretch;
    let taps: Vec<(usize, f64)> = ((center - reach).floor() as i64
        ..=(center + reach).ceil() as i64)
        .map(|index| (index, (index as f64 - center) / stretch))
        .filter(|(_, distance)| distance.abs() < LOBES)
        .map(|(index, distance)| {
            let inside = index.clamp(0, i64::from(source_length) - 1) as usize;
            (inside, sinc(distance) * sinc(distance / LOBES))
        })
        .collect();
    let sum: f64 = taps.iter().map(|(_, weight)| weight).sum();
    taps.into_iter()
        .map(|(index, weight)| (index, weight / sum))
        .collect()
}

/// Three-lobe Lanczos of 0..255 codes, summed over both axes at once in f64.
pub(crate) fn lanczos(codes: &[[f64; 3]], case: ScaleCase) -> Vec<[f64; 3]> {
    let (source_width, source_height) = case.source;
    let (_, _, width, height) = case.picture;
    let mut scaled = Vec::new();
    for y in 0..height {
        let down = weights(y, height, source_height);
        for x in 0..width {
            let across = weights(x, width, source_width);
            let mut sum = [0.0; 3];
            for &(row, row_weight) in &down {
                for &(column, column_weight) in &across {
                    let pixel = codes[row * source_width as usize + column];
                    for (total, code) in sum.iter_mut().zip(pixel) {
                        *total += code * row_weight * column_weight;
                    }
                }
            }
            scaled.push(sum.map(|code| code.clamp(0.0, 255.0)));
        }
    }
    scaled
}

/// The most any channel of the picture is off `expected`. The bars must be black.
pub(crate) fn largest_error(drawn: &[u8], case: ScaleCase, expected: &[[f64; 3]]) -> f64 {
    let (left, top, width, height) = case.picture;
    let mut largest: f64 = 0.0;
    for (index, pixel) in drawn.as_chunks::<RGBA_BYTES>().0.iter().enumerate() {
        let (x, y) = (index as u32 % case.target.0, index as u32 / case.target.0);
        if !(left..left + width).contains(&x) || !(top..top + height).contains(&y) {
            assert_eq!(*pixel, BLACK, "the bar at {x}, {y}");
            continue;
        }
        let wanted = expected[((y - top) * width + x - left) as usize];
        for (&got, want) in pixel.iter().zip(wanted) {
            largest = largest.max((f64::from(got) - want).abs());
        }
    }
    largest
}
