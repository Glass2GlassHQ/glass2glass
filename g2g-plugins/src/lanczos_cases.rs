// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::memory::SystemSlice;
use g2g_core::{
    Caps, Colorimetry, Dim, Interlace, MemoryDomain, PixelAspect, Rate, RawVideoFormat,
};

use crate::hdr_patches::hdr_colour::{sdr_codes, HdrTransfer};

#[path = "../tests/common/lanczos_reference.rs"]
mod lanczos_reference;

pub(crate) use lanczos_reference::{
    detailed_codes, lanczos, largest_error, opaque_rgba, ScaleCase,
    DOWNSCALE_BETWEEN_BARS_ABOVE_AND_BELOW, UPSCALE_BETWEEN_SIDE_BARS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrawnVideo {
    Rgba,
    Nv12,
    PqRgba,
}

const PQ_PEAK_NITS: f32 = 1000.0;
const NV12_CHROMA: (u8, u8) = (100, 160);

#[derive(Debug)]
pub(crate) struct DetailedFrame {
    pub(crate) caps: Caps,
    pub(crate) bytes: Vec<u8>,
    pub(crate) stream_peak_nits: Option<f32>,
    // each pixel as the unscaled picture shows it
    shown: Vec<[f64; 3]>,
}

impl DetailedFrame {
    pub(crate) fn new(video: DrawnVideo, size: (u32, u32)) -> Self {
        let codes = detailed_codes(size);
        let (format, colorimetry) = match video {
            DrawnVideo::Rgba => (RawVideoFormat::Rgba8, Colorimetry::UNKNOWN),
            DrawnVideo::Nv12 => (RawVideoFormat::Nv12, Colorimetry::BT709),
            DrawnVideo::PqRgba => (RawVideoFormat::Rgba8, Colorimetry::BT2100_PQ),
        };
        let bytes = match video {
            DrawnVideo::Rgba | DrawnVideo::PqRgba => opaque_rgba(&codes),
            DrawnVideo::Nv12 => {
                let luma = codes.iter().map(|&[_, _, detail]| detail);
                let (cb, cr) = NV12_CHROMA;
                luma.chain([cb, cr].repeat(codes.len() / 4)).collect()
            }
        };
        let shown = codes
            .iter()
            .map(|&code| match video {
                DrawnVideo::Rgba => code.map(f64::from),
                DrawnVideo::Nv12 => bt709_rgb(code[2]),
                DrawnVideo::PqRgba => shown_pq(code.map(|code| f64::from(code) / 255.0)),
            })
            .collect();
        Self {
            caps: Caps::RawVideo {
                format,
                width: Dim::Fixed(size.0),
                height: Dim::Fixed(size.1),
                framerate: Rate::Any,
                interlace: Interlace::Any,
                colorimetry,
                pixel_aspect: PixelAspect::Any,
            },
            bytes,
            stream_peak_nits: (video == DrawnVideo::PqRgba).then_some(PQ_PEAK_NITS),
            shown,
        }
    }

    pub(crate) fn domain(&self) -> MemoryDomain {
        MemoryDomain::System(SystemSlice::from_boxed(
            self.bytes.clone().into_boxed_slice(),
        ))
    }

    pub(crate) fn scaled(&self, case: ScaleCase) -> Vec<[f64; 3]> {
        lanczos(&self.shown, case)
    }
}

// limited range BT.709, unrounded
fn bt709_rgb(luma: u8) -> [f64; 3] {
    const RED_WEIGHT: f64 = 0.2126;
    const BLUE_WEIGHT: f64 = 0.0722;
    const GREEN_WEIGHT: f64 = 1.0 - RED_WEIGHT - BLUE_WEIGHT;
    let (cb, cr) = NV12_CHROMA;
    let luma = (f64::from(luma) - 16.0) / 219.0;
    let red = luma + 2.0 * (1.0 - RED_WEIGHT) * (f64::from(cr) - 128.0) / 224.0;
    let blue = luma + 2.0 * (1.0 - BLUE_WEIGHT) * (f64::from(cb) - 128.0) / 224.0;
    let green = (luma - RED_WEIGHT * red - BLUE_WEIGHT * blue) / GREEN_WEIGHT;
    [red, green, blue].map(|channel| 255.0 * channel.clamp(0.0, 1.0))
}

fn shown_pq(signal: [f64; 3]) -> [f64; 3] {
    let transfer = HdrTransfer::Pq {
        peak_nits: PQ_PEAK_NITS.into(),
    };
    sdr_codes(signal, transfer).map(f64::from)
}

pub(crate) const SCALE_CASES: [ScaleCase; 2] = [
    UPSCALE_BETWEEN_SIDE_BARS,
    DOWNSCALE_BETWEEN_BARS_ABOVE_AND_BELOW,
];

/// Draw every case through `draw` and hold it to the kernel's formula.
pub(crate) fn assert_scaled(
    renderer: &str,
    tolerance: impl Fn(DrawnVideo) -> f64,
    mut draw: impl FnMut(&DetailedFrame, ScaleCase) -> Vec<u8>,
) {
    for case in SCALE_CASES {
        for video in [DrawnVideo::Rgba, DrawnVideo::Nv12, DrawnVideo::PqRgba] {
            let frame = DetailedFrame::new(video, case.source);
            let error = largest_error(&draw(&frame, case), case, &frame.scaled(case));
            assert!(
                error <= tolerance(video),
                "{renderer} {video:?} {case:?} is {error:.2} codes off"
            );
        }
    }
}

#[test]
fn scaling_ahead_of_the_tone_map_gives_another_picture() {
    // so the PQ frames in `assert_scaled` tell the two orders apart
    const LEAST_DIFFERENCE: f64 = 20.0;
    for case in SCALE_CASES {
        let codes: Vec<[f64; 3]> = detailed_codes(case.source)
            .into_iter()
            .map(|code| code.map(f64::from))
            .collect();
        let tone_mapped_last: Vec<u8> = lanczos(&codes, case)
            .into_iter()
            .flat_map(|code| {
                let [red, green, blue] = shown_pq(code.map(|code| code / 255.0));
                [red as u8, green as u8, blue as u8, u8::MAX]
            })
            .collect();
        let (_, _, width, height) = case.picture;
        let without_bars = ScaleCase {
            target: (width, height),
            picture: (0, 0, width, height),
            ..case
        };
        let expected = DetailedFrame::new(DrawnVideo::PqRgba, case.source).scaled(case);
        assert!(largest_error(&tone_mapped_last, without_bars, &expected) > LEAST_DIFFERENCE);
    }
}
