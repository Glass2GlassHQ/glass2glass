// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::memory::SystemSlice;
use g2g_core::{
    Caps, Colorimetry, Dim, Interlace, MemoryDomain, PixelAspect, Rate, RawVideoFormat,
};

use crate::colorspace::{LightTransform, DEFAULT_HDR_PEAK_NITS};
use crate::yuvmatrix::YuvRgbMatrix;

#[path = "../tests/common/hdr_colour.rs"]
pub(crate) mod hdr_colour;
#[path = "../tests/common/hdr_curves.rs"]
mod hdr_curves;

use hdr_colour::{bt2020_rgb, sdr_codes, HdrTransfer};

// limited range BT.2020 Y'CbCr at 10 bits. 573 is reference white in PQ and 721 is in HLG (BT.2408)
const PATCHES: [[u16; 3]; 16] = [
    [64, 512, 512],
    [200, 512, 512],
    [330, 512, 512],
    [448, 512, 512],
    [573, 512, 512],
    [650, 512, 512],
    [721, 512, 512],
    [800, 512, 512],
    [940, 512, 512],
    [540, 232, 538],
    [420, 580, 300],
    [408, 352, 340],
    [260, 700, 690],
    [228, 430, 770],
    [500, 470, 560],
    [690, 400, 580],
];
// two 4:2:0 chroma samples wide, so a pixel in the middle filters no other patch's chroma in
const PATCH_WIDTH: usize = 4;
const PATCH_MIDDLE: usize = 1;
const RGBA_BYTES: usize = 4;
pub(crate) const PATCHES_WIDTH: u32 = (PATCHES.len() * PATCH_WIDTH) as u32;
pub(crate) const PATCHES_HEIGHT: u32 = 2;

pub(crate) const HDR_CASES: [(Colorimetry, Option<f32>); 4] = [
    (Colorimetry::BT2100_PQ, None),
    (Colorimetry::BT2100_PQ, Some(4000.0)),
    // a peak at reference white leaves nothing to compress
    (Colorimetry::BT2100_PQ, Some(203.0)),
    (Colorimetry::BT2100_HLG, None),
];

fn eight_bit([y, cb, cr]: [u16; 3]) -> [u16; 3] {
    [y / 4, cb / 4, cr / 4]
}

fn eight_bit_rgb(patch: [u16; 3]) -> [u8; 3] {
    let [y, cb, cr] = eight_bit(patch).map(i32::from);
    let (r, g, b) = YuvRgbMatrix::new(Colorimetry::BT2100_PQ).yuv_to_rgb(y, cb, cr);
    [r as u8, g as u8, b as u8]
}

pub(crate) fn patches_caps(format: RawVideoFormat, colorimetry: Colorimetry) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(PATCHES_WIDTH),
        height: Dim::Fixed(PATCHES_HEIGHT),
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry,
        pixel_aspect: PixelAspect::Any,
    }
}

pub(crate) fn patches_bytes(format: RawVideoFormat) -> Vec<u8> {
    let semi_planar = |patches: &[[u16; 3]]| -> Vec<u16> {
        let row = patches.iter().flat_map(|[y, ..]| [*y; PATCH_WIDTH]);
        let luma = row.clone().chain(row);
        let chroma = patches.iter().flat_map(|[_, cb, cr]| [*cb, *cr, *cb, *cr]);
        luma.chain(chroma).collect()
    };
    match format {
        // P010 stores each 10-bit code in the top bits of its 16-bit word
        RawVideoFormat::P010 => semi_planar(&PATCHES)
            .into_iter()
            .flat_map(|code| (code << 6).to_le_bytes())
            .collect(),
        RawVideoFormat::Nv12 => semi_planar(&PATCHES.map(eight_bit))
            .into_iter()
            .map(|code| code as u8)
            .collect(),
        RawVideoFormat::Rgba8 => {
            let row = PATCHES.iter().flat_map(|&patch| {
                let [r, g, b] = eight_bit_rgb(patch);
                [[r, g, b, u8::MAX]; PATCH_WIDTH]
            });
            row.clone().chain(row).flatten().collect()
        }
        other => unreachable!("no HDR patches in {other:?}"),
    }
}

pub(crate) fn patches_frame(format: RawVideoFormat) -> MemoryDomain {
    MemoryDomain::System(SystemSlice::from_boxed(
        patches_bytes(format).into_boxed_slice(),
    ))
}

// what BT.2100 and BT.2390 give for each patch
pub(crate) fn standard_codes(
    format: RawVideoFormat,
    colorimetry: Colorimetry,
    stream_peak_nits: Option<f32>,
) -> Vec<[i32; 3]> {
    let transfer = match colorimetry {
        Colorimetry::BT2100_HLG => HdrTransfer::Hlg,
        _ => HdrTransfer::Pq {
            peak_nits: stream_peak_nits.map_or(DEFAULT_HDR_PEAK_NITS.into(), f64::from),
        },
    };
    PATCHES
        .iter()
        .map(|&patch| {
            let signal = match format {
                RawVideoFormat::P010 => bt2020_rgb(patch, 10),
                RawVideoFormat::Nv12 => bt2020_rgb(eight_bit(patch), 8),
                _ => eight_bit_rgb(patch).map(|code| f64::from(code) / 255.0),
            };
            sdr_codes(signal, transfer)
        })
        .collect()
}

// what the `colorspace` element's 8-bit conversion gives for each patch
pub(crate) fn colorspace_codes(
    colorimetry: Colorimetry,
    stream_peak_nits: Option<f32>,
) -> Vec<[i32; 3]> {
    let peak_nits = stream_peak_nits.map_or(DEFAULT_HDR_PEAK_NITS.into(), f64::from);
    let light = LightTransform::build(colorimetry, Colorimetry::BT709, peak_nits)
        .unwrap()
        .expect("HDR to BT.709 changes the transfer");
    PATCHES
        .iter()
        .map(|&patch| {
            let [r, g, b] = eight_bit_rgb(patch).map(i32::from);
            let (r, g, b) = light.apply(r, g, b);
            [r, g, b]
        })
        .collect()
}

pub(crate) fn assert_patches(
    rgba: &[u8],
    expected: &[[i32; 3]],
    tolerance: i32,
    drawn_as: core::fmt::Arguments<'_>,
) {
    assert_eq!(expected.len(), PATCHES.len());
    for ((pixel, wanted), patch) in rgba
        .chunks(PATCH_WIDTH * RGBA_BYTES)
        .map(|patch| &patch[PATCH_MIDDLE * RGBA_BYTES..])
        .zip(expected)
        .zip(PATCHES)
    {
        for (&got, &want) in pixel.iter().zip(wanted) {
            let off = (i32::from(got) - want).abs();
            assert!(
                off <= tolerance,
                "{drawn_as}: patch {patch:?} drew {:?}, expected {wanted:?}",
                &pixel[..3]
            );
        }
    }
}
