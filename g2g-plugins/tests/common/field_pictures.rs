// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // no one test file uses every helper here

use crate::annexb;

// written by tools/h264-field-pictures-fixture.py: field pairs with B fields and long-term fields, and one frame picture
pub(crate) const FIXTURE: &str = "h264_96x64_field_pictures.h264";
pub(crate) const STREAM: &[u8] = include_bytes!("../fixtures/h264_96x64_field_pictures.h264");
pub(crate) const PICTURE: (u32, u32) = (96, 64);
pub(crate) const FIELD_PERIOD_NS: u64 = 20_000_000;
pub(crate) const FRAMES: usize = 8;
// the display index of each frame in coded order, and the coded index of the one frame picture
const DISPLAY_ORDER: [u64; FRAMES] = [0, 3, 1, 2, 4, 5, 6, 7];
const FRAME_PICTURE: usize = 4;

// the bytes and the time of each field and frame picture, in coded order
pub(crate) fn field_units() -> Vec<(Vec<u8>, u64)> {
    let field_times = DISPLAY_ORDER.iter().enumerate().flat_map(|(coded, shown)| {
        let first_field = 2 * shown * FIELD_PERIOD_NS;
        let second_field = (coded != FRAME_PICTURE).then_some(first_field + FIELD_PERIOD_NS);
        core::iter::once(first_field).chain(second_field)
    });
    let units: Vec<(Vec<u8>, u64)> = annexb::access_units(STREAM)
        .into_iter()
        .zip(field_times)
        .collect();
    assert_eq!(units.len(), 2 * FRAMES - 1);
    units
}

pub(crate) fn first_field_times() -> Vec<u64> {
    (0..FRAMES as u64)
        .map(|shown| 2 * shown * FIELD_PERIOD_NS)
        .collect()
}
