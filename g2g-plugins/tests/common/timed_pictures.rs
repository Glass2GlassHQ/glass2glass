// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[derive(Debug, PartialEq)]
pub(crate) struct Picture {
    pub(crate) pts_ns: u64,
    pub(crate) pixels: Vec<u8>,
}

pub(crate) fn times(pictures: &[Picture]) -> Vec<u64> {
    pictures.iter().map(|picture| picture.pts_ns).collect()
}
