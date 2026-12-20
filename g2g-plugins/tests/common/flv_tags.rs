// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

pub(crate) const TAG_AUDIO: u8 = 8;
pub(crate) const TAG_VIDEO: u8 = 9;

#[derive(Debug)]
pub(crate) struct FlvTag<'a> {
    pub(crate) tag_type: u8,
    pub(crate) timestamp_ms: u32,
    pub(crate) body: &'a [u8],
}

// every tag of an FLV file, in file order
pub(crate) fn flv_tags(flv: &[u8]) -> Vec<FlvTag<'_>> {
    let header_len = u32::from_be_bytes(flv[5..9].try_into().expect("header length")) as usize;
    // each tag follows a 4-byte previous tag size, then has an 11-byte header
    let mut pos = header_len + 4;
    let mut tags = Vec::new();
    while pos + 11 <= flv.len() {
        let size = u32::from_be_bytes([0, flv[pos + 1], flv[pos + 2], flv[pos + 3]]) as usize;
        let timestamp_ms =
            u32::from_be_bytes([flv[pos + 7], flv[pos + 4], flv[pos + 5], flv[pos + 6]]);
        tags.push(FlvTag {
            tag_type: flv[pos],
            timestamp_ms,
            body: &flv[pos + 11..pos + 11 + size],
        });
        pos += 11 + size + 4;
    }
    tags
}
