// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// each klv's file offset, key and value
pub(crate) fn klvs(file: &[u8]) -> Vec<(usize, &[u8], &[u8])> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < file.len() {
        let first = file[at + 16];
        let length_bytes = if first < 0x80 {
            0
        } else {
            usize::from(first & 0x7F)
        };
        let value_at = at + 17 + length_bytes;
        let len = match length_bytes {
            0 => usize::from(first),
            _ => file[at + 17..value_at]
                .iter()
                .fold(0, |len, &byte| len << 8 | usize::from(byte)),
        };
        found.push((at, &file[at..at + 16], &file[value_at..value_at + len]));
        at = value_at + len;
    }
    found
}
