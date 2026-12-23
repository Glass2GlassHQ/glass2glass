// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

pub(crate) const HEAD_TERMINATOR: &[u8] = b"\r\n\r\n";
pub(crate) const MAX_HEAD_BYTES: usize = 64 * 1024;

// `None` until the empty line that ends the head has arrived
pub(crate) fn head_len(received: &[u8]) -> Option<usize> {
    received
        .windows(HEAD_TERMINATOR.len())
        .position(|window| window == HEAD_TERMINATOR)
}
