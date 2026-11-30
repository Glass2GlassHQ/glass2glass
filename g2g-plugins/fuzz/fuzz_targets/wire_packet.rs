// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![no_main]
// g2g_core::wire packet and seek decoding, which the remote sources and
// ipcpipelinesrc run on every message a peer sends.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = g2g_core::wire::decode_seek(data);
    let Ok(packet) = g2g_core::wire::decode_packet(data) else {
        return;
    };
    // decoded frames hold system memory, which always encodes
    let encoded = g2g_core::wire::encode_packet(&packet).expect("a decoded packet encodes");
    g2g_core::wire::decode_packet(&encoded).expect("a re-encoded packet decodes");
});
