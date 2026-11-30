// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![no_main]
// g2g_core::wire packet, seek and bus message decoding, which the remote
// sources and the ipcpipeline elements run on every message a peer sends.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = g2g_core::wire::decode_seek(data);
    if let Ok(message) = g2g_core::wire::decode_bus_message(data) {
        let encoded =
            g2g_core::wire::encode_bus_message(&message).expect("a decoded message encodes");
        // level readings can be NaN, which is never equal to itself
        let decoded =
            g2g_core::wire::decode_bus_message(&encoded).expect("a re-encoded message decodes");
        assert_eq!(g2g_core::wire::encode_bus_message(&decoded), Ok(encoded));
    }
    let Ok(packet) = g2g_core::wire::decode_packet(data) else {
        return;
    };
    // decoded frames hold system memory, which always encodes
    let encoded = g2g_core::wire::encode_packet(&packet).expect("a decoded packet encodes");
    g2g_core::wire::decode_packet(&encoded).expect("a re-encoded packet decodes");
});
