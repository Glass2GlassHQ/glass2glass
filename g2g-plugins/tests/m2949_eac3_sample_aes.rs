// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "sample-aes"))]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;
use g2g_launch::written_bytes;

use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter, STREAM_TYPE_EAC3};

const KEY: &str = "6732672073616d706c652d616573206b";
const IV: &str = "1032547698badcfe0123456789abcdef";

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

// Apple's audio_setup_information for the 5.1 fixture: 'zec3', priming 0, version 1, then the dec3 payload
const AUDIO_SETUP: [u8; 17] = [
    b'a', b'p', b'a', b'd', b'z', b'e', b'c', b'3', 0, 0, 1, 5, 0x06, 0x00, 0x20, 0x0F, 0x00,
];

#[test]
fn encrypted_eac3_decrypts_back_to_the_clear_stream() {
    for name in ["eac3_5_1_48000.eac3", "eac3_two_blocks_32000.eac3"] {
        let encrypted = written_bytes(
            &format!(
                "filesrc location={} ! typefind ! ac3parse ! \
                 mpegtsmux encryption-key={KEY} encryption-iv={IV}",
                fixture(name)
            ),
            &format!("m2949_{name}.ts"),
        );
        let mut demuxer = TsDemuxer::new();
        let mut splitter = TsPacketSplitter::new();
        splitter.push(&encrypted, &mut demuxer);
        splitter.finish(&mut demuxer);
        let stream = &demuxer.streams()[0];
        assert_eq!(stream.stream_type, STREAM_TYPE_EAC3);
        assert!(stream.sample_aes);
        assert!(encrypted.windows(4).any(|window| window == b"ec3d"));

        let decrypted = written_bytes(
            &format!(
                "filesrc location={}/m2949_{name}.ts ! \
                 tsdemux stream=eac3 decryption-key={KEY} decryption-iv={IV}",
                env!("CARGO_TARGET_TMPDIR")
            ),
            &format!("m2949_{name}"),
        );
        assert!(
            decrypted == std::fs::read(fixture(name)).unwrap(),
            "{name} decrypts to its source"
        );
    }
}

#[test]
fn pmt_declares_the_dec3_as_audio_setup() {
    let encrypted = written_bytes(
        &format!(
            "filesrc location={} ! typefind ! ac3parse ! \
             mpegtsmux encryption-key={KEY} encryption-iv={IV}",
            fixture("eac3_5_1_48000.eac3")
        ),
        "m2949_setup.ts",
    );
    assert!(encrypted
        .windows(AUDIO_SETUP.len())
        .any(|window| window == AUDIO_SETUP));
}
