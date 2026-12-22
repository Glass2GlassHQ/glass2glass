// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;
use g2g_launch::{launch, written_bytes};

// tools/enhanced-flv-fixtures.sh: ffmpeg's stereo 48 kHz encode
const FFMPEG_FLV: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/flv_eac3_48k.flv"
);
const SYNCWORD: [u8; 2] = [0x0B, 0x77];
const EX_HEADER_CODED_FRAMES: [u8; 5] = [0x91, b'e', b'c', b'-', b'3'];

fn count(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|w| *w == needle)
        .count()
}

#[test]
fn ec3_tags_survive_a_remux() {
    let elementary = written_bytes(
        &format!("filesrc location={FFMPEG_FLV} ! flvdemux stream=eac3"),
        "m2950.eac3",
    );
    assert_eq!(elementary[..2], SYNCWORD);

    let remuxed = written_bytes(
        &format!("filesrc location={FFMPEG_FLV} ! flvdemux stream=eac3 ! eflvmux"),
        "m2950.flv",
    );
    let source = std::fs::read(FFMPEG_FLV).unwrap();
    let source_tags = count(&source, &EX_HEADER_CODED_FRAMES);
    assert!(source_tags > 0);
    assert_eq!(count(&remuxed, &EX_HEADER_CODED_FRAMES), source_tags);
    let again = written_bytes(
        &format!(
            "filesrc location={}/m2950.flv ! flvdemux stream=eac3",
            env!("CARGO_TARGET_TMPDIR")
        ),
        "m2950_again.eac3",
    );
    assert!(again == elementary);
}

#[test]
fn flvmux_refuses_a_codec_without_a_legacy_sound_format() {
    let line = format!("filesrc location={FFMPEG_FLV} ! flvdemux stream=eac3 ! flvmux ! fakesink");
    assert!(!launch(&[], &line).status.success());
}
