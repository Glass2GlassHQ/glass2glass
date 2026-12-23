// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::written_bytes;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

// each container was written by ffmpeg from the `.dts` file it is compared with
fn assert_carries(container: &str, demuxer: &str, source: &str) {
    let demuxed = written_bytes(
        &format!("filesrc location={FIXTURES}/{container} ! {demuxer} ! audio/x-dts ! dcaparse"),
        &format!("m3064_{container}.dts"),
    );
    let source = std::fs::read(format!("{FIXTURES}/{source}")).unwrap();
    assert!(demuxed == source, "{container}");
}

#[test]
fn frames_that_straddle_program_stream_packets_come_out_whole() {
    assert_carries(
        "dts_5_1_48000.vob",
        "mpegpsdemux stream=dts",
        "dts_5_1_48000.dts",
    );
}

#[test]
fn a_dtsc_entry_and_an_mp4a_entry_with_the_dts_object_type_are_dts() {
    for container in ["dts_stereo_48000.mov", "dts_stereo_48000.mp4"] {
        assert_carries(container, "qtdemux stream=dts", "dts_stereo_48000.dts");
    }
}

#[test]
fn a_wav_file_with_the_dts_format_tag_is_dts() {
    assert_carries("dts_stereo_48000.wav", "wavparse", "dts_stereo_48000.dts");
}
