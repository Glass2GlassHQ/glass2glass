// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::time::ticks_to_ns;
use g2g_core::{AudioFormat, Caps, CapsSet};
use g2g_plugins::typefind::{elementary_audio_caps, sniff_caps};
use g2g_plugins::wavpackparse::WavpackParse;

mod ffprobe;
mod parserfeed;
use ffprobe::fixture_path;
use parserfeed::{feed, through_matroska, Captured};

// `wavpack -m --blocksize=2048` wrote four blocks per frame and an MD5 block with no audio at the end
const SURROUND: &str = "wavpack_5_1_48000.wv";
// a rate the block flags have no code for, and an APE tag behind the last block
const STEREO: &str = "wavpack_stereo_37800.wv";

async fn parse(bytes: &[u8]) -> Captured {
    feed(&mut WavpackParse::new(), AudioFormat::Wavpack, bytes).await
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture_path(name)).unwrap()
}

fn wavpack_caps(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::Wavpack,
        channels,
        sample_rate,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

fn starts(out: &Captured) -> Vec<u64> {
    out.frames.iter().map(|frame| frame.timing.pts_ns).collect()
}

#[tokio::test]
async fn joins_the_blocks_of_a_5_1_frame() {
    let bytes = read(SURROUND);
    assert_eq!(
        sniff_caps(&bytes),
        Some(elementary_audio_caps(AudioFormat::Wavpack))
    );
    let out = parse(&bytes).await;
    assert_eq!(out.caps, [wavpack_caps(6, 48_000)]);
    assert_eq!(out.sizes(), [4466, 2990, 2966], "ffprobe's packet sizes");
    assert_eq!(
        starts(&out),
        [0, 2048, 3424].map(|n| ticks_to_ns(n, 48_000))
    );
}

#[tokio::test]
async fn reads_a_rate_from_the_metadata_and_keeps_the_frame_ahead_of_an_ape_tag() {
    let out = parse(&read(STEREO)).await;
    assert_eq!(out.caps, [wavpack_caps(2, 37_800)]);
    assert_eq!(out.sizes(), [1148, 898], "ffprobe's packet sizes");
    assert_eq!(starts(&out), [0, ticks_to_ns(2048, 37_800)]);
}

#[tokio::test]
async fn drops_a_frame_missing_its_last_block() {
    let mut bytes = read(SURROUND);
    bytes.truncate(4466 + 2990 + 746);
    assert_eq!(parse(&bytes).await.sizes(), [4466, 2990]);
}

#[tokio::test]
async fn resynchronizes_at_the_next_whole_frame() {
    // a cut inside the first frame leaves its other three blocks without a first one
    let bytes = read(SURROUND);
    assert_eq!(parse(&bytes[100..]).await.sizes(), [2990, 2966]);
}

#[tokio::test]
async fn matroska_rebuilds_every_block() {
    for (name, audio_len) in [(SURROUND, 4466 + 2990 + 2966), (STEREO, 1148 + 898)] {
        let mut expected = read(name);
        expected.truncate(audio_len);
        // matroska has no place for the total length and position of each block
        let mut at = 0;
        while at < audio_len {
            expected[at + 10..at + 20].fill(0);
            let len = u32::from_le_bytes(expected[at + 4..at + 8].try_into().unwrap());
            at += len as usize + 8;
        }
        let carried = through_matroska(&fixture_path(name), "wavpackparse", "wavpack").await;
        assert!(carried == expected, "{name}");
    }
}

#[test]
fn caps_strings_use_gst_names() {
    let caps = wavpack_caps(2, 44_100);
    assert_eq!(
        CapsSet::from_gst_string(&caps.to_gst_string()),
        Some(CapsSet::one(caps))
    );
}
