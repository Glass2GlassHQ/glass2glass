// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::time::ticks_to_ns;
use g2g_core::{AudioFormat, Caps, ChannelLayout};
use g2g_plugins::ac4parse::Ac4Parse;
use g2g_plugins::typefind::{elementary_audio_caps, sniff_caps};

#[path = "common/ac4_frames.rs"]
mod ac4_frames;
mod parserfeed;
use ac4_frames::{
    long_sync_frame_with_crc, sync_frame, Heads, FIVE_ONE, FIVE_ONE_FOUR, IMMERSIVE_STEREO,
    RAW_FRAME_LEN, STEREO,
};
use parserfeed::{feed, Captured};

const FRAMES: [bool; 5] = [true, false, false, true, false];

async fn parse(bytes: &[u8]) -> Captured {
    feed(&mut Ac4Parse::new(), AudioFormat::Ac4, bytes).await
}

fn stream(heads: &Heads) -> Vec<u8> {
    let raw = heads.raw_frames(&FRAMES);
    raw.iter().flat_map(|raw| sync_frame(raw)).collect()
}

fn ac4_caps(channels: u8) -> Caps {
    Caps::Audio {
        format: AudioFormat::Ac4,
        channels,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

#[tokio::test]
async fn reads_channels_and_rate_from_the_table_of_contents() {
    for (heads, channels) in [
        (&STEREO, 2),
        (&FIVE_ONE, 6),
        (&FIVE_ONE_FOUR, 10),
        (&IMMERSIVE_STEREO, 2),
    ] {
        let bytes = stream(heads);
        assert_eq!(
            sniff_caps(&bytes),
            Some(elementary_audio_caps(AudioFormat::Ac4))
        );
        let out = parse(&bytes).await;
        assert_eq!(out.caps, [ac4_caps(channels)]);
        let keyframes: Vec<bool> = out.frames.iter().map(|f| f.timing.keyframe).collect();
        assert_eq!(keyframes, FRAMES);
    }
}

#[tokio::test]
async fn frame_times_do_not_round_a_29_97_frame_to_whole_samples() {
    let out = parse(&stream(&STEREO)).await;
    let times: Vec<u64> = out.frames.iter().map(|f| f.timing.pts_ns).collect();
    let expected: Vec<u64> = (0..5).map(|n| ticks_to_ns(n * 1001, 30_000)).collect();
    assert_eq!(times, expected);
}

#[tokio::test]
async fn splits_long_headers_and_checksums_past_garbage() {
    let raw = STEREO.raw_frames(&FRAMES);
    let mut bytes = vec![0xAC, 0x40, 0x00, 0x05, 0xFF];
    bytes.extend(raw.iter().flat_map(|raw| long_sync_frame_with_crc(raw)));
    bytes.truncate(bytes.len() - 1);
    assert_eq!(parse(&bytes).await.sizes(), [RAW_FRAME_LEN + 9; 4]);
}
