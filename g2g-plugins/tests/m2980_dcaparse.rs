// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::time::ticks_to_ns;
use g2g_core::{AudioFormat, Caps, CapsSet};
use g2g_plugins::dcaparse::DcaParse;
use g2g_plugins::typefind::{elementary_audio_caps, sniff_caps};

mod ffprobe;
mod parserfeed;
use ffprobe::fixture_path;
use parserfeed::{feed, through_matroska, Captured};

// ffmpeg's dca encoder wrote the 5.1 file at 1509 kbit/s and the stereo one at 1344 kbit/s
const SURROUND: &str = "dts_5_1_48000.dts";
const STEREO: &str = "dts_stereo_48000.dts";
// the stereo file repacked into 14-bit little-endian words, which ffmpeg decodes to the same samples
const STEREO_14_BIT: &str = "dts_stereo_48000_14bit_le.dts";
// three stereo frames, each with a DTS-HD extension substream behind it
const STEREO_HD: &str = "dts_stereo_48000_hd.dts";

const SAMPLES_PER_FRAME: u64 = 512;

async fn parse(bytes: &[u8]) -> Captured {
    feed(&mut DcaParse::new(), AudioFormat::Dts, bytes).await
}

fn dts_caps(channels: u8) -> Caps {
    Caps::Audio {
        format: AudioFormat::Dts,
        channels,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture_path(name)).unwrap()
}

fn swap_byte_pairs(bytes: &[u8]) -> Vec<u8> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|[a, b]| [*b, *a])
        .collect()
}

#[tokio::test]
async fn splits_a_5_1_stream_with_sample_accurate_times() {
    let out = parse(&read(SURROUND)).await;
    assert_eq!(out.caps, [dts_caps(6)]);
    assert_eq!(out.sizes(), [2012; 4], "ffprobe's packet sizes");
    for (index, frame) in out.frames.iter().enumerate() {
        let expected_ns = ticks_to_ns(index as u64 * SAMPLES_PER_FRAME, 48_000);
        assert_eq!(frame.timing.pts_ns, expected_ns);
    }
}

#[tokio::test]
async fn reads_all_four_word_formats() {
    let sixteen_bit = read(STEREO);
    let fourteen_bit = read(STEREO_14_BIT);
    for (bytes, frame_len) in [
        (swap_byte_pairs(&sixteen_bit), 1792),
        (sixteen_bit, 1792),
        (swap_byte_pairs(&fourteen_bit), 2048),
        (fourteen_bit, 2048),
    ] {
        assert_eq!(
            sniff_caps(&bytes),
            Some(elementary_audio_caps(AudioFormat::Dts))
        );
        let out = parse(&bytes).await;
        assert_eq!(out.caps, [dts_caps(2)]);
        assert_eq!(out.sizes(), [frame_len; 4]);
    }
}

#[tokio::test]
async fn keeps_a_dts_hd_extension_with_its_core() {
    let out = parse(&read(STEREO_HD)).await;
    assert_eq!(
        out.sizes(),
        [1892, 1896, 1900],
        "gst dcaparse's buffer sizes"
    );
}

#[tokio::test]
async fn resynchronizes_past_garbage_and_drops_a_truncated_tail() {
    let stream = read(STEREO);
    let mut bytes = vec![0x7F, 0xFE, 0x80, 0x01, 0xFC];
    bytes.extend_from_slice(&stream);
    bytes.truncate(bytes.len() - 100);
    assert_eq!(parse(&bytes).await.sizes(), [1792; 3]);
}

#[tokio::test]
async fn matroska_carries_the_frames_both_ways() {
    let carried = through_matroska(&fixture_path(SURROUND), "dcaparse", "dts").await;
    assert_eq!(carried, read(SURROUND));
}

#[test]
fn caps_strings_use_gst_names() {
    assert_eq!(
        CapsSet::from_gst_string("audio/x-dts"),
        Some(CapsSet::one(Caps::Audio {
            format: AudioFormat::Dts,
            channels: g2g_core::ANY_CHANNELS,
            sample_rate: g2g_core::ANY_SAMPLE_RATE,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }))
    );
    assert!(dts_caps(6).to_gst_string().starts_with("audio/x-dts"));
}
