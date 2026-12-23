// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/fragmented_mp4.rs"]
mod fragmented_mp4;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use fragmented_mp4::fragment_samples;
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, Caps, ChannelLayout, MultiInputElement, ANY_SAMPLE_RATE};
use g2g_plugins::mp4muxn::Mp4MuxN;
use hls_mux_fixture::{frame, CaptureSink};

const SAMPLES_PER_FRAME: u32 = 960;

// `frames` frames of 20 ms each, in a code 3 packet
fn opus_packet(frames: u8) -> Vec<u8> {
    const FULL_BAND_20_MS: u8 = 31;
    vec![FULL_BAND_20_MS << 3 | 3, frames, 0, 0, 0]
}

async fn durations(frames_of_packets: &[u8]) -> Vec<i64> {
    let mut mux = Mp4MuxN::new(1);
    mux.configure_pipeline(
        0,
        &Caps::Audio {
            format: AudioFormat::Opus,
            channels: 1,
            sample_rate: ANY_SAMPLE_RATE,
            channel_layout: ChannelLayout::UNSPECIFIED,
        },
    )
    .unwrap();
    let mut out = CaptureSink::default();
    let mut pts_ns = 0;
    for &frames in frames_of_packets {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        pts_ns += u64::from(frames) * 20_000_000;
        let packet = frame(opus_packet(frames), timing);
        mux.process(0, packet, &mut out).await.unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut out).await.unwrap();
    let file: Vec<u8> = out
        .frames
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect();
    fragment_samples(&file)
        .iter()
        .map(|sample| sample.duration)
        .collect()
}

fn expected(frames_of_packets: &[u8]) -> Vec<i64> {
    let samples = |frames: &u8| i64::from(u32::from(*frames) * SAMPLES_PER_FRAME);
    frames_of_packets.iter().map(samples).collect()
}

#[tokio::test]
async fn the_first_packet_of_a_stream_without_a_known_rate_lasts_as_long_as_it_says() {
    assert_eq!(durations(&[1, 1]).await, expected(&[1, 1]));
}

#[tokio::test]
async fn packets_of_different_lengths_keep_their_own() {
    let packets = [3, 5, 1, 5, 3, 1];
    assert_eq!(durations(&packets).await, expected(&packets));
}
