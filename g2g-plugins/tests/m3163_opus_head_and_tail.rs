// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "opus")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout};
use g2g_plugins::opusenc::OpusEnc;
use g2g_plugins::opusparse::OPUS_RATE_HZ;
use launch::{fixture, launch};

// ffmpeg's `-c:a libopus` file of one second of a sine
const OGG: &str = "opus_mono_1s.opus";
const SAMPLES: usize = 48_000;

#[tokio::test]
async fn the_output_gain_of_the_header_is_applied() {
    // gst and ffmpeg decode it to a peak of 292, and of 2921 without the gain
    const PEAKS: core::ops::RangeInclusive<u16> = 280..=304;
    let pcm = launch(&format!(
        "filesrc location={} ! matroskademux ! opusdec ! audio/x-raw,format=S16LE",
        fixture("opus_stereo_output_gain_minus_20db.mka")
    ))
    .await
    .concat();
    let peak = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&sample| i16::from_le_bytes(sample).unsigned_abs())
        .max()
        .expect("decoded samples");
    assert!(PEAKS.contains(&peak), "peak {peak}");
}

#[tokio::test]
async fn a_parser_passes_the_header_on() {
    let demuxed = format!("filesrc location={} ! oggdemux", fixture(OGG));
    let decoder = "opusdec ! audio/x-raw,format=S16LE";
    let direct = launch(&format!("{demuxed} ! {decoder}")).await.concat();
    let parsed = launch(&format!("{demuxed} ! opusparse ! {decoder}"))
        .await
        .concat();
    assert_eq!(parsed.len(), direct.len());
    assert!(parsed == direct);
}

#[tokio::test]
async fn the_samples_the_encoder_looks_ahead_by_are_encoded_at_the_end() {
    // ffmpeg and gst write 51 packets of 20 ms for one second
    const PACKETS: usize = 51;
    let mut encoder = OpusEnc::new();
    encoder
        .configure_pipeline(&Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 1,
            sample_rate: OPUS_RATE_HZ,
            channel_layout: ChannelLayout::UNSPECIFIED,
        })
        .expect("configure");
    let mut sink = CollectSink::default();
    let pcm = Frame::from_system_bytes(vec![0u8; SAMPLES * 2], FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(pcm), PipelinePacket::Eos] {
        encoder.process(packet, &mut sink).await.expect("process");
    }
    let packets = sink
        .packets
        .iter()
        .filter(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
        .count();
    assert_eq!(packets, PACKETS);
}

#[test]
fn mono_and_stereo_are_taken_with_their_speakers_declared() {
    let accepts = |channels, channel_layout| {
        OpusEnc::new()
            .configure_pipeline(&Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels,
                sample_rate: OPUS_RATE_HZ,
                channel_layout,
            })
            .is_ok()
    };
    assert!(accepts(1, ChannelLayout::MONO));
    assert!(accepts(2, ChannelLayout::STEREO));
    let back_speakers =
        ChannelLayout::of(&[g2g_core::ChannelPosition::Bl, g2g_core::ChannelPosition::Br]);
    assert!(!accepts(2, back_speakers));
}
