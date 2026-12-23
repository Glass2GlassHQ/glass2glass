// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, VideoCodec};
use g2g_plugins::ffmpegaudiodec::FfmpegAudioDec;
use g2g_plugins::ffmpegdec::FfmpegH264Dec;
use g2g_plugins::flacparse::FlacParse;
use g2g_plugins::typefind::elementary_video_caps;
use parsed_access_units::parsed_access_unit_bytes;

const H264: &[u8] = include_bytes!("fixtures/h264_320x180.h264");
const FLAC: &[u8] = include_bytes!("fixtures/flac_mono_8000.flac");

fn payloads(sink: CollectSink) -> Vec<Vec<u8>> {
    let frames = sink.packets.into_iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame),
        _ => None,
    });
    frames
        .map(|frame| frame.domain.as_system_slice().unwrap().to_vec())
        .collect()
}

async fn decoded(mut decoder: impl AsyncElement, caps: &Caps, packets: &[Vec<u8>]) -> Vec<u8> {
    decoder.configure_pipeline(caps).unwrap();
    let mut sink = CollectSink::default();
    for packet in packets {
        let frame = Frame::from_system_bytes(packet.clone(), FrameTiming::default(), 0);
        let packet = PipelinePacket::DataFrame(frame);
        decoder.process(packet, &mut sink).await.unwrap();
    }
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    payloads(sink).concat()
}

fn with_empty_packets(packets: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let pairs = packets.iter().map(|packet| [packet.clone(), Vec::new()]);
    pairs.flatten().collect()
}

#[tokio::test]
async fn an_empty_packet_does_not_end_the_video() {
    let units = parsed_access_unit_bytes(VideoCodec::H264, H264).await;
    let caps = elementary_video_caps(VideoCodec::H264);
    let expected = decoded(FfmpegH264Dec::new(), &caps, &units).await;
    let pictures = decoded(FfmpegH264Dec::new(), &caps, &with_empty_packets(&units)).await;
    assert!(!expected.is_empty());
    assert!(pictures == expected, "the same pictures");
}

#[tokio::test]
async fn an_empty_packet_does_not_end_the_sound() {
    let caps = Caps::Audio {
        format: AudioFormat::Flac,
        channels: 1,
        sample_rate: 8_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let mut parser = FlacParse::new();
    parser.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, FLAC, &mut sink).await;
    let frames = payloads(sink);
    let expected = decoded(FfmpegAudioDec::new(), &caps, &frames).await;
    let samples = decoded(FfmpegAudioDec::new(), &caps, &with_empty_packets(&frames)).await;
    assert!(!expected.is_empty());
    assert!(samples == expected, "the same samples");
}

#[tokio::test]
async fn a_flac_stream_that_ends_ahead_of_its_header_ends_without_an_error() {
    let caps = Caps::Audio {
        format: AudioFormat::Flac,
        channels: 1,
        sample_rate: 8_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    assert!(decoded(FfmpegAudioDec::new(), &caps, &[]).await.is_empty());
}
