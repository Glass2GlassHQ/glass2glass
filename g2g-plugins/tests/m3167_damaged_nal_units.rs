// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, VideoCodec};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::h266parse::H266Parse;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};

const H264: &[u8] = include_bytes!("fixtures/h264_64x48_bframes.h264");
const H265: &[u8] = include_bytes!("fixtures/h265_320x180.hevc");
const H266: &[u8] = include_bytes!("fixtures/h266_322x182_main10.266");
const LARGE_H264: &[u8] = include_bytes!("fixtures/h264_640x480.h264");
const START_CODE: [u8; 4] = [0, 0, 0, 1];
const FORBIDDEN_ZERO_BIT: u8 = 0x80;

fn access_units(packets: &[PipelinePacket]) -> Vec<Vec<u8>> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                Some(frame.domain.as_system_slice().expect("system").to_vec())
            }
            _ => None,
        })
        .collect()
}

async fn parse(mut parser: impl AsyncElement, codec: VideoCodec, stream: &[u8]) -> Vec<Vec<u8>> {
    parser
        .configure_pipeline(&elementary_video_caps(codec))
        .expect("configure");
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, stream, &mut sink).await;
    access_units(&sink.packets)
}

async fn assert_a_damaged_nal_unit_stays_in_its_access_unit<P: AsyncElement>(
    parser: fn() -> P,
    codec: VideoCodec,
    stream: &[u8],
) {
    let clean = parse(parser(), codec, stream).await;
    assert!(clean.len() > 5, "{codec:?}");
    let damaged_nal = [
        &START_CODE[..],
        &[FORBIDDEN_ZERO_BIT | 0x61, 0x11, 0xC4, 0x22],
    ]
    .concat();
    let mut expected = clean.clone();
    expected[2].extend_from_slice(&damaged_nal);
    let parsed = parse(parser(), codec, &expected.concat()).await;
    assert_eq!(parsed.len(), clean.len(), "{codec:?}");
    assert_eq!(parsed, expected, "{codec:?}");
}

#[tokio::test]
async fn a_nal_unit_with_the_forbidden_bit_does_not_stop_the_parser() {
    assert_a_damaged_nal_unit_stays_in_its_access_unit(
        H264Parse::reframing,
        VideoCodec::H264,
        H264,
    )
    .await;
    assert_a_damaged_nal_unit_stays_in_its_access_unit(
        H265Parse::reframing,
        VideoCodec::H265,
        H265,
    )
    .await;
    assert_a_damaged_nal_unit_stays_in_its_access_unit(
        H266Parse::reframing,
        VideoCodec::H266,
        H266,
    )
    .await;
}

#[tokio::test]
async fn a_buffer_above_the_pending_limit_is_split() {
    const PENDING_LIMIT_BYTES: usize = 16 * 1024 * 1024;
    let units_per_copy = parse(H264Parse::reframing(), VideoCodec::H264, LARGE_H264)
        .await
        .len();
    let copies = PENDING_LIMIT_BYTES / LARGE_H264.len() + 1;
    let mut parser = H264Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .expect("configure");
    let mut sink = CollectSink::default();
    let whole_file = Frame::from_system_bytes(LARGE_H264.repeat(copies), FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(whole_file), PipelinePacket::Eos] {
        parser.process(packet, &mut sink).await.expect("parse");
    }
    assert_eq!(access_units(&sink.packets).len(), units_per_copy * copies);
}
