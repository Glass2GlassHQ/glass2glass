// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, Rate, Segment, VideoCodec};
use g2g_plugins::av1parse::Av1Parse;
use g2g_plugins::av2parse::Av2Parse;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::mpegvideoparse::MpegVideoParse;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};

const H264: &[u8] = include_bytes!("fixtures/h264_320x180.h264");
const H264_BFRAMES: &[u8] = include_bytes!("fixtures/h264_64x48_bframes.h264");
const MPEG2: &[u8] = include_bytes!("fixtures/mpeg2_64x48_25fps_bframes.m2v");
const AV1: &[u8] = include_bytes!("fixtures/av1_321x181.obu");
const AV2: &[u8] = include_bytes!("fixtures/av2_66x70.obu");

fn timings(packets: &[PipelinePacket]) -> Vec<FrameTiming> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect()
}

fn whole(stream: &[u8]) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        stream.to_vec(),
        FrameTiming::default(),
        0,
    ))
}

async fn assert_the_size_is_announced_again(
    mut parser: impl AsyncElement,
    codec: VideoCodec,
    stream: &[u8],
) {
    let unsized_caps = elementary_video_caps(codec);
    parser.configure_pipeline(&unsized_caps).expect("configure");
    let mut sink = CollectSink::default();
    for packet in [
        PipelinePacket::CapsChanged(unsized_caps.clone()),
        whole(stream),
        PipelinePacket::Segment(Segment::new()),
        PipelinePacket::CapsChanged(unsized_caps.clone()),
        whole(stream),
        PipelinePacket::Eos,
    ] {
        parser.process(packet, &mut sink).await.expect("parse");
    }
    let announced: Vec<&Caps> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::CapsChanged(caps) => Some(caps),
            _ => None,
        })
        .collect();
    assert_eq!(announced.len(), 4, "{codec:?}: {announced:?}");
    assert_eq!(announced[2], &unsized_caps);
    assert_eq!(announced[1], announced[3], "{codec:?}");
}

#[tokio::test]
async fn caps_from_upstream_are_refined_again() {
    assert_the_size_is_announced_again(H264Parse::reframing(), VideoCodec::H264, H264).await;
    assert_the_size_is_announced_again(MpegVideoParse::new(), VideoCodec::Mpeg2, MPEG2).await;
    assert_the_size_is_announced_again(Av1Parse::reframing(), VideoCodec::Av1, AV1).await;
    assert_the_size_is_announced_again(Av2Parse::reframing(), VideoCodec::Av2, AV2).await;
}

#[tokio::test]
async fn av2parse_finishes_the_held_unit_before_a_new_segment() {
    let mut caps = elementary_video_caps(VideoCodec::Av2);
    let mut parser = Av2Parse::reframing();
    parser.configure_pipeline(&caps).expect("configure");
    if let Caps::CompressedVideo { framerate, .. } = &mut caps {
        *framerate = Rate::Fixed(25 << 16);
    }
    let mut sink = CollectSink::default();
    for packet in [
        PipelinePacket::CapsChanged(caps),
        whole(AV2),
        PipelinePacket::Segment(Segment::new()),
        whole(AV2),
        PipelinePacket::Eos,
    ] {
        parser.process(packet, &mut sink).await.expect("parse");
    }
    let boundary = sink
        .packets
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Segment(_)))
        .expect("the segment goes through");
    let pts = |packets| -> Vec<u64> {
        timings(packets)
            .iter()
            .map(|timing| timing.pts_ns)
            .collect()
    };
    let (first, second) = sink.packets.split_at(boundary);
    assert!(pts(first).len() > 1);
    assert_eq!(pts(first), pts(second));
}

// a PPS that differs from `pps` only in its id, which leads the payload as an exp-Golomb code
fn pps_with_id(pps: &[u8], id: u32) -> Vec<u8> {
    let mut bits: String = pps[1..].iter().map(|byte| format!("{byte:08b}")).collect();
    assert!(bits.starts_with('1'), "the fixture's PPS id is 0");
    let code = format!("{:b}", id + 1);
    bits.replace_range(..1, &format!("{}{code}", "0".repeat(code.len() - 1)));
    while !bits.len().is_multiple_of(8) {
        bits.push('0');
    }
    let payload = bits
        .as_bytes()
        .chunks(8)
        .map(|byte| u8::from_str_radix(std::str::from_utf8(byte).unwrap(), 2).unwrap());
    [&[0, 0, 0, 1, pps[0]][..], &payload.collect::<Vec<u8>>()].concat()
}

#[tokio::test]
async fn pictures_are_timed_in_a_stream_with_many_parameter_sets() {
    const NAL_TYPE_PPS: u8 = 8;
    const EXTRA_PARAMETER_SETS: u32 = 20;
    let parsed = |stream: Vec<u8>| async move {
        let mut parser = H264Parse::reframing();
        parser
            .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
            .expect("configure");
        let mut sink = CollectSink::default();
        feed_in_chunks(&mut parser, &stream, &mut sink).await;
        timings(&sink.packets)
    };
    let mut many_parameter_sets = Vec::new();
    for nal in annexb::nal_payloads(H264_BFRAMES) {
        many_parameter_sets.extend_from_slice(&[0, 0, 0, 1]);
        many_parameter_sets.extend_from_slice(&nal);
        if nal[0] & 0x1F == NAL_TYPE_PPS {
            for id in 1..=EXTRA_PARAMETER_SETS {
                many_parameter_sets.extend(pps_with_id(&nal, id));
            }
        }
    }
    let expected = parsed(H264_BFRAMES.to_vec()).await;
    assert!(expected.iter().all(|timing| timing.pts().is_some()));
    assert_eq!(parsed(many_parameter_sets).await, expected);
}
