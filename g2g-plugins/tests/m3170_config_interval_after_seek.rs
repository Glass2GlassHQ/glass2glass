// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, BitstreamAlignment, Caps, Segment, VideoCodec};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const H264: &[u8] = include_bytes!("fixtures/h264_320x180.h264");
const KEYFRAME_SPACING_NS: u64 = 500_000_000;
const NAL_TYPE_IDR: u8 = 5;
const NAL_TYPE_SPS: u8 = 7;

fn nal_types(access_unit: &[u8]) -> Vec<u8> {
    annexb::nal_payloads(access_unit)
        .iter()
        .map(|nal| nal[0] & 0x1F)
        .collect()
}

fn keyframe(bytes: &[u8], pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes.to_vec(), timing, 0))
}

// the times in tenths of a second at which parameter sets go out after playing `first_pass_start..` for 3 s and then `seek`
async fn insertions_after_a_seek(seek: Vec<PipelinePacket>, target_ns: u64) -> Vec<u64> {
    const KEYFRAMES_PER_PASS: u64 = 6;
    const FIRST_PASS_START_NS: u64 = 100_000_000_000;
    const TENTH_NS: u64 = 100_000_000;
    let with_parameter_sets = annexb::access_units(H264).remove(0);
    let bare_idr: Vec<u8> = annexb::nal_payloads(&with_parameter_sets)
        .into_iter()
        .filter(|nal| nal[0] & 0x1F == NAL_TYPE_IDR)
        .flat_map(|nal| [&[0, 0, 0, 1][..], &nal].concat())
        .collect();
    let mut caps = elementary_video_caps(VideoCodec::H264);
    if let Caps::CompressedVideo { alignment, .. } = &mut caps {
        *alignment = BitstreamAlignment::AccessUnit;
    }
    let mut parser = H264Parse::reframing().with_config_interval(1);
    parser.configure_pipeline(&caps).expect("configure");
    let mut sink = CollectSink::default();
    let mut packets = vec![keyframe(&with_parameter_sets, FIRST_PASS_START_NS)];
    let pass = |start_ns: u64| {
        let bare_idr = bare_idr.clone();
        (0..KEYFRAMES_PER_PASS)
            .map(move |index| keyframe(&bare_idr, start_ns + index * KEYFRAME_SPACING_NS))
    };
    packets.extend(pass(FIRST_PASS_START_NS + KEYFRAME_SPACING_NS));
    packets.extend(seek);
    let before_seek = sink_len_after(&mut parser, &mut sink, packets).await;
    let after_seek = pass(target_ns).collect();
    sink_len_after(&mut parser, &mut sink, after_seek).await;
    sink.packets[before_seek..]
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .filter(|frame| {
            nal_types(frame.domain.as_system_slice().expect("system")).contains(&NAL_TYPE_SPS)
        })
        .map(|frame| frame.timing.pts_ns / TENTH_NS)
        .collect()
}

async fn sink_len_after(
    parser: &mut H264Parse,
    sink: &mut CollectSink,
    packets: Vec<PipelinePacket>,
) -> usize {
    for packet in packets {
        parser.process(packet, sink).await.expect("parse");
    }
    sink.packets.len()
}

#[tokio::test]
async fn parameter_sets_go_out_from_the_seek_target_on() {
    let segment = || PipelinePacket::Segment(Segment::new());
    let flushing = insertions_after_a_seek(vec![PipelinePacket::Flush, segment()], 0).await;
    assert_eq!(flushing, [0, 10, 20]);
    let without_flush = insertions_after_a_seek(vec![segment()], 0).await;
    assert_eq!(without_flush, [0, 10, 20]);
    // 200 ms after the last keyframe before the seek, inside the interval
    let nearby =
        insertions_after_a_seek(vec![PipelinePacket::Flush, segment()], 103_200_000_000).await;
    assert_eq!(nearby, [1032, 1042, 1052]);
}
