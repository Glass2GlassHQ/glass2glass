// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, BitstreamAlignment, Caps, Segment, VideoCodec};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::h266parse::H266Parse;
use g2g_plugins::mpegvideoparse::MpegVideoParse;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};

const H264: &[u8] = include_bytes!("fixtures/h264_320x180.h264");
const H265: &[u8] = include_bytes!("fixtures/h265_640x480.h265");
const H266: &[u8] = include_bytes!("fixtures/h266_322x182_main10.266");
const MPEG2: &[u8] = include_bytes!("fixtures/mpeg2_64x48_25fps_bframes.m2v");
const FRAME_PERIOD_NS: u64 = 40_000_000;

fn frames(sink: CollectSink) -> Vec<Frame> {
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

fn container_caps(codec: VideoCodec) -> Caps {
    let mut caps = elementary_video_caps(codec);
    let sample_alignment = match codec {
        VideoCodec::Mpeg2 => BitstreamAlignment::Unspecified,
        _ => BitstreamAlignment::AccessUnit,
    };
    if let Caps::CompressedVideo { alignment, .. } = &mut caps {
        *alignment = sample_alignment;
    }
    caps
}

// the samples a demuxer sends twice, the second time behind the segment a loop opens
async fn assert_a_loop_starts_at_zero_again<P: AsyncElement>(
    parser: fn() -> P,
    codec: VideoCodec,
    stream: &[u8],
) {
    let mut splitter = parser();
    splitter
        .configure_pipeline(&elementary_video_caps(codec))
        .expect("configure");
    let mut split = CollectSink::default();
    feed_in_chunks(&mut splitter, stream, &mut split).await;
    let samples: Vec<Vec<u8>> = frames(split)
        .iter()
        .map(|frame| frame.domain.as_system_slice().expect("system").to_vec())
        .collect();
    let span_ns = samples.len() as u64 * FRAME_PERIOD_NS;
    let sample_pts: Vec<u64> = (0..samples.len() as u64)
        .map(|index| index * FRAME_PERIOD_NS)
        .collect();

    let mut looped = parser();
    looped
        .configure_pipeline(&container_caps(codec))
        .expect("configure");
    let mut sink = CollectSink::default();
    for base in [0, span_ns] {
        let segment = Segment {
            base,
            ..Segment::new()
        };
        let pass = samples.iter().zip(&sample_pts).map(|(sample, &pts_ns)| {
            let timing = FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            };
            PipelinePacket::DataFrame(Frame::from_system_bytes(sample.clone(), timing, 0))
        });
        for packet in [PipelinePacket::Segment(segment)].into_iter().chain(pass) {
            looped.process(packet, &mut sink).await.expect("parse");
        }
    }
    looped
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("Eos");
    let parsed_pts: Vec<u64> = frames(sink)
        .iter()
        .map(|frame| frame.timing.pts_ns)
        .collect();
    let (first_pass, second_pass) = parsed_pts.split_at(samples.len());
    assert_eq!(first_pass, sample_pts, "{codec:?}: first pass");
    assert_eq!(second_pass, sample_pts, "{codec:?}: second pass");
}

#[tokio::test]
async fn the_first_picture_of_a_segment_loop_keeps_its_zero_timestamp() {
    assert_a_loop_starts_at_zero_again(H264Parse::reframing, VideoCodec::H264, H264).await;
    assert_a_loop_starts_at_zero_again(H265Parse::reframing, VideoCodec::H265, H265).await;
    assert_a_loop_starts_at_zero_again(H266Parse::reframing, VideoCodec::H266, H266).await;
}

#[tokio::test]
async fn a_looped_mpeg2_sample_keeps_its_zero_timestamp() {
    assert_a_loop_starts_at_zero_again(MpegVideoParse::new, VideoCodec::Mpeg2, MPEG2).await;
}
