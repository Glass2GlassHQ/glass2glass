// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, Rate, VideoCodec};
use g2g_plugins::av1parse::Av1Parse;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};

const LOW_OVERHEAD: &[u8] = include_bytes!("fixtures/av1_321x181.obu");
const ANNEX_B: &[u8] = include_bytes!("fixtures/av1_321x181_annexb.obu");
const FRAME_PERIOD_NS: u64 = 40_000_000;
const PICTURES: u64 = 10;

fn timings(sink: CollectSink) -> Vec<FrameTiming> {
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect()
}

async fn parser_after_caps(framerate: Rate, sink: &mut CollectSink) -> Av1Parse {
    let mut caps = elementary_video_caps(VideoCodec::Av1);
    let mut parser = Av1Parse::reframing();
    parser.configure_pipeline(&caps).expect("configure");
    if let Caps::CompressedVideo {
        framerate: declared,
        ..
    } = &mut caps
    {
        *declared = framerate;
    }
    parser
        .process(PipelinePacket::CapsChanged(caps), sink)
        .await
        .expect("caps");
    parser
}

#[tokio::test]
async fn a_raw_stream_is_timed_from_its_frame_rate() {
    for stream in [LOW_OVERHEAD, ANNEX_B] {
        let mut sink = CollectSink::default();
        let mut parser = parser_after_caps(Rate::Fixed(25 << 16), &mut sink).await;
        feed_in_chunks(&mut parser, stream, &mut sink).await;
        let timings = timings(sink);
        let pts: Vec<u64> = timings.iter().map(|timing| timing.pts_ns).collect();
        let expected: Vec<u64> = (0..PICTURES).map(|index| index * FRAME_PERIOD_NS).collect();
        assert_eq!(pts, expected);
        let keyframes: Vec<bool> = timings.iter().map(|timing| timing.keyframe).collect();
        assert!(keyframes[0]);
        assert!(!keyframes[1..].contains(&true));
    }
}

#[tokio::test]
async fn without_a_frame_rate_only_the_first_unit_is_stamped() {
    let mut sink = CollectSink::default();
    let mut parser = parser_after_caps(Rate::Any, &mut sink).await;
    feed_in_chunks(&mut parser, LOW_OVERHEAD, &mut sink).await;
    let timings = timings(sink);
    assert_eq!(timings.len() as u64, PICTURES);
    assert_eq!(timings[0].pts(), Some(0));
    assert!(timings[1..].iter().all(|timing| timing.pts().is_none()));
}

#[tokio::test]
async fn an_upstream_timestamp_moves_the_clock() {
    const STAMP_NS: u64 = 7_000_000_000;
    let mut sink = CollectSink::default();
    let mut parser = parser_after_caps(Rate::Fixed(25 << 16), &mut sink).await;
    let stamped = FrameTiming {
        pts_ns: STAMP_NS,
        ..FrameTiming::default()
    };
    let whole_stream = Frame::from_system_bytes(LOW_OVERHEAD.to_vec(), stamped, 0);
    for packet in [PipelinePacket::DataFrame(whole_stream), PipelinePacket::Eos] {
        parser.process(packet, &mut sink).await.expect("parse");
    }
    let pts: Vec<u64> = timings(sink).iter().map(|timing| timing.pts_ns).collect();
    let expected: Vec<u64> = (0..PICTURES)
        .map(|index| STAMP_NS + index * FRAME_PERIOD_NS)
        .collect();
    assert_eq!(pts, expected);
}
