// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::time::ticks_to_ns;
use g2g_core::{AsyncElement, VideoCodec};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};
mod ts_video_pts_common;
use ts_video_pts_common::{
    demux_pts, h264_poc_type_2_stream,
    Structure::{self, BottomField, Frame, TopField},
    PERIOD,
};

const FIELD: u64 = PERIOD / 2;
const H264_STREAM_TYPE: u8 = 0x1B;
const PICTURES: [Structure; 9] = [
    TopField,
    BottomField,
    TopField,
    BottomField,
    Frame,
    Frame,
    TopField,
    BottomField,
    TopField,
];

fn presentation_90khz() -> Vec<u64> {
    let mut next = 0;
    PICTURES
        .iter()
        .map(|&structure| {
            let shown = next;
            next += if structure == Frame { PERIOD } else { FIELD };
            shown
        })
        .collect()
}

#[tokio::test]
async fn h264parse_shows_fields_half_a_frame_period_apart() {
    let mut parser = H264Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .unwrap();
    let mut sink = CollectSink::default();
    let stream = h264_poc_type_2_stream(&PICTURES, true).concat();
    feed_in_chunks(&mut parser, &stream, &mut sink).await;
    let timings: Vec<FrameTiming> = sink
        .packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect();
    let ns = |ticks| ticks_to_ns(ticks, 90_000);
    let shown: Vec<u64> = timings.iter().map(|timing| timing.pts_ns).collect();
    let expected: Vec<u64> = presentation_90khz().into_iter().map(ns).collect();
    assert_eq!(shown, expected);
    for (timing, structure) in timings.iter().zip(PICTURES) {
        if structure != Frame {
            assert_eq!(timing.duration_ns, ns(FIELD));
        }
    }
}

#[test]
fn a_frame_period_measured_from_stamps_counts_fields() {
    const STAMPED: [usize; 2] = [0, 4];
    let expected = presentation_90khz();
    let stamps: Vec<Option<u64>> = expected
        .iter()
        .enumerate()
        .map(|(index, &pts)| STAMPED.contains(&index).then_some(pts))
        .collect();
    let shown = demux_pts(
        H264_STREAM_TYPE,
        &h264_poc_type_2_stream(&PICTURES, false),
        &stamps,
    );
    let after_second_stamp = STAMPED[1]..;
    let expected: Vec<Option<u64>> = expected.into_iter().map(Some).collect();
    assert_eq!(
        shown[after_second_stamp.clone()],
        expected[after_second_stamp]
    );
}
