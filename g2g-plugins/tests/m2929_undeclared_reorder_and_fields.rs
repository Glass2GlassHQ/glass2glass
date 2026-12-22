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
#[path = "common/fragmented_mp4.rs"]
mod fragmented_mp4;
use fragmented_mp4::{be32, child, fragment_samples, mux_raw_video};
#[allow(dead_code)] // the transport stream tests use the rest
mod ts_video_pts_common;
use ts_video_pts_common::{h264_field_coded_stream, h264_stream, PictureKind, PERIOD};

const FIELD: u64 = PERIOD / 2;
const POC_LSBS: u32 = 16;
// the frames level 3.1 holds at 1280x720 and at 1280x1440, and no SPS here declares a reorder depth
const PICTURE_BUFFER_FRAMES: u64 = 5;
const FIELD_STREAM_BUFFER_FRAMES: u64 = 2;
const MINI_GOPS: u32 = 4;

// the display position of each frame, coded I P B B P B B ...
fn reordered_positions() -> Vec<u32> {
    let mini_gop = |index: u32| [3, 1, 2].map(|position| 3 * index + position);
    [0].into_iter()
        .chain((0..MINI_GOPS).flat_map(mini_gop))
        .collect()
}

// two order counts a frame
fn frame_coded(positions: &[u32]) -> Vec<u8> {
    let pictures: Vec<(PictureKind, u32, u32)> = positions
        .iter()
        .enumerate()
        .map(|(index, position)| {
            let kind = match index {
                0 => PictureKind::Idr,
                _ => PictureKind::Reference,
            };
            (kind, index as u32 % POC_LSBS, 2 * position % POC_LSBS)
        })
        .collect();
    h264_stream(&pictures, true).concat()
}

fn field_coded(positions: &[u32]) -> Vec<u8> {
    let counts: Vec<u32> = positions
        .iter()
        .flat_map(|position| [2 * position % POC_LSBS, (2 * position + 1) % POC_LSBS])
        .collect();
    h264_field_coded_stream(&counts, true).concat()
}

async fn parsed(stream: &[u8]) -> Vec<FrameTiming> {
    let mut parser = H264Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, stream, &mut sink).await;
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect()
}

fn ns(ticks_90khz: u64) -> u64 {
    ticks_to_ns(ticks_90khz, 90_000)
}

fn check_decode_times(timings: &[FrameTiming], unit_90khz: u64, buffer_frames: u64) {
    let untimed = ((buffer_frames + 1) * PERIOD / unit_90khz) as usize;
    assert!(timings.len() > untimed);
    for (index, timing) in timings.iter().enumerate() {
        // one frame of reordering
        let expected = (index >= untimed).then(|| ns(index as u64 * unit_90khz - PERIOD));
        assert_eq!(timing.dts(), expected, "unit {index}");
    }
}

#[tokio::test]
async fn a_reorder_depth_the_vui_leaves_out_is_measured() {
    let positions = reordered_positions();
    let timings = parsed(&frame_coded(&positions)).await;
    for (timing, position) in timings.iter().zip(&positions) {
        assert_eq!(timing.pts_ns, ns(u64::from(*position) * PERIOD));
    }
    check_decode_times(&timings, PERIOD, PICTURE_BUFFER_FRAMES);
}

#[tokio::test]
async fn fields_decode_half_a_frame_period_apart() {
    let positions = reordered_positions();
    let timings = parsed(&field_coded(&positions)).await;
    assert_eq!(timings.len(), 2 * positions.len());
    assert!(timings.iter().all(|timing| timing.duration_ns == ns(FIELD)));
    check_decode_times(&timings, FIELD, FIELD_STREAM_BUFFER_FRAMES);
}

#[tokio::test]
async fn a_second_idr_field_follows_the_last_field() {
    let group = field_coded(&reordered_positions());
    let timings = parsed(&[group.clone(), group].concat()).await;
    let mut pts: Vec<u64> = timings.iter().map(|timing| timing.pts_ns).collect();
    pts.sort_unstable();
    let expected: Vec<u64> = (0..pts.len() as u64).map(|unit| ns(unit * FIELD)).collect();
    assert_eq!(pts, expected);
    check_decode_times(&timings, FIELD, FIELD_STREAM_BUFFER_FRAMES);
}

#[tokio::test]
async fn b_frames_after_an_in_order_opening_keep_decode_times_in_order() {
    let in_order = 0..10;
    let positions: Vec<u32> = in_order.chain([12, 10, 11, 15, 13, 14]).collect();
    let timings = parsed(&frame_coded(&positions)).await;
    let decode: Vec<u64> = timings
        .iter()
        .map(|timing| timing.dts().unwrap_or(timing.pts_ns))
        .collect();
    assert!(decode.is_sorted(), "{decode:?}");
    for (dts_ns, timing) in decode.iter().zip(&timings) {
        assert!(*dts_ns <= timing.pts_ns);
    }
}

async fn check_muxed(stream: &[u8], unit_90khz: u64) {
    let file = mux_raw_video(stream, "h264parse", "mp4mux").await;
    let samples = fragment_samples(&file);
    let elst = child(&file, &[b"moov", b"trak", b"edts", b"elst"]);
    let media_time = be32(elst, 12);
    assert_eq!(media_time, PERIOD as i64, "one frame of reordering");
    for (index, sample) in samples.iter().enumerate() {
        assert_eq!(sample.decode, index as i64 * unit_90khz as i64);
    }
    let timings = parsed(stream).await;
    assert_eq!(samples.len(), timings.len());
    for (sample, timing) in samples.iter().zip(&timings) {
        let presented_ns = ns((sample.presentation - media_time) as u64);
        assert_eq!(presented_ns, timing.pts_ns);
    }
}

#[tokio::test]
async fn fragmented_mp4_times_both_back_to_the_first_unit() {
    let positions = reordered_positions();
    check_muxed(&frame_coded(&positions), PERIOD).await;
    check_muxed(&field_coded(&positions), FIELD).await;
}

#[tokio::test]
async fn an_undeclared_stream_that_never_reorders_has_no_edit() {
    let positions: Vec<u32> = (0..12).collect();
    let file = mux_raw_video(&frame_coded(&positions), "h264parse", "mp4mux").await;
    assert!(!file.windows(4).any(|kind| kind == b"edts"));
    for (index, sample) in fragment_samples(&file).iter().enumerate() {
        assert_eq!(sample.decode, index as i64 * PERIOD as i64);
        assert_eq!(sample.presentation, sample.decode);
    }
}
