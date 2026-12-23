// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-decode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
mod decode_ref;
mod framemd5_common;
#[path = "common/media_foundation_decode.rs"]
mod media_foundation_decode;

use collect_sink::{feed_in_chunks, CollectSink};
use framemd5_common::ffmpeg_frame_md5s;
use g2g_core::runtime::block_on;
use g2g_core::{AsyncElement, Frame, PipelinePacket, Rate, VideoCodec};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::mfdecode::MfDecode;
use g2g_plugins::typefind::elementary_video_caps;
use media_foundation_decode::decode_h264;

fn pictures_match_ffmpeg(fixture: &str, picture: (u32, u32)) {
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let stream = std::fs::read(&path).expect("fixture");
    let mut parser = H264Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .expect("the parser opens");
    let mut parsed = CollectSink::default();
    block_on(feed_in_chunks(&mut parser, &stream, &mut parsed));
    let access_units: Vec<Frame> = parsed
        .packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect();
    let mut shown: Vec<u64> = access_units.iter().map(|unit| unit.timing.pts_ns).collect();
    shown.sort_unstable();
    let decoded = decode_h264(&mut MfDecode::new(), access_units, picture, Rate::Any);
    assert_eq!(decoded.md5s, ffmpeg_frame_md5s(&path).md5s, "{fixture}");
    assert_eq!(decoded.pts_ns, shown, "{fixture}");
}

#[test]
fn a_crop_at_the_left_and_top_shows_the_whole_picture() {
    pictures_match_ffmpeg("h264_304x180_crop.h264", (304, 180));
}

// three sequences of one coded size, and pictures of each still wait for output when the next SPS comes
#[test]
fn each_picture_is_cut_by_the_crop_it_was_coded_with() {
    pictures_match_ffmpeg("h264_80x48_corner_crops.h264", (80, 48));
}
