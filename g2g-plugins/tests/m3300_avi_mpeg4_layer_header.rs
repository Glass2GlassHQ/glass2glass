// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "ffmpeg")]

#[path = "common/sink_times.rs"]
mod sink_times;
use sink_times::{fixture, frame_times};

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=0.6 -c:v mpeg4 -bf 2 -g 10 v.mp4, then ffmpeg -i v.mp4 -c copy
#[tokio::test]
async fn mpeg4_decodes_with_its_layer_header_in_the_stream_format_alone() {
    const FRAMES: u64 = 15;
    const FRAME_NS: u64 = 40_000_000;
    let line = format!(
        "filesrc location={} ! decodebin ! video/x-raw ! checksumsink name=pictures",
        fixture("avi_mpeg4_vol_in_strf.avi")
    );
    let expected: Vec<u64> = (0..FRAMES).map(|frame| frame * FRAME_NS).collect();
    assert_eq!(frame_times(&line, "pictures").await, expected);
}
