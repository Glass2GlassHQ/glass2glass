// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

mod fallback_fanout_common;
#[path = "common/restarted_container.rs"]
mod restarted_container;

use restarted_container::assert_plays_on;

#[tokio::test]
async fn a_restarted_container_plays_on_where_it_stopped() {
    for file in ["av_seek_h264_aac.ts", "av_seek_h264_aac.mkv"] {
        assert_plays_on(file, &["video", "audio"], "").await;
    }
}

#[tokio::test]
async fn a_restarted_single_stream_plays_on_where_it_stopped() {
    for file in [
        "av_seek_h264_aac.ts",
        "h264_64x48_25fps_gop10_bframes_offset.mp4",
    ] {
        assert_plays_on(file, &["video"], "! autovideosink").await;
    }
}
