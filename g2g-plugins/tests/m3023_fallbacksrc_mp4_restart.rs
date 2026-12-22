// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

mod fallback_fanout_common;
#[path = "common/restarted_container.rs"]
mod restarted_container;

use restarted_container::assert_plays_on;

#[tokio::test]
async fn a_restarted_mp4_file_plays_on_where_it_stopped() {
    for file in [
        "av_seek_h264_aac.mp4",
        "av_seek_h264_aac_faststart.mp4",
        "h264_aac_frag_keyframe.mp4",
    ] {
        assert_plays_on(file, &["video", "audio"], "").await;
    }
}
