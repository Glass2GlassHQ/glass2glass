// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

mod fallback_fanout_common;
#[path = "common/restarted_container.rs"]
mod restarted_container;

use std::sync::atomic::Ordering;

use restarted_container::{assert_plays_on, VIDEO_FRAME_MS};

// slower than the source reads, so pictures of the first life wait in the links when the audio has ended
const SLOW_SINK_FRAME_MS: u64 = 20;

#[tokio::test]
async fn a_restarted_container_waits_for_the_pictures_a_slow_sink_has_not_taken() {
    VIDEO_FRAME_MS.store(SLOW_SINK_FRAME_MS, Ordering::Relaxed);
    assert_plays_on("h264_aac_audio_ends_first.mkv", &["video", "audio"], "").await;
}
