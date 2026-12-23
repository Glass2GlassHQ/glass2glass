// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "ffmpeg"))]

#[path = "common/sink_times.rs"]
mod sink_times;
use sink_times::{fixture, frame_times};

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=0.6 -f lavfi -i sine=440:sample_rate=48000:duration=0.6 -c:v libvpx-vp9 -c:a aac
#[tokio::test]
async fn decodebin_plays_the_vp9_picture_of_an_mp4() {
    const FRAMES: usize = 15;
    let line = format!(
        "filesrc location={} ! decodebin ! video/x-raw ! checksumsink name=pictures",
        fixture("mp4_vp9_aac.mp4")
    );
    assert_eq!(frame_times(&line, "pictures").await.len(), FRAMES);
}
