// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/text_overlay.rs"]
mod text_overlay;

use std::ops::Range;

use g2g_core::{PipelinePacket, Segment};

use text_overlay::{at, black_picture, cue, overlay};

const PICTURES: usize = 20;
const CUE_PICTURES: Range<usize> = 5..15;

// a stream whose timestamps start at `picture`
fn starts_at(picture: usize) -> (usize, PipelinePacket) {
    let segment = Segment {
        start: at(picture),
        position: at(picture),
        ..Segment::new()
    };
    (0, PipelinePacket::Segment(segment))
}

#[tokio::test]
async fn a_cue_is_drawn_at_its_running_time() {
    let expected: Vec<bool> = (0..PICTURES)
        .map(|picture| CUE_PICTURES.contains(&picture))
        .collect();
    for (video_start, text_start) in [(2, 0), (0, 2), (3, 3)] {
        let mut video = vec![starts_at(video_start)];
        video.extend((0..PICTURES).map(|picture| (0, black_picture(at(video_start + picture)))));
        let cue = cue(CUE_PICTURES.start + text_start..CUE_PICTURES.end + text_start);
        let text = vec![starts_at(text_start), (0, cue)];
        assert_eq!(
            overlay(video, text).await,
            expected,
            "video from {video_start}, text from {text_start}"
        );
    }
}
