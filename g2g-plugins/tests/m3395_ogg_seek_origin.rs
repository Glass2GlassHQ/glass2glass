// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{Seek, StreamType};

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{fixture, passes_of};

// the sound starts 0.2 s ahead of the pictures, with the video stream first in the file, see m3299
const LATE_VIDEO: &str = "ogg_vp8_late_vorbis.ogg";
const TARGET_NS: u64 = 500_000_000;

#[tokio::test]
async fn a_seek_ahead_of_the_first_frame_counts_from_the_earliest_stream() {
    // one read that holds the whole file, and reads shorter than the pages ahead of the sound
    for blocksize in [65_536, 512] {
        let line = format!(
            "filesrc location={} blocksize={blocksize} ! oggdemux name=d \
             d.video_0 ! {{sink}} d.audio_0 ! {{sink}}",
            fixture(LATE_VIDEO)
        );
        let whole = passes_of(&line, &[]).await.unwrap();
        let sound = whole.iter().find(|pass| pass.kind == StreamType::Audio);
        let target_pts_ns = sound.unwrap().segment.start + TARGET_NS;
        let passes = passes_of(&line, &[Seek::flush_to(TARGET_NS)])
            .await
            .unwrap();
        for kind in [StreamType::Video, StreamType::Audio] {
            let pass = passes.iter().rfind(|pass| pass.kind == kind);
            let segment = pass.unwrap_or_else(|| panic!("no {kind:?}")).segment;
            assert_eq!(
                segment.start, target_pts_ns,
                "blocksize {blocksize} {kind:?}"
            );
            assert_eq!(segment.to_stream_time(target_pts_ns), Some(TARGET_NS));
        }
    }
}
