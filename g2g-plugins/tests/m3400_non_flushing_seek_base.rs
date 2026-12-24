// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{Seek, SeekFlags};

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{fixture, passes_of};

const MS: u64 = 1_000_000;

// a segment without a stop ends with the last unit, and the next turn's running time counts on from there
#[tokio::test]
async fn a_loop_over_the_whole_file_counts_the_last_picture() {
    let turn = |flags| Seek {
        flags: flags | SeekFlags::SEGMENT,
        ..Seek::flush_to(0)
    };
    let seeks = [turn(SeekFlags::FLUSH), turn(SeekFlags::NONE)];
    // 50 pictures at 25 a second, which the AVI file starts a picture late
    for (name, demux, pictures_end_ns) in [
        ("av_seek_h264_aac.mp4", "qtdemux", 2_000 * MS),
        ("av_seek_h264_aac.mkv", "matroskademux", 2_000 * MS),
        ("av_seek_h264_mp3.avi", "avidemux", 2_040 * MS),
        ("av_seek_vp8_vorbis.ogg", "oggdemux", 2_000 * MS),
    ] {
        let line = format!(
            "filesrc location={} ! {demux} name=d d.video_0 ! {{sink}}",
            fixture(name)
        );
        let passes = passes_of(&line, &seeks).await.unwrap();
        let [_, second] = &passes[..] else {
            panic!("{name}: {} passes", passes.len());
        };
        let base = second.segment.base;
        assert!(base.abs_diff(pictures_end_ns) <= MS, "{name}: {base}");
    }
}
