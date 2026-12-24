// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{Seek, SeekFlags, SeekType};

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{fixture, passes_of};

const MS: u64 = 1_000_000;
const TARGET_NS: u64 = 400 * MS;
const STOP_NS: u64 = 1_000 * MS;

fn span(flags: SeekFlags) -> Seek {
    Seek {
        flags,
        stop_type: SeekType::Set,
        stop: STOP_NS,
        ..Seek::flush_to(TARGET_NS)
    }
}

// parse_launch pins the PID for a plain tsdemux on a file
#[tokio::test]
async fn a_pinned_pid_plays_to_the_stop_of_a_seek() {
    let line = format!(
        "filesrc location={} ! tsdemux ! {{sink}}",
        fixture("av_seek_h264_aac.ts")
    );
    let plain = span(SeekFlags::FLUSH);
    let segment = span(SeekFlags::FLUSH | SeekFlags::SEGMENT);
    for seeks in [&[plain][..], &[segment, plain], &[plain, plain]] {
        let passes = passes_of(&line, seeks)
            .await
            .unwrap_or_else(|e| panic!("{seeks:?}: {e:?}"));
        assert_eq!(passes.len(), seeks.len());
        for pass in &passes {
            let stop = pass.segment.stop.unwrap();
            let last = pass
                .pts()
                .into_iter()
                .filter(|&pts_ns| pts_ns <= stop)
                .max();
            // 25 pictures a second
            assert!(stop - last.unwrap() < 40 * MS, "{seeks:?}");
        }
    }
}
