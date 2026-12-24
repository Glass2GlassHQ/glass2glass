// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "openh264"))]

use g2g_core::{Seek, SeekFlags, SeekType};

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{fixture, passes_of};

const MS: u64 = 1_000_000;
const START_NS: u64 = 400 * MS;
const STOP_NS: u64 = 1_200 * MS;
const NEXT_TARGET_NS: u64 = 1_600 * MS;

fn reverse(flags: SeekFlags) -> Seek {
    Seek {
        rate: -1.0,
        flags,
        stop_type: SeekType::Set,
        stop: STOP_NS,
        ..Seek::flush_to(START_NS)
    }
}

// the helper sends the second seek once the first pass ended with Eos or segment-done
#[tokio::test]
async fn a_seek_plays_on_after_a_reverse_pass() {
    // a local file with H.264 pictures plays through Mp4Src
    let line = format!(
        "uridecodebin uri=file:///{} ! {{sink}}",
        fixture("av_seek_h264_aac.mp4").trim_start_matches('/')
    );
    for flags in [SeekFlags::FLUSH, SeekFlags::FLUSH | SeekFlags::SEGMENT] {
        let passes = passes_of(&line, &[reverse(flags), Seek::flush_to(NEXT_TARGET_NS)])
            .await
            .unwrap();
        let [backward, forward] = &passes[..] else {
            panic!("{flags:?}: {} passes", passes.len());
        };
        assert_eq!(backward.segment.rate, -1.0);
        assert_eq!(forward.segment.rate, 1.0);
        let target = forward.segment.start;
        assert_eq!(forward.segment.to_stream_time(target), Some(NEXT_TARGET_NS));
        assert!(forward.pts().iter().any(|&pts_ns| pts_ns >= target));
    }
}
