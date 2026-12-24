// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{Seek, SeekFlags, SeekType};

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{fixture, passes_of};

const MS: u64 = 1_000_000;
const TARGET_NS: u64 = 1_020 * MS;
const STOP_NS: u64 = 1_400 * MS;
// a stream and the longest time between two of its units
const STREAMS: [(&str, &str, &str, u64); 4] = [
    (
        "av_seek_h264_mp3.avi",
        "avidemux stream=h264",
        "avidemux name=d d.video_0",
        40 * MS,
    ),
    (
        "av_seek_h264_mp3.avi",
        "avidemux stream=mp3",
        "avidemux name=d d.audio_0",
        27 * MS,
    ),
    (
        "av_seek_mpeg2_mp2.mpg",
        "mpegpsdemux",
        "mpegpsdemux name=d d.video_0",
        40 * MS,
    ),
    (
        "av_seek_mpeg2_mp2.mpg",
        "mpegpsdemux stream=mp2",
        "mpegpsdemux name=d d.audio_0",
        25 * MS,
    ),
];

#[tokio::test]
async fn a_single_output_plays_a_seek_as_the_named_pad_does() {
    let to_the_end = Seek::flush_to(TARGET_NS);
    let to_a_stop = Seek {
        stop_type: SeekType::Set,
        stop: STOP_NS,
        ..to_the_end
    };
    let turn = Seek {
        flags: SeekFlags::SEGMENT | SeekFlags::FLUSH,
        ..to_a_stop
    };
    for (name, single, named, longest_step_ns) in STREAMS {
        let line = |demux: &str| format!("filesrc location={} ! {demux} ! {{sink}}", fixture(name));
        for seeks in [&[to_the_end][..], &[to_a_stop], &[turn, to_the_end]] {
            let passes = passes_of(&line(single), seeks).await.unwrap();
            assert_eq!(passes.len(), seeks.len(), "{name} {single}");
            for pass in &passes {
                let start = pass.segment.start;
                assert_eq!(pass.segment.to_stream_time(start), Some(TARGET_NS));
                let first = pass
                    .pts()
                    .into_iter()
                    .filter(|&pts_ns| pts_ns >= start)
                    .min();
                assert!(first.unwrap() - start <= longest_step_ns, "{name} {single}");
            }
            let through_pad = passes_of(&line(named), seeks).await.unwrap();
            let units = |passes: &[seek_passes::Pass]| -> Vec<_> {
                passes
                    .iter()
                    .map(|pass| (pass.segment, pass.pts()))
                    .collect()
            };
            assert_eq!(units(&passes), units(&through_pad), "{name} {single}");
        }
    }
}
