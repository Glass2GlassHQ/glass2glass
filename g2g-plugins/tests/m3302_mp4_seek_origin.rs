// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "ffmpeg")]

use g2g_core::runtime::{attach_seek, parse_launch, run_graph_with_bus, LatencyProfile};
use g2g_core::{Bus, BusMessage, Seek};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

#[path = "common/sink_times.rs"]
mod sink_times;
use sink_times::fixture;

// ffmpeg -f lavfi -itsoffset 0.2 -i testsrc2=size=64x48:rate=25:duration=0.8 -f lavfi -i sine=440:sample_rate=48000:duration=1
//   -c:v libx264 -bf 0 -g 5 -c:a aac, the second with -movflags frag_keyframe+delay_moov
const LATE_VIDEO: [&str; 2] = ["mp4_late_video.mp4", "fmp4_late_video.mp4"];
const TARGET_NS: u64 = 300_000_000;
// the first picture at or after the target, 0.2 s plus three frames
const PICTURE_AT_TARGET_NS: u64 = 320_000_000;

async fn first_picture_after_seek(line: &str) -> u64 {
    const BUS_CAPACITY: usize = 256;
    let mut graph =
        parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    attach_seek(&mut graph, Seek::flush_to(TARGET_NS)).expect("the line seeks");
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    run_graph_with_bus(
        graph,
        &WallClock::new(),
        LatencyProfile::Throughput,
        &handle,
    )
    .await
    .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Checksum {
            element, pts_ns, ..
        } = message
        {
            if element == "pictures" {
                return pts_ns;
            }
        }
    }
    panic!("`{line}` shows no picture");
}

#[tokio::test]
async fn a_seek_counts_from_the_sound_that_starts_first_linked_or_not() {
    for name in LATE_VIDEO {
        let path = fixture(name);
        let uri = format!("file:///{}", path.trim_start_matches('/'));
        let pictures = "video/x-raw ! checksumsink name=pictures";
        for line in [
            format!("filesrc location={path} ! decodebin ! {pictures}"),
            format!("filesrc location={path} ! decodebin name=d d.video_0 ! {pictures} d.audio_0 ! fakesink"),
            format!("uridecodebin uri={uri} ! {pictures}"),
        ] {
            assert_eq!(
                first_picture_after_seek(&line).await,
                PICTURE_AT_TARGET_NS,
                "{line}"
            );
        }
    }
}
