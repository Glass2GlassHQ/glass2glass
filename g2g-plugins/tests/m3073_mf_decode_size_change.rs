// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-decode"))]

mod decode_ref;
mod framemd5_common;

use decode_ref::two_plane_to_planar;
use framemd5_common::{ffmpeg_frame_md5s, frame_md5};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

struct Part {
    fixture: &'static str,
    picture: (u32, u32),
}

// the first has B-frames, so a picture is still held for reordering when the second one starts
const PARTS: [Part; 3] = [
    Part {
        fixture: "h264_80x48_corner_crops.h264",
        picture: (80, 48),
    },
    Part {
        fixture: "h264_320x180.h264",
        picture: (320, 180),
    },
    Part {
        fixture: "h264_80x48_corner_crops.h264",
        picture: (80, 48),
    },
];

async fn every_picture_leaves(low_latency: bool) {
    let path = |fixture: &str| format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let scratch = std::env::temp_dir().join(format!("g2g-m3073-{}", std::process::id()));
    let input = scratch.with_extension(format!("{low_latency}.h264"));
    let output = scratch.with_extension(format!("{low_latency}.nv12"));
    let streams: Vec<Vec<u8>> = PARTS
        .iter()
        .map(|part| std::fs::read(path(part.fixture)).expect("fixture"))
        .collect();
    std::fs::write(&input, streams.concat()).expect("write the joined stream");
    let line = format!(
        "filesrc location={} ! h264parse ! mfh264dec low-latency={low_latency} ! filesink location={}",
        input.display(),
        output.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("parses");
    run_graph(graph, &ZeroClock, 4).await.expect("runs");
    let decoded = std::fs::read(&output).expect("decoded pictures");
    std::fs::remove_file(&input).ok();
    std::fs::remove_file(&output).ok();

    let mut rest = decoded.as_slice();
    for Part { fixture, picture } in PARTS {
        let expected = ffmpeg_frame_md5s(&path(fixture));
        let part_bytes = expected.frame_size * expected.md5s.len();
        assert!(rest.len() >= part_bytes, "{fixture}: pictures are missing");
        let (pictures, after) = rest.split_at(part_bytes);
        let md5s: Vec<String> = pictures
            .chunks(expected.frame_size)
            .map(|nv12| frame_md5(&two_plane_to_planar(nv12, 8, picture)))
            .collect();
        assert_eq!(md5s, expected.md5s, "{fixture}");
        rest = after;
    }
    assert!(rest.is_empty());
}

#[tokio::test]
async fn pictures_held_at_a_size_change_still_leave() {
    every_picture_leaves(true).await;
}

#[tokio::test]
async fn pictures_held_by_frame_threads_still_leave() {
    every_picture_leaves(false).await;
}
