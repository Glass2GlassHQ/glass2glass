// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

const TEST_PICTURES: &str =
    "videotestsrc num-buffers=2 ! video/x-raw,format=RGBA,width=64,height=48";

async fn pixels(source: &str, transform: &str, tag: &str) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!("g2g-m3010-{tag}-{}.raw", std::process::id()));
    let line = format!(
        "{source} ! {transform} ! filesink location={}",
        path.to_str().unwrap().replace('\\', "/")
    );
    let graph = parse_launch(&default_registry(), &line)
        .unwrap_or_else(|error| panic!("`{line}` does not parse: {error}"));
    run_graph(graph, &ZeroClock, 2)
        .await
        .unwrap_or_else(|error| panic!("`{line}` fails: {error:?}"));
    let written = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(!written.is_empty(), "`{line}` wrote nothing");
    written
}

#[tokio::test]
async fn autovideoflip_takes_every_direction_gst_names() {
    // every pixel differs, so no two directions give the same picture
    let picture: Vec<u8> = (0..64 * 48u32).flat_map(u32::to_le_bytes).collect();
    let input = std::env::temp_dir().join(format!("g2g-m3010-in-{}.raw", std::process::id()));
    std::fs::write(&input, picture).unwrap();
    let source = format!(
        "filesrc location={} bytestream-format=raw ! rawvideoparse format=rgba width=64 height=48",
        input.to_str().unwrap().replace('\\', "/")
    );
    let mut turned = Vec::new();
    for (direction, method) in [
        ("identity", "none"),
        ("90r", "clockwise"),
        ("180", "rotate-180"),
        ("90l", "counterclockwise"),
        ("horiz", "horizontal-flip"),
        ("vert", "vertical-flip"),
        ("ul-lr", "upper-left-diagonal"),
        ("ur-ll", "upper-right-diagonal"),
    ] {
        let by_direction = pixels(
            &source,
            &format!("autovideoflip video-direction={direction}"),
            "flip",
        )
        .await;
        let by_method = pixels(&source, &format!("videoflip method={method}"), "flip").await;
        assert!(by_direction == by_method, "{direction} is not {method}");
        assert!(
            !turned.contains(&by_direction),
            "{direction} repeats another direction"
        );
        turned.push(by_direction);
    }
    std::fs::remove_file(&input).unwrap();
}

#[tokio::test]
async fn autodeinterlace_takes_gst_field_properties() {
    let auto = pixels(
        TEST_PICTURES,
        "videoconvert ! video/x-raw,format=I420 ! autodeinterlace mode=interlaced fields=top layout=bff",
        "deinterlace",
    )
    .await;
    let named = pixels(
        TEST_PICTURES,
        "videoconvert ! video/x-raw,format=I420 ! deinterlace mode=interlaced fields=top tff=bff",
        "deinterlace",
    )
    .await;
    assert!(auto == named);
}

#[tokio::test]
async fn autovideoconvert_converts_format_and_size() {
    let converted = pixels(
        TEST_PICTURES,
        "autovideoconvert ! video/x-raw,format=NV12,width=32,height=24",
        "convert",
    )
    .await;
    assert_eq!(converted.len(), 2 * 32 * 24 * 3 / 2);
}
