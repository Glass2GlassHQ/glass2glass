// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2834: a bare decodebin plugs tilegridassembler after the decoder of a HEIF or
// AVIF grid image, so the decoded picture is the whole grid. The references are
// ffmpeg's decode of each fixture from tools/heif-grid-fixture.sh.

#![cfg(all(feature = "std", feature = "metadata", feature = "rav1d"))]

use std::path::PathBuf;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

struct Fixture {
    file: &'static str,
    reference: &'static str,
}

const AV1: Fixture = Fixture {
    file: concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/av1_grid_mp4box.avif"
    ),
    reference: concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/av1_grid_mp4box.avif.yuv420p"
    ),
};

#[cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]
const HEVC: Fixture = Fixture {
    file: concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hevc_grid_mp4box.heic"
    ),
    reference: concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hevc_grid_mp4box.heic.yuv420p"
    ),
};

fn output_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g-m2834-{tag}-{}", std::process::id()))
}

// the bytes `tail` writes to `filesink location={out}` after `filesrc ! decodebin`
async fn decoded(fixture: &Fixture, tag: &str, tail: &str) -> Vec<u8> {
    let out = output_path(tag);
    let line = format!(
        "filesrc location={} ! decodebin ! {tail} ! filesink location={}",
        fixture.file,
        out.display()
    );
    let graph = parse_launch(&default_registry(), &line)
        .unwrap_or_else(|error| panic!("parses `{line}`: {error}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|error| panic!("runs `{line}`: {error:?}"));
    let bytes = std::fs::read(&out).expect("the picture is written");
    std::fs::remove_file(&out).ok();
    bytes
}

async fn assert_decodes_as_ffmpeg_does(fixture: &Fixture, tag: &str) {
    let reference = std::fs::read(fixture.reference).expect("the reference decode is checked in");
    let picture = decoded(fixture, tag, "videoconvert ! video/x-raw,format=I420").await;
    assert_eq!(
        picture.len(),
        reference.len(),
        "one picture at the grid's output size"
    );
    assert!(picture == reference, "the assembled pixels are ffmpeg's");
}

#[tokio::test]
async fn decodebin_assembles_an_avif_grid_as_ffmpeg_does() {
    assert_decodes_as_ffmpeg_does(&AV1, "avif").await;
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]
#[tokio::test]
async fn decodebin_assembles_a_heic_grid_as_ffmpeg_does() {
    assert_decodes_as_ffmpeg_does(&HEVC, "heic").await;
}

#[cfg(feature = "png")]
#[tokio::test]
async fn decodebin_writes_the_whole_grid_to_a_png() {
    // PNG signature, then the IHDR chunk's length and type before its 32-bit width and height
    const IHDR_WIDTH_AT: usize = 16;
    const GRID_OUTPUT_SIZE: (u32, u32) = (92, 46);
    let png = decoded(&AV1, "png", "videoconvert ! pngenc").await;
    let size_field = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
    assert_eq!(
        (size_field(IHDR_WIDTH_AT), size_field(IHDR_WIDTH_AT + 4)),
        GRID_OUTPUT_SIZE
    );
}
