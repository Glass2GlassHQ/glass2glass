// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/annexb.rs"]
mod annexb;

use std::path::{Path, PathBuf};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

use annexb::nal_payloads;

// tools/h265-tiles-fixture.sh writes all three: the source, GPAC's split of it, and the source with tiles 0 and 3
// grey, whose other tiles ffmpeg decodes to the source's samples
const SOURCE: &str = "h265_320x192_tiles_2x2.hevc";
const GPAC_TILES: &str = "h265_320x192_tiles_2x2_gpac.mp4";
const WITHOUT_TILES_0_AND_3: &str = "h265_320x192_tiles_2x2_drop_0_3.hevc";
const TILES: usize = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

async fn run_to_file(name: &str, pipeline: &str) -> PathBuf {
    let output = std::env::temp_dir().join(format!("g2g-m2867-{}-{name}", std::process::id()));
    let line = format!("{pipeline} ! filesink location={}", output.display());
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
    output
}

async fn demuxed(name: &str, tiles: &Path, properties: &str) -> Vec<Vec<u8>> {
    let source = tiles.display();
    let pipeline = format!("filesrc location={source} ! qtdemux {properties}");
    let output = run_to_file(name, &pipeline).await;
    let stream = std::fs::read(&output).unwrap();
    std::fs::remove_file(&output).unwrap();
    nal_payloads(&stream)
}

fn nals_of(name: &str) -> Vec<Vec<u8>> {
    nal_payloads(&std::fs::read(fixture(name)).unwrap())
}

#[tokio::test]
async fn every_tile_kept_rebuilds_the_source_stream() {
    let source = nals_of(SOURCE);
    let gpac = demuxed("gpac.hevc", &fixture(GPAC_TILES), "").await;
    assert_eq!(gpac, source, "tiles GPAC split");
    let branches: String = (0..=TILES)
        .map(|port| format!(" s.src_{port} ! m."))
        .collect();
    for fragmented in [true, false] {
        let pipeline = format!(
            "filesrc location={} ! h265parse ! h265tilesplit name=s{branches} \
             mp4mux name=m fragmented={fragmented}",
            fixture(SOURCE).display()
        );
        let tiles = run_to_file(&format!("{fragmented}.mp4"), &pipeline).await;
        let rebuilt = demuxed(&format!("{fragmented}.hevc"), &tiles, "").await;
        std::fs::remove_file(&tiles).unwrap();
        assert_eq!(rebuilt, source, "fragmented={fragmented}");
    }
}

#[tokio::test]
async fn a_dropped_tile_becomes_a_grey_slice() {
    let rebuilt = demuxed("drop.hevc", &fixture(GPAC_TILES), "tile-drop=0,3").await;
    assert_eq!(rebuilt, nals_of(WITHOUT_TILES_0_AND_3));
}
