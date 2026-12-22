// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

#[path = "common/hevc_tiles.rs"]
mod hevc_tiles;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_plugins::registry::default_registry;

use hevc_tiles::{fixture, pictures, serve, ZeroClock, TILES};

// tools/h265-tiles-fixture.sh: a 2x2 grid, each tile at two qualities, in two segments of five pictures
const PACKAGE: &str = "h265_tiles_dash_two_qualities_gpac";
const SEGMENTS: usize = 2;
const PICTURES: usize = 10;
// the bandwidths of the MPD
const BASE: u32 = 10_000;
const LOW: u32 = 48_365;
const HIGH: u32 = 189_745;

// whether each tile's high quality was fetched
async fn high_quality_tiles(properties: &str) -> [bool; TILES] {
    let (url, requests) = serve(&fixture(PACKAGE), "tiles.mpd", |_| {});
    let port = url.replace(|c: char| !c.is_ascii_digit(), "");
    let name = format!("g2g-m2931-{}-{port}.hevc", std::process::id());
    let output = std::env::temp_dir().join(name);
    let line = format!(
        "dashsrc location={url} {properties} ! qtdemux ! filesink location={}",
        output.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
    let played = pictures(&std::fs::read(&output).unwrap());
    std::fs::remove_file(&output).unwrap();
    assert_eq!(played.len(), PICTURES);
    let fetched = |quality: &str, tile: usize| {
        requests.starting_with(&format!("/{quality}_dash_track{}_", tile + 2))
    };
    core::array::from_fn(|tile| {
        assert_eq!(fetched("high", tile) + fetched("low", tile), SEGMENTS);
        fetched("high", tile) == SEGMENTS
    })
}

#[tokio::test]
async fn the_first_tiles_of_the_mode_get_the_bandwidth() {
    let all_low = BASE + TILES as u32 * LOW;
    let room_for = |tiles: u32| format!("max-bandwidth={}", all_low + tiles * (HIGH - LOW));
    for (mode, high_tiles, expected) in [
        ("none", 2, [false; TILES]),
        ("rows", 2, [true, true, false, false]),
        ("rrows", 2, [false, false, true, true]),
        ("cols", 2, [true, false, true, false]),
        // as in GPAC, the middle of two rows is the second
        ("center", 1, [false, false, false, true]),
    ] {
        let properties = format!("tile-mode={mode} {}", room_for(high_tiles));
        assert_eq!(high_quality_tiles(&properties).await, expected, "{mode}");
    }
}

#[tokio::test]
async fn without_a_bandwidth_limit_a_lower_rank_plays_a_lower_quality() {
    let played = high_quality_tiles("tile-mode=cols").await;
    assert_eq!(played, [true, false, true, false]);
}
