// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

#[path = "common/hevc_tiles.rs"]
mod hevc_tiles;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_plugins::registry::default_registry;

use hevc_tiles::{fixture, pictures, serve, Requests, ZeroClock, TILES};

// tools/h265-tiles-fixture.sh: each tile at two qualities, in two segments of five pictures
const PACKAGE: &str = "h265_tiles_dash_two_qualities_gpac";
const SEGMENTS: usize = 2;
// the base and every tile at its low quality, by the bandwidths of the MPD
const LOW_QUALITY_BANDWIDTH: u32 = 10_000 + TILES as u32 * 48_365;
const INSIDE_TILE_1: &str = "200,10,64,64";

type Pictures = Vec<Vec<Vec<u8>>>;

async fn play(properties: &str) -> (Pictures, Requests) {
    let (url, requests) = serve(&fixture(PACKAGE), "tiles.mpd", |_| {});
    let output = std::env::temp_dir().join(format!(
        "g2g-m2898-{}-{}.hevc",
        std::process::id(),
        url.replace(|c: char| !c.is_ascii_digit(), "")
    ));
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
    (played, requests)
}

fn requests_by_tile(requests: &Requests, quality: &str) -> [usize; TILES] {
    core::array::from_fn(|tile| {
        requests.starting_with(&format!("/{quality}_dash_track{}_", tile + 2))
    })
}

#[tokio::test]
async fn hidden_tiles_play_at_their_lowest_quality() {
    let (high, _) = play("").await;
    let (low, _) = play(&format!("max-bandwidth={LOW_QUALITY_BANDWIDTH}")).await;
    let (played, requests) = play(&format!("visible-region={INSIDE_TILE_1}")).await;

    let hidden = [SEGMENTS, 0, SEGMENTS, SEGMENTS];
    assert_eq!(requests_by_tile(&requests, "high"), [0, SEGMENTS, 0, 0]);
    assert_eq!(requests_by_tile(&requests, "low"), hidden);
    assert_eq!(played.len(), high.len());
    for (picture, (high, low)) in played.iter().zip(high.iter().zip(&low)) {
        assert_ne!(high[1], low[1]);
        assert_eq!(
            *picture,
            [&low[0], &high[1], &low[2], &low[3]].map(Vec::clone)
        );
    }
}

#[tokio::test]
async fn hidden_tiles_can_be_left_out() {
    let properties = format!("visible-region={INSIDE_TILE_1} skip-hidden-tiles=true");
    let (played, requests) = play(&properties).await;
    assert_eq!(requests_by_tile(&requests, "high"), [0, SEGMENTS, 0, 0]);
    assert_eq!(requests_by_tile(&requests, "low"), [0; TILES]);
    let (high, _) = play("").await;
    assert_eq!(played.len(), high.len());
    assert!(played.iter().zip(&high).all(|(a, b)| a[1] == b[1]));
}
