// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{PipelineClock, VideoCodec};
use g2g_plugins::registry::default_registry;
use g2g_plugins::sei::{build_sei_nal, PAYLOAD_MOTION_CONSTRAINED_TILE_SETS};

// tools/h265-tiles-fixture.sh: a 2x2 grid whose encoder writes no motion-constrained tile sets SEI
const STREAM: &[u8] = include_bytes!("fixtures/h265_320x192_tiles_2x2.hevc");
const TILES: usize = 4;
// ISO/IEC 14496-15 10.4.2
const INDEPENDENT: u8 = 1;
const INDEPENDENT_WITHIN_PICTURE: u8 = 2;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// the SEI goes ahead of the first slice, an IDR_W_RADL
fn stream_with_sei(payload: &[u8]) -> Vec<u8> {
    const FIRST_SLICE: [u8; 5] = [0, 0, 1, 19 << 1, 1];
    let at = STREAM
        .windows(FIRST_SLICE.len())
        .position(|bytes| bytes == FIRST_SLICE)
        .unwrap();
    let sei = build_sei_nal(
        PAYLOAD_MOTION_CONSTRAINED_TILE_SETS,
        payload,
        VideoCodec::H265,
    );
    [&STREAM[..at], &sei, &STREAM[at..]].concat()
}

async fn independence_by_tile(name: &str, stream: &[u8]) -> Vec<u8> {
    let file = |extension: &str| {
        std::env::temp_dir().join(format!(
            "g2g-m2870-{}-{name}.{extension}",
            std::process::id()
        ))
    };
    let (input, output) = (file("hevc"), file("mp4"));
    std::fs::write(&input, stream).unwrap();
    let branches: String = (0..=TILES)
        .map(|port| format!(" s.src_{port} ! m."))
        .collect();
    let line = format!(
        "filesrc location={} ! h265parse ! h265tilesplit name=s{branches} \
         mp4mux name=m ! filesink location={}",
        input.display(),
        output.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
    let mp4 = std::fs::read(&output).unwrap();
    std::fs::remove_file(&input).unwrap();
    std::fs::remove_file(&output).unwrap();
    // grouping_type, default_length, default index and entry_count, then the entry's groupID and flags
    const FLAGS_AT: usize = 4 + 4 + 4 + 4 + 2;
    (0..mp4.len() - FLAGS_AT)
        .filter(|&at| mp4[at..].starts_with(b"trif"))
        .map(|at| (mp4[at + FLAGS_AT] >> 5) & 0b11)
        .collect()
}

#[tokio::test]
async fn a_tile_alone_in_a_motion_constrained_set_is_independent() {
    assert_eq!(
        independence_by_tile("none", STREAM).await,
        [INDEPENDENT_WITHIN_PICTURE; TILES]
    );

    // mc_all_tiles_exact_sample_value_match_flag and each_tile_one_tile_set_flag set
    let every_tile = stream_with_sei(&[0b1101_0000]);
    assert_eq!(
        independence_by_tile("all", &every_tile).await,
        [INDEPENDENT; TILES]
    );

    // exact, two sets: tile 1 alone, then tiles 2 and 3, each field as it is coded
    let sets = [
        "1", "0", "0", "010", // two sets
        "1", "1", "010", "010", "0", // mcts_id 0, one rectangle, tiles 1 to 1, no level
        "010", "1", "011", "00100", "0", // mcts_id 1, one rectangle, tiles 2 to 3, no level
    ]
    .concat();
    let payload: Vec<u8> = format!("{sets:0<32}")
        .as_bytes()
        .chunks(8)
        .map(|bits| u8::from_str_radix(std::str::from_utf8(bits).unwrap(), 2).unwrap())
        .collect();
    assert_eq!(
        independence_by_tile("listed", &stream_with_sei(&payload)).await,
        [
            INDEPENDENT_WITHIN_PICTURE,
            INDEPENDENT,
            INDEPENDENT_WITHIN_PICTURE,
            INDEPENDENT_WITHIN_PICTURE
        ]
    );
}
