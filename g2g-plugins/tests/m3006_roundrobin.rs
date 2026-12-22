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

#[tokio::test]
async fn each_buffer_goes_to_the_next_output_in_turn() {
    let directory =
        std::env::temp_dir().join(format!("g2g-m3006-roundrobin-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = |name: &str| directory.join(name).to_str().unwrap().replace('\\', "/");
    std::fs::write(path("input"), b"aabbccddeeffg").unwrap();
    let pipeline = format!(
        "filesrc location={} blocksize=2 caps=application/octet-stream ! roundrobin name=r \
         r. ! filesink location={}  r. ! filesink location={}  r. ! filesink location={}",
        path("input"),
        path("first"),
        path("second"),
        path("third"),
    );
    let graph = parse_launch(&default_registry(), &pipeline).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 2)
        .await
        .expect("pipeline runs");

    let outputs = ["first", "second", "third"].map(|name| std::fs::read(path(name)).unwrap());
    std::fs::remove_dir_all(&directory).unwrap();
    // gst's `filesrc blocksize=2 ! roundrobin` writes the same three files
    assert_eq!(
        outputs,
        [b"aaddg".to_vec(), b"bbee".to_vec(), b"ccff".to_vec()]
    );
}
