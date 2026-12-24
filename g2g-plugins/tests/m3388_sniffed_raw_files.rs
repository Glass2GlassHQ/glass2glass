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

async fn frames(file: &str, content: &[u8], downstream: &str) -> u64 {
    let directory = std::env::temp_dir().join(format!("g2g-m3388-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("a directory");
    let path = directory.join(file);
    std::fs::write(&path, content).expect("the file is written");
    let line = format!(
        "filesrc location={} ! {downstream} ! fakesink",
        path.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("the line parses");
    let stats = run_graph(graph, &ZeroClock, 4)
        .await
        .expect("the line runs");
    stats.frames_consumed
}

#[tokio::test]
async fn flat_pictures_of_the_mpeg_ts_sync_byte_reach_a_raw_parser() {
    const SYNC_BYTE: u8 = 0x47;
    let pictures = [SYNC_BYTE; 64 * 64 * 3];
    let parser = "rawvideoparse format=GRAY8 width=64 height=64 framerate=25/1";
    assert_eq!(frames("pictures.bin", &pictures, parser).await, 3);
    assert_eq!(frames("pictures", &pictures, parser).await, 3);
}
