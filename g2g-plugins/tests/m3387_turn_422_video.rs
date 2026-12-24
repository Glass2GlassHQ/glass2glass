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
async fn videoconvert_gives_a_quarter_turn_a_format_it_takes() {
    for format in ["Y42B", "I422_10LE", "I422_12LE"] {
        for method in ["clockwise", "counterclockwise", "transpose", "rotate-180"] {
            let line = format!(
                "videotestsrc num-buffers=2 ! videoconvert \
                 ! video/x-raw,format={format},width=32,height=16 \
                 ! videoconvert ! videoflip method={method} ! fakesink"
            );
            let graph = parse_launch(&default_registry(), &line).expect("the line parses");
            let stats = run_graph(graph, &ZeroClock, 4)
                .await
                .unwrap_or_else(|error| panic!("{format} {method}: {error:?}"));
            assert_eq!(stats.frames_consumed, 2, "{format} {method}");
        }
    }
}
