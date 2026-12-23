// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use g2g_core::runtime::{parse_launch, run_graph_with_bus, LatencyProfile};
use g2g_core::{Bus, BusMessage};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

const BUS_CAPACITY: usize = 1024;

pub(crate) fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR")).replace('\\', "/")
}

// the times of the frames each named `checksumsink` in `line` gets
pub(crate) async fn frame_times(line: &str, sink: &str) -> Vec<u64> {
    let graph =
        parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    run_graph_with_bus(
        graph,
        &WallClock::new(),
        LatencyProfile::Throughput,
        &handle,
    )
    .await
    .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
    drop(handle);
    let mut times = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Checksum {
            element, pts_ns, ..
        } = message
        {
            if element == sink {
                times.push(pts_ns);
            }
        }
    }
    times
}
