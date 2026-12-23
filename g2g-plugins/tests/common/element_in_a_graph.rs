// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::runtime::run_source_transform_sink;
use g2g_core::{AsyncElement, Caps, PipelineClock, PipelinePacket};

use crate::collect_sink::CollectSink;
use crate::scripted_source::ScriptedSource;

const LINK_CAPACITY: usize = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// what an element sends in a running graph
pub(crate) async fn sent_in_a_graph(
    mut element: impl AsyncElement,
    caps: &Caps,
    packets: Vec<PipelinePacket>,
) -> Vec<PipelinePacket> {
    let caps = caps.clone();
    let mut source = ScriptedSource { caps, packets };
    let mut sink = CollectSink::default();
    run_source_transform_sink(
        &mut source,
        &mut element,
        &mut sink,
        &ZeroClock,
        LINK_CAPACITY,
    )
    .await
    .unwrap();
    sink.packets
}
