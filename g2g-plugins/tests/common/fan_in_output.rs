// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{MultiInputElement, PipelinePacket};

use crate::collect_sink::CollectSink;

// what a fan-in sends when it is given `packets`, each with its input
pub(crate) async fn sent(
    element: &mut impl MultiInputElement,
    packets: impl IntoIterator<Item = (usize, PipelinePacket)>,
) -> Vec<PipelinePacket> {
    let mut sink = CollectSink::default();
    for (input, packet) in packets {
        element.process(input, packet, &mut sink).await.unwrap();
    }
    sink.packets
}
