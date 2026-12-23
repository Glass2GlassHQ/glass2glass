// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/element_in_a_graph.rs"]
mod element_in_a_graph;
#[path = "common/pcm_ramp.rs"]
mod pcm_ramp;
#[path = "common/scripted_source.rs"]
mod scripted_source;

use element_in_a_graph::sent_in_a_graph;
use g2g_core::PipelinePacket;
use g2g_plugins::audiobuffersplit::AudioBufferSplit;
use pcm_ramp::{pcm_ramp, s16_caps};

const SAMPLE_RATE: u32 = 48_000;
const GAP_NS: u64 = 1_000_000_000;

#[tokio::test]
async fn silence_fills_a_gap_in_gapless_mode() {
    let mut packets = pcm_ramp(1, SAMPLE_RATE);
    let samples = |packets: &[PipelinePacket]| -> usize {
        packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
                _ => None,
            })
            .map(|bytes| bytes.len() / size_of::<i16>())
            .sum()
    };
    let samples_in = samples(&packets);
    let after_gap = packets.len() / 2;
    let mut gap_start_ns = 0;
    for packet in packets[after_gap..].iter_mut().rev() {
        let PipelinePacket::DataFrame(frame) = packet else {
            panic!("the ramp has only frames");
        };
        gap_start_ns = frame.timing.pts_ns;
        frame.timing.pts_ns += GAP_NS;
    }
    let gap = PipelinePacket::Gap {
        pts_ns: gap_start_ns,
        duration_ns: GAP_NS,
    };
    packets.insert(after_gap, gap);
    packets.push(PipelinePacket::Eos);
    let element = AudioBufferSplit::new().with_gapless(true);
    let sent = sent_in_a_graph(element, &s16_caps(1, SAMPLE_RATE), packets).await;
    assert_eq!(samples(&sent), samples_in + SAMPLE_RATE as usize);
}
