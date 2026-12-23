// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/scripted_source.rs"]
mod scripted_source;
#[path = "common/text_overlay.rs"]
mod text_overlay;

use collect_sink::CollectSink;
use g2g_core::runtime::{run_graph, GraphNodeRef};
use g2g_core::{
    Caps, Dim, Frame, FrameTiming, G2gError, Graph, MultiInputElement, PipelinePacket, Rate,
    RawVideoFormat,
};
use g2g_plugins::smpte::Smpte;
use scripted_source::ScriptedSource;
use text_overlay::{rgba, ZeroClock, LINK_CAPACITY};

const PICTURES: u64 = 10;
const OUTGOING: usize = 0;
const INCOMING: usize = 1;

fn i420(width: u32, frames_per_second: u32) -> Caps {
    let mut caps = rgba();
    if let Caps::RawVideo {
        format,
        width: of_caps,
        height,
        framerate,
        ..
    } = &mut caps
    {
        *format = RawVideoFormat::I420;
        (*of_caps, *height) = (Dim::Fixed(width), Dim::Fixed(2));
        *framerate = Rate::Fixed(frames_per_second << 16);
    }
    caps
}

fn pictures(width: u32, pts: std::ops::Range<u64>) -> impl Iterator<Item = PipelinePacket> {
    pts.map(move |pts_ns| {
        let timing = FrameTiming {
            pts_ns,
            duration_ns: 1,
            ..FrameTiming::default()
        };
        let bytes = vec![128; width as usize * 3];
        PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
    })
}

fn changed(first: &Caps, second: &Caps, widths: [u32; 2]) -> ScriptedSource {
    let packets = pictures(widths[0], 0..PICTURES)
        .chain([PipelinePacket::CapsChanged(second.clone())])
        .chain(pictures(widths[1], PICTURES..2 * PICTURES))
        .chain([PipelinePacket::Eos]);
    ScriptedSource {
        caps: first.clone(),
        packets: packets.collect(),
    }
}

// the pictures and the caps changes that leave the wipe when `ahead` has sent everything first
async fn wiped(sources: [ScriptedSource; 2], ahead: usize) -> Vec<PipelinePacket> {
    let mut sink = CollectSink::default();
    let mut wipe = Smpte::new();
    for (input, source) in sources.iter().enumerate() {
        wipe.configure_pipeline(input, &source.caps).unwrap();
    }
    let mut packets = sources.map(|source| source.packets);
    for input in [ahead, 1 - ahead] {
        for packet in std::mem::take(&mut packets[input]) {
            wipe.process(input, packet, &mut sink).await.unwrap();
        }
    }
    sink.packets
}

fn assert_every_picture_goes_out_under_its_caps(packets: &[PipelinePacket], caps: &Caps) {
    let count = PICTURES as usize;
    assert_eq!(packets.len(), 2 * count + 1);
    assert!(matches!(&packets[count], PipelinePacket::CapsChanged(new) if new == caps));
}

#[tokio::test]
async fn an_input_that_is_ahead_keeps_its_pictures_at_new_caps() {
    let (slow, fast) = (i420(4, 25), i420(4, 50));
    let steady = ScriptedSource {
        caps: slow.clone(),
        packets: pictures(4, 0..2 * PICTURES)
            .chain([PipelinePacket::Eos])
            .collect(),
    };
    let sources = [changed(&slow, &fast, [4, 4]), steady];
    let packets = wiped(sources, OUTGOING).await;
    assert_every_picture_goes_out_under_its_caps(&packets, &fast);
}

#[tokio::test]
async fn both_inputs_change_their_size() {
    let (small, large) = (i420(4, 25), i420(8, 25));
    for ahead in [OUTGOING, INCOMING] {
        let source = || changed(&small, &large, [4, 8]);
        let packets = wiped([source(), source()], ahead).await;
        assert_every_picture_goes_out_under_its_caps(&packets, &large);
        let PipelinePacket::DataFrame(last) = packets.last().unwrap() else {
            panic!("{packets:?}");
        };
        assert_eq!(last.domain.as_system_slice().unwrap().len(), 24);
    }
}

#[tokio::test]
async fn a_graph_refuses_new_caps_of_another_size_on_one_input() {
    let (small, large) = (i420(4, 25), i420(8, 25));
    for changing in [OUTGOING, INCOMING] {
        let mut sink = CollectSink::default();
        let mut graph = Graph::new();
        let wipe = graph.add_muxer(GraphNodeRef::muxer(Smpte::new()), 2);
        let output = graph.add_sink(GraphNodeRef::element_ref(&mut sink));
        for input in [OUTGOING, INCOMING] {
            let source = if input == changing {
                changed(&small, &large, [4, 8])
            } else {
                changed(&small, &small, [4, 4])
            };
            let source = graph.add_source(GraphNodeRef::source(source));
            graph.link(source, wipe.input(input as u8)).unwrap();
        }
        graph.link(wipe.output(), output).unwrap();
        let run = run_graph(graph, &ZeroClock, LINK_CAPACITY).await;
        assert_eq!(run.err(), Some(G2gError::CapsMismatch));
    }
}
