// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// that a Gap goes through is checked by `m3148`
#![cfg(feature = "videocompare")]

use g2g_core::frame::{Frame, PipelinePacket};
use g2g_core::{FrameTiming, MultiInputElement, RawVideoFormat, Segment};
use g2g_plugins::videocompare::VideoCompare;

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/registered_elements.rs"]
mod registered_elements;

use collect_sink::CollectSink;
use registered_elements::raw_video_caps;

const SIDE: u32 = 16;
const FRAME_NS: u64 = 40_000_000;
const REFERENCE: usize = 0;
const COMPARED: usize = 1;

fn frame(index: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * FRAME_NS,
        duration_ns: FRAME_NS,
        ..FrameTiming::default()
    };
    let pixels = vec![0x40; (SIDE * SIDE * 4) as usize];
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, index))
}

fn gap(index: u64) -> PipelinePacket {
    PipelinePacket::Gap {
        pts_ns: index * FRAME_NS,
        duration_ns: FRAME_NS,
    }
}

async fn sent_for(steps: Vec<(usize, PipelinePacket)>) -> Vec<String> {
    let mut compare = VideoCompare::new(2);
    for input in [REFERENCE, COMPARED] {
        compare
            .configure_pipeline(input, &raw_video_caps(RawVideoFormat::Rgba8, SIDE, SIDE))
            .expect("RGBA is taken");
    }
    let mut out = CollectSink::default();
    for (input, packet) in steps {
        compare
            .process(input, packet, &mut out)
            .await
            .expect("the packet is taken");
    }
    out.packets
        .iter()
        .map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => format!("frame {}", frame.timing.pts_ns / FRAME_NS),
            PipelinePacket::Gap { pts_ns, .. } => format!("gap {}", pts_ns / FRAME_NS),
            PipelinePacket::Segment(_) => "segment".into(),
            other => format!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn a_gap_and_a_segment_wait_behind_a_held_frame() {
    let second_pass = Segment {
        base: 3 * FRAME_NS,
        ..Segment::new()
    };
    let sent = sent_for(vec![
        (COMPARED, frame(0)),
        (REFERENCE, frame(0)),
        (REFERENCE, frame(1)),
        (REFERENCE, gap(2)),
        (REFERENCE, PipelinePacket::Segment(second_pass)),
        (COMPARED, frame(2)),
    ])
    .await;
    assert_eq!(sent, ["frame 0", "frame 1", "gap 2", "segment"]);
}

#[tokio::test]
async fn a_gap_on_the_compared_input_releases_the_frames_in_it() {
    let sent = sent_for(vec![
        (COMPARED, frame(0)),
        (REFERENCE, frame(0)),
        (REFERENCE, frame(1)),
        (COMPARED, gap(1)),
    ])
    .await;
    assert_eq!(sent, ["frame 0", "frame 1"]);
}
