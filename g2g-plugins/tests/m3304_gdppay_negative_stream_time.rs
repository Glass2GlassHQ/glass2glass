// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, CapsSet, Segment};
use g2g_plugins::gdp::{GdpDepay, GdpPay};

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const CAPS: &str = "video/x-raw,format=NV12,width=64,height=48,framerate=25/1";

async fn round_trip(segment: Segment) -> Segment {
    let set = CapsSet::from_gst_string(CAPS).expect("the caps parse");
    let caps = set.alternatives()[0].clone();
    let mut pay = GdpPay::new();
    pay.configure_pipeline(&caps).expect("raw input");
    let mut payloaded = CollectSink::default();
    pay.process(PipelinePacket::Segment(segment), &mut payloaded)
        .await
        .expect("payloads the segment");
    let unit = Frame::from_system_bytes(vec![0; 4], FrameTiming::default(), 0);
    pay.process(PipelinePacket::DataFrame(unit), &mut payloaded)
        .await
        .expect("payloads a frame");
    let mut depay = GdpDepay::new();
    depay
        .configure_pipeline(&Caps::Gdp {
            original: Some(Box::new(caps)),
        })
        .expect("gdp input");
    let mut out = CollectSink::default();
    for packet in payloaded.packets {
        if matches!(packet, PipelinePacket::DataFrame(_)) {
            depay.process(packet, &mut out).await.expect("depayloads");
        }
    }
    let mut segments = out.packets.iter().filter_map(|packet| match packet {
        PipelinePacket::Segment(segment) => Some(*segment),
        _ => None,
    });
    segments.next_back().expect("a segment")
}

// tsdemux opens at the first decode time, which is ahead of the stream's first presentation time
#[tokio::test]
async fn a_segment_that_starts_ahead_of_the_stream_keeps_its_times() {
    const START_NS: u64 = 1_320_000_000;
    const REORDER_NS: u64 = 80_000_000;
    for rate in [1.0, 2.0] {
        let segment = Segment {
            rate,
            start: START_NS,
            time: -(REORDER_NS as i64),
            ..Segment::new()
        };
        let depayloaded = round_trip(segment).await;
        for pts_ns in [START_NS + REORDER_NS, START_NS + 5 * REORDER_NS] {
            assert_eq!(
                depayloaded.to_running_time(pts_ns),
                segment.to_running_time(pts_ns)
            );
            assert_eq!(
                depayloaded.to_stream_time(pts_ns),
                segment.to_stream_time(pts_ns)
            );
        }
    }
}
