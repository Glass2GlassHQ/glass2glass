// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::task::{Context, Poll};

use g2g_core::frame::Frame;
use g2g_core::{
    FrameTiming, G2gError, MultiInputElement, MultiOutputElement, MultiOutputSink, PipelinePacket,
    PushOutcome, Segment,
};
use g2g_plugins::framesplit::{FrameMerge, FrameSplit};

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const MILLISECOND_NS: u64 = 1_000_000;

// takes frames on one port and keeps what each branch got
struct Branches {
    open_port: usize,
    sent: [Vec<PipelinePacket>; 2],
}

impl MultiOutputSink for Branches {
    fn poll_push_to(
        &mut self,
        _: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.sent[port].extend(packet.take());
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn poll_port_ready(&mut self, _: &mut Context<'_>, port: usize) -> Poll<Result<(), G2gError>> {
        if port == self.open_port {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }

    fn port_count(&self) -> usize {
        self.sent.len()
    }
}

struct SplitAndMerge {
    split: FrameSplit,
    merge: FrameMerge,
    branches: Branches,
    out: CollectSink,
}

impl SplitAndMerge {
    fn new(log: &str) -> Self {
        Self {
            split: FrameSplit::new(2).with_dispatch_log(log),
            merge: FrameMerge::new(2).with_dispatch_log(log),
            branches: Branches {
                open_port: 0,
                sent: [Vec::new(), Vec::new()],
            },
            out: CollectSink::default(),
        }
    }

    async fn send(&mut self, packet: PipelinePacket) {
        self.split
            .process(packet, &mut self.branches)
            .await
            .expect("the split sends it on");
    }

    async fn send_frame(&mut self, port: usize, pts_ms: u64) {
        self.branches.open_port = port;
        let timing = FrameTiming {
            pts_ns: pts_ms * MILLISECOND_NS,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(vec![0; 4], timing, 0);
        self.send(PipelinePacket::DataFrame(frame)).await;
    }

    async fn send_segment(&mut self, base_ms: u64) {
        let segment = Segment {
            base: base_ms * MILLISECOND_NS,
            ..Segment::new()
        };
        self.send(PipelinePacket::Segment(segment)).await;
    }

    async fn send_gap(&mut self, pts_ms: u64) {
        self.send(PipelinePacket::Gap {
            pts_ns: pts_ms * MILLISECOND_NS,
            duration_ns: MILLISECOND_NS,
        })
        .await;
    }

    async fn deliver(&mut self, port: usize) {
        for packet in std::mem::take(&mut self.branches.sent[port]) {
            self.merge
                .process(port, packet, &mut self.out)
                .await
                .expect("the merge takes it");
        }
    }

    fn merged(&self) -> Vec<String> {
        self.out
            .packets
            .iter()
            .map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => {
                    format!("frame {}", frame.timing.pts_ns / MILLISECOND_NS)
                }
                PipelinePacket::Segment(segment) => {
                    format!("segment {}", segment.base / MILLISECOND_NS)
                }
                PipelinePacket::Gap { pts_ns, .. } => format!("gap {}", pts_ns / MILLISECOND_NS),
                PipelinePacket::Flush => "flush".into(),
                other => format!("{other:?}"),
            })
            .collect()
    }
}

#[tokio::test]
async fn segments_and_gaps_keep_their_place_among_the_frames() {
    for late_port in [0, 1] {
        let mut subject = SplitAndMerge::new(&format!("m3275-order-{late_port}"));
        subject.send_segment(0).await;
        subject.send_frame(late_port, 0).await;
        subject.send_frame(1 - late_port, 40).await;
        subject.send_gap(80).await;
        subject.send_segment(120).await;
        subject.send_frame(1 - late_port, 1).await;
        subject.send_frame(late_port, 2).await;
        subject.send_gap(3).await;
        subject.deliver(1 - late_port).await;
        subject.deliver(late_port).await;
        assert_eq!(
            subject.merged(),
            [
                "segment 0",
                "frame 0",
                "frame 40",
                "gap 80",
                "segment 120",
                "frame 1",
                "frame 2",
                "gap 3"
            ],
            "branch {late_port} is late"
        );
    }
}

#[tokio::test]
async fn frames_from_before_a_flush_do_not_take_the_place_of_later_ones() {
    let mut subject = SplitAndMerge::new("m3275-flush");
    subject.send_segment(0).await;
    subject.send_frame(1, 900).await;
    subject.send(PipelinePacket::Flush).await;
    subject.send_segment(0).await;
    subject.send_frame(0, 0).await;
    subject.send_frame(1, 40).await;
    subject.deliver(0).await;
    subject.deliver(1).await;
    let merged = subject.merged();
    let flush = merged
        .iter()
        .position(|packet| packet == "flush")
        .expect("the Flush goes out");
    assert_eq!(merged[flush + 1..], ["segment 0", "frame 0", "frame 40"]);
}

#[tokio::test]
async fn a_frame_that_arrives_ahead_of_its_flush_is_not_counted_as_a_later_one() {
    let mut subject = SplitAndMerge::new("m3275-early");
    subject.send(PipelinePacket::Flush).await;
    subject.send_segment(0).await;
    subject.send_frame(1, 900).await;
    let before_the_flush = [0, 1].map(|port| std::mem::take(&mut subject.branches.sent[port]));
    subject.send(PipelinePacket::Flush).await;
    subject.send_segment(0).await;
    subject.send_frame(1, 0).await;
    subject.send_frame(1, 40).await;
    let after_the_flush = std::mem::replace(&mut subject.branches.sent, before_the_flush);
    subject.deliver(0).await;
    subject.deliver(1).await;
    subject.branches.sent = after_the_flush;
    subject.deliver(0).await;
    subject.deliver(1).await;
    let merged = subject.merged();
    assert_eq!(
        merged[merged.len() - 4..],
        ["flush", "segment 0", "frame 0", "frame 40"]
    );
}
