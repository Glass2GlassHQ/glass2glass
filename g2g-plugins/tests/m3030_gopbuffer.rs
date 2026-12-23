// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;
use std::task::{Context, Poll};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AsyncElement, Frame, FrameTiming, G2gError, OutputSink, PipelineClock, PipelinePacket,
    PropValue, PushOutcome, Segment,
};
use g2g_plugins::gopbuffer::GopBuffer;
use g2g_plugins::registry::default_registry;

const MS_NS: u64 = 1_000_000;
const FRAME_MS: u64 = 100;
const GOP_FRAMES: u64 = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[derive(Default)]
struct Received {
    frames_ms: Vec<u64>,
    flushes: usize,
}

impl OutputSink for Received {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        match packet.take() {
            Some(PipelinePacket::DataFrame(frame)) => {
                self.frames_ms.push(frame.timing.pts_ns / MS_NS)
            }
            Some(PipelinePacket::Flush) => self.flushes += 1,
            _ => {}
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

// a keyframe every four frames of 100 ms
fn frame(number: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: number * FRAME_MS * MS_NS,
        duration_ns: FRAME_MS * MS_NS,
        keyframe: number.is_multiple_of(GOP_FRAMES),
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(vec![number as u8], timing, number))
}

fn buffer(minimum_ms: u64, max_ms: u64) -> GopBuffer {
    let mut buffer = GopBuffer::new();
    for (name, ms) in [("minimum-duration", minimum_ms), ("max-size-time", max_ms)] {
        buffer
            .set_property(name, PropValue::Uint(ms * MS_NS))
            .unwrap();
    }
    buffer
}

fn frames(range: std::ops::Range<u64>) -> Vec<u64> {
    range.map(|number| number * FRAME_MS).collect()
}

#[tokio::test]
async fn the_oldest_gop_leaves_once_the_rest_lasts_long_enough() {
    let mut buffer = buffer(1000, 0);
    let mut received = Received::default();
    // the frames after the first GOP last 900 ms here
    for number in 0..13 {
        buffer.process(frame(number), &mut received).await.unwrap();
    }
    assert!(received.frames_ms.is_empty());
    buffer.process(frame(13), &mut received).await.unwrap();
    assert_eq!(received.frames_ms, frames(0..4));

    buffer
        .process(PipelinePacket::Eos, &mut received)
        .await
        .unwrap();
    assert_eq!(received.frames_ms, frames(0..14));
}

#[tokio::test]
async fn the_limit_sends_a_gop_the_minimum_still_holds() {
    let mut buffer = buffer(10_000, 500);
    let mut received = Received::default();
    for number in 0..8 {
        buffer.process(frame(number), &mut received).await.unwrap();
    }
    // the last frame of the first GOP is 500 ms old at the end of frame 7
    assert!(received.frames_ms.is_empty());
    buffer.process(frame(8), &mut received).await.unwrap();
    assert_eq!(received.frames_ms, frames(0..4));
}

#[tokio::test]
async fn gops_ahead_of_a_jump_back_in_time_still_leave() {
    let new_segment = Segment {
        base: 1,
        ..Segment::new()
    };
    // the minimum keeps the last three GOPs, and the limit the last two
    for (minimum_ms, max_ms, sent_after_jump) in [(1000, 0, 4), (10_000, 500, 8)] {
        for segment in [None, Some(new_segment)] {
            let mut buffer = buffer(minimum_ms, max_ms);
            let mut received = Received::default();
            let packets = (100..116)
                .map(frame)
                .chain(segment.map(PipelinePacket::Segment))
                .chain((0..16).map(frame));
            for packet in packets {
                buffer.process(packet, &mut received).await.unwrap();
            }
            let sent = [frames(100..116), frames(0..sent_after_jump)].concat();
            assert_eq!(received.frames_ms, sent, "segment: {segment:?}");
        }
    }
}

#[tokio::test]
async fn a_jump_ahead_under_a_new_segment_adds_no_held_time() {
    const JUMP_AT: u64 = 16;
    const JUMP_FRAMES: u64 = 1000;
    for (minimum_ms, max_ms) in [(1000, 0), (10_000, 500)] {
        let mut continuous = buffer(minimum_ms, max_ms);
        let mut jumping = buffer(minimum_ms, max_ms);
        let mut continuous_received = Received::default();
        let mut jumping_received = Received::default();
        for number in 0..2 * JUMP_AT {
            let jump = if number < JUMP_AT { 0 } else { JUMP_FRAMES };
            if number == JUMP_AT {
                let segment = Segment {
                    start: (number + jump) * FRAME_MS * MS_NS,
                    base: number * FRAME_MS * MS_NS,
                    ..Segment::new()
                };
                let packet = PipelinePacket::Segment(segment);
                jumping
                    .process(packet, &mut jumping_received)
                    .await
                    .unwrap();
            }
            continuous
                .process(frame(number), &mut continuous_received)
                .await
                .unwrap();
            jumping
                .process(frame(number + jump), &mut jumping_received)
                .await
                .unwrap();
            assert_eq!(
                jumping_received.frames_ms.len(),
                continuous_received.frames_ms.len(),
                "sent after frame {number}, minimum {minimum_ms} ms, limit {max_ms} ms"
            );
        }
        assert!(!jumping_received.frames_ms.is_empty());
    }
}

#[tokio::test]
async fn output_starts_on_a_keyframe_and_a_flush_empties_the_buffer() {
    let mut buffer = buffer(200, 0);
    let mut received = Received::default();
    for number in 2..10 {
        buffer.process(frame(number), &mut received).await.unwrap();
    }
    assert_eq!(received.frames_ms, frames(4..8));
    buffer
        .process(PipelinePacket::Flush, &mut received)
        .await
        .unwrap();
    buffer
        .process(PipelinePacket::Eos, &mut received)
        .await
        .unwrap();
    assert_eq!(received.flushes, 1);
    assert_eq!(
        received.frames_ms,
        frames(4..8),
        "frames 8 and 9 were dropped"
    );
}

#[tokio::test]
async fn a_launch_line_passes_every_frame() {
    let source = format!(
        "{}/tests/fixtures/h264_640x480_bframes.h264",
        env!("CARGO_MANIFEST_DIR")
    );
    let copy: PathBuf = std::env::temp_dir().join(format!("g2g-m3030-{}.h264", std::process::id()));
    let line = format!(
        "filesrc location={source} ! h264parse ! gopbuffer minimum-duration=100000000 ! filesink location={}",
        copy.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let copied = std::fs::read(&copy).unwrap();
    std::fs::remove_file(&copy).ok();
    assert!(copied == std::fs::read(&source).unwrap());

    let raw = parse_launch(&default_registry(), "videotestsrc ! gopbuffer ! fakesink").unwrap();
    assert!(run_graph(raw, &ZeroClock, 4).await.is_err());
}
