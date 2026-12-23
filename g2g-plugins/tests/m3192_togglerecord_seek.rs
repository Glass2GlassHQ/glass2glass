// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, AudioFormat, BitstreamAlignment, Caps, ChannelLayout, Colorimetry, Dim, G2gError,
    PixelAspect, Rate, Segment, VideoCodec,
};
use g2g_plugins::togglerecord::{RecordGroup, ToggleRecord};

const FRAME_NS: u64 = 100_000_000;
const KEYFRAME_EVERY: u64 = 4;

fn video_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(16),
        height: Dim::Fixed(16),
        framerate: Rate::Fixed(10 << 16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

fn audio_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: 8000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn frames(range: Range<u64>) -> Vec<PipelinePacket> {
    range
        .map(|index| {
            let timing = FrameTiming {
                pts_ns: index * FRAME_NS,
                dts_ns: index * FRAME_NS,
                duration_ns: FRAME_NS,
                keyframe: index % KEYFRAME_EVERY == 0,
                ..Default::default()
            };
            PipelinePacket::DataFrame(Frame::from_system_bytes(vec![0; 2], timing, index))
        })
        .collect()
}

fn segment(start: u64, stop: Option<u64>) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start: start * FRAME_NS,
        stop: stop.map(|stop| stop * FRAME_NS),
        time: (start * FRAME_NS) as i64,
        ..Segment::new()
    })
}

fn seek_to(range: Range<u64>) -> Vec<PipelinePacket> {
    let mut packets = vec![PipelinePacket::Flush, segment(range.start, None)];
    packets.extend(frames(range));
    packets
}

fn joined(first: Vec<PipelinePacket>, second: Vec<PipelinePacket>) -> Vec<PipelinePacket> {
    first.into_iter().chain(second).collect()
}

struct Stream {
    element: ToggleRecord,
    out: CollectSink,
}

impl Stream {
    fn new(mut element: ToggleRecord, caps: &Caps) -> Self {
        element.configure_pipeline(caps).unwrap();
        Self {
            element,
            out: CollectSink::default(),
        }
    }

    async fn play(&mut self, packets: Vec<PipelinePacket>) {
        for packet in packets {
            self.element.process(packet, &mut self.out).await.unwrap();
            tokio::task::yield_now().await;
        }
    }

    // the pts and the running time of each frame, in frames
    fn take_timeline(&mut self) -> Vec<(u64, Option<u64>)> {
        let mut segment = Segment::new();
        let mut timeline = Vec::new();
        for packet in self.out.packets.drain(..) {
            match packet {
                PipelinePacket::Flush => segment = Segment::new(),
                PipelinePacket::Segment(next) => segment = next,
                PipelinePacket::DataFrame(frame) => {
                    let pts_ns = frame.timing.pts_ns;
                    let running_time = segment
                        .to_running_time(pts_ns)
                        .filter(|_| segment.presents(pts_ns));
                    timeline.push((pts_ns / FRAME_NS, running_time.map(|ns| ns / FRAME_NS)));
                }
                _ => {}
            }
        }
        timeline
    }

    fn take_pts(&mut self) -> Vec<u64> {
        let timeline = self.take_timeline();
        timeline.into_iter().map(|(pts, _)| pts).collect()
    }
}

struct Pair {
    main: Stream,
    secondary: Stream,
}

impl Pair {
    fn recording(is_live: bool) -> Self {
        let group: Arc<RecordGroup> = RecordGroup::new();
        group.set_record(true);
        let main = ToggleRecord::main(group.clone()).with_is_live(is_live);
        let secondary = ToggleRecord::secondary(group).with_is_live(is_live);
        Self {
            main: Stream::new(main, &video_caps()),
            secondary: Stream::new(secondary, &audio_caps()),
        }
    }

    // both streams at frame 16, eight frames recorded
    async fn after_eight_recorded_frames() -> Self {
        let mut pair = Self::recording(false);
        pair.play(frames(8..16), frames(8..16)).await;
        assert_eq!(pair.main.take_pts(), Vec::from_iter(0..8));
        assert_eq!(pair.secondary.take_pts(), Vec::from_iter(0..8));
        pair
    }

    async fn play(&mut self, main: Vec<PipelinePacket>, secondary: Vec<PipelinePacket>) {
        // biased: the secondary asks for a decision before the main stream has made it
        let both =
            async { tokio::join!(biased; self.secondary.play(secondary), self.main.play(main)) };
        tokio::time::timeout(Duration::from_secs(5), both)
            .await
            .expect("neither stream waits for good");
    }
}

#[tokio::test]
async fn a_backward_seek_continues_the_recording_at_the_next_keyframe() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    pair.play(seek_to(2..8), seek_to(2..8)).await;
    assert_eq!(pair.main.take_pts(), [8, 9, 10, 11]);
    assert_eq!(pair.secondary.take_pts(), [8, 9, 10, 11]);
}

#[tokio::test]
async fn a_secondary_that_flushes_first_waits_for_the_flushed_main_stream() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    let main = joined(frames(16..20), seek_to(8..12));
    pair.play(main, seek_to(8..12)).await;
    assert_eq!(pair.main.take_pts(), Vec::from_iter(8..16));
    assert_eq!(pair.secondary.take_pts(), [12, 13, 14, 15]);
}

#[tokio::test]
async fn a_secondary_that_flushes_last_drops_what_precedes_its_flush() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    pair.play(seek_to(0..4), Vec::new()).await;
    let secondary = joined(frames(16..20), seek_to(0..4));
    pair.play(Vec::new(), secondary).await;
    assert_eq!(pair.main.take_pts(), [8, 9, 10, 11]);
    assert_eq!(pair.secondary.take_pts(), [8, 9, 10, 11]);
}

#[tokio::test]
async fn a_flush_of_the_main_stream_alone_stalls_neither() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    pair.play(seek_to(0..100), Vec::new()).await;
    pair.play(Vec::new(), frames(16..100)).await;
    // the secondary asks ahead of the main stream here, and waits as it did before the flush
    pair.play(frames(100..104), frames(100..104)).await;
    assert_eq!(pair.main.take_pts(), Vec::from_iter(8..112));
    assert_eq!(pair.secondary.take_pts(), Vec::from_iter(24..112));
}

#[tokio::test]
async fn a_flush_of_the_secondary_alone_stalls_neither() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    let continued = PipelinePacket::Segment(Segment {
        base: 16 * FRAME_NS,
        start: 16 * FRAME_NS,
        ..Segment::new()
    });
    let secondary = joined(vec![PipelinePacket::Flush, continued], frames(16..100));
    pair.play(frames(16..100), secondary).await;
    assert_eq!(pair.main.take_pts(), Vec::from_iter(8..92));
    assert_eq!(pair.secondary.take_pts(), Vec::from_iter(8..92));
}

#[tokio::test]
async fn a_seek_after_the_end_records_again() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    let end = || vec![PipelinePacket::Eos];
    pair.play(end(), end()).await;
    pair.play(seek_to(0..4), seek_to(0..4)).await;
    assert_eq!(pair.main.take_pts(), [8, 9, 10, 11]);
    assert_eq!(pair.secondary.take_pts(), [8, 9, 10, 11]);
}

#[tokio::test]
async fn the_segment_after_a_seek_starts_at_the_recorded_time() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    pair.play(seek_to(20..24), seek_to(20..24)).await;
    let expected = [(8, Some(0)), (9, Some(1)), (10, Some(2)), (11, Some(3))];
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

#[tokio::test]
async fn a_first_segment_that_starts_late_holds_the_recorded_frames() {
    let mut pair = Pair::recording(false);
    let late = || joined(vec![segment(20, None)], frames(20..24));
    pair.play(late(), late()).await;
    let expected = [(0, Some(0)), (1, Some(1)), (2, Some(2)), (3, Some(3))];
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

#[tokio::test]
async fn frames_outside_the_input_segment_stay_outside() {
    let mut pair = Pair::after_eight_recorded_frames().await;
    let packets = || {
        let opening = vec![PipelinePacket::Flush, segment(22, Some(25))];
        joined(opening, frames(20..26))
    };
    pair.play(packets(), packets()).await;
    let expected = [
        (8, None),
        (9, None),
        (10, Some(0)),
        (11, Some(1)),
        (12, Some(2)),
        (13, None),
    ];
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

#[tokio::test]
async fn is_live_keeps_timestamps_and_segments_across_a_seek() {
    let mut pair = Pair::recording(true);
    pair.play(frames(8..16), frames(8..16)).await;
    pair.main.take_pts();
    pair.secondary.take_pts();
    pair.play(seek_to(4..8), seek_to(4..8)).await;
    let expected = [(4, Some(0)), (5, Some(1)), (6, Some(2)), (7, Some(3))];
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

// `frame_range` once more, with the running time `base` frames on
fn one_loop(base: u64, segment_start: u64, frame_range: Range<u64>) -> Vec<PipelinePacket> {
    let segment = PipelinePacket::Segment(Segment {
        base: base * FRAME_NS,
        start: segment_start * FRAME_NS,
        stop: Some(frame_range.end * FRAME_NS),
        ..Segment::new()
    });
    joined(vec![segment], frames(frame_range))
}

#[tokio::test]
async fn two_loops_of_a_segment_are_recorded_one_after_the_other() {
    let mut pair = Pair::recording(false);
    let loops = || joined(one_loop(0, 20, 20..24), one_loop(4, 20, 20..24));
    pair.play(loops(), loops()).await;
    let expected = Vec::from_iter((0..8).map(|frame| (frame, Some(frame))));
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

#[tokio::test]
async fn recording_can_start_in_the_second_loop() {
    let mut pair = Pair::recording(false);
    let group = pair.main.element.group().clone();
    group.set_record(false);
    pair.play(one_loop(0, 20, 20..24), one_loop(0, 20, 20..24))
        .await;
    group.set_record(true);
    pair.play(one_loop(4, 20, 20..24), one_loop(4, 20, 20..24))
        .await;
    let expected = [(0, Some(0)), (1, Some(1)), (2, Some(2)), (3, Some(3))];
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

#[tokio::test]
async fn frames_ahead_of_each_loop_stay_outside() {
    let mut pair = Pair::recording(false);
    let loops = || joined(one_loop(0, 22, 20..24), one_loop(2, 22, 20..24));
    pair.play(loops(), loops()).await;
    let expected = [
        (0, None),
        (1, None),
        (2, Some(0)),
        (3, Some(1)),
        (2, None),
        (3, None),
        (4, Some(2)),
        (5, Some(3)),
    ];
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

#[tokio::test]
async fn is_live_keeps_timestamps_and_segments_across_a_loop() {
    let mut pair = Pair::recording(true);
    let loops = || joined(one_loop(0, 20, 20..24), one_loop(4, 20, 20..24));
    pair.play(loops(), loops()).await;
    let expected = Vec::from_iter((0..8).map(|frame| (20 + frame % 4, Some(frame))));
    assert_eq!(pair.main.take_timeline(), expected);
    assert_eq!(pair.secondary.take_timeline(), expected);
}

// gst's `togglerecord` posts an error for such a segment too
#[tokio::test]
async fn a_segment_with_another_rate_is_refused() {
    for rate in [2.0, -1.0] {
        for is_live in [false, true] {
            let mut stream = Pair::recording(is_live).main;
            let segment = PipelinePacket::Segment(Segment {
                rate,
                ..Segment::new()
            });
            let refused = stream.element.process(segment, &mut stream.out).await;
            assert_eq!(refused, Err(G2gError::CapsMismatch), "rate {rate}");
        }
    }
}
