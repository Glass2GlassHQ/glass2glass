// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "runtime"))]

#[path = "common/count_sink.rs"]
mod count_sink;
use count_sink::CountSink;

use core::future::Future;
use core::pin::Pin;
use core::task::Poll;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use g2g_core::fanout::MultiInputElement;
use g2g_core::runtime::{block_on, run_muxer_sink, DynSourceLoop, SourceLoop};
use g2g_core::{
    Caps, ConfigureOutcome, Dim, Frame, FrameTiming, G2gError, OutputSink, PipelineClock,
    PipelinePacket, Rate, RawVideoFormat, Segment, TagList, TagScope, MOST_FRAMES_BEFORE_A_RESTART,
};

const VIDEO: usize = 0;
const TEXT: usize = 1;
const LINK_CAPACITY: usize = 2;
// more turns than it takes to empty a link
const SETTLE_YIELDS: usize = 100;
const SMALL: u32 = 2;
const LARGE: u32 = 4;

struct ZeroClock;

impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn picture_caps(side: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(side),
        height: Dim::Fixed(side),
        framerate: Rate::Fixed(30 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

fn frame(pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(vec![0; 16], timing, 0))
}

fn tags() -> PipelinePacket {
    PipelinePacket::Tags {
        tags: TagList::new(),
        scope: TagScope::Stream,
    }
}

fn gap(pts_ns: u64) -> PipelinePacket {
    PipelinePacket::Gap {
        pts_ns,
        duration_ns: 1,
    }
}

fn splice_info() -> PipelinePacket {
    PipelinePacket::SpliceInfo(Frame::from_system_bytes(
        vec![0; 16],
        FrameTiming::default(),
        0,
    ))
}

fn resized(side: u32) -> PipelinePacket {
    PipelinePacket::CapsChanged(picture_caps(side))
}

async fn settled_after(other: &AtomicBool) {
    while !other.load(Ordering::SeqCst) {
        yield_once().await;
    }
    for _ in 0..SETTLE_YIELDS {
        yield_once().await;
    }
}

async fn yield_once() {
    let mut yielded = false;
    core::future::poll_fn(|cx| {
        if yielded {
            return Poll::Ready(());
        }
        yielded = true;
        cx.waker().wake_by_ref();
        Poll::Pending
    })
    .await
}

struct Burst {
    packets: Vec<PipelinePacket>,
    waits_for: Option<Arc<AtomicBool>>,
    ends_after: Option<Arc<AtomicBool>>,
    sent: Arc<AtomicBool>,
}

impl Burst {
    fn new(packets: Vec<PipelinePacket>) -> Self {
        Self {
            packets,
            waits_for: None,
            ends_after: None,
            sent: Arc::default(),
        }
    }

    fn after(packets: Vec<PipelinePacket>, other: &Burst) -> Self {
        Self {
            waits_for: Some(other.sent.clone()),
            ..Self::new(packets)
        }
    }
}

impl SourceLoop for Burst {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(picture_caps(SMALL)))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if let Some(other) = &self.waits_for {
                settled_after(other).await;
            }
            let sent = self.packets.len() as u64;
            for packet in std::mem::take(&mut self.packets) {
                out.push(packet).await?;
            }
            if let Some(other) = &self.ends_after {
                settled_after(other).await;
            }
            out.push(PipelinePacket::Eos).await?;
            self.sent.store(true, Ordering::SeqCst);
            Ok(sent)
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Seen {
    Configured(Caps),
    Frame(u64),
    Gap(u64),
    Tags,
    SpliceInfo,
    Flush,
    Eos,
}

// what the element was given, with the input it came in on
type Log = Arc<Mutex<Vec<(usize, Seen)>>>;

struct OrderedMux {
    log: Log,
}

impl MultiInputElement for OrderedMux {
    type ProcessFuture<'a> = core::future::Ready<Result<(), G2gError>>;

    fn input_count(&self) -> usize {
        2
    }

    fn input_pts_ordered(&self) -> bool {
        true
    }

    fn output_follows_input(&self) -> Option<usize> {
        Some(VIDEO)
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        self.log
            .lock()
            .unwrap()
            .push((input, Seen::Configured(absolute_caps.clone())));
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(picture_caps(SMALL))
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        let seen = match packet {
            PipelinePacket::DataFrame(frame) => Some(Seen::Frame(frame.timing.pts_ns)),
            PipelinePacket::Gap { pts_ns, .. } => Some(Seen::Gap(pts_ns)),
            PipelinePacket::Tags { .. } => Some(Seen::Tags),
            PipelinePacket::SpliceInfo(_) => Some(Seen::SpliceInfo),
            PipelinePacket::Flush => Some(Seen::Flush),
            PipelinePacket::Eos => Some(Seen::Eos),
            _ => None,
        };
        if let Some(seen) = seen {
            self.log.lock().unwrap().push((input, seen));
        }
        core::future::ready(Ok(()))
    }
}

fn merged(mut video: Burst, mut text: Burst) -> Vec<(usize, Seen)> {
    let log = Log::default();
    let mut mux = OrderedMux { log: log.clone() };
    let mut sink = CountSink::default();
    let sources: Vec<&mut dyn DynSourceLoop> = vec![&mut video, &mut text];
    block_on(run_muxer_sink(
        sources,
        &mut mux,
        &mut sink,
        &ZeroClock,
        LINK_CAPACITY,
    ))
    .unwrap();
    let log = log.lock().unwrap().clone();
    // both inputs start at this size, so what is left is the change
    let negotiated = Seen::Configured(picture_caps(SMALL));
    log.into_iter()
        .filter(|(_, seen)| *seen != negotiated)
        .collect()
}

fn frames(input: usize, pts: impl IntoIterator<Item = u64>) -> Vec<(usize, Seen)> {
    pts.into_iter()
        .map(|pts_ns| (input, Seen::Frame(pts_ns)))
        .collect()
}

#[test]
fn every_packet_follows_the_frames_queued_ahead_of_it() {
    let mut video_packets: Vec<PipelinePacket> = (0..3).map(frame).collect();
    video_packets.extend([resized(LARGE), tags(), splice_info(), gap(2)]);
    video_packets.extend((3..6).map(frame));
    let video = Burst::new(video_packets);
    // the video waits in the queue until the text arrives
    let text = Burst::after(vec![frame(1), frame(4)], &video);
    let expected = [
        frames(VIDEO, [0]),
        frames(TEXT, [1]),
        frames(VIDEO, [1, 2]),
        vec![
            (VIDEO, Seen::Configured(picture_caps(LARGE))),
            (VIDEO, Seen::Tags),
            (VIDEO, Seen::SpliceInfo),
            (VIDEO, Seen::Gap(2)),
        ],
        frames(VIDEO, [3]),
        frames(TEXT, [4]),
        vec![(TEXT, Seen::Eos)],
        frames(VIDEO, [4, 5]),
        vec![(VIDEO, Seen::Eos)],
    ]
    .concat();
    assert_eq!(merged(video, text), expected);
}

#[test]
fn an_input_whose_eos_waits_does_not_hold_the_other_back() {
    let text = Burst::new(vec![frame(4)]);
    let video = Burst::after((0..6).map(frame).collect(), &text);
    let expected = [
        frames(VIDEO, 0..4),
        frames(TEXT, [4]),
        vec![(TEXT, Seen::Eos)],
        frames(VIDEO, [4, 5]),
        vec![(VIDEO, Seen::Eos)],
    ]
    .concat();
    assert_eq!(merged(video, text), expected);
}

// the text ends only once the video is sent and taken, so a video frame that waits for it comes after its Eos
#[test]
fn a_gap_lets_the_other_input_go_on_and_is_on_its_timeline() {
    const TEXT_START_NS: u64 = 100;
    let text_start = PipelinePacket::Segment(Segment {
        start: TEXT_START_NS,
        position: TEXT_START_NS,
        ..Segment::new()
    });
    let mut video_packets = vec![PipelinePacket::Segment(Segment::new())];
    video_packets.extend((0..6).map(frame));
    let video = Burst::new(video_packets);
    let text = Burst {
        ends_after: Some(video.sent.clone()),
        ..Burst::new(vec![
            text_start,
            frame(TEXT_START_NS + 1),
            PipelinePacket::Gap {
                pts_ns: TEXT_START_NS + 2,
                duration_ns: 10,
            },
        ])
    };
    let expected = [
        frames(VIDEO, [0]),
        frames(TEXT, [1]),
        vec![(TEXT, Seen::Gap(2))],
        frames(VIDEO, 1..6),
        vec![(VIDEO, Seen::Eos), (TEXT, Seen::Eos)],
    ]
    .concat();
    assert_eq!(merged(video, text), expected);
}

#[test]
fn a_flush_keeps_the_caps_and_tags_among_the_frames_it_drops() {
    let video = Burst::new(vec![
        frame(0),
        resized(LARGE),
        tags(),
        frame(1),
        PipelinePacket::Flush,
        frame(2),
    ]);
    let text = Burst::after(vec![frame(3)], &video);
    let expected = [
        vec![
            (VIDEO, Seen::Configured(picture_caps(LARGE))),
            (VIDEO, Seen::Tags),
            (VIDEO, Seen::Flush),
        ],
        frames(VIDEO, [2]),
        vec![(VIDEO, Seen::Eos)],
        frames(TEXT, [3]),
        vec![(TEXT, Seen::Eos)],
    ]
    .concat();
    assert_eq!(merged(video, text), expected);
}

#[test]
fn what_an_input_sent_before_its_flush_does_not_pass_the_other_ones_new_frames() {
    let video = Burst::new(vec![frame(900), PipelinePacket::Flush, frame(0), frame(1)]);
    let text = Burst::after(vec![frame(950), PipelinePacket::Flush, frame(0)], &video);
    let expected = [
        vec![(VIDEO, Seen::Flush), (TEXT, Seen::Flush)],
        frames(TEXT, [0]),
        vec![(TEXT, Seen::Eos)],
        frames(VIDEO, [0, 1]),
        vec![(VIDEO, Seen::Eos)],
    ]
    .concat();
    assert_eq!(merged(video, text), expected);
}

// a video source that restarts next to a quiet text input
#[test]
fn an_input_that_flushes_alone_plays_on() {
    let quiet = gap(10_000);
    let new_frames = MOST_FRAMES_BEFORE_A_RESTART as u64 + 1;
    let mut video_packets = vec![frame(0), PipelinePacket::Flush];
    video_packets.extend((0..new_frames).map(frame));
    let video = Burst::new(video_packets);
    let text = Burst {
        ends_after: Some(video.sent.clone()),
        ..Burst::new(vec![quiet])
    };
    let seen = merged(video, text);
    let last_frame = (VIDEO, Seen::Frame(new_frames - 1));
    let position = |wanted: &(usize, Seen)| seen.iter().position(|seen| seen == wanted);
    assert!(position(&last_frame).unwrap() < position(&(TEXT, Seen::Eos)).unwrap());
}

#[test]
fn a_frame_that_is_over_before_the_video_loops_is_left_out() {
    const LOOP_NS: u64 = 100;
    let looped = PipelinePacket::Segment(Segment {
        base: LOOP_NS,
        ..Segment::new()
    });
    let lasting = |pts_ns, duration_ns| {
        let timing = FrameTiming {
            pts_ns,
            duration_ns,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(vec![0; 16], timing, 0))
    };
    let opening = || PipelinePacket::Segment(Segment::new());
    let video = Burst::new(vec![opening(), frame(0), looped, frame(1), frame(30)]);
    // the second one is on screen until 20 after the loop
    let text = Burst::after(vec![opening(), lasting(50, 10), lasting(60, 60)], &video);
    let seen = merged(video, text);
    let texts: Vec<_> = seen
        .iter()
        .filter(|(input, seen)| *input == TEXT && matches!(seen, Seen::Frame(_)))
        .collect();
    assert_eq!(texts, [&(TEXT, Seen::Frame(0))]);
}
