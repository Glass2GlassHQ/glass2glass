// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/text_overlay.rs"]
mod text_overlay;

use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use g2g_core::runtime::{run_graph, GraphNode, GraphNodeRef, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, G2gError, Graph, OutputSink, PipelinePacket, Segment,
    TextFormat,
};
use g2g_plugins::textoverlay::TextOverlayN;

use text_overlay::{at, black_picture, cue, has_text, rgba, ZeroClock, LINK_CAPACITY, PICTURE_NS};

// more turns of the runtime than it takes to empty a link
const SETTLE_YIELDS: usize = 100;

struct Burst {
    caps: Caps,
    packets: Vec<PipelinePacket>,
    waits_for: Option<Arc<AtomicBool>>,
    sent: Arc<AtomicBool>,
}

impl SourceLoop for Burst {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(self.caps.clone()))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if let Some(other) = &self.waits_for {
                while !other.load(Ordering::SeqCst) {
                    tokio::task::yield_now().await;
                }
                for _ in 0..SETTLE_YIELDS {
                    tokio::task::yield_now().await;
                }
            }
            let packets = std::mem::take(&mut self.packets);
            let sent = packets.len() as u64;
            for packet in packets {
                out.push(packet).await?;
            }
            out.push(PipelinePacket::Eos).await?;
            self.sent.store(true, Ordering::SeqCst);
            Ok(sent)
        })
    }
}

// the picture each frame presents as, counted in running time, and whether it has text on it
type Shown = Arc<Mutex<Vec<(Option<u64>, bool)>>>;

struct Screen {
    segment: Segment,
    shown: Shown,
}

impl AsyncElement for Screen {
    type ProcessFuture<'a> = core::future::Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        match packet {
            PipelinePacket::Segment(segment) => self.segment = segment,
            PipelinePacket::DataFrame(frame) => {
                let running_ns = self.segment.to_running_time(frame.timing.pts_ns);
                let picture = running_ns.map(|running_ns| running_ns / PICTURE_NS);
                self.shown.lock().unwrap().push((picture, has_text(&frame)));
            }
            _ => {}
        }
        core::future::ready(Ok(()))
    }
}

// passes text on, without its segments when `drops_segments` is set
struct TextPath {
    drops_segments: bool,
}

impl AsyncElement for TextPath {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let dropped = match packet {
                PipelinePacket::Segment(_) => self.drops_segments,
                PipelinePacket::Eos => true,
                _ => false,
            };
            if !dropped {
                out.push(packet).await?;
            }
            Ok(())
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum Arrival {
    VideoFirst,
    TextFirst,
    Together,
}

async fn overlay(
    video: Vec<PipelinePacket>,
    text: Vec<PipelinePacket>,
    text_path: TextPath,
    arrival: Arrival,
) -> Vec<(Option<u64>, bool)> {
    let shown = Shown::default();
    let video_sent = Arc::new(AtomicBool::new(false));
    let text_sent = Arc::new(AtomicBool::new(false));
    let burst = |caps, packets, waits_for: Option<&Arc<AtomicBool>>, sent: &Arc<AtomicBool>| {
        GraphNodeRef::Source(Box::new(Burst {
            caps,
            packets,
            waits_for: waits_for.cloned(),
            sent: sent.clone(),
        }))
    };
    let (video_waits_for, text_waits_for) = match arrival {
        Arrival::VideoFirst => (None, Some(&video_sent)),
        Arrival::TextFirst => (Some(&text_sent), None),
        Arrival::Together => (None, None),
    };
    let utf8 = Caps::Text {
        format: TextFormat::Utf8,
    };
    let mut graph: Graph<GraphNode> = Graph::new();
    let video = graph.add_source(burst(rgba(), video, video_waits_for, &video_sent));
    let text = graph.add_source(burst(utf8, text, text_waits_for, &text_sent));
    let text_path = graph.add_transform(GraphNodeRef::element(text_path));
    let overlay = graph.add_muxer(GraphNodeRef::muxer(TextOverlayN::new()), 2);
    let screen = graph.add_sink(GraphNodeRef::element(Screen {
        segment: Segment::new(),
        shown: shown.clone(),
    }));
    graph.link(video, overlay.input(0)).unwrap();
    graph.link(text, text_path).unwrap();
    graph.link(text_path, overlay.input(1)).unwrap();
    graph.link(overlay.output(), screen).unwrap();
    run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
    let shown = shown.lock().unwrap();
    shown.clone()
}

// timestamps from picture `start` on present from picture `base` of the running time on
fn segment(start: usize, base: usize) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start: at(start),
        position: at(start),
        base: at(base),
        ..Segment::new()
    })
}

fn pictures(range: Range<usize>) -> impl Iterator<Item = PipelinePacket> {
    range.map(|picture| black_picture(at(picture)))
}

async fn assert_drawn(
    video: impl Fn() -> Vec<PipelinePacket>,
    text: impl Fn() -> Vec<PipelinePacket>,
    drops_segments: bool,
    presented: Range<usize>,
    cued: impl Fn(usize) -> bool,
) {
    let expected: Vec<(Option<u64>, bool)> = presented
        .map(|picture| (Some(picture as u64), cued(picture)))
        .collect();
    for arrival in [Arrival::VideoFirst, Arrival::TextFirst, Arrival::Together] {
        assert_eq!(
            overlay(video(), text(), TextPath { drops_segments }, arrival).await,
            expected,
            "{arrival:?}"
        );
    }
}

const PICTURES: usize = 20;
const JUMP_AT: usize = 10;
const VIDEO_JUMPS_TO: usize = 500;
const TEXT_JUMPS_TO: usize = 7000;

fn jumping_video() -> Vec<PipelinePacket> {
    let mut video = vec![segment(0, 0)];
    video.extend(pictures(0..JUMP_AT));
    video.push(segment(VIDEO_JUMPS_TO, JUMP_AT));
    video.extend(pictures(
        VIDEO_JUMPS_TO..VIDEO_JUMPS_TO + PICTURES - JUMP_AT,
    ));
    video
}

#[tokio::test]
async fn cues_around_a_discontinuity_are_drawn_at_their_running_time() {
    let text = || {
        vec![
            segment(0, 0),
            cue(2..4),
            cue(7..9),
            segment(TEXT_JUMPS_TO, JUMP_AT),
            cue(TEXT_JUMPS_TO + 1..TEXT_JUMPS_TO + 3),
            cue(TEXT_JUMPS_TO + 6..TEXT_JUMPS_TO + 8),
        ]
    };
    assert_drawn(jumping_video, text, false, 0..PICTURES, |picture| {
        [2..4, 7..9, 11..13, 16..18]
            .iter()
            .any(|cue| cue.contains(&picture))
    })
    .await;
}

#[tokio::test]
async fn a_cue_over_a_discontinuity_is_drawn_to_its_end() {
    let text = || vec![segment(0, 0), cue(8..12), segment(TEXT_JUMPS_TO, JUMP_AT)];
    assert_drawn(jumping_video, text, false, 0..PICTURES, |picture| {
        (8..12).contains(&picture)
    })
    .await;
}

#[tokio::test]
async fn text_without_a_segment_follows_the_video_timestamps() {
    let text = || vec![cue(2..4), cue(VIDEO_JUMPS_TO + 3..VIDEO_JUMPS_TO + 5)];
    assert_drawn(jumping_video, text, true, 0..PICTURES, |picture| {
        [2..4, 13..15].iter().any(|cue| cue.contains(&picture))
    })
    .await;
}

// a demuxer lowers the start when a later unit presents earlier, the timestamps stay on one timeline
#[tokio::test]
async fn a_lowered_start_keeps_the_queued_cues_in_place() {
    const FIRST_START: usize = 2;
    const CUES: [Range<usize>; 2] = [5..8, 14..16];
    let video = || {
        let mut video = vec![segment(FIRST_START, 0)];
        video.extend(pictures(FIRST_START..10));
        video.push(segment(0, 0));
        video.extend(pictures(10..PICTURES));
        video
    };
    let text = || {
        let [first, second] = CUES;
        vec![
            segment(FIRST_START, 0),
            cue(first),
            segment(0, 0),
            cue(second),
        ]
    };
    for arrival in [Arrival::VideoFirst, Arrival::TextFirst, Arrival::Together] {
        let lit: Vec<bool> = overlay(
            video(),
            text(),
            TextPath {
                drops_segments: false,
            },
            arrival,
        )
        .await
        .into_iter()
        .map(|(_, lit)| lit)
        .collect();
        let expected: Vec<bool> = (FIRST_START..PICTURES)
            .map(|picture| CUES.iter().any(|cue| cue.contains(&picture)))
            .collect();
        assert_eq!(lit, expected, "{arrival:?}");
    }
}

#[tokio::test]
async fn frames_queued_before_a_flush_are_dropped() {
    let video = || {
        let mut video = vec![segment(0, 0)];
        video.extend(pictures(0..JUMP_AT));
        video.push(PipelinePacket::Flush);
        video.push(segment(VIDEO_JUMPS_TO, 0));
        video.extend(pictures(VIDEO_JUMPS_TO..VIDEO_JUMPS_TO + PICTURES));
        video
    };
    let text = vec![
        segment(0, 0),
        PipelinePacket::Flush,
        segment(VIDEO_JUMPS_TO, 0),
        cue(VIDEO_JUMPS_TO + 3..VIDEO_JUMPS_TO + 5),
    ];
    let expected: Vec<(Option<u64>, bool)> = (0..PICTURES as u64)
        .map(|picture| (Some(picture), (3..5).contains(&picture)))
        .collect();
    assert_eq!(
        overlay(
            video(),
            text,
            TextPath {
                drops_segments: false
            },
            Arrival::VideoFirst
        )
        .await,
        expected
    );
}
