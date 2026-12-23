// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/text_overlay.rs"]
mod text_overlay;

use std::future::{ready, Ready};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use collect_sink::CollectSink;
use g2g_core::element::BoxFuture;
use g2g_core::runtime::{run_graph, GraphNodeRef, SourceLoop};
use g2g_core::{
    Caps, ClosedCaptionFormat, ConfigureOutcome, Frame, FrameTiming, G2gError, Graph,
    MultiInputElement, MultiOutputSink, MultiOutputSource, OutputSink, PipelinePacket,
    RawVideoFormat, TextFormat, MOST_FRAMES_BEFORE_A_RESTART, MOST_PICTURES_AHEAD,
};
use g2g_plugins::clock::WallClock;
use g2g_plugins::codecalpha::AlphaCombine;
use g2g_plugins::concat::Concat;
use g2g_plugins::registry::default_registry;
use g2g_plugins::textoverlay::TextOverlayN;
use text_overlay::{at, black_picture, cue, has_text, overlay_by, rgba, ZeroClock, HEIGHT, WIDTH};

const PICTURES: u64 = 200;
const LINK_CAPACITY: usize = 4;
// the link, the picture its source waits to push, and the one that filled the queue
const PAST_THE_LIMIT: u64 = LINK_CAPACITY as u64 + 2;
const IDLE_TURNS: usize = 50;
const HANG: Duration = Duration::from_secs(20);

fn raw(format: RawVideoFormat) -> Caps {
    let mut caps = rgba();
    if let Caps::RawVideo {
        format: of_caps, ..
    } = &mut caps
    {
        *of_caps = format;
    }
    caps
}

fn i420() -> Caps {
    raw(RawVideoFormat::I420)
}

fn picture(caps: &Caps, index: usize) -> PipelinePacket {
    let bytes = match caps {
        Caps::RawVideo { format, .. } => {
            let bytes = format
                .unpadded_frame_bytes(WIDTH, HEIGHT)
                .expect("a known size");
            vec![128; bytes as usize]
        }
        _ => hls_mux_fixture::annexb(&[&[0x65, 0x88, 0x84, 0x21]]),
    };
    let timing = FrameTiming {
        pts_ns: at(index),
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

async fn turn() {
    let mut yielded = false;
    std::future::poll_fn(|context| {
        if std::mem::replace(&mut yielded, true) {
            return std::task::Poll::Ready(());
        }
        context.waker().wake_by_ref();
        std::task::Poll::Pending
    })
    .await;
}

// the packets a source has handed over
type Pushed = Arc<AtomicU64>;

struct Pictures {
    caps: Caps,
    pushed: Pushed,
}

// ends once the other source waits, and keeps how far that one got
struct Silent {
    caps: Caps,
    other: Pushed,
    other_waited_at: Pushed,
}

macro_rules! source {
    ($source:ty, |$self:ident, $out:ident| $run:expr) => {
        impl SourceLoop for $source {
            type RunFuture<'a> = BoxFuture<'a, Result<u64, G2gError>>;
            type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

            fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
                ready(Ok(self.caps.clone()))
            }

            fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
                Ok(ConfigureOutcome::Accepted)
            }

            fn run<'a>(&'a mut $self, $out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
                Box::pin(async move {
                    $run;
                    $out.push(PipelinePacket::Eos).await?;
                    Ok(0)
                })
            }
        }
    };
}

source!(Pictures, |self, out| {
    for index in 0..PICTURES {
        out.push(picture(&self.caps, index as usize)).await?;
        self.pushed.fetch_add(1, Ordering::SeqCst);
    }
});

source!(Silent, |self, out| {
    let mut last = 0;
    let mut idle_turns = 0;
    while idle_turns < IDLE_TURNS {
        turn().await;
        let now = self.other.load(Ordering::SeqCst);
        idle_turns = if now == last { idle_turns + 1 } else { 0 };
        last = now;
    }
    self.other_waited_at.store(last, Ordering::SeqCst);
    if matches!(&self.caps, Caps::RawVideo { .. }) {
        out.push(picture(&self.caps, 0)).await?;
    }
});

// a fan-in, the caps of its two inputs, the input that has its pictures early, and how many it takes
fn cases() -> Vec<(&'static str, [Caps; 2], usize, u64)> {
    let limit = MOST_PICTURES_AHEAD as u64;
    let text = Caps::Text {
        format: TextFormat::Utf8,
    };
    let captions = Caps::ClosedCaption {
        format: ClosedCaptionFormat::Cea708,
    };
    let gray = raw(RawVideoFormat::Gray8);
    let mut cases = vec![
        ("smpte", [i420(), i420()], 0, limit),
        ("smpte", [i420(), i420()], 1, limit),
        ("streammux", [i420(), i420()], 0, limit),
        ("textoverlay", [rgba(), text.clone()], 0, limit),
        ("subpictureoverlay", [rgba(), rgba()], 0, limit),
        ("subpictureoverlay", [rgba(), rgba()], 1, limit),
        ("ccinsert", [hls_mux_fixture::h264_caps(), text], 0, limit),
        ("cccombiner", [i420(), captions], 0, limit),
        ("shapewipe", [rgba(), gray], 0, limit),
        ("alphacombine", [i420(), i420()], 0, limit),
        ("alphacombine", [i420(), i420()], 1, limit),
        ("concat", [i420(), i420()], 1, 0),
    ];
    if cfg!(feature = "onvif") {
        cases.push((
            "onvifmetadatacombiner",
            [i420(), Caps::OnvifMetadata],
            0,
            limit,
        ));
    }
    if cfg!(feature = "videocompare") {
        cases.push(("videocompare", [rgba(), rgba()], 0, limit));
        cases.push(("videocompare", [rgba(), rgba()], 1, limit));
    }
    cases
}

#[tokio::test]
async fn a_video_input_that_runs_ahead_waits() {
    let registry = default_registry();
    for (name, caps, early, limit) in cases() {
        let muxer = registry.make_muxer(name, 2).expect(name);
        let pushed = Pushed::default();
        let waited_at = Pushed::default();
        let mut sink = CollectSink::default();
        let mut graph = Graph::new();
        let element = graph.add_muxer(GraphNodeRef::Muxer(muxer), 2);
        let output = graph.add_sink(GraphNodeRef::element_ref(&mut sink));
        for (input, caps) in caps.into_iter().enumerate() {
            let source = if input == early {
                let pushed = pushed.clone();
                graph.add_source(GraphNodeRef::source(Pictures { caps, pushed }))
            } else {
                graph.add_source(GraphNodeRef::source(Silent {
                    caps,
                    other: pushed.clone(),
                    other_waited_at: waited_at.clone(),
                }))
            };
            graph.link(source, element.input(input as u8)).unwrap();
        }
        graph.link(element.output(), output).unwrap();
        tokio::time::timeout(HANG, run_graph(graph, &ZeroClock, LINK_CAPACITY))
            .await
            .unwrap_or_else(|_| panic!("{name} stopped"))
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        let waited_at = waited_at.load(Ordering::SeqCst);
        assert!(
            (limit..=limit + PAST_THE_LIMIT).contains(&waited_at),
            "{name}, input {early}: {waited_at} of {PICTURES} pictures"
        );
        assert_eq!(pushed.load(Ordering::SeqCst), PICTURES, "{name}");
    }
}

fn utf8() -> Caps {
    Caps::Text {
        format: TextFormat::Utf8,
    }
}

#[tokio::test]
async fn a_text_input_that_goes_silent_does_not_stop_the_video() {
    let count = PICTURES as usize;
    let video = (0..count)
        .map(|index| (0, black_picture(at(index))))
        .collect();
    // the end of the text waits for every picture
    let gap = PipelinePacket::Gap {
        pts_ns: at(count),
        duration_ns: 0,
    };
    let text = vec![(0, cue(0..2)), (count, gap)];
    let shown = tokio::time::timeout(HANG, overlay_by(&WallClock::new(), video, text))
        .await
        .expect("the video stopped");
    assert_eq!(shown.len(), count);
    assert_eq!(shown[..3], [true, true, false]);
}

// a file with its pictures ahead of its text
struct TextLast;

impl MultiOutputSource for TextLast {
    type RunFuture<'a> = Pin<Box<dyn std::future::Future<Output = Result<u64, G2gError>> + 'a>>;

    fn output_count(&self) -> usize {
        2
    }

    fn output_caps(&self, output: usize) -> Result<Caps, G2gError> {
        Ok([rgba(), utf8()][output].clone())
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for index in 0..PICTURES as usize {
                out.push_to(0, black_picture(at(index))).await?;
            }
            // longer than a silent text input of another source is waited for
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            out.push_to(1, cue(0..2)).await?;
            for port in 0..2 {
                out.push_to(port, PipelinePacket::Eos).await?;
            }
            Ok(0)
        })
    }
}

#[tokio::test]
async fn pictures_wait_for_late_text_from_their_own_source() {
    let mut sink = CollectSink::default();
    let mut graph = Graph::new();
    let source = graph.add_fanout_src(GraphNodeRef::fanout_source(TextLast), 2);
    let overlay = graph.add_muxer(GraphNodeRef::muxer(TextOverlayN::new()), 2);
    for input in 0..2 {
        graph
            .link(source.output(input), overlay.input(input))
            .unwrap();
    }
    let output = graph.add_sink(GraphNodeRef::element_ref(&mut sink));
    graph.link(overlay.output(), output).unwrap();
    let clock = WallClock::new();
    tokio::time::timeout(HANG, run_graph(graph, &clock, LINK_CAPACITY))
        .await
        .expect("the video stopped")
        .unwrap();
    let shown: Vec<bool> = frames(sink).iter().map(has_text).collect();
    assert_eq!(shown[..3], [true, true, false]);
    assert_eq!(shown.len() as u64, PICTURES);
}

fn frames(sink: CollectSink) -> Vec<Frame> {
    let packets = sink.packets.into_iter();
    packets
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

async fn sent(
    element: &mut impl MultiInputElement,
    packets: impl IntoIterator<Item = (usize, PipelinePacket)>,
) -> Vec<Frame> {
    let mut sink = CollectSink::default();
    for (input, packet) in packets {
        element.process(input, packet, &mut sink).await.unwrap();
    }
    frames(sink)
}

#[tokio::test]
async fn a_waiting_concat_input_is_read_up_to_the_flush_of_a_seek() {
    let mut concat = Concat::new(2);
    assert!(concat.may_read_input(0) && !concat.may_read_input(1));
    sent(&mut concat, [(0, PipelinePacket::Flush)]).await;
    assert!(concat.may_read_input(1));
    sent(
        &mut concat,
        [(1, black_picture(at(9))), (1, PipelinePacket::Flush)],
    )
    .await;
    assert!(!concat.may_read_input(1));
    let played = sent(
        &mut concat,
        [(0, PipelinePacket::Eos), (1, black_picture(at(1)))],
    )
    .await;
    assert_eq!(played.len(), 1);
    assert_eq!(played[0].timing.pts_ns, at(1));
}

const COLOR: usize = 0;
const ALPHA: usize = 1;

fn plane(index: usize, sample: u8) -> PipelinePacket {
    let bytes = vec![sample; (WIDTH * HEIGHT * 3 / 2) as usize];
    let timing = FrameTiming {
        pts_ns: at(index),
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

#[tokio::test]
async fn alphacombine_goes_on_when_one_input_flushes_alone() {
    for flushed in [COLOR, ALPHA] {
        let mut element = AlphaCombine::new();
        for input in [COLOR, ALPHA] {
            element.configure_pipeline(input, &i420()).unwrap();
        }
        let pair = |index| [(COLOR, plane(index, 0)), (ALPHA, plane(index, 77))];
        sent(&mut element, pair(0)).await;
        sent(&mut element, [(flushed, PipelinePacket::Flush)]).await;
        let after = 1..=MOST_FRAMES_BEFORE_A_RESTART + 1;
        sent(&mut element, after.clone().flat_map(pair)).await;
        let next = sent(&mut element, pair(after.end() + 1)).await;
        let alpha = |frame: &Frame| *frame.domain.as_system_slice().unwrap().last().unwrap();
        let last = next.last().expect("the pictures go on");
        assert_eq!((last.timing.pts_ns, alpha(last)), (at(after.end() + 1), 77));
    }
}
