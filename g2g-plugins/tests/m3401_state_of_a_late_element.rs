// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use core::future::{ready, Future, Ready};
use core::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use g2g_core::frame::Frame;
use g2g_core::runtime::{
    run_source_tee_dynamic, GraphMutator, GraphNode, RunBuilder, RunStats, SourceLoop,
};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ConfigureOutcome, Dim, FrameTiming, G2gError, Graph,
    OutputSink, PipelinePacket, Rate, RawVideoFormat, Segment, Tag, TagList, TagScope,
};
use g2g_plugins::clock::WallClock;

const LINK_CAPACITY: usize = 1;
const START_NS: u64 = 9_400_000_000;
const RUN_LIMIT: Duration = Duration::from_secs(20);

fn caps(width: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(width),
        height: Dim::Fixed(16),
        framerate: Rate::Fixed(25 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

const NEGOTIATED_WIDTH: u32 = 32;
const STREAM_WIDTH: u32 = 64;

fn segment_from(start: u64) -> Segment {
    Segment {
        start,
        ..Segment::new()
    }
}

fn title() -> TagList {
    [Tag::Title("late".into())].into_iter().collect()
}

#[derive(Debug, Clone, PartialEq)]
enum Seen {
    Caps(Caps),
    Segment(Segment),
    Tags(TagList),
    Frame,
}

type Log = Arc<Mutex<Vec<Seen>>>;

struct TimedSource {
    stop: Arc<AtomicBool>,
}

impl SourceLoop for TimedSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(caps(NEGOTIATED_WIDTH)))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            out.push(PipelinePacket::CapsChanged(caps(STREAM_WIDTH)))
                .await?;
            out.push(PipelinePacket::Segment(segment_from(START_NS)))
                .await?;
            out.push(PipelinePacket::Tags {
                tags: title(),
                scope: TagScope::Global,
            })
            .await?;
            let mut sequence = 0;
            while !self.stop.load(Ordering::SeqCst) {
                let timing = FrameTiming {
                    pts_ns: START_NS + sequence * 40_000_000,
                    ..FrameTiming::default()
                };
                let frame = Frame::from_system_bytes(vec![0; 4], timing, sequence);
                out.push(PipelinePacket::DataFrame(frame)).await?;
                sequence += 1;
                tokio::task::yield_now().await;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(sequence)
        })
    }
}

#[derive(Default)]
struct Recorder {
    log: Log,
    forwards: bool,
    segment_sent: Option<Segment>,
}

impl Recorder {
    fn sink(log: &Log) -> Self {
        Self {
            log: log.clone(),
            ..Self::default()
        }
    }

    fn transform(log: &Log) -> Self {
        Self {
            forwards: true,
            ..Self::sink(log)
        }
    }
}

impl AsyncElement for Recorder {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, caps: &Caps) -> Result<Caps, G2gError> {
        Ok(caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        mut packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let seen = match &packet {
                PipelinePacket::CapsChanged(caps) => Some(Seen::Caps(caps.clone())),
                PipelinePacket::Segment(segment) => Some(Seen::Segment(*segment)),
                PipelinePacket::Tags { tags, .. } => Some(Seen::Tags(tags.clone())),
                PipelinePacket::DataFrame(_) => Some(Seen::Frame),
                _ => None,
            };
            self.log.lock().unwrap().extend(seen);
            if let (PipelinePacket::Segment(segment), Some(sent)) = (&mut packet, self.segment_sent)
            {
                *segment = sent;
            }
            if self.forwards && !matches!(packet, PipelinePacket::Eos) {
                out.push(packet).await?;
            }
            Ok(())
        })
    }
}

async fn until_a_frame(log: &Log) {
    log.lock().unwrap().retain(|seen| *seen != Seen::Frame);
    while !log.lock().unwrap().contains(&Seen::Frame) {
        tokio::task::yield_now().await;
    }
}

fn ahead_of_the_first_frame(log: &Log) -> Vec<Seen> {
    let log = log.lock().unwrap();
    log.iter()
        .take_while(|seen| **seen != Seen::Frame)
        .cloned()
        .collect()
}

fn state_in_force() -> Vec<Seen> {
    vec![Seen::Segment(segment_from(START_NS)), Seen::Tags(title())]
}

async fn mutated(
    middle: Option<Recorder>,
    first_sink: &Log,
    mutate: impl AsyncFnOnce(GraphMutator<'_>),
) {
    let stop = Arc::new(AtomicBool::new(false));
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(TimedSource { stop: stop.clone() }));
    let tee = graph.add_tee(1);
    let sink = graph.add_sink(GraphNode::element(Recorder::sink(first_sink)));
    graph.set_node_name(tee.node(), "tee".into());
    graph.set_node_name(sink, "sink".into());
    graph.link(source, tee.input()).unwrap();
    match middle {
        Some(middle) => {
            let middle = graph.add_transform(GraphNode::element(middle));
            graph.set_node_name(middle, "middle".into());
            graph.link(tee.out(0), middle).unwrap();
            graph.link(middle, sink).unwrap();
        }
        None => graph.link(tee.out(0), sink).unwrap(),
    }
    let clock = WallClock::new();
    let (mutator, run) = RunBuilder::new(graph, &clock, LINK_CAPACITY).run_mutable();
    let drive = async {
        until_a_frame(first_sink).await;
        mutate(mutator).await;
        stop.store(true, Ordering::SeqCst);
    };
    finished(async { tokio::join!(run, drive).0 }).await;
}

async fn finished(run: impl Future<Output = Result<RunStats, G2gError>>) {
    tokio::time::timeout(RUN_LIMIT, run)
        .await
        .expect("the run ends")
        .expect("the run succeeds");
}

#[tokio::test]
async fn a_replacement_sink_gets_the_state_in_force() {
    let late = Log::default();
    mutated(None, &Log::default(), async |mutator| {
        let sink = Box::new(Recorder::sink(&late));
        mutator.replace_sink("sink", sink).await.unwrap();
        until_a_frame(&late).await;
    })
    .await;
    assert_eq!(ahead_of_the_first_frame(&late), state_in_force());
}

#[tokio::test]
async fn a_spliced_element_gets_the_state_and_its_consumer_does_not_get_it_twice() {
    let (first, late) = (Log::default(), Log::default());
    mutated(None, &first, async |mutator| {
        first.lock().unwrap().clear();
        let transform = Box::new(Recorder::transform(&late));
        mutator.insert_before("sink", transform).await.unwrap();
        until_a_frame(&late).await;
        until_a_frame(&first).await;
    })
    .await;
    assert_eq!(ahead_of_the_first_frame(&late), state_in_force());
    assert_eq!(ahead_of_the_first_frame(&first), []);
}

#[tokio::test]
async fn every_element_of_a_late_branch_gets_the_state_in_force() {
    let (transform, sink) = (Log::default(), Log::default());
    mutated(None, &Log::default(), async |mutator| {
        let branch: Vec<Box<dyn g2g_core::element::DynAsyncElement>> = vec![
            Box::new(Recorder::transform(&transform)),
            Box::new(Recorder::sink(&sink)),
        ];
        mutator.add_branch("tee", branch).await.unwrap();
        until_a_frame(&sink).await;
    })
    .await;
    assert_eq!(ahead_of_the_first_frame(&transform), state_in_force());
    assert_eq!(ahead_of_the_first_frame(&sink), state_in_force());
}

#[tokio::test]
async fn lifting_out_an_element_that_changed_the_segment_restores_it() {
    let first = Log::default();
    let middle = Recorder {
        segment_sent: Some(segment_from(0)),
        ..Recorder::transform(&Log::default())
    };
    mutated(Some(middle), &first, async |mutator| {
        first.lock().unwrap().clear();
        mutator.remove("middle").await.unwrap();
        until_a_frame(&first).await;
    })
    .await;
    assert_eq!(
        ahead_of_the_first_frame(&first),
        [Seen::Segment(segment_from(START_NS))]
    );
}

#[tokio::test]
async fn a_late_branch_of_a_dynamic_tee_gets_the_caps_and_state_in_force() {
    let (first, late) = (Log::default(), Log::default());
    let stop = Arc::new(AtomicBool::new(false));
    let mut source = TimedSource { stop: stop.clone() };
    let (handle, run) = run_source_tee_dynamic(&mut source, LINK_CAPACITY);
    handle.add_branch(Box::new(Recorder::sink(&first))).unwrap();
    let drive = async {
        until_a_frame(&first).await;
        handle.add_branch(Box::new(Recorder::sink(&late))).unwrap();
        until_a_frame(&late).await;
        stop.store(true, Ordering::SeqCst);
    };
    finished(async { tokio::join!(run, drive).0 }).await;
    let mut expected = vec![Seen::Caps(caps(STREAM_WIDTH))];
    expected.extend(state_in_force());
    assert_eq!(ahead_of_the_first_frame(&late), expected);
}
