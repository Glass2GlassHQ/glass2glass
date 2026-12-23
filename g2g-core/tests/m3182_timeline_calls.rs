// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "runtime"))]

use core::future::{ready, Future, Ready};
use core::pin::Pin;
use std::sync::{Arc, Mutex};

use g2g_core::element::BoxFuture;
use g2g_core::runtime::{block_on, GraphNode, RunBuilder, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, ConfigureOutcome, Dim, Frame, FrameTiming, G2gError, Graph,
    Interlace, OutputSink, PipelineClock, PipelinePacket, PixelAspect, Rate, RawVideoFormat,
    Segment,
};

const LINK_CAPACITY: usize = 2;
const FRAME_NS: u64 = 1_000;
const FPS: u32 = 25;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn caps(fps: u32, colorimetry: Colorimetry) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Fixed(16),
        height: Dim::Fixed(16),
        framerate: Rate::Fixed(fps << 16),
        interlace: Interlace::Progressive,
        colorimetry,
        pixel_aspect: PixelAspect::SQUARE,
    }
}

fn negotiated() -> Caps {
    caps(FPS, Colorimetry::BT709)
}

fn frame(index: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * FRAME_NS,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(vec![0; 4], timing, index))
}

fn segment(start: u64, base: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start,
        base,
        ..Segment::new()
    })
}

struct ScriptedSource(Vec<PipelinePacket>);

impl SourceLoop for ScriptedSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(negotiated()))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for packet in core::mem::take(&mut self.0) {
                out.push(packet).await?;
            }
            Ok(0)
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Call {
    Configure(Caps),
    // the caps the element has at the call
    Finish(Caps),
    Reset,
    Process(Seen),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seen {
    Frame(u64),
    Caps,
    Segment,
    Flush,
    Gap,
    Eos,
}

fn seen(packet: &PipelinePacket) -> Seen {
    match packet {
        PipelinePacket::DataFrame(frame) => Seen::Frame(frame.timing.pts_ns / FRAME_NS),
        PipelinePacket::CapsChanged(_) => Seen::Caps,
        PipelinePacket::Segment(_) => Seen::Segment,
        PipelinePacket::Flush => Seen::Flush,
        PipelinePacket::Gap { .. } => Seen::Gap,
        PipelinePacket::Eos => Seen::Eos,
        other => panic!("the script has no {other:?}"),
    }
}

// sends each frame when the next one arrives
struct HoldsOneFrame {
    calls: Arc<Mutex<Vec<Call>>>,
    input: Option<Caps>,
    held: Option<Frame>,
}

impl HoldsOneFrame {
    fn record(&self, call: Call) {
        self.calls.lock().unwrap().push(call);
    }

    async fn send_held(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if let Some(frame) = self.held.take() {
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl AsyncElement for HoldsOneFrame {
    type ProcessFuture<'a> = BoxFuture<'a, Result<(), G2gError>>;

    fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream.clone())
    }

    fn configure_pipeline(&mut self, caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.record(Call::Configure(caps.clone()));
        self.input = Some(caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn finish_timeline<'a>(
        &'a mut self,
        out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        self.record(Call::Finish(self.input.clone().expect("configured")));
        Some(Box::pin(self.send_held(out)))
    }

    fn reset_timeline(&mut self) {
        self.record(Call::Reset);
        self.held = None;
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        self.record(Call::Process(seen(&packet)));
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.send_held(out).await?;
                    self.held = Some(frame);
                }
                PipelinePacket::Eos => self.send_held(out).await?,
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

struct RecordingSink(Arc<Mutex<Vec<Seen>>>);

impl AsyncElement for RecordingSink {
    type ProcessFuture<'a> = Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream.clone())
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        self.0.lock().unwrap().push(seen(&packet));
        ready(Ok(()))
    }
}

type Calls = Arc<Mutex<Vec<Call>>>;
type Received = Arc<Mutex<Vec<Seen>>>;

fn graph_of(
    packets: Vec<PipelinePacket>,
    wrap: impl FnOnce(HoldsOneFrame) -> GraphNode,
) -> (Graph<GraphNode>, Calls, Received) {
    let calls = Calls::default();
    let received = Received::default();
    let mut graph: Graph<GraphNode> = Graph::new();
    let source = graph.add_source(GraphNode::source(ScriptedSource(packets)));
    let transform = graph.add_transform(wrap(HoldsOneFrame {
        calls: calls.clone(),
        input: None,
        held: None,
    }));
    let sink = graph.add_sink(GraphNode::element(RecordingSink(received.clone())));
    graph.link(source, transform).unwrap();
    graph.link(transform, sink).unwrap();
    (graph, calls, received)
}

// the runner opens every stream with a `Segment`, `expected` is what follows it
fn assert_ran(calls: &Calls, received: &Received, expected: &[Call], sent: &[Seen]) {
    let opening = [
        Call::Configure(negotiated()),
        Call::Finish(negotiated()),
        Call::Reset,
        Call::Process(Seen::Segment),
    ];
    assert_eq!(
        *calls.lock().unwrap(),
        [&opening, expected].concat(),
        "calls"
    );
    assert_eq!(
        *received.lock().unwrap(),
        [&[Seen::Segment], sent].concat(),
        "sent"
    );
}

fn assert_calls(packets: Vec<PipelinePacket>, expected: &[Call], sent: &[Seen]) {
    let (graph, calls, received) = graph_of(packets, GraphNode::element);
    block_on(RunBuilder::new(graph, &ZeroClock, LINK_CAPACITY).run()).expect("runs");
    assert_ran(&calls, &received, expected, sent);
}

fn caps_change(changed: &Caps) -> (Vec<PipelinePacket>, Vec<Call>, Vec<Seen>) {
    (
        vec![
            frame(0),
            PipelinePacket::CapsChanged(changed.clone()),
            frame(1),
            PipelinePacket::Eos,
        ],
        vec![
            Call::Process(Seen::Frame(0)),
            Call::Finish(negotiated()),
            Call::Reset,
            Call::Configure(changed.clone()),
            Call::Process(Seen::Caps),
            Call::Process(Seen::Frame(1)),
            Call::Process(Seen::Eos),
        ],
        vec![Seen::Frame(0), Seen::Caps, Seen::Frame(1), Seen::Eos],
    )
}

#[test]
fn a_caps_change_finishes_under_the_old_caps() {
    for changed in [
        caps(2 * FPS, Colorimetry::BT709),
        caps(FPS, Colorimetry::BT601),
    ] {
        let (packets, expected, sent) = caps_change(&changed);
        assert_calls(packets, &expected, &sent);
    }
}

#[test]
fn repeated_caps_finish_nothing() {
    assert_calls(
        vec![
            frame(0),
            PipelinePacket::CapsChanged(negotiated()),
            frame(1),
            PipelinePacket::Eos,
        ],
        &[
            Call::Process(Seen::Frame(0)),
            Call::Configure(negotiated()),
            Call::Process(Seen::Caps),
            Call::Process(Seen::Frame(1)),
            Call::Process(Seen::Eos),
        ],
        &[Seen::Caps, Seen::Frame(0), Seen::Frame(1), Seen::Eos],
    );
}

#[test]
fn a_loop_finishes_ahead_of_its_segment() {
    assert_calls(
        vec![
            frame(0),
            segment(0, 2 * FRAME_NS),
            frame(0),
            PipelinePacket::Eos,
        ],
        &[
            Call::Process(Seen::Frame(0)),
            Call::Finish(negotiated()),
            Call::Reset,
            Call::Process(Seen::Segment),
            Call::Process(Seen::Frame(0)),
            Call::Process(Seen::Eos),
        ],
        &[Seen::Frame(0), Seen::Segment, Seen::Frame(0), Seen::Eos],
    );
}

#[test]
fn a_lowered_start_keeps_the_timeline() {
    assert_calls(
        vec![
            segment(FRAME_NS, 0),
            frame(1),
            segment(0, 0),
            frame(2),
            PipelinePacket::Eos,
        ],
        &[
            Call::Finish(negotiated()),
            Call::Reset,
            Call::Process(Seen::Segment),
            Call::Process(Seen::Frame(1)),
            Call::Process(Seen::Segment),
            Call::Process(Seen::Frame(2)),
            Call::Process(Seen::Eos),
        ],
        &[
            Seen::Segment,
            Seen::Segment,
            Seen::Frame(1),
            Seen::Frame(2),
            Seen::Eos,
        ],
    );
}

#[test]
fn a_seek_drops_the_held_frame() {
    assert_calls(
        vec![
            frame(0),
            PipelinePacket::Flush,
            segment(5 * FRAME_NS, 0),
            frame(5),
            PipelinePacket::Eos,
        ],
        &[
            Call::Process(Seen::Frame(0)),
            Call::Reset,
            Call::Process(Seen::Flush),
            Call::Finish(negotiated()),
            Call::Reset,
            Call::Process(Seen::Segment),
            Call::Process(Seen::Frame(5)),
            Call::Process(Seen::Eos),
        ],
        &[Seen::Flush, Seen::Segment, Seen::Frame(5), Seen::Eos],
    );
}

// a restarted source flushes, then repeats its caps and segment
#[test]
fn a_restart_drops_the_held_frame() {
    assert_calls(
        vec![
            frame(0),
            PipelinePacket::Flush,
            PipelinePacket::CapsChanged(negotiated()),
            segment(0, 0),
            frame(0),
            PipelinePacket::Eos,
        ],
        &[
            Call::Process(Seen::Frame(0)),
            Call::Reset,
            Call::Process(Seen::Flush),
            Call::Configure(negotiated()),
            Call::Process(Seen::Caps),
            Call::Finish(negotiated()),
            Call::Reset,
            Call::Process(Seen::Segment),
            Call::Process(Seen::Frame(0)),
            Call::Process(Seen::Eos),
        ],
        &[
            Seen::Flush,
            Seen::Caps,
            Seen::Segment,
            Seen::Frame(0),
            Seen::Eos,
        ],
    );
}

#[test]
fn a_gap_and_the_end_are_left_to_the_element() {
    let gap = PipelinePacket::Gap {
        pts_ns: FRAME_NS,
        duration_ns: FRAME_NS,
    };
    assert_calls(
        vec![frame(0), gap, frame(2), PipelinePacket::Eos],
        &[
            Call::Process(Seen::Frame(0)),
            Call::Process(Seen::Gap),
            Call::Process(Seen::Frame(2)),
            Call::Process(Seen::Eos),
        ],
        &[Seen::Gap, Seen::Frame(0), Seen::Frame(2), Seen::Eos],
    );
}

#[cfg(feature = "multi-thread")]
#[test]
fn the_threaded_runner_makes_the_same_calls() {
    use g2g_core::runtime::ThreadSpawner;

    let (packets, expected, sent) = caps_change(&caps(2 * FPS, Colorimetry::BT709));
    let (graph, calls, received) = graph_of(packets, GraphNode::element);
    block_on(RunBuilder::new(graph, &ZeroClock, LINK_CAPACITY).run_threaded(&ThreadSpawner))
        .expect("runs");
    assert_ran(&calls, &received, &expected, &sent);
}

#[cfg(feature = "dyn-slot")]
#[test]
fn the_element_in_a_slot_gets_the_calls() {
    use g2g_core::slot::ElementSlot;

    let (packets, expected, sent) = caps_change(&caps(2 * FPS, Colorimetry::BT709));
    let (graph, calls, received) = graph_of(packets, |element| {
        GraphNode::element(ElementSlot::new(Box::new(element)))
    });
    block_on(RunBuilder::new(graph, &ZeroClock, LINK_CAPACITY).run()).expect("runs");
    assert_ran(&calls, &received, &expected, &sent);
}
