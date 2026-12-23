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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::time::Duration;

use g2g_core::fanout::MultiInputElement;
use g2g_core::runtime::{block_on, run_graph, GraphNode, SourceLoop};
use g2g_core::{
    ByteStreamEncoding, Caps, ConfigureOutcome, Frame, FrameTiming, G2gError, Graph, OutputSink,
    PipelineClock, PipelinePacket,
};

const PAUSED: usize = 0;
const OTHER: usize = 1;
const FRAMES: u64 = 50;
const LINK_CAPACITY: usize = 2;
// the frames in the link and the one its source waits to push
const FRAMES_AHEAD_OF_THE_ELEMENT: u64 = LINK_CAPACITY as u64 + 1;
const SETTLED: Duration = Duration::from_millis(50);
const TIME_LIMIT: Duration = Duration::from_secs(20);

const CAPS: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::MpegTs,
};

struct ZeroClock;

impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// lets the other arms of the cooperative runner run, and gives the threaded ones time
async fn settle() {
    let start = std::time::Instant::now();
    core::future::poll_fn(|context| {
        if start.elapsed() >= SETTLED {
            return Poll::Ready(());
        }
        std::thread::sleep(Duration::from_micros(200));
        context.waker().wake_by_ref();
        Poll::Pending
    })
    .await;
}

#[derive(Clone, Default)]
struct Counts {
    // frames the source of the paused input has handed over
    pushed: Arc<AtomicU64>,
    pushed_while_paused: Arc<AtomicU64>,
    received: Arc<AtomicU64>,
}

struct PausedSource(Counts);

impl SourceLoop for PausedSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(CAPS))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for sequence in 0..FRAMES {
                let timing = FrameTiming {
                    pts_ns: sequence,
                    ..FrameTiming::default()
                };
                let frame = Frame::from_system_bytes(vec![0], timing, sequence);
                out.push(PipelinePacket::DataFrame(frame)).await?;
                self.0.pushed.fetch_add(1, Ordering::SeqCst);
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(FRAMES)
        })
    }
}

#[derive(Clone, Copy)]
enum Other {
    // ends once the paused source has stopped
    SendsNothing,
    // ends once the element has a frame of either input
    SendsOneFrame,
}

struct OtherSource(Counts, Other);

impl SourceLoop for OtherSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(CAPS))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            match self.1 {
                Other::SendsNothing => {
                    settle().await;
                    let pushed = self.0.pushed.load(Ordering::SeqCst);
                    self.0.pushed_while_paused.store(pushed, Ordering::SeqCst);
                }
                Other::SendsOneFrame => {
                    let frame = Frame::from_system_bytes(vec![0], FrameTiming::default(), 0);
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                    while self.0.received.load(Ordering::SeqCst) == 0 {
                        settle().await;
                    }
                }
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(0)
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Pauses {
    UntilTheOtherInputEnds,
    EveryInput,
}

struct PausingMux {
    counts: Counts,
    pts_ordered: bool,
    pauses: Pauses,
    other_ended: bool,
}

impl MultiInputElement for PausingMux {
    type ProcessFuture<'a> = core::future::Ready<Result<(), G2gError>>;

    fn input_count(&self) -> usize {
        2
    }

    fn input_pts_ordered(&self) -> bool {
        self.pts_ordered
    }

    fn may_read_input(&self, input: usize) -> bool {
        match self.pauses {
            Pauses::UntilTheOtherInputEnds => input == OTHER || self.other_ended,
            Pauses::EveryInput => false,
        }
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(
        &mut self,
        _input: usize,
        _caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(CAPS)
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        match packet {
            PipelinePacket::DataFrame(_) => {
                self.counts.received.fetch_add(1, Ordering::SeqCst);
            }
            PipelinePacket::Eos if input == OTHER => self.other_ended = true,
            _ => {}
        }
        core::future::ready(Ok(()))
    }
}

fn graph(
    counts: &Counts,
    pts_ordered: bool,
    terminal: bool,
    pauses: Pauses,
    other: Other,
) -> Graph<GraphNode> {
    let mux = GraphNode::muxer(PausingMux {
        counts: counts.clone(),
        pts_ordered,
        pauses,
        other_ended: false,
    });
    let mut graph = Graph::new();
    let paused = graph.add_source(GraphNode::source(PausedSource(counts.clone())));
    let other = graph.add_source(GraphNode::source(OtherSource(counts.clone(), other)));
    let inputs = if terminal {
        let mux = graph.add_fanin_sink(mux, 2);
        [PAUSED, OTHER].map(|pad| mux.input(pad as u8))
    } else {
        let mux = graph.add_muxer(mux, 2);
        let sink = graph.add_sink(GraphNode::element(CountSink::default()));
        graph.link(mux.output(), sink).unwrap();
        [PAUSED, OTHER].map(|pad| mux.input(pad as u8))
    };
    graph.link(paused, inputs[PAUSED]).unwrap();
    graph.link(other, inputs[OTHER]).unwrap();
    graph
}

// a run that stops fails instead of blocking the test
fn within_time_limit(run: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    let running = std::thread::spawn(move || {
        run();
        done.send(()).unwrap();
    });
    if finished.recv_timeout(TIME_LIMIT) == Err(RecvTimeoutError::Timeout) {
        panic!("the run stopped");
    }
    running.join().unwrap();
}

#[test]
fn a_paused_input_makes_its_source_wait_and_is_read_again_later() {
    for (pts_ordered, terminal) in [(false, false), (true, false), (false, true)] {
        let counts = Counts::default();
        let run_counts = counts.clone();
        within_time_limit(move || {
            let pauses = Pauses::UntilTheOtherInputEnds;
            let graph = graph(
                &run_counts,
                pts_ordered,
                terminal,
                pauses,
                Other::SendsNothing,
            );
            block_on(run_graph(graph, &ZeroClock, LINK_CAPACITY)).unwrap();
        });
        // the merge by timestamp takes one frame of every input
        let limit = FRAMES_AHEAD_OF_THE_ELEMENT + u64::from(pts_ordered);
        let ahead = counts.pushed_while_paused.load(Ordering::SeqCst);
        assert!(ahead > 0 && ahead <= limit, "{ahead} of {FRAMES} frames");
        assert_eq!(counts.received.load(Ordering::SeqCst), FRAMES);
    }
}

#[cfg(feature = "multi-thread")]
#[test]
fn a_paused_input_makes_its_source_wait_in_the_threaded_runner() {
    use g2g_core::runtime::{run_graph_threaded, ThreadSpawner};
    for pts_ordered in [false, true] {
        let counts = Counts::default();
        let run_counts = counts.clone();
        within_time_limit(move || {
            let pauses = Pauses::UntilTheOtherInputEnds;
            let graph = graph(&run_counts, pts_ordered, false, pauses, Other::SendsNothing);
            let run = run_graph_threaded(graph, &ZeroClock, LINK_CAPACITY, &ThreadSpawner);
            block_on(run).unwrap();
        });
        let limit = FRAMES_AHEAD_OF_THE_ELEMENT + u64::from(pts_ordered);
        let ahead = counts.pushed_while_paused.load(Ordering::SeqCst);
        assert!(ahead > 0 && ahead <= limit, "{ahead} of {FRAMES} frames");
        assert_eq!(counts.received.load(Ordering::SeqCst), FRAMES);
    }
}

#[test]
fn an_element_that_pauses_every_input_is_read_when_no_tick_can_change_that() {
    let counts = Counts::default();
    let run_counts = counts.clone();
    within_time_limit(move || {
        let graph = graph(
            &run_counts,
            false,
            false,
            Pauses::EveryInput,
            Other::SendsNothing,
        );
        block_on(run_graph(graph, &ZeroClock, LINK_CAPACITY)).unwrap();
    });
    assert_eq!(counts.received.load(Ordering::SeqCst), FRAMES);
}

#[test]
fn a_merge_by_timestamp_takes_the_frame_it_waits_for_from_a_paused_input() {
    let counts = Counts::default();
    let run_counts = counts.clone();
    within_time_limit(move || {
        let pauses = Pauses::UntilTheOtherInputEnds;
        let graph = graph(&run_counts, true, false, pauses, Other::SendsOneFrame);
        block_on(run_graph(graph, &ZeroClock, LINK_CAPACITY)).unwrap();
    });
    assert_eq!(counts.received.load(Ordering::SeqCst), FRAMES + 1);
}
