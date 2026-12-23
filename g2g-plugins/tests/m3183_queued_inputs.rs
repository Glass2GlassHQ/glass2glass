// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::collections::VecDeque;
use std::future::{ready, Ready};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use collect_sink::CollectSink;
use g2g_core::element::BoxFuture;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{run_graph, GraphNodeRef, SourceLoop};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, ConfigureOutcome, G2gError, Graph,
    MultiInputElement, OutputSink, PipelineClock, PropValue,
};
use g2g_plugins::audiointerleave::AudioInterleave;
use g2g_plugins::audiomixer::AudioMixer;
use g2g_plugins::clock::WallClock;
use g2g_plugins::interleave::Interleave;
use g2g_plugins::livesync::LiveSync;

// one sample lasts a millisecond
const RATE: u32 = 1_000;
const MS: u64 = 1_000_000;
const BUFFER_MS: u64 = 20;
const BUFFERS: u64 = 500;
const LIMIT_MS: u64 = 1_000;
const LINK_CAPACITY: usize = 4;
// the link, the buffer its source waits to push, and the one that went over the limit
const BUFFERS_PAST_THE_LIMIT: u64 = LINK_CAPACITY as u64 + 2;
const IDLE_TURNS: usize = 50;
const HANG: Duration = Duration::from_secs(20);

fn pcm(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

// a buffer of ones
fn buffer(pts_ms: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: pts_ms * MS,
        duration_ns: BUFFER_MS * MS,
        ..FrameTiming::default()
    };
    let bytes = 1i16.to_le_bytes().repeat(BUFFER_MS as usize);
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn buffers(start_ms: u64, count: u64) -> impl Iterator<Item = Step> {
    (0..count).map(move |index| Step::Push(buffer(start_ms + index * BUFFER_MS)))
}

// the packets a source has handed over
type Pushed = Arc<AtomicU64>;

enum Step {
    Push(PipelinePacket),
    WaitFor(Pushed, u64),
    // once the other source waits, keeps the most packets it was ahead of this one
    NoteLead(Pushed, Arc<AtomicU64>),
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

async fn until_idle(pushed: &Pushed) {
    let mut last = pushed.load(Ordering::SeqCst);
    let mut idle_turns = 0;
    while idle_turns < IDLE_TURNS {
        turn().await;
        let now = pushed.load(Ordering::SeqCst);
        idle_turns = if now == last { idle_turns + 1 } else { 0 };
        last = now;
    }
}

struct Input {
    caps: Caps,
    steps: Vec<Step>,
    pushed: Pushed,
}

impl Input {
    fn new(steps: impl IntoIterator<Item = Step>) -> Self {
        Self {
            caps: pcm(1, RATE),
            steps: steps.into_iter().collect(),
            pushed: Pushed::default(),
        }
    }
}

impl SourceLoop for Input {
    type RunFuture<'a> = BoxFuture<'a, Result<u64, G2gError>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(self.caps.clone()))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for step in std::mem::take(&mut self.steps) {
                match step {
                    Step::Push(packet) => {
                        out.push(packet).await?;
                        self.pushed.fetch_add(1, Ordering::SeqCst);
                    }
                    Step::WaitFor(other, count) => {
                        while other.load(Ordering::SeqCst) < count {
                            turn().await;
                        }
                    }
                    Step::NoteLead(other, most) => {
                        until_idle(&other).await;
                        let own = self.pushed.load(Ordering::SeqCst);
                        let lead = other.load(Ordering::SeqCst).saturating_sub(own);
                        most.fetch_max(lead, Ordering::SeqCst);
                    }
                }
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(self.pushed.load(Ordering::SeqCst))
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Joins {
    Mixer,
    Interleave,
    AudioInterleave,
}

const ALL: [Joins; 3] = [Joins::Mixer, Joins::Interleave, Joins::AudioInterleave];

impl Joins {
    fn element(self, inputs: usize) -> GraphNodeRef<'static> {
        match self {
            Self::Mixer => GraphNodeRef::muxer(AudioMixer::new(inputs, pcm(1, RATE))),
            Self::Interleave => GraphNodeRef::muxer(Interleave::new(inputs).with_rate(RATE)),
            Self::AudioInterleave => {
                let mut element = AudioInterleave::new(inputs);
                let rate = PropValue::Uint(RATE.into());
                element.set_property("rate", rate).unwrap();
                GraphNodeRef::muxer(element)
            }
        }
    }

    // per millisecond of output, how many inputs play
    fn playing(self, inputs: usize, sink: &CollectSink) -> Vec<i32> {
        let channels = if self == Self::Mixer { 1 } else { inputs };
        let samples: Vec<i32> = sink
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
                _ => None,
            })
            .flat_map(|bytes| bytes.as_chunks::<2>().0)
            .map(|&sample| i16::from_le_bytes(sample).into())
            .collect();
        samples
            .chunks(channels)
            .map(|frame| frame.iter().sum())
            .collect()
    }
}

async fn finished<Clock: PipelineClock>(name: &str, graph: Graph<GraphNodeRef<'_>>, clock: &Clock) {
    tokio::time::timeout(HANG, run_graph(graph, clock, LINK_CAPACITY))
        .await
        .unwrap_or_else(|_| panic!("{name} stopped"))
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
}

struct ZeroClock;

impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

async fn joined<const INPUTS: usize>(joins: Joins, inputs: [Input; INPUTS]) -> Vec<i32> {
    let mut sink = CollectSink::default();
    let mut graph = Graph::new();
    let element = graph.add_muxer(joins.element(INPUTS), INPUTS as u8);
    let output = graph.add_sink(GraphNodeRef::element_ref(&mut sink));
    for (pad, input) in inputs.into_iter().enumerate() {
        let source = graph.add_source(GraphNodeRef::source(input));
        graph.link(source, element.input(pad as u8)).unwrap();
    }
    graph.link(element.output(), output).unwrap();
    finished(&format!("{joins:?}"), graph, &ZeroClock).await;
    joins.playing(INPUTS, &sink)
}

// a pair of sources, one as fast as it can and one that waits for it, and the most buffers the first was ahead
fn fast_and_slow() -> ([Input; 2], Arc<AtomicU64>) {
    let fast = Input::new(buffers(0, BUFFERS));
    let most_ahead = Arc::new(AtomicU64::new(0));
    let slow = Input::new(buffers(0, BUFFERS).flat_map(|push| {
        let note = Step::NoteLead(fast.pushed.clone(), most_ahead.clone());
        [note, push]
    }));
    ([fast, slow], most_ahead)
}

fn assert_waited(joins: Joins, most_ahead: &AtomicU64) {
    let ahead_ms = most_ahead.load(Ordering::SeqCst) * BUFFER_MS;
    let bound_ms = LIMIT_MS + BUFFERS_PAST_THE_LIMIT * BUFFER_MS;
    assert!(
        (LIMIT_MS..=bound_ms).contains(&ahead_ms),
        "{joins:?} is {ahead_ms} ms ahead"
    );
}

#[tokio::test]
async fn an_input_that_runs_ahead_waits_for_the_slow_one() {
    for joins in ALL {
        let (inputs, most_ahead) = fast_and_slow();
        let playing = joined(joins, inputs).await;
        assert_waited(joins, &most_ahead);
        assert_eq!(playing, vec![2; (BUFFERS * BUFFER_MS) as usize]);
    }
}

#[tokio::test]
async fn an_input_that_ended_does_not_count() {
    const SHORT: u64 = 5;
    for joins in ALL {
        let ([fast, slow], most_ahead) = fast_and_slow();
        let playing = joined(joins, [Input::new(buffers(0, SHORT)), fast, slow]).await;
        assert_waited(joins, &most_ahead);
        let mut expected = vec![3; (SHORT * BUFFER_MS) as usize];
        expected.resize((BUFFERS * BUFFER_MS) as usize, 2);
        assert_eq!(playing, expected, "{joins:?}");
    }
}

#[tokio::test]
async fn an_input_that_sent_nothing_yet_counts_from_where_the_output_starts() {
    const START_MS: u64 = 5_000;
    // more than the link takes, less than the limit
    const PUSHED_BEFORE_THE_LATE_INPUT_STARTS: u64 = 30;
    // the output of `audiointerleave` starts at 0
    for joins in [Joins::Mixer, Joins::Interleave] {
        let early = Input::new(buffers(START_MS, BUFFERS));
        let wait = Step::WaitFor(early.pushed.clone(), PUSHED_BEFORE_THE_LATE_INPUT_STARTS);
        let late = Input::new([wait].into_iter().chain(buffers(START_MS, BUFFERS)));
        let playing = joined(joins, [early, late]).await;
        assert_eq!(playing, vec![2; (BUFFERS * BUFFER_MS) as usize]);
    }
}

#[tokio::test]
async fn a_seek_back_does_not_pause_the_mixer_input_that_flushes_last() {
    const BEFORE_MS: u64 = 100_000;
    const LEFT_OVER: u64 = 10;
    const AFTER: u64 = 100;
    let last = Input::new(
        buffers(BEFORE_MS, LEFT_OVER)
            .chain([Step::Push(PipelinePacket::Flush)])
            .chain(buffers(0, AFTER)),
    );
    let last_plays_on = LEFT_OVER + 1 + AFTER / 2;
    let first = Input::new(
        buffers(BEFORE_MS, 1)
            .chain([Step::Push(PipelinePacket::Flush)])
            .chain(buffers(0, AFTER / 2))
            .chain([Step::WaitFor(last.pushed.clone(), last_plays_on)])
            .chain(buffers(AFTER / 2 * BUFFER_MS, AFTER / 2)),
    );
    let playing = joined(Joins::Mixer, [last, first]).await;
    assert!(playing.ends_with(&[2; BUFFER_MS as usize]));
}

#[tokio::test]
async fn a_gap_lets_the_other_input_of_a_mixer_play_on() {
    const GAP_BUFFERS: u64 = 400;
    let playing_on = Input::new(buffers(0, BUFFERS));
    let gap = PipelinePacket::Gap {
        pts_ns: 0,
        duration_ns: GAP_BUFFERS * BUFFER_MS * MS,
    };
    let quiet = Input::new(
        [
            Step::Push(gap),
            Step::WaitFor(playing_on.pushed.clone(), GAP_BUFFERS),
        ]
        .into_iter()
        .chain(buffers(GAP_BUFFERS * BUFFER_MS, BUFFERS - GAP_BUFFERS)),
    );
    let playing = joined(Joins::Mixer, [playing_on, quiet]).await;
    let mut expected = vec![1; (GAP_BUFFERS * BUFFER_MS) as usize];
    expected.resize((BUFFERS * BUFFER_MS) as usize, 2);
    assert_eq!(playing, expected);
}

// sends each buffer once `HELD` more have come, as a filter that looks ahead does
#[derive(Debug, Default)]
struct LooksAhead {
    held: VecDeque<PipelinePacket>,
}

const HELD: usize = 200;

impl AsyncElement for LooksAhead {
    type ProcessFuture<'a> = BoxFuture<'a, Result<(), G2gError>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let kept = match packet {
                PipelinePacket::DataFrame(_) => {
                    self.held.push_back(packet);
                    HELD
                }
                PipelinePacket::Eos => 0,
                other => return out.push(other).await.map(|_| ()),
            };
            while self.held.len() > kept {
                let packet = self.held.pop_front().expect("longer than `kept`");
                out.push(packet).await?;
            }
            Ok(())
        })
    }
}

#[tokio::test]
async fn branches_of_one_source_further_apart_than_the_limit_play() {
    for joins in ALL {
        let mut sink = CollectSink::default();
        let mut graph = Graph::new();
        let source = graph.add_source(GraphNodeRef::source(Input::new(buffers(0, BUFFERS))));
        let tee = graph.add_tee(2);
        let looks_ahead = graph.add_transform(GraphNodeRef::element(LooksAhead::default()));
        let element = graph.add_muxer(joins.element(2), 2);
        let output = graph.add_sink(GraphNodeRef::element_ref(&mut sink));
        graph.link(source, tee.input()).unwrap();
        graph.link(tee.out(0), element.input(0)).unwrap();
        graph.link(tee.out(1), looks_ahead).unwrap();
        graph.link(looks_ahead, element.input(1)).unwrap();
        graph.link(element.output(), output).unwrap();
        finished(&format!("{joins:?}"), graph, &ZeroClock).await;
        assert_eq!(
            joins.playing(2, &sink),
            vec![2; (BUFFERS * BUFFER_MS) as usize]
        );
    }
}

fn sent(sink: &CollectSink) -> u64 {
    let is_buffer = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
    sink.packets.iter().filter(is_buffer).count() as u64
}

// `livesync sync=true` on a source that always has the next buffer ready
#[tokio::test]
async fn livesync_holds_one_buffer_and_keeps_the_input_s_pace() {
    const COUNT: u64 = 100;
    // ticks as long as a buffer, longer than one, and late
    for tick_ms in [BUFFER_MS, 3 * BUFFER_MS, BUFFER_MS + 7] {
        let mut livesync = LiveSync::new().with_sync(true);
        livesync.configure_pipeline(0, &pcm(1, RATE)).unwrap();
        let mut sink = CollectSink::default();
        let mut read = 0;
        let mut now_ms = 1;
        loop {
            while read < COUNT && livesync.may_read_input(0) {
                let packet = buffer(read * BUFFER_MS);
                livesync
                    .handle(0, packet, now_ms * MS, &mut sink)
                    .await
                    .unwrap();
                read += 1;
            }
            assert!(read - sent(&sink) <= 1, "{} held", read - sent(&sink));
            let due = COUNT.min((now_ms - 1) / BUFFER_MS + 1);
            assert_eq!(sent(&sink), due, "at {now_ms} ms, ticks of {tick_ms} ms");
            if due == COUNT {
                break;
            }
            now_ms += tick_ms;
            livesync
                .handle(0, PipelinePacket::Tick, now_ms * MS, &mut sink)
                .await
                .unwrap();
        }
        assert_eq!(livesync.get_property("duplicate"), Some(PropValue::Uint(0)));
    }
}

#[tokio::test]
async fn livesync_reads_its_paused_input_again_after_a_tick() {
    const COUNT: u64 = 20;
    let mut sink = CollectSink::default();
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNodeRef::source(Input::new(buffers(0, COUNT))));
    let livesync = graph.add_muxer(GraphNodeRef::muxer(LiveSync::new().with_sync(true)), 1);
    let output = graph.add_sink(GraphNodeRef::element_ref(&mut sink));
    graph.link(source, livesync.input(0)).unwrap();
    graph.link(livesync.output(), output).unwrap();
    let started = std::time::Instant::now();
    finished("livesync", graph, &WallClock::new()).await;
    assert!(started.elapsed() >= Duration::from_millis((COUNT - 1) * BUFFER_MS));
    assert!(sent(&sink) >= COUNT);
}
