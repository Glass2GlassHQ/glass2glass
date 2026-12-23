// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/text_overlay.rs"]
mod text_overlay;

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use collect_sink::CollectSink;
use g2g_core::runtime::{run_graph, GraphNodeRef};
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, Frame, FrameTiming, G2gError, Graph, MultiOutputSink,
    MultiOutputSource, PipelinePacket,
};
use g2g_plugins::audiomixer::AudioMixer;
use text_overlay::ZeroClock;

// one sample lasts a millisecond
const RATE: u32 = 1_000;
const MS: u64 = 1_000_000;
const BUFFER_MS: u64 = 20;
const BUFFERS: u64 = 500;
const TRACKS: usize = 2;
const LIMIT_MS: u64 = 1_000;
const LINK_CAPACITY: usize = 4;
// the link, the buffer its source waits to push, and the one that went over the limit
const BUFFERS_PAST_THE_LIMIT: u64 = LINK_CAPACITY as u64 + 2;
const IDLE_TURNS: usize = 50;
const HANG: Duration = Duration::from_secs(10);

const PCM: Caps = Caps::Audio {
    format: AudioFormat::PcmS16Le,
    channels: 1,
    sample_rate: RATE,
    channel_layout: ChannelLayout::UNSPECIFIED,
};

fn ones(index: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * BUFFER_MS * MS,
        duration_ns: BUFFER_MS * MS,
        ..FrameTiming::default()
    };
    let bytes = 1i16.to_le_bytes().repeat(BUFFER_MS as usize);
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

// the buffers of its first track a source has handed over
type Pushed = Arc<AtomicU64>;

struct TwoTracks {
    // this track comes `lead_ms` before the other one of the same time
    leading: usize,
    lead_ms: u64,
    pushed: Pushed,
    // waits for that source before each buffer, and keeps how far it got ahead
    other: Option<(Pushed, Pushed)>,
}

async fn until_idle(pushed: &Pushed) -> u64 {
    let mut last = pushed.load(Ordering::SeqCst);
    let mut idle_turns = 0;
    while idle_turns < IDLE_TURNS {
        tokio::task::yield_now().await;
        let now = pushed.load(Ordering::SeqCst);
        idle_turns = if now == last { idle_turns + 1 } else { 0 };
        last = now;
    }
    last
}

impl MultiOutputSource for TwoTracks {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;

    fn output_count(&self) -> usize {
        TRACKS
    }

    fn output_caps(&self, _output: usize) -> Result<Caps, G2gError> {
        Ok(PCM)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let lead = self.lead_ms / BUFFER_MS;
            for index in 0..BUFFERS + lead {
                if let Some((other, most_ahead)) = &self.other {
                    let ahead = until_idle(other).await.saturating_sub(index);
                    most_ahead.fetch_max(ahead, Ordering::SeqCst);
                }
                if index < BUFFERS {
                    out.push_to(self.leading, ones(index)).await?;
                    self.pushed.fetch_add(1, Ordering::SeqCst);
                }
                if index >= lead {
                    out.push_to(1 - self.leading, ones(index - lead)).await?;
                }
            }
            for track in 0..TRACKS {
                out.push_to(track, PipelinePacket::Eos).await?;
            }
            Ok(0)
        })
    }
}

// a mixer per track, each with an input from every source
fn mixers<'a>(
    sources: [TwoTracks; 2],
    sinks: impl IntoIterator<Item = GraphNodeRef<'a>>,
) -> Graph<GraphNodeRef<'a>> {
    let mut graph = Graph::new();
    let sources = sources
        .map(|source| graph.add_fanout_src(GraphNodeRef::fanout_source(source), TRACKS as u8));
    for (track, sink) in sinks.into_iter().enumerate() {
        let mixer = GraphNodeRef::muxer(AudioMixer::new(sources.len(), PCM));
        let mixer = graph.add_muxer(mixer, sources.len() as u8);
        for (input, source) in sources.iter().enumerate() {
            graph
                .link(source.output(track as u8), mixer.input(input as u8))
                .unwrap();
        }
        let output = graph.add_sink(sink);
        graph.link(mixer.output(), output).unwrap();
    }
    graph
}

// track by track, how many samples of both sources each mixer put out
async fn mixed(sources: [TwoTracks; 2]) -> Vec<usize> {
    let mut sinks: Vec<CollectSink> = (0..TRACKS).map(|_| CollectSink::default()).collect();
    let graph = mixers(
        sources,
        sinks.iter_mut().map(|sink| GraphNodeRef::element_ref(sink)),
    );
    tokio::time::timeout(HANG, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the mixers stopped")
        .unwrap();
    let both = 2i16.to_le_bytes();
    let samples_of_both = |sink: &CollectSink| -> usize {
        let packets = sink.packets.iter();
        let bytes = packets.filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        });
        bytes
            .flat_map(|bytes| bytes.as_chunks::<2>().0)
            .filter(|&sample| *sample == both)
            .count()
    };
    sinks.iter().map(samples_of_both).collect()
}

// in each of them another track is ahead
fn crossed(lead_ms: u64) -> [TwoTracks; 2] {
    [0, 1].map(|leading| TwoTracks {
        leading,
        lead_ms,
        pushed: Pushed::default(),
        other: None,
    })
}

#[tokio::test]
async fn two_mixers_that_wait_for_each_other_s_source_play() {
    for lead_ms in [0, 500, 1_500, 5_000] {
        let every_sample = (BUFFERS * BUFFER_MS) as usize;
        assert_eq!(
            mixed(crossed(lead_ms)).await,
            [every_sample; TRACKS],
            "{lead_ms} ms"
        );
    }
}

#[cfg(feature = "multi-thread")]
#[tokio::test]
async fn two_mixers_on_threads_of_their_own_play() {
    use g2g_core::runtime::{run_graph_threaded, ThreadSpawner};
    use g2g_plugins::fakesink::FakeSink;
    const RUNS: usize = 20;
    for _ in 0..RUNS {
        let sinks = (0..TRACKS).map(|_| GraphNodeRef::element(FakeSink::new()));
        let graph = mixers(crossed(3_000), sinks);
        let run = run_graph_threaded(graph, &ZeroClock, LINK_CAPACITY, &ThreadSpawner);
        tokio::time::timeout(HANG, run)
            .await
            .expect("the mixers stopped")
            .unwrap();
    }
}

#[tokio::test]
async fn two_mixers_still_pause_the_source_that_is_ahead_in_both() {
    let most_ahead = Pushed::default();
    let fast = TwoTracks {
        leading: 0,
        lead_ms: 0,
        pushed: Pushed::default(),
        other: None,
    };
    let slow = TwoTracks {
        leading: 0,
        lead_ms: 0,
        pushed: Pushed::default(),
        other: Some((fast.pushed.clone(), most_ahead.clone())),
    };
    mixed([fast, slow]).await;
    let ahead_ms = most_ahead.load(Ordering::SeqCst) * BUFFER_MS;
    let bound_ms = LIMIT_MS + BUFFERS_PAST_THE_LIMIT * BUFFER_MS;
    assert!(
        (LIMIT_MS..=bound_ms).contains(&ahead_ms),
        "{ahead_ms} ms ahead"
    );
}
