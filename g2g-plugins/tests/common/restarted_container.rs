// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use g2g_core::runtime::{run_graph, ElementFactory, LaunchFactory, Registry};
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, ConfigureOutcome,
    G2gError, OutputSink, PipelinePacket, Segment, StreamType, VideoCodec,
};
use g2g_plugins::aiff::AiffParse;
use g2g_plugins::au::AuParse;
use g2g_plugins::avidemux::AviDemux;
use g2g_plugins::tsdemux::TsDemux;
use g2g_plugins::uridecodebin::{mkv_uri_fanout, mp4_uri_fanout, ts_uri_fanout};
use g2g_plugins::wavparse::WavParse;
use g2g_plugins::y4m::Y4mDec;

use crate::fallback_fanout_common::{
    byte_stream, compressed_audio, compressed_video, parsed, registry_without_sinks, StubContainer,
    ZeroClock,
};

const LINK_CAPACITY: usize = 4;
// longer than a run, so the black and silent generators never take over
const NO_FALLBACK: &str = "timeout=60000000000";
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const RUN_BOUND: Duration = Duration::from_secs(20);
const POLL_INTERVAL: Duration = Duration::from_millis(20);
// no frame for this long and the one life of a run is over
const LIFE_OVER: Duration = Duration::from_millis(400);
// one tick of the 90 kHz clock MPEG-TS counts time in
const TOLERANCE_NS: u64 = 11_112;

// the running time of each frame of a kind, `None` outside its segment
type Presented = BTreeMap<&'static str, Vec<Option<u64>>>;

static PRESENTED: Mutex<Presented> = Mutex::new(BTreeMap::new());

// how long the video sink takes over each frame, none unless a test sets it
pub(crate) static VIDEO_FRAME_MS: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct RunningTimeSink {
    kind: &'static str,
    segment: Segment,
}

impl AsyncElement for RunningTimeSink {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.kind = StreamType::of(absolute_caps).name();
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        let mut pace = Duration::ZERO;
        match packet {
            PipelinePacket::Segment(segment) => self.segment = segment,
            PipelinePacket::Flush => panic!("a restart flushes the {} sink", self.kind),
            PipelinePacket::DataFrame(frame) => {
                let running_ns = self.segment.to_running_time(frame.timing.pts_ns);
                let mut presented = PRESENTED.lock().unwrap();
                presented.entry(self.kind).or_default().push(running_ns);
                if self.kind == StreamType::Video.name() {
                    pace = Duration::from_millis(VIDEO_FRAME_MS.load(Ordering::Relaxed));
                }
            }
            _ => {}
        }
        Box::pin(async move {
            if !pace.is_zero() {
                tokio::time::sleep(pace).await;
            }
            Ok(())
        })
    }
}

fn registry() -> Registry {
    let mut registry = registry_without_sinks(StubContainer {
        fanout: mp4_uri_fanout,
        bytes: byte_stream(ByteStreamEncoding::IsoBmff),
        video: compressed_video(VideoCodec::H264),
        audio: compressed_audio(AudioFormat::Aac),
    });
    registry.register_uri_fanout(mkv_uri_fanout);
    registry.register_uri_fanout(ts_uri_fanout);
    registry.register(ElementFactory::of::<TsDemux>("tsdemux", |_| {
        Box::new(TsDemux::new())
    }));
    registry.register(ElementFactory::of::<AviDemux>("avidemux", |_| {
        Box::new(AviDemux::new())
    }));
    registry.register(ElementFactory::of::<WavParse>("wavparse", |_| {
        Box::new(WavParse::new())
    }));
    registry.register(ElementFactory::of::<AiffParse>("aiffparse", |_| {
        Box::new(AiffParse::new())
    }));
    registry.register(ElementFactory::of::<AuParse>("auparse", |_| {
        Box::new(AuParse::new())
    }));
    registry.register(ElementFactory::of::<Y4mDec>("y4mdec", |_| {
        Box::new(Y4mDec::new())
    }));
    for sink in ["autovideosink", "autoaudiosink"] {
        registry.register_launch(LaunchFactory::new(sink, Vec::new(), || {
            Box::new(RunningTimeSink::default())
        }));
    }
    registry
}

fn presented_frames() -> BTreeMap<&'static str, usize> {
    let presented = PRESENTED.lock().unwrap();
    presented
        .iter()
        .map(|(kind, frames)| (*kind, frames.len()))
        .collect()
}

async fn presented_at_least(frames: &BTreeMap<&'static str, usize>) {
    let presents = |kind: &str| presented_frames().get(kind).copied().unwrap_or(0);
    while frames.iter().any(|(kind, count)| presents(kind) < *count) {
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

async fn presented_nothing_more() {
    let mut before = None;
    while before.as_ref() != Some(&presented_frames()) {
        before = Some(presented_frames());
        tokio::time::sleep(LIFE_OVER).await;
    }
}

// what `line` has presented once `done` resolves
async fn present(line: &str, done: impl Future<Output = ()>) -> Presented {
    PRESENTED.lock().unwrap().clear();
    let graph = parsed(&registry(), line);
    tokio::select! {
        stats = run_graph(graph, &ZeroClock, LINK_CAPACITY) => panic!("the run ended: {stats:?}"),
        run = tokio::time::timeout(RUN_BOUND, done) => {
            assert!(run.is_ok(), "{line}: {:?}", presented_frames());
        }
    }
    PRESENTED.lock().unwrap().clone()
}

pub(crate) async fn assert_plays_on(file: &str, kinds: &[&'static str], rest_of_line: &str) {
    static ONE_RUN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _one_run = ONE_RUN.lock().await;
    let line = |restart: &str| {
        format!("fallbacksrc uri=file://{FIXTURES}/{file} {NO_FALLBACK} {restart} {rest_of_line}")
    };
    let first_of_each = kinds.iter().map(|kind| (*kind, 1)).collect();
    let once = present(&line(""), async {
        presented_at_least(&first_of_each).await;
        presented_nothing_more().await;
    })
    .await;
    let two_lives = once
        .iter()
        .map(|(kind, frames)| (*kind, 2 * frames.len()))
        .collect();
    let twice = present(&line("restart-on-eos=true"), presented_at_least(&two_lives)).await;
    let mut offsets = Vec::new();
    for (kind, once) in once {
        let frames = once.len();
        let (first, rest) = twice[kind].split_at(frames);
        let second = &rest[..frames];
        let last_ns = first.iter().flatten().max().unwrap();
        // tsdemux moves the start of its segment back when an earlier stream comes second
        for (first_ns, second_ns) in first.iter().zip(second).skip(frames / 2) {
            assert_eq!(first_ns.is_some(), second_ns.is_some(), "{file} {kind}");
            if let (Some(first_ns), Some(second_ns)) = (first_ns, second_ns) {
                offsets.push(second_ns.saturating_sub(*first_ns));
            }
        }
        let next_ns = second.iter().flatten().min().unwrap();
        assert!(
            next_ns > last_ns,
            "{file} {kind}: {next_ns} after {last_ns}"
        );
    }
    let (least, most) = (offsets.iter().min().unwrap(), offsets.iter().max().unwrap());
    assert!(
        most - least <= TOLERANCE_NS,
        "{file}: restarted {least} to {most} later"
    );
}
