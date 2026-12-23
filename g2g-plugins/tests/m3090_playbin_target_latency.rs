// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "mp4-cenc",
    feature = "dash",
    feature = "hls",
    feature = "aac-decode",
    any(
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "windows", feature = "mf-decode")
    )
))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/dash_live_server.rs"]
mod dash_live_server;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use std::cell::RefCell;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::time::Duration;

use cenc_fixture::Track;
use dash_fixture::work_dir;
use dash_live_server::{now_unix, xs_datetime};
use g2g_core::runtime::{parse_launch, run_graph, LaunchFactory};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, ConfigureOutcome, G2gError,
    MonotonicClock, OutputSink, PipelinePacket, Segment, StreamType,
};
use launch::registry;
use separate_audio::{package, source_tracks};

const SECONDS: u64 = 12;
// puts the first segment played 0.2 s further back than the target, up to 1 s when the source starts late
const PRESENTATION_AGE_SECS: f64 = 6.2;
const PLAYED: Duration = Duration::from_secs(4);
const SERVICE_DESCRIPTION: &str = r#"<ServiceDescription id="0"><Latency target="4000"/><PlaybackRate min="0.8" max="1.25"/></ServiceDescription>"#;
const SEGMENT_SINK: &str = "segmentrecorder";
const LINK_CAPACITY: usize = 4;

thread_local! {
    // `cargo test` runs each test on a thread of its own, and `run_graph` keeps the sinks on it
    static RECEIVED: RefCell<Vec<(StreamType, Segment)>> = const { RefCell::new(Vec::new()) };
}

struct SegmentRecorder {
    kind: StreamType,
    segment: Segment,
}

impl AsyncElement for SegmentRecorder {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.kind = StreamType::of(absolute_caps);
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        match packet {
            PipelinePacket::Segment(segment) => self.segment = segment,
            PipelinePacket::DataFrame(_) => {
                RECEIVED.with_borrow_mut(|received| received.push((self.kind, self.segment)));
            }
            _ => {}
        }
        Box::pin(async { Ok(()) })
    }
}

fn repeated(track: &Track) -> Track {
    let period_ns = 1_000_000_000;
    let second: Vec<_> = track
        .frames
        .iter()
        .filter(|(_, timing)| timing.pts_ns < period_ns)
        .collect();
    let frames = (0..SECONDS)
        .flat_map(|repeat| {
            second.iter().map(move |(bytes, timing)| {
                let mut timing = *timing;
                timing.pts_ns += repeat * period_ns;
                timing.dts_ns += repeat * period_ns;
                (bytes.clone(), timing)
            })
        })
        .collect();
    Track {
        caps: track.caps.clone(),
        frames,
    }
}

async fn serve_live(dir: &Path, tracks: &[Track], service_description: &str) -> String {
    package(dir, ByteStreamEncoding::IsoBmff, tracks, &["eng"]).await;
    let mpd = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
    let started_at = "{started_at}";
    let live = mpd
        .replacen(
            r#"type="static""#,
            &format!(r#"type="dynamic" availabilityStartTime="{started_at}" suggestedPresentationDelay="PT4S" minimumUpdatePeriod="PT60S""#),
            1,
        )
        .replacen("<Period", &format!("{service_description}<Period"), 1);
    assert!(live.contains(started_at) && live.contains(service_description));
    let dir = dir.to_path_buf();
    let origin = http_routes::serve(move |path| match path {
        // `dashsrc` picks its first segment by this start time, so a slow test start does not change it
        "/dash.mpd" => {
            let availability_start = xs_datetime(now_unix() - PRESENTATION_AGE_SECS);
            Some(live.replace(started_at, &availability_start).into_bytes())
        }
        path => std::fs::read(dir.join(path.trim_start_matches('/'))).ok(),
    });
    format!("{origin}/dash.mpd")
}

struct Rates {
    // the rate each video frame is shown at
    video: Vec<f64>,
    // the rate the samples of each audio buffer were stretched by
    audio: Vec<f64>,
}

async fn play(line: &str) -> Rates {
    let mut registry = registry();
    registry.register_launch(LaunchFactory::new(SEGMENT_SINK, Vec::new(), || {
        Box::new(SegmentRecorder {
            kind: StreamType::Unknown,
            segment: Segment::new(),
        })
    }));
    let line = line.replace("{sink}", SEGMENT_SINK);
    let graph = parse_launch(&registry, &line).unwrap_or_else(|error| panic!("{line}: {error}"));
    let run = run_graph(graph, &MonotonicClock, LINK_CAPACITY);
    if let Ok(ended) = tokio::time::timeout(PLAYED, run).await {
        panic!("{line}: {ended:?}");
    }
    let received = RECEIVED.take();
    let segments = |kind| received.iter().filter(move |frame| frame.0 == kind);
    let audio = segments(StreamType::Audio);
    assert!(audio.clone().all(|(_, segment)| segment.rate == 1.0));
    Rates {
        video: segments(StreamType::Video)
            .map(|frame| frame.1.rate)
            .collect(),
        audio: audio.map(|frame| frame.1.applied_rate).collect(),
    }
}

fn catches_up(rates: &[f64]) -> bool {
    rates.iter().any(|&rate| rate > 1.0)
}

fn stays_at_one(rates: &[f64]) -> bool {
    !rates.is_empty() && rates.iter().all(|&rate| rate == 1.0)
}

// plays a live MPD of the sound and the pictures, whose URI replaces {uri} in `line`
async fn play_live(name: &str, service_description: &str, line: &str) -> Rates {
    let tracks = source_tracks().await.map(|track| repeated(&track));
    play_tracks(name, &tracks, service_description, line).await
}

async fn play_tracks(name: &str, tracks: &[Track], service_description: &str, line: &str) -> Rates {
    let dir = work_dir("m3090", name);
    let uri = serve_live(&dir, tracks, service_description).await;
    let played = play(&line.replace("{uri}", &uri)).await;
    let _ = std::fs::remove_dir_all(&dir);
    played
}

const PLAYBIN: &str = "playbin uri={uri} video-sink={sink} audio-sink={sink}";

#[tokio::test]
async fn playbin_plays_a_late_live_mpd_faster_and_stretches_its_sound() {
    let played = play_live("playbin", SERVICE_DESCRIPTION, PLAYBIN).await;
    assert!(catches_up(&played.video), "{:?}", played.video);
    assert!(catches_up(&played.audio), "{:?}", played.audio);
}

#[tokio::test]
async fn playbin_keeps_the_rate_without_a_target_latency() {
    let played = play_live("playbin-no-target", "", PLAYBIN).await;
    assert!(stays_at_one(&played.video) && stays_at_one(&played.audio));
}

#[tokio::test]
async fn uridecodebin_keeps_the_rate_unless_asked() {
    let line = "uridecodebin name=d uri={uri} d. ! {sink} d. ! {sink}";
    let played = play_live("uridecodebin", SERVICE_DESCRIPTION, line).await;
    assert!(stays_at_one(&played.video) && stays_at_one(&played.audio));
}

#[tokio::test]
async fn uridecodebin_keeps_the_target_latency_when_asked() {
    let line = "uridecodebin name=d uri={uri} keep-target-latency=true d. ! {sink} d. ! {sink}";
    let played = play_live("uridecodebin-asked", "", line).await;
    assert!(catches_up(&played.video), "{:?}", played.video);
    assert!(catches_up(&played.audio), "{:?}", played.audio);
}

#[tokio::test]
async fn uridecodebin_keeps_the_target_latency_of_a_sound_only_mpd() {
    let line = "uridecodebin uri={uri} keep-target-latency=true ! {sink}";
    let [_, audio] = source_tracks().await;
    let played = play_tracks("audio", &[repeated(&audio)], "", line).await;
    assert!(catches_up(&played.audio), "{:?}", played.audio);
}

#[test]
fn a_file_has_no_target_latency_to_keep() {
    let uri = launch::file_uri(Path::new(&launch::fixture("av_h264_aac.mp4")));
    for line in [
        format!("uridecodebin uri={uri} keep-target-latency=true ! fakesink"),
        format!("uridecodebin name=d uri={uri} keep-target-latency=true d. ! fakesink"),
    ] {
        let Err(error) = parse_launch(&registry(), &line) else {
            panic!("{line} parsed");
        };
        assert!(error.to_string().contains("keep-target-latency"), "{error}");
    }
}
