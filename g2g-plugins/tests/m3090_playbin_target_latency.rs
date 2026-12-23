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

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Mutex;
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
// puts the first segment played most of a second further back than the target
const PRESENTATION_AGE_SECS: f64 = 6.45;
const PLAYED: Duration = Duration::from_secs(4);
const SERVICE_DESCRIPTION: &str = r#"<ServiceDescription id="0"><Latency target="4000"/><PlaybackRate min="0.8" max="1.25"/></ServiceDescription>"#;
const SEGMENT_SINK: &str = "segmentrecorder";
const LINK_CAPACITY: usize = 4;

// the segment of each frame a sink received, with the kind of its stream
static RECEIVED: Mutex<Vec<(StreamType, Segment)>> = Mutex::new(Vec::new());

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
                RECEIVED.lock().unwrap().push((self.kind, self.segment));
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
    let availability_start = xs_datetime(now_unix() - PRESENTATION_AGE_SECS);
    let mpd = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
    let live = mpd
        .replacen(
            r#"type="static""#,
            &format!(r#"type="dynamic" availabilityStartTime="{availability_start}" suggestedPresentationDelay="PT4S" minimumUpdatePeriod="PT60S""#),
            1,
        )
        .replacen("<Period", &format!("{service_description}<Period"), 1);
    assert_ne!(live, mpd);
    let dir = dir.to_path_buf();
    let origin = http_routes::serve(move |path| match path {
        "/dash.mpd" => Some(live.clone().into_bytes()),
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
    RECEIVED.lock().unwrap().clear();
    let line = line.replace("{sink}", SEGMENT_SINK);
    let graph = parse_launch(&registry, &line).unwrap_or_else(|error| panic!("{line}: {error}"));
    let run = run_graph(graph, &MonotonicClock, LINK_CAPACITY);
    if let Ok(ended) = tokio::time::timeout(PLAYED, run).await {
        panic!("{line}: {ended:?}");
    }
    let received = RECEIVED.lock().unwrap();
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

#[tokio::test]
async fn the_bins_play_a_late_live_mpd_faster_and_stretch_its_sound() {
    let tracks = source_tracks().await.map(|track| repeated(&track));
    let dir = work_dir("m3090", "audio-and-video");
    let sound_dir = work_dir("m3090", "audio");
    let live = |description| serve_live(&dir, &tracks, description);

    let sinks = "video-sink={sink} audio-sink={sink}";
    let uri = live(SERVICE_DESCRIPTION).await;
    let played = play(&format!("playbin uri={uri} {sinks}")).await;
    assert!(catches_up(&played.video), "{:?}", played.video);
    assert!(catches_up(&played.audio), "{:?}", played.audio);

    let uri = live("").await;
    let played = play(&format!("playbin uri={uri} {sinks}")).await;
    assert!(stays_at_one(&played.video) && stays_at_one(&played.audio));

    let branches = "d. ! {sink} d. ! {sink}";
    let uri = live(SERVICE_DESCRIPTION).await;
    let played = play(&format!("uridecodebin name=d uri={uri} {branches}")).await;
    assert!(stays_at_one(&played.video) && stays_at_one(&played.audio));

    let uri = live("").await;
    let bin = format!("uridecodebin name=d uri={uri} keep-target-latency=true");
    let played = play(&format!("{bin} {branches}")).await;
    assert!(catches_up(&played.video), "{:?}", played.video);
    assert!(catches_up(&played.audio), "{:?}", played.audio);

    let uri = serve_live(&sound_dir, &tracks[1..], "").await;
    let played = play(&format!(
        "uridecodebin uri={uri} keep-target-latency=true ! {{sink}}"
    ))
    .await;
    assert!(catches_up(&played.audio), "{:?}", played.audio);

    for dir in [dir, sound_dir] {
        let _ = std::fs::remove_dir_all(&dir);
    }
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
