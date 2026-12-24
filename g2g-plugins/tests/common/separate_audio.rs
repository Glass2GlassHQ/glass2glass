// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use g2g_core::frame::FrameTiming;
use g2g_core::runtime::{LaunchFactory, Registry};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, ConfigureOutcome, G2gError,
    MultiInputElement, OutputSink, PipelinePacket, PropValue, Segment, StreamType, Tag, TagList,
};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::tsmuxn::TsMux;

use crate::cenc_fixture::{demux, fixture, Track};
use crate::dash_fixture::{cmaf_mux, dash_sink, end_inputs, feed_segments, mux};
use crate::hls_mux_fixture::{bytestream, frame, NullSink};
use crate::launch::{file_uri, launch_path, registry, try_run};

pub(crate) const CONTAINERS: [ByteStreamEncoding; 2] =
    [ByteStreamEncoding::IsoBmff, ByteStreamEncoding::MpegTs];
const VIDEO_LATENESS_NS: u64 = 200_000_000;
pub(crate) const CLOCK_SINK: &str = "firstframeclock";
// one tick of the 90 kHz clock MPEG-TS counts time in
const TOLERANCE_NS: u64 = 11_112;

#[derive(Debug, Clone, Copy)]
pub(crate) struct FirstFrame {
    pub(crate) running_ns: u64,
    pub(crate) pts_ns: u64,
    pub(crate) position_ns: Option<u64>,
}

// how long the video sink takes over each frame, none unless a test sets it
pub(crate) static VIDEO_FRAME_MS: AtomicU64 = AtomicU64::new(0);

static PRESENTED: Mutex<BTreeMap<&str, Vec<FirstFrame>>> = Mutex::new(BTreeMap::new());

// records each video or audio frame inside its segment
#[derive(Default)]
pub(crate) struct FirstFrameClock {
    kind: &'static str,
    segment: Segment,
}

impl AsyncElement for FirstFrameClock {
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
            PipelinePacket::DataFrame(frame) => {
                if self.kind == StreamType::Video.name() {
                    pace = Duration::from_millis(VIDEO_FRAME_MS.load(Ordering::Relaxed));
                }
                let pts_ns = frame.timing.pts_ns;
                if let Some(running_ns) = self.segment.to_running_time(pts_ns) {
                    let mut presented = PRESENTED.lock().unwrap();
                    presented.entry(self.kind).or_default().push(FirstFrame {
                        running_ns,
                        pts_ns,
                        position_ns: self.segment.to_stream_time(pts_ns),
                    });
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

pub(crate) async fn source_tracks() -> [Track; 2] {
    let mut tracks = demux(&fixture("av_h264_aac.mp4"), &[]).await;
    tracks.sort_by_key(|track| StreamType::of(&track.caps) != StreamType::Video);
    tracks.try_into().unwrap()
}

async fn mux_tracks(
    encoding: ByteStreamEncoding,
    tracks: &[Track],
    audio_languages: &[&str],
) -> Vec<Vec<(Vec<u8>, FrameTiming)>> {
    let mut inputs = Vec::new();
    for (input, Track { caps, frames }) in tracks.iter().enumerate() {
        let language = input
            .checked_sub(1)
            .and_then(|rendition| audio_languages.get(rendition));
        let tags: TagList = language
            .map(|language| Tag::Language((*language).into()))
            .into_iter()
            .collect();
        inputs.push(match encoding {
            ByteStreamEncoding::MpegTs => {
                mux(TsMux::new(1).with_track_tags(0, tags), caps, frames).await
            }
            _ => mux(cmaf_mux().with_track_tags(0, tags), caps, frames).await,
        });
    }
    inputs
}

const AUDIO_GROUP: &str = "audio";

// a variant for the first track, and an audio rendition for each track after it with its language
pub(crate) async fn package_hls(
    dir: &Path,
    encoding: ByteStreamEncoding,
    tracks: &[Track],
    audio_languages: &[&str],
) -> String {
    let inputs = mux_tracks(encoding, tracks, audio_languages).await;
    write_hls(dir, encoding, &inputs, audio_languages).await
}

// a variant for the first of `inputs`, muxed streams of `encoding`, and an audio rendition for each after it
pub(crate) async fn write_hls(
    dir: &Path,
    encoding: ByteStreamEncoding,
    inputs: &[Vec<(Vec<u8>, FrameTiming)>],
    audio_languages: &[&str],
) -> String {
    let master = dir.join("master.m3u8");
    let mut sink = HlsMultivariantSink::new(inputs.len());
    let mut set = |name: &str, value| sink.set_property(name, value).unwrap();
    let text = |value: &str| PropValue::Str(value.to_string());
    set(
        "multivariant-playlist-location",
        text(&launch_path(&master)),
    );
    set("target-duration", PropValue::Uint(1));
    set("playlist-length", PropValue::Uint(0));
    set("max-files", PropValue::Uint(0));
    if !audio_languages.is_empty() {
        set("sink0-audio-group", text(AUDIO_GROUP));
    }
    for (rendition, language) in audio_languages.iter().enumerate() {
        let input = rendition + 1;
        set(&format!("sink{input}-rendition"), text("audio"));
        set(&format!("sink{input}-group-id"), text(AUDIO_GROUP));
        set(&format!("sink{input}-name"), text(language));
        set(&format!("sink{input}-language"), text(language));
    }
    for (input, frames) in inputs.iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(encoding))
            .unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    for input in 0..inputs.len() {
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }
    file_uri(&master)
}

// an AdaptationSet for the video and one for each audio language
pub(crate) async fn package(
    dir: &Path,
    encoding: ByteStreamEncoding,
    tracks: &[Track],
    audio_languages: &[&str],
) -> String {
    let inputs = mux_tracks(encoding, tracks, audio_languages).await;
    write_dash(dir, encoding, &inputs).await
}

// an AdaptationSet for each of `inputs`, muxed streams of `encoding`
pub(crate) async fn write_dash(
    dir: &Path,
    encoding: ByteStreamEncoding,
    inputs: &[Vec<(Vec<u8>, FrameTiming)>],
) -> String {
    let mut sink = dash_sink(dir, inputs.len(), 1);
    feed_segments(&mut sink, encoding, inputs).await;
    end_inputs(&mut sink, inputs.len()).await;
    file_uri(&dir.join("dash.mpd"))
}

// `source_tracks` with the video VIDEO_LATENESS_NS later
pub(crate) async fn late_video_tracks() -> [Track; 2] {
    let [mut video, audio] = source_tracks().await;
    for (_, timing) in &mut video.frames {
        timing.pts_ns += VIDEO_LATENESS_NS;
        timing.dts_ns += VIDEO_LATENESS_NS;
    }
    [video, audio]
}

static ONE_RUN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// the first frame of each kind in each of its `lives`, from a `run` that never ends, given the frames of a life
pub(crate) async fn first_frames_of_lives(
    frames_per_life: &[(&'static str, usize)],
    lives: usize,
    run: impl Future<Output = ()>,
) -> BTreeMap<&'static str, Vec<FirstFrame>> {
    const RUN_BOUND: Duration = Duration::from_secs(20);
    const POLL_INTERVAL: Duration = Duration::from_millis(20);
    let _one_run = ONE_RUN.lock().await;
    PRESENTED.lock().unwrap().clear();
    let all_lived = async {
        while frames_per_life.iter().any(|(kind, frames)| {
            let presented = PRESENTED.lock().unwrap();
            presented.get(kind).map_or(0, Vec::len) <= frames * (lives - 1)
        }) {
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    };
    tokio::time::timeout(RUN_BOUND, async {
        tokio::select! {
            () = run => panic!("the run ended"),
            () = all_lived => {}
        }
    })
    .await
    .unwrap_or_else(|_| {
        let presented = PRESENTED.lock().unwrap().clone();
        panic!("{presented:?}")
    });
    let presented = PRESENTED.lock().unwrap();
    frames_per_life
        .iter()
        .map(|(kind, frames)| {
            let every_life = presented[kind].iter().step_by(*frames).take(lives);
            (*kind, every_life.copied().collect())
        })
        .collect()
}

pub(crate) fn registry_with_clock_sink() -> Registry {
    let mut registry = registry();
    registry.register_launch(LaunchFactory::new(CLOCK_SINK, Vec::new(), || {
        Box::new(FirstFrameClock::default())
    }));
    registry
}

// every frame of each kind that `line`, with {sink} for each sink, presents
pub(crate) async fn presented_frames(line: &str) -> BTreeMap<&'static str, Vec<FirstFrame>> {
    presented_by(async {
        try_run(
            &registry_with_clock_sink(),
            &line.replace("{sink}", CLOCK_SINK),
        )
        .await
        .unwrap();
    })
    .await
}

// every frame of each kind that the `FirstFrameClock` sinks of `run` present
pub(crate) async fn presented_by(
    run: impl Future<Output = ()>,
) -> BTreeMap<&'static str, Vec<FirstFrame>> {
    let _one_run = ONE_RUN.lock().await;
    PRESENTED.lock().unwrap().clear();
    run.await;
    let presented = PRESENTED.lock().unwrap();
    presented.clone()
}

// the first frame of each kind that `line`, with {sink} for each sink, presents
pub(crate) async fn first_frames(line: &str) -> BTreeMap<&'static str, FirstFrame> {
    let presented = presented_frames(line).await;
    presented
        .into_iter()
        .map(|(kind, frames)| (kind, frames[0]))
        .collect()
}

// `line` presents its first frames as far apart as `tracks` has them
pub(crate) async fn assert_runs_in_time(line: &str, tracks: &[Track; 2]) {
    assert_in_time(&first_frames(line).await, tracks);
}

pub(crate) fn assert_in_time(first: &BTreeMap<&str, FirstFrame>, tracks: &[Track; 2]) {
    let [first_video_ns, first_audio_ns] = tracks.each_ref().map(|track| {
        let times = track.frames.iter().map(|(_, timing)| timing.pts_ns);
        times.min().unwrap()
    });
    let packaged_lateness_ns = first_video_ns - first_audio_ns;
    let [video_ns, audio_ns] = ["video", "audio"].map(|kind| first[kind].running_ns);
    assert!(
        video_ns > audio_ns && (video_ns - audio_ns).abs_diff(packaged_lateness_ns) <= TOLERANCE_NS,
        "{first:?}, packaged {packaged_lateness_ns}"
    );
}

pub(crate) async fn assert_plays_in_time(uri: &str, tracks: &[Track; 2]) {
    assert_runs_in_time(&playbin_line(uri), tracks).await;
}

pub(crate) fn playbin_line(uri: &str) -> String {
    format!("playbin uri={uri} video-sink={{sink}} audio-sink={{sink}}")
}
