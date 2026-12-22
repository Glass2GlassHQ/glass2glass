// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Mutex;
use std::time::Duration;

use g2g_core::frame::FrameTiming;
use g2g_core::runtime::LaunchFactory;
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
const CLOCK_SINK: &str = "firstframeclock";
// one tick of the 90 kHz clock MPEG-TS counts time in
const TOLERANCE_NS: u64 = 11_112;

#[derive(Debug, Clone, Copy)]
pub(crate) struct FirstFrame {
    pub(crate) running_ns: u64,
    pub(crate) pts_ns: u64,
}

static FIRST_FRAMES: Mutex<BTreeMap<&str, Vec<FirstFrame>>> = Mutex::new(BTreeMap::new());

// records the first video or audio frame inside its segment, and again each time that frame comes back
#[derive(Default)]
pub(crate) struct FirstFrameClock {
    kind: &'static str,
    segment: Segment,
    first_pts_ns: Option<u64>,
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
        match packet {
            PipelinePacket::Segment(segment) => self.segment = segment,
            PipelinePacket::DataFrame(frame) => {
                let pts_ns = frame.timing.pts_ns;
                if let Some(running_ns) = self.segment.to_running_time(pts_ns) {
                    if *self.first_pts_ns.get_or_insert(pts_ns) == pts_ns {
                        let mut first = FIRST_FRAMES.lock().unwrap();
                        first
                            .entry(self.kind)
                            .or_default()
                            .push(FirstFrame { running_ns, pts_ns });
                    }
                }
            }
            _ => {}
        }
        Box::pin(async { Ok(()) })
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
    let mut sink = dash_sink(dir, inputs.len(), 1);
    feed_segments(&mut sink, encoding, &inputs).await;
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

// the first frame of each kind in each of its lives, from a `run` that never ends, once `kinds` have had `lives`
pub(crate) async fn first_frames_of_lives(
    kinds: &[&str],
    lives: usize,
    run: impl Future<Output = ()>,
) -> BTreeMap<&'static str, Vec<FirstFrame>> {
    const RUN_BOUND: Duration = Duration::from_secs(20);
    const POLL_INTERVAL: Duration = Duration::from_millis(20);
    let _one_run = ONE_RUN.lock().await;
    FIRST_FRAMES.lock().unwrap().clear();
    let all_lived = async {
        while kinds.iter().any(|kind| {
            let first = FIRST_FRAMES.lock().unwrap();
            first.get(kind).map_or(0, Vec::len) < lives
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
        let first = FIRST_FRAMES.lock().unwrap().clone();
        panic!("{first:?}")
    });
    FIRST_FRAMES.lock().unwrap().clone()
}

// the first frame of each kind that `line`, with {sink} for each sink, presents
pub(crate) async fn first_frames(line: &str) -> BTreeMap<&'static str, FirstFrame> {
    let _one_run = ONE_RUN.lock().await;
    let mut registry = registry();
    registry.register_launch(LaunchFactory::new(CLOCK_SINK, Vec::new(), || {
        Box::new(FirstFrameClock::default())
    }));
    FIRST_FRAMES.lock().unwrap().clear();
    try_run(&registry, &line.replace("{sink}", CLOCK_SINK))
        .await
        .unwrap();
    let first = FIRST_FRAMES.lock().unwrap();
    first
        .iter()
        .map(|(kind, lives)| (*kind, lives[0]))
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
