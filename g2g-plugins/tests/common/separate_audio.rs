// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Mutex;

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

static FIRST_RUNNING_TIMES: Mutex<BTreeMap<&str, u64>> = Mutex::new(BTreeMap::new());

// records the running time of the first video or audio frame
#[derive(Default)]
struct FirstFrameClock {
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
        match packet {
            PipelinePacket::Segment(segment) => self.segment = segment,
            PipelinePacket::DataFrame(frame) => {
                if let Some(running_ns) = self.segment.to_running_time(frame.timing.pts_ns) {
                    let mut first = FIRST_RUNNING_TIMES.lock().unwrap();
                    first.entry(self.kind).or_insert(running_ns);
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
    let master = dir.join("master.m3u8");
    let inputs = mux_tracks(encoding, tracks, audio_languages).await;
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
    set("sink0-audio-group", text(AUDIO_GROUP));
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

// `playbin` presents the first frames of `uri` as far apart as `tracks` has them
pub(crate) async fn assert_plays_in_time(uri: &str, tracks: &[Track; 2]) {
    static ONE_RUN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _one_run = ONE_RUN.lock().await;
    let [first_video_ns, first_audio_ns] = tracks.each_ref().map(|track| {
        let times = track.frames.iter().map(|(_, timing)| timing.pts_ns);
        times.min().unwrap()
    });
    let packaged_lateness_ns = first_video_ns - first_audio_ns;
    let mut registry = registry();
    registry.register_launch(LaunchFactory::new(CLOCK_SINK, Vec::new(), || {
        Box::new(FirstFrameClock::default())
    }));
    FIRST_RUNNING_TIMES.lock().unwrap().clear();
    let line = format!("playbin uri={uri} video-sink={CLOCK_SINK} audio-sink={CLOCK_SINK}");
    try_run(&registry, &line).await.unwrap();
    let first = FIRST_RUNNING_TIMES.lock().unwrap().clone();
    let lateness_ns = first["video"].abs_diff(first["audio"]);
    assert!(
        first["video"] > first["audio"]
            && lateness_ns.abs_diff(packaged_lateness_ns) <= TOLERANCE_NS,
        "{uri}: {first:?}, packaged {packaged_lateness_ns}"
    );
}
