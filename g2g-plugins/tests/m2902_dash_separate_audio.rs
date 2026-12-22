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
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;

use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Mutex;

use g2g_core::runtime::LaunchFactory;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, ConfigureOutcome, G2gError, OutputSink,
    PipelinePacket, Segment, StreamType,
};
use g2g_plugins::tsmuxn::TsMux;

use cenc_fixture::{demux, fixture, Track};
use dash_fixture::{cmaf_mux, dash_sink, end_inputs, feed_segments, mux, work_dir};
use launch::{file_uri, launch, registry, try_run, APPSINK_SPACER};

const CONTAINERS: [ByteStreamEncoding; 2] =
    [ByteStreamEncoding::IsoBmff, ByteStreamEncoding::MpegTs];
const VIDEO_LATENESS_NS: u64 = 200_000_000;
const CLOCK_SINK: &str = "firstframeclock";
// a decoder can count time in units of 100 ns
const TOLERANCE_NS: u64 = 1_000;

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

async fn source_tracks() -> [Track; 2] {
    let mut tracks = demux(&fixture("av_h264_aac.mp4"), &[]).await;
    tracks.sort_by_key(|track| StreamType::of(&track.caps) != StreamType::Video);
    tracks.try_into().unwrap()
}

// an AdaptationSet for the video and one for the audio
async fn package(dir: &Path, encoding: ByteStreamEncoding, tracks: &[Track; 2]) -> String {
    let mut inputs = Vec::new();
    for Track { caps, frames } in tracks {
        inputs.push(match encoding {
            ByteStreamEncoding::MpegTs => mux(TsMux::new(1), caps, frames).await,
            _ => mux(cmaf_mux(), caps, frames).await,
        });
    }
    let mut sink = dash_sink(dir, inputs.len(), 1);
    feed_segments(&mut sink, encoding, &inputs).await;
    end_inputs(&mut sink, inputs.len()).await;
    file_uri(&dir.join("dash.mpd"))
}

#[tokio::test]
async fn playbin_plays_separate_audio_in_time_with_the_video() {
    let [mut video, audio] = source_tracks().await;
    for (_, timing) in &mut video.frames {
        timing.pts_ns += VIDEO_LATENESS_NS;
        timing.dts_ns += VIDEO_LATENESS_NS;
    }
    let tracks = [video, audio];
    let [first_video_ns, first_audio_ns] = tracks.each_ref().map(|track| {
        let times = track.frames.iter().map(|(_, timing)| timing.pts_ns);
        times.min().unwrap()
    });
    let packaged_lateness_ns = first_video_ns - first_audio_ns;
    let mut registry = registry();
    registry.register_launch(LaunchFactory::new(CLOCK_SINK, Vec::new(), || {
        Box::new(FirstFrameClock::default())
    }));
    for encoding in CONTAINERS {
        let dir = work_dir("m2902", &format!("playbin-{encoding:?}"));
        let uri = package(&dir, encoding, &tracks).await;
        FIRST_RUNNING_TIMES.lock().unwrap().clear();
        let line = format!("playbin uri={uri} video-sink={CLOCK_SINK} audio-sink={CLOCK_SINK}");
        try_run(&registry, &line).await.unwrap();
        let first = FIRST_RUNNING_TIMES.lock().unwrap().clone();
        let lateness_ns = first["video"].abs_diff(first["audio"]);
        assert!(
            first["video"] > first["audio"]
                && lateness_ns.abs_diff(packaged_lateness_ns) <= TOLERANCE_NS,
            "{encoding:?}: {first:?}, packaged {packaged_lateness_ns}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn decodebin_after_dashsrc_decodes_either_container() {
    let tracks = source_tracks().await;
    let mut decoded = Vec::new();
    for encoding in CONTAINERS {
        let dir = work_dir("m2902", &format!("decodebin-{encoding:?}"));
        let uri = package(&dir, encoding, &tracks).await;
        for line in [
            format!("dashsrc location={uri} ! decodebin"),
            format!("uridecodebin uri={uri}"),
        ] {
            decoded.push(launch(&format!("{line} ! {APPSINK_SPACER}")).await);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    assert_eq!(decoded[0].len(), tracks[0].frames.len());
    assert!(decoded.iter().all(|pictures| *pictures == decoded[0]));
}

#[tokio::test]
async fn content_type_picks_the_audio_adaptation_set() {
    let tracks = source_tracks().await;
    let audio: Vec<u8> = tracks[1]
        .frames
        .iter()
        .flat_map(|(bytes, _)| bytes.clone())
        .collect();
    for (encoding, demuxer) in CONTAINERS.into_iter().zip(["qtdemux", "tsdemux"]) {
        let dir = work_dir("m2902", &format!("audio-{encoding:?}"));
        let uri = package(&dir, encoding, &tracks).await;
        let line = format!("dashsrc location={uri} content-type=audio ! {demuxer} stream=aac");
        assert!(launch(&line).await.concat() == audio, "{encoding:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
