// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
mod fallback_fanout_common;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use g2g_core::runtime::{run_graph, LaunchFactory, Registry};
use g2g_core::{AudioFormat, ByteStreamEncoding, VideoCodec};
use g2g_plugins::uridecodebin::{dash_uri_fanout, hls_uri_fanout};

use dash_fixture::work_dir;
use fallback_fanout_common::{
    byte_stream, compressed_audio, compressed_video, parsed, registry_without_sinks, StubContainer,
    ZeroClock,
};
use separate_audio::{
    assert_in_time, first_frames_of_lives, late_video_tracks, package, package_hls,
    FirstFrameClock, CONTAINERS,
};

const LINK_CAPACITY: usize = 4;
// longer than a run, so the black and silent generators never take over
const NO_FALLBACK: &str = "timeout=60000000000";

fn registry() -> Registry {
    let mut registry = registry_without_sinks(StubContainer {
        fanout: dash_uri_fanout,
        bytes: byte_stream(ByteStreamEncoding::IsoBmff),
        video: compressed_video(VideoCodec::H264),
        audio: compressed_audio(AudioFormat::Aac),
    });
    registry.register_uri_fanout(hls_uri_fanout);
    for sink in ["autovideosink", "autoaudiosink"] {
        registry.register_launch(LaunchFactory::new(sink, Vec::new(), || {
            Box::new(FirstFrameClock::default())
        }));
    }
    registry
}

#[tokio::test]
async fn separate_audio_restarts_in_time_with_the_video() {
    let tracks = late_video_tracks().await;
    // the stand-in decoder gives out its pictures in decode order
    let mut first_decoded = tracks.clone();
    for track in &mut first_decoded {
        track.frames.truncate(1);
    }
    let [video_frames, audio_frames] = tracks.each_ref().map(|track| track.frames.len());
    let frames_per_life = [("video", video_frames), ("audio", audio_frames)];
    let registry = registry();
    for encoding in CONTAINERS {
        let dir = work_dir("m2954", &format!("{encoding:?}"));
        for uri in [
            package(&dir, encoding, &tracks, &["eng"]).await,
            package_hls(&dir, encoding, &tracks, &["eng"]).await,
        ] {
            let line = format!("fallbacksrc uri={uri} restart-on-eos=true {NO_FALLBACK}");
            let graph = parsed(&registry, &line);
            let lives = first_frames_of_lives(&frames_per_life, 2, async {
                run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
            })
            .await;
            for life in 0..2 {
                let first = lives
                    .iter()
                    .map(|(kind, lives)| (*kind, lives[life]))
                    .collect();
                assert_in_time(&first, &first_decoded);
            }
            for (track, (kind, frames)) in tracks.iter().zip(frames_per_life) {
                let [first, second] = lives[kind][..] else {
                    panic!("{lives:?}");
                };
                let first_life_ns = track.frames[frames - 1].1.pts_ns - track.frames[0].1.pts_ns;
                assert!(
                    second.running_ns > first.running_ns + first_life_ns,
                    "{encoding:?} {kind}: {lives:?}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn a_failed_video_restarts_the_audio_with_it() {
    let tracks = late_video_tracks().await;
    let dir = work_dir("m2954", "failed-video");
    let uri = package(&dir, ByteStreamEncoding::IsoBmff, &tracks, &["eng"]).await;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("video") && name.ends_with(".m4s") {
            std::fs::remove_file(path).unwrap();
        }
    }
    let graph = parsed(&registry(), &format!("fallbacksrc uri={uri} {NO_FALLBACK}"));
    first_frames_of_lives(&[("audio", tracks[1].frames.len())], 2, async {
        run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
    })
    .await;
    let _ = std::fs::remove_dir_all(&dir);
}
