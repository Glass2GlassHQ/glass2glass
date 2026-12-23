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
#[path = "common/restarted_separate_audio.rs"]
mod restarted_separate_audio;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use std::path::Path;
use std::sync::atomic::Ordering;

use cenc_fixture::Track;
use dash_fixture::work_dir;
use launch::file_uri;
use restarted_separate_audio::{assert_second_life_follows_the_first, two_lives};
use separate_audio::{late_video_tracks, package, package_hls, CONTAINERS, VIDEO_FRAME_MS};

const SLOW_SINK_FRAME_MS: u64 = 30;
// `RestartFanoutSrc` pauses for one second before a restart, and this many pictures take the slow sink longer than that
const VIDEO_REPEATS: u64 = 12;
// one tick of the 90 kHz clock MPEG-TS counts time in
const TS_TICK_NS: u64 = 11_112;

// the video goes on for longer than the audio
async fn long_video_tracks() -> [Track; 2] {
    let [mut video, audio] = late_video_tracks().await;
    let first_dts_ns = video.frames[0].1.dts_ns;
    let last = &video.frames[video.frames.len() - 1].1;
    let length_ns = last.dts_ns + last.duration_ns - first_dts_ns;
    let once = core::mem::take(&mut video.frames);
    for repeat in 0..VIDEO_REPEATS {
        video
            .frames
            .extend(once.iter().cloned().map(|(bytes, mut timing)| {
                timing.pts_ns += repeat * length_ns;
                timing.dts_ns += repeat * length_ns;
                (bytes, timing)
            }));
    }
    [video, audio]
}

// fMP4 video with an MPEG-TS audio rendition
async fn package_mixed_hls(dir: &Path, tracks: &[Track; 2]) -> String {
    let mut masters = Vec::new();
    for encoding in CONTAINERS {
        let dir = dir.join(format!("{encoding:?}"));
        std::fs::create_dir_all(&dir).unwrap();
        package_hls(&dir, encoding, tracks, &["eng"]).await;
        masters.push(dir.join("master.m3u8"));
    }
    let rendition = |master: &Path| {
        let playlist = std::fs::read_to_string(master).unwrap();
        let mut lines = playlist.lines().map(String::from);
        let line = lines.find(|line| line.starts_with("#EXT-X-MEDIA:"));
        (playlist, line.expect("the master has a rendition"))
    };
    let [video_master, audio_master] = &masters[..] else {
        panic!("one master for each container");
    };
    let (playlist, own_audio) = rendition(video_master);
    let (_, ts_audio) = rendition(audio_master);
    let audio_dir = file_uri(audio_master.parent().unwrap());
    let ts_audio = ts_audio.replace("URI=\"", &format!("URI=\"{audio_dir}/"));
    std::fs::write(video_master, playlist.replace(&own_audio, &ts_audio)).unwrap();
    file_uri(video_master)
}

#[tokio::test]
async fn separate_audio_waits_for_the_pictures_a_slow_sink_has_not_taken() {
    VIDEO_FRAME_MS.store(SLOW_SINK_FRAME_MS, Ordering::Relaxed);
    let tracks = long_video_tracks().await;
    for encoding in CONTAINERS {
        let dir = work_dir("m3144", &format!("{encoding:?}"));
        for uri in [
            package(&dir, encoding, &tracks, &["eng"]).await,
            package_hls(&dir, encoding, &tracks, &["eng"]).await,
        ] {
            assert_second_life_follows_the_first(&uri, &tracks).await;
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn separate_audio_in_another_container_restarts_with_the_video() {
    VIDEO_FRAME_MS.store(SLOW_SINK_FRAME_MS, Ordering::Relaxed);
    let tracks = long_video_tracks().await;
    let dir = work_dir("m3144", "mixed");
    let uri = package_mixed_hls(&dir, &tracks).await;
    let lives = two_lives(&uri, &tracks).await;
    // MPEG-TS timestamps have a delay the fMP4 ones lack, so only the lives are compared
    let [first, second] = [0, 1].map(|life| {
        lives["video"][life]
            .running_ns
            .abs_diff(lives["audio"][life].running_ns)
    });
    assert!(first.abs_diff(second) <= TS_TICK_NS, "{lives:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
