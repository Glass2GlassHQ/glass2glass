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
#[path = "common/separate_audio.rs"]
mod separate_audio;

use dash_fixture::work_dir;
use launch::launch;
use separate_audio::{assert_plays_in_time, late_video_tracks, package, package_hls, CONTAINERS};

const LANGUAGES: [&str; 2] = ["eng", "fra"];
const SKIPPED_FRENCH_FRAMES: usize = 4;

#[tokio::test]
async fn the_audio_in_the_language_asked_for_plays() {
    let [video, english] = late_video_tracks().await;
    let mut french = english.clone();
    french.frames.drain(..SKIPPED_FRENCH_FRAMES);
    let french_bytes: Vec<u8> = french
        .frames
        .iter()
        .flat_map(|(bytes, _)| bytes.clone())
        .collect();
    let tracks = [video.clone(), english.clone(), french.clone()];
    let in_english = [video.clone(), english];
    let in_french = [video, french];
    for (encoding, demuxer) in CONTAINERS.into_iter().zip(["qtdemux", "tsdemux"]) {
        let dir = work_dir("m2913", &format!("{encoding:?}"));
        let mpd = package(&dir, encoding, &tracks, &LANGUAGES).await;
        let master = package_hls(&dir, encoding, &tracks, &LANGUAGES).await;
        for uri in [&mpd, &master] {
            assert_plays_in_time(&format!("{uri}#audio-lang=fra"), &in_french).await;
            for first in ["", "#audio-lang=deu"] {
                assert_plays_in_time(&format!("{uri}{first}"), &in_english).await;
            }
        }
        let line = format!(
            "dashsrc location={mpd} content-type=audio audio-lang=FRA ! {demuxer} stream=aac"
        );
        assert!(launch(&line).await.concat() == french_bytes, "{encoding:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
