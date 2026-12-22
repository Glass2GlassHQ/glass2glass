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
use launch::{launch, APPSINK_SPACER};
use separate_audio::{assert_plays_in_time, late_video_tracks, package, source_tracks, CONTAINERS};

#[tokio::test]
async fn playbin_plays_separate_audio_in_time_with_the_video() {
    let tracks = late_video_tracks().await;
    for encoding in CONTAINERS {
        let dir = work_dir("m2902", &format!("playbin-{encoding:?}"));
        let uri = package(&dir, encoding, &tracks, &["eng"]).await;
        assert_plays_in_time(&uri, &tracks).await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn decodebin_after_dashsrc_decodes_either_container() {
    let tracks = source_tracks().await;
    let mut decoded = Vec::new();
    for encoding in CONTAINERS {
        let dir = work_dir("m2902", &format!("decodebin-{encoding:?}"));
        let uri = package(&dir, encoding, &tracks, &["eng"]).await;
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
        let uri = package(&dir, encoding, &tracks, &["eng"]).await;
        let line = format!("dashsrc location={uri} content-type=audio ! {demuxer} stream=aac");
        assert!(launch(&line).await.concat() == audio, "{encoding:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
