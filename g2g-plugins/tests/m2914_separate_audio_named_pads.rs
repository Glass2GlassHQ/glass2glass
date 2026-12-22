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

use g2g_core::ByteStreamEncoding;

use dash_fixture::work_dir;
use launch::{launch, try_launch_sinks, APPSINK_SPACER};
use separate_audio::{assert_runs_in_time, late_video_tracks, package, package_hls, CONTAINERS};

#[tokio::test]
async fn named_pads_reach_the_separate_audio() {
    let tracks = late_video_tracks().await;
    for encoding in CONTAINERS {
        let dir = work_dir("m2914", &format!("{encoding:?}"));
        for uri in [
            package(&dir, encoding, &tracks, &["eng"]).await,
            package_hls(&dir, encoding, &tracks, &["eng"]).await,
        ] {
            for branches in [
                "d.video_0 ! {sink} d.audio_0 ! {sink}",
                "d.audio_0 ! {sink} d.video_0 ! {sink}",
            ] {
                let line = format!("uridecodebin uri={uri} name=d {branches}");
                assert_runs_in_time(&line, &tracks).await;
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn a_source_no_branch_reads_is_left_out() {
    let tracks = late_video_tracks().await;
    let dir = work_dir("m2914", "audio-only");
    let uri = package(&dir, ByteStreamEncoding::IsoBmff, &tracks, &["eng"]).await;
    let expected = launch(&format!(
        "dashsrc location={uri} content-type=audio ! decodebin ! {APPSINK_SPACER}"
    ))
    .await;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("video") && name.ends_with(".m4s") {
            std::fs::remove_file(path).unwrap();
        }
    }
    let line = |branches| format!("uridecodebin uri={uri} name=d {branches}");
    let audio = try_launch_sinks(&line("d.audio_0 ! {sink}")).await.unwrap();
    assert!(!expected.is_empty() && audio[0] == expected);
    try_launch_sinks(&line("d.video_0 ! {sink}"))
        .await
        .expect_err("the video's segments are gone");
    let _ = std::fs::remove_dir_all(&dir);
}
