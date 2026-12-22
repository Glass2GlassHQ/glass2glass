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

use g2g_core::runtime::{attach_seek_controller, parse_launch};

use dash_fixture::work_dir;
use launch::registry;
use separate_audio::{assert_plays_in_time, late_video_tracks, package_hls, CONTAINERS};

#[tokio::test]
async fn playbin_plays_a_separate_audio_rendition_in_time_with_the_video() {
    let tracks = late_video_tracks().await;
    for encoding in CONTAINERS {
        let dir = work_dir("m2912", &format!("playbin-{encoding:?}"));
        let uri = package_hls(&dir, encoding, &tracks, &["en"]).await;
        assert_plays_in_time(&uri, &tracks).await;
        let mut graph = parse_launch(&registry(), &format!("playbin uri={uri}")).unwrap();
        attach_seek_controller(&mut graph).expect("both sources take the seek");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
