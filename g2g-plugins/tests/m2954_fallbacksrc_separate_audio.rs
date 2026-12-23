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

use g2g_core::runtime::run_graph;
use g2g_core::ByteStreamEncoding;

use dash_fixture::work_dir;
use fallback_fanout_common::{parsed, ZeroClock};
use restarted_separate_audio::{
    assert_second_life_follows_the_first, registry, LINK_CAPACITY, NO_FALLBACK,
};
use separate_audio::{first_frames_of_lives, late_video_tracks, package, package_hls, CONTAINERS};

#[tokio::test]
async fn separate_audio_restarts_in_time_with_the_video() {
    let tracks = late_video_tracks().await;
    for encoding in CONTAINERS {
        let dir = work_dir("m2954", &format!("{encoding:?}"));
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
