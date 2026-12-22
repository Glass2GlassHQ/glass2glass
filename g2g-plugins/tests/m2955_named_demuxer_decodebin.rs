// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "mp4-cenc",
    feature = "dash",
    feature = "hls",
    feature = "aac-decode"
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
use launch::{file_uri, launch};
use separate_audio::{package, package_hls, source_tracks, CONTAINERS};

#[tokio::test]
async fn decodebin_follows_a_demuxer_with_a_named_stream() {
    let tracks = source_tracks().await;
    for (encoding, demuxer) in CONTAINERS.into_iter().zip(["qtdemux", "tsdemux"]) {
        let dir = work_dir("m2955", &format!("{encoding:?}"));
        let mpd = package(&dir, encoding, &tracks, &["eng"]).await;
        package_hls(&dir, encoding, &tracks, &["eng"]).await;
        let audio_playlist = file_uri(&dir.join("stream_1.m3u8"));
        for source in [
            format!("dashsrc location={mpd} content-type=audio"),
            format!("hlssrc location={audio_playlist}"),
        ] {
            let demuxed = format!("{source} ! {demuxer} stream=aac");
            let parsed = launch(&format!("{demuxed} ! aacparse ! decodebin")).await;
            assert_eq!(parsed.len(), tracks[1].frames.len());
            let decoded = launch(&format!("{demuxed} ! decodebin")).await;
            assert!(decoded == parsed, "{demuxed}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
