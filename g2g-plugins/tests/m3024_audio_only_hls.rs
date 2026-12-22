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
use launch::{launch, try_launch};
use separate_audio::{package_hls, source_tracks, CONTAINERS};

#[tokio::test]
async fn an_audio_only_playlist_decodes_without_naming_the_stream() {
    let [_, audio] = source_tracks().await;
    let frames = audio.frames.len();
    for (encoding, demuxer) in CONTAINERS.into_iter().zip(["qtdemux", "tsdemux"]) {
        let dir = work_dir("m3024", &format!("{encoding:?}"));
        let playlist = package_hls(&dir, encoding, std::slice::from_ref(&audio), &[]).await;
        let source = format!("hlssrc location={playlist}");
        let named = launch(&format!("{source} ! {demuxer} stream=aac ! decodebin")).await;
        assert_eq!(named.len(), frames);
        for line in [
            format!("{source} ! decodebin"),
            format!("{source} ! {demuxer} ! decodebin"),
            format!("{source} ! {demuxer} ! aacparse ! decodebin"),
            format!("uridecodebin uri={playlist}"),
        ] {
            let decoded = try_launch(&line).await;
            assert!(
                decoded.as_ref() == Ok(&named),
                "{line}: {:?}",
                decoded.map(|buffers| buffers.len())
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
