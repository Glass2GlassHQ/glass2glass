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

use g2g_core::runtime::{parse_launch, ParseError};
use g2g_core::{ByteStreamEncoding, StreamType};

use dash_fixture::work_dir;
use launch::try_run;
use separate_audio::{
    first_frames_of_lives, package, package_hls, playbin_line, presented_frames,
    registry_with_clock_sink, source_tracks, CLOCK_SINK, CONTAINERS,
};

const MASTER_PLAYLIST: &str = "master.m3u8";
const MEDIA_PLAYLIST: &str = "stream_0.m3u8";
// longer than a run, so the black and silent generators never take over
const NO_FALLBACK: &str = "timeout=60000000000";

#[tokio::test]
async fn one_stream_of_a_local_playlist_or_mpd_plays_in_every_uri_element() {
    for track in source_tracks().await {
        let kind = StreamType::of(&track.caps).name();
        for encoding in CONTAINERS {
            let dir = work_dir("m3196", &format!("{encoding:?} {kind}"));
            let tracks = std::slice::from_ref(&track);
            let mpd = package(&dir, encoding, tracks, &[]).await;
            let master = package_hls(&dir, encoding, tracks, &[]).await;
            let media = master.replace(MASTER_PLAYLIST, MEDIA_PLAYLIST);
            for uri in [mpd, master, media].map(|uri| uri.replace(' ', "%20")) {
                for line in [
                    playbin_line(&uri),
                    format!("uridecodebin uri={uri} ! {{sink}}"),
                    format!("uriplaylistbin uris={uri} ! {{sink}}"),
                    format!("fallbacksrc uri={uri} fallback-uri={uri} {NO_FALLBACK} ! {{sink}}"),
                ] {
                    let presented = presented_frames(&line).await;
                    let kinds: Vec<_> = presented.into_keys().collect();
                    assert_eq!(kinds, [kind], "{line}");
                }
                let line = format!("fallbacksrc uri={uri} {NO_FALLBACK} ! {CLOCK_SINK}");
                // panics when the run ends or presents no frame of this kind
                first_frames_of_lives(&[(kind, track.frames.len())], 1, async {
                    try_run(&registry_with_clock_sink(), &line).await.unwrap();
                })
                .await;
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[tokio::test]
async fn an_audio_playlist_has_nothing_for_a_video_profile() {
    let [_, audio] = source_tracks().await;
    let dir = work_dir("m3196", "transcode");
    let tracks = std::slice::from_ref(&audio);
    let master = package_hls(&dir, ByteStreamEncoding::MpegTs, tracks, &[]).await;
    let media = master.replace(MASTER_PLAYLIST, MEDIA_PLAYLIST);
    let line =
        format!("uritranscodebin source-uri={media} dest-uri={media}.jpg profile=image/jpeg");
    let parsed = parse_launch(&registry_with_clock_sink(), &line).map(|_| ());
    assert!(
        matches!(parsed, Err(ParseError::EncodebinInput(_))),
        "{line}: {parsed:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
