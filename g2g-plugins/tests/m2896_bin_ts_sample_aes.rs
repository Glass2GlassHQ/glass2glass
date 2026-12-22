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

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/hls_ts_fixture.rs"]
mod hls_ts_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use std::path::Path;

use g2g_plugins::discover::discover;
use g2g_plugins::textencoding::hex_encode;

use dash_fixture::work_dir;
use hls_ts_fixture::{changing_segments, clear_segments, serve_playlist, ts_bytes};
use launch::{launch, registry, try_launch, try_launch_sinks};
use sample_aes_fixture::{IV, KEY};

// decodebin builds the element after it once to read its caps, which uses up an appsink's channel registration
const APPSINK_SPACER: &str = "identity";

fn launch_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn file_uri(path: &Path) -> String {
    format!("file:///{}", launch_path(path).trim_start_matches('/'))
}

fn keys() -> String {
    format!(
        "decryption-key={} decryption-iv={}",
        hex_encode(&KEY),
        hex_encode(&IV)
    )
}

#[tokio::test]
async fn the_bins_play_an_encrypted_ts_file_with_its_key() {
    const LINES: [&str; 6] = [
        "filesrc location={path} ! decodebin {keys}",
        "filesrc location={path} ! tsdemux ! decodebin {keys}",
        "filesrc location={path} ! decodebin name=d {keys} d.video_0",
        "uridecodebin uri={uri} {keys}",
        "uridecodebin name=d uri={uri} {keys} d.video_0",
        "filesrc location={path} ! parsebin {keys}",
    ];
    let dir = work_dir("m2896", "file");
    let clear = dir.join("clear.ts");
    std::fs::write(&clear, ts_bytes(None).await).unwrap();
    let encrypted = dir.join("encrypted.ts");
    std::fs::write(&encrypted, ts_bytes(Some((KEY, IV))).await).unwrap();
    let on = |line: &str, file: &Path, keys: &str| {
        let line = line
            .replace("{path}", &launch_path(file))
            .replace("{uri}", &file_uri(file))
            .replace("{keys}", keys);
        format!("{line} ! {APPSINK_SPACER}")
    };
    for line in LINES {
        let played = launch(&on(line, &clear, "")).await;
        assert!(!played.is_empty(), "{line}");
        assert!(
            launch(&on(line, &encrypted, &keys())).await == played,
            "{line}"
        );
        let key_without_iv = format!("decryption-key={}", hex_encode(&KEY));
        for refused in ["", &key_without_iv] {
            let line = on(line, &encrypted, refused);
            assert!(try_launch(&line).await.is_err(), "{line}");
        }
    }
    let playbin = format!(
        "playbin uri={} video-sink=fakesink audio-sink=fakesink",
        file_uri(&encrypted)
    );
    assert!(try_launch_sinks(&playbin).await.is_err());
    try_launch_sinks(&format!("{playbin} {}", keys()))
        .await
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_bins_play_a_playlist_whose_keys_change() {
    let segments = changing_segments().await;
    let clear = serve_playlist(clear_segments(segments.len()).await);
    let mut unnamed_key = segments.clone();
    unnamed_key[1].tags = String::new();
    let unnamed_key = serve_playlist(unnamed_key);
    let encrypted = serve_playlist(segments);
    for line in [
        "hlssrc location={origin}/index.m3u8 ! decodebin",
        "hlssrc location={origin}/index.m3u8 ! parsebin",
        "hlssrc location={origin}/master.m3u8 ! decodebin name=d d.video_0",
        "uridecodebin uri={origin}/index.m3u8",
        "uridecodebin name=d uri={origin}/master.m3u8 d.video_0",
    ] {
        let on = |origin: &str| format!("{} ! {APPSINK_SPACER}", line.replace("{origin}", origin));
        let played = launch(&on(&clear)).await;
        assert!(!played.is_empty(), "{line}");
        assert!(launch(&on(&encrypted)).await == played, "{line}");
        assert!(try_launch(&on(&unnamed_key)).await.is_err(), "{line}");
    }
    let playbin = |origin: &str| {
        format!("playbin uri={origin}/master.m3u8 video-sink=fakesink audio-sink=fakesink")
    };
    try_launch_sinks(&playbin(&encrypted)).await.unwrap();
    assert!(try_launch_sinks(&playbin(&unnamed_key)).await.is_err());
}

#[tokio::test]
async fn discover_lists_the_streams_of_an_encrypted_ts_file() {
    let dir = work_dir("m2896", "discover");
    let file = dir.join("file.ts");
    let mut found = Vec::new();
    for encryption in [None, Some((KEY, IV))] {
        std::fs::write(&file, ts_bytes(encryption).await).unwrap();
        let discovered = discover(&registry(), &launch_path(&file)).await.unwrap();
        let streams: Vec<String> = discovered
            .streams
            .iter()
            .map(|stream| format!("{} {}", stream.id, stream.caps.to_gst_string()))
            .collect();
        assert_eq!(streams.len(), 2);
        found.push(streams);
    }
    assert_eq!(found[0], found[1]);
    let _ = std::fs::remove_dir_all(&dir);
}
