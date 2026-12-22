// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;
#[path = "common/launch.rs"]
mod launch;

use std::path::{Path, PathBuf};

use g2g_core::{AsyncElement, PropValue};
use g2g_plugins::textencoding::hex_decode;

use dash_fixture::work_dir;
use drm_fixture::{cmaf_track, hls_sink, package_hls, KEY, KID};
use launch::{launch, try_launch};

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const KEY_FILE: &str = "k.key";
// Shaka Packager's identity key without --hls_key_uri: base64 of the key id
const KEY_ID_DATA_URI: &str = "data:text/plain;base64,ECEyQ1RldoeYqbrL3O3+Dw==";
const WIDEVINE_KEY_FORMAT: &str = "urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed";
const MASTER: &str =
    "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=100000,CODECS=\"avc1.64000a\"\nindex.m3u8\n";

// av_h264_aac.mp4's video as an HLS stream with its key file, beside a master playlist
async fn package(dir: &Path, scheme: &str) {
    let mut sink = hls_sink(dir);
    if scheme != "none" {
        sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
            .unwrap();
    }
    package_hls(&mut sink, &cmaf_track(scheme).await)
        .await
        .unwrap();
    std::fs::write(dir.join(KEY_FILE), hex_decode(KEY).unwrap()).unwrap();
    std::fs::write(dir.join("master.m3u8"), MASTER).unwrap();
}

fn serve(dir: PathBuf) -> String {
    http_routes::serve(move |path| std::fs::read(dir.join(path.trim_start_matches('/'))).ok())
}

fn edit_playlist(dir: &Path, edit: impl Fn(&str) -> String) {
    let path = dir.join("index.m3u8");
    let playlist = std::fs::read_to_string(&path).unwrap();
    let edited = edit(&playlist);
    assert_ne!(playlist, edited);
    std::fs::write(path, edited).unwrap();
}

async fn clear_access_units(dir: &Path) -> Vec<Vec<u8>> {
    package(dir, "none").await;
    let clear = launch(&format!(
        "hlssrc location={}/index.m3u8 ! fmp4demux",
        serve(dir.to_path_buf())
    ))
    .await;
    assert!(!clear.is_empty());
    clear
}

#[tokio::test]
async fn the_playlists_key_reaches_the_demuxer() {
    let dir = work_dir("m2859", "identity");
    let clear = clear_access_units(&dir).await;
    for scheme in SCHEMES {
        package(&dir, scheme).await;
        let origin = serve(dir.clone());
        for line in [
            format!("hlssrc location={origin}/index.m3u8 ! fmp4demux"),
            format!("hlssrc location={origin}/master.m3u8 ! parsebin name=d d.video_0"),
        ] {
            assert!(launch(&line).await == clear, "{line} {scheme}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_stream_with_no_fetchable_key_plays_under_the_demuxers_key_only() {
    let dir = work_dir("m2859", "no-key");
    let clear = clear_access_units(&dir).await;
    for scheme in SCHEMES {
        for key_tag in [
            format!("URI=\"{KEY_ID_DATA_URI}\",KEYFORMAT=\"identity\""),
            format!("URI=\"data:text/plain;base64,AAAA\",KEYFORMAT=\"{WIDEVINE_KEY_FORMAT}\""),
            String::from("URI=\"missing.key\""),
        ] {
            package(&dir, scheme).await;
            edit_playlist(&dir, |playlist| {
                playlist.replace(&format!("URI=\"{KEY_FILE}\""), &key_tag)
            });
            let origin = serve(dir.clone());
            for demuxer in ["index.m3u8 ! fmp4demux", "master.m3u8 ! parsebin name=d"] {
                let line = |keys: &str| {
                    let branch = if demuxer.contains("name=d") {
                        "d.video_0"
                    } else {
                        ""
                    };
                    format!("hlssrc location={origin}/{demuxer} {keys} {branch}")
                };
                let with_key = line(&format!("decryption-keys={KID}:{KEY}"));
                assert!(launch(&with_key).await == clear, "{with_key} {key_tag}");
                assert!(try_launch(&line("")).await.is_err(), "{key_tag}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn an_encrypted_playlist_over_an_init_segment_marked_clear_is_refused() {
    let dir = work_dir("m2859", "marked-clear");
    clear_access_units(&dir).await;
    edit_playlist(&dir, |playlist| {
        playlist.replacen(
            "#EXTINF",
            &format!("#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"{KEY_FILE}\"\n#EXTINF"),
            1,
        )
    });
    let line = format!(
        "hlssrc location={}/index.m3u8 ! fmp4demux decryption-key={KEY}",
        serve(dir.clone())
    );
    assert!(try_launch(&line).await.is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
