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
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use std::path::Path;

use g2g_plugins::textencoding::hex_encode;

use dash_fixture::work_dir;
use launch::{launch, try_launch, try_launch_sinks};
use sample_aes_fixture::{demux, encrypting_mux, CLEAR_TS, IV, KEY};

const KEY_FILE: &str = "key.bin";

fn forward_slashes(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

async fn encrypted_ts() -> Vec<u8> {
    encrypting_mux(&demux(&std::fs::read(CLEAR_TS).unwrap()))
        .await
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect()
}

// `segments` are the tags ahead of each copy of the encrypted stream
async fn serve(segments: &[String]) -> String {
    let mut playlist = String::from("#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXT-X-MEDIA-SEQUENCE:0\n");
    for tags in segments {
        playlist.push_str(&format!("{tags}#EXTINF:2.0,\nseg.ts\n"));
    }
    playlist.push_str("#EXT-X-ENDLIST\n");
    let segment = encrypted_ts().await;
    let origin = http_routes::serve(move |path| match path {
        "/index.m3u8" => Some(playlist.clone().into_bytes()),
        "/seg.ts" => Some(segment.clone()),
        "/key.bin" => Some(KEY.to_vec()),
        _ => None,
    });
    format!("hlssrc location={origin}/index.m3u8")
}

fn key_tag(iv: &[u8; 16]) -> String {
    format!(
        "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"{KEY_FILE}\",IV=0x{}\n",
        hex_encode(iv)
    )
}

const BRANCHES: &str =
    "tsdemux name=d d.video_0 ! {decrypt} ! {sink} d.audio_0 ! {decrypt} ! {sink}";

#[tokio::test]
async fn the_playlists_key_decrypts_both_streams() {
    let clear = try_launch_sinks(&format!(
        "filesrc location={} ! {}",
        CLEAR_TS.replace('\\', "/"),
        BRANCHES.replace("{decrypt}", "identity")
    ))
    .await
    .unwrap();
    assert!(clear.iter().all(|units| !units.is_empty()));
    let source = serve(&[key_tag(&IV)]).await;
    let decrypted = try_launch_sinks(&format!(
        "{source} ! {}",
        BRANCHES.replace("{decrypt}", "sampleaesdecrypt")
    ))
    .await
    .unwrap();
    assert!(decrypted == clear);
}

#[tokio::test]
async fn a_file_decrypts_with_the_key_set_on_the_element() {
    let dir = work_dir("m2860", "file");
    let file = dir.join("encrypted.ts");
    std::fs::write(&file, encrypted_ts().await).unwrap();
    let clear = launch(&format!(
        "filesrc location={} ! tsdemux",
        CLEAR_TS.replace('\\', "/")
    ))
    .await;
    let with = |keys: &str| {
        format!(
            "filesrc location={} ! tsdemux ! sampleaesdecrypt {keys}",
            forward_slashes(&file)
        )
    };
    let (key, iv) = (hex_encode(&KEY), hex_encode(&IV));
    let both = with(&format!("decryption-key={key} decryption-iv={iv}"));
    assert!(launch(&both).await == clear);
    for refused in [String::new(), format!("decryption-key={key}")] {
        assert!(try_launch(&with(&refused)).await.is_err(), "{refused}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_branch_that_does_not_decrypt_fails_the_stream() {
    let source = serve(&[key_tag(&IV)]).await;
    assert!(try_launch(&format!("{source} ! tsdemux")).await.is_err());
    let one_branch = format!(
        "{source} ! tsdemux name=d d.video_0 ! sampleaesdecrypt ! {{sink}} d.audio_0 ! {{sink}}"
    );
    assert!(try_launch_sinks(&one_branch).await.is_err());
}

#[tokio::test]
async fn a_key_that_changes_mid_stream_is_refused() {
    let other_iv = [0x42; 16];
    for (second, plays) in [
        (key_tag(&IV), true),
        (key_tag(&other_iv), false),
        (String::from("#EXT-X-KEY:METHOD=NONE\n"), false),
    ] {
        let source = serve(&[key_tag(&IV), second.clone()]).await;
        let line = format!("{source} ! tsdemux ! sampleaesdecrypt");
        assert_eq!(try_launch(&line).await.is_ok(), plays, "{second}");
    }
}
