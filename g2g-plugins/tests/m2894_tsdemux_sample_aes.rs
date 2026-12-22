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
#[path = "common/launch.rs"]
mod launch;
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use std::path::Path;

use g2g_plugins::cenc::{new_key_handle, ContentKey};
use g2g_plugins::textencoding::hex_encode;
use g2g_plugins::tsdemux::{TsDemux, TsStream};

use dash_fixture::work_dir;
use launch::{launch, try_launch, try_launch_sinks};
use sample_aes_fixture::{demux, keyed_demux, mux, tsdemux, unit_bytes, CLEAR_TS, IV, KEY};

const ROTATED: ContentKey = ContentKey {
    key: [0x5C; 16],
    iv: [0x42; 16],
};

async fn segment(encryption: Option<([u8; 16], [u8; 16])>) -> Vec<u8> {
    mux(&demux(&std::fs::read(CLEAR_TS).unwrap()), encryption)
        .await
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect()
}

fn launch_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

#[tokio::test]
async fn a_file_decrypts_with_the_key_set_on_the_demuxer() {
    let dir = work_dir("m2894", "file");
    let file = dir.join("encrypted.ts");
    std::fs::write(&file, segment(Some((KEY, IV))).await).unwrap();
    let (key, iv) = (hex_encode(&KEY), hex_encode(&IV));
    let both = format!("decryption-key={key} decryption-iv={iv}");
    let one_stream = |path: &Path, keys: &str| {
        format!("filesrc location={} ! tsdemux {keys}", launch_path(path))
    };
    let clear = launch(&one_stream(Path::new(CLEAR_TS), "")).await;
    assert!(!clear.is_empty());
    assert!(launch(&one_stream(&file, &both)).await == clear);
    for refused in [
        String::new(),
        format!("decryption-key={key}"),
        format!("decryption-iv={iv}"),
    ] {
        let line = one_stream(&file, &refused);
        assert!(try_launch(&line).await.is_err(), "{line}");
    }
    let two_streams = |path: &Path, keys: &str| {
        format!(
            "filesrc location={} ! tsdemux name=d {keys} d.video_0 ! {{sink}} d.audio_0 ! {{sink}}",
            launch_path(path)
        )
    };
    let clear = try_launch_sinks(&two_streams(Path::new(CLEAR_TS), ""))
        .await
        .unwrap();
    assert!(clear.iter().all(|units| !units.is_empty()));
    let decrypted = try_launch_sinks(&two_streams(&file, &both)).await.unwrap();
    assert!(decrypted == clear);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn each_unit_decrypts_under_the_key_its_bytes_start_at() {
    let clear = demux(&std::fs::read(CLEAR_TS).unwrap());
    let segments = [
        segment(None).await,
        segment(Some((KEY, IV))).await,
        segment(Some((ROTATED.key, ROTATED.iv))).await,
        segment(None).await,
    ];
    let first_key_at = segments[0].len();
    let second_key_at = first_key_at + segments[1].len();
    // both keys are published before the demuxer reads a byte
    let keys = new_key_handle();
    {
        let mut store = keys.lock().unwrap();
        store.publish_at(first_key_at as u64, ContentKey { key: KEY, iv: IV });
        store.publish_at(second_key_at as u64, ROTATED);
    }
    let ts = segments.concat();
    for (stream, units) in [
        (TsStream::H264, &clear.video),
        (TsStream::Aac, &clear.audio),
    ] {
        let demuxer = TsDemux::new().with_sample_aes_key_handle(keys.clone());
        let decrypted = tsdemux(demuxer, stream, &ts).await.unwrap();
        assert!(
            decrypted == vec![unit_bytes(units); segments.len()].concat(),
            "{stream:?}"
        );
    }
}

#[tokio::test]
async fn a_key_leaves_the_clear_units_alone() {
    let clear = demux(&std::fs::read(CLEAR_TS).unwrap());
    let ts = segment(None).await;
    let units = tsdemux(keyed_demux(), TsStream::H264, &ts).await.unwrap();
    assert!(units == unit_bytes(&clear.video));
}
