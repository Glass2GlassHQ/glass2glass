// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "hls")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use std::path::Path;

use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, ByteStreamEncoding, PropValue};
use g2g_plugins::hls::{parse, KeyMethod, Playlist, SegmentKey};
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::sampleaesdecrypt::{new_key_handle, SampleAesDecrypt, SampleAesKey};
use g2g_plugins::textencoding::hex_encode;

use hls_mux_fixture::{bytestream, frame, h264_caps, NullSink};
use sample_aes_fixture::{
    aac_caps, assert_streams_encrypted, decrypt, demux, encrypting_mux, unit_bytes, CLEAR_TS, IV,
    KEY,
};

const KEY_FILE: &str = "key.bin";

fn ts_sink(dir: &Path) -> HlsSink {
    let at = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let mut sink = HlsSink::new(at("seg%05d.ts"))
        .with_playlist_location(at("index.m3u8"))
        .with_target_duration(1)
        .with_playlist_length(0)
        .with_max_files(0);
    sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    sink
}

#[tokio::test]
async fn segments_decrypt_with_the_key_and_iv_the_playlist_names() {
    let clear = demux(&std::fs::read(CLEAR_TS).unwrap());
    let dir = std::env::temp_dir().join(format!("g2g-m2826-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut sink = ts_sink(&dir);
    sink.set_property("encryption-iv", PropValue::Str(hex_encode(&IV)))
        .unwrap();
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    for (bytes, timing) in encrypting_mux(&clear).await {
        sink.process(frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();

    let text = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("expected a media playlist");
    };
    assert!(!playlist.segments.is_empty());
    let expected_key = SegmentKey {
        method: KeyMethod::SampleAes,
        uri: KEY_FILE.into(),
        iv: Some(IV),
        key_id: None,
        key_format: None,
    };
    for segment in &playlist.segments {
        assert_eq!(segment.keys, core::slice::from_ref(&expected_key));
    }

    // a player takes the IV from the playlist and the key from the key URI
    let handle = new_key_handle();
    handle.lock().unwrap().set_current(SampleAesKey {
        key: KEY,
        iv: playlist.segments[0].keys[0].iv.unwrap(),
    });
    let segments: Vec<u8> = playlist
        .segments
        .iter()
        .flat_map(|segment| std::fs::read(dir.join(&segment.uri)).unwrap())
        .collect();
    let encrypted = demux(&segments);
    assert_streams_encrypted(&encrypted.streams);
    let video = decrypt(
        SampleAesDecrypt::from_key_handle(handle.clone()),
        &h264_caps(),
        &encrypted.video,
    )
    .await;
    let audio = decrypt(
        SampleAesDecrypt::from_key_handle(handle),
        &aac_caps(),
        &encrypted.audio,
    )
    .await;
    assert_eq!(video, unit_bytes(&clear.video));
    assert_eq!(audio, unit_bytes(&clear.audio));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ts_key_uri_without_an_iv_is_refused() {
    let dir = std::env::temp_dir();
    assert!(ts_sink(&dir)
        .configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .is_err());
}
