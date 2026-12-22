// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "hls")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use std::path::{Path, PathBuf};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::hls::{parse, KeyMethod, Playlist, SegmentKey};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::textencoding::hex_encode;

use hls_mux_fixture::{bytestream, frame, mux_ts, synthetic_aus, NullSink};

const IV: [u8; 16] = [0x5A; 16];
const SPS_STREAM: &[u8] = include_bytes!("fixtures/h264_320x192.h264");

const FAIRPLAY_URI: &str = "skd://asset1";

// Shaka Packager's key line for the same setup: no IV, which the FairPlay license carries
const FAIRPLAY_LINE: &str = "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"skd://asset1\",\
KEYFORMAT=\"com.apple.streamingkeydelivery\",KEYFORMATVERSIONS=\"1\"\n";

fn work_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("g2g-m2885-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn text(value: impl Into<String>) -> PropValue {
    PropValue::Str(value.into())
}

// the sink writes the key line from its properties and never looks for encrypted samples
async fn ts_frames() -> Vec<(Vec<u8>, FrameTiming)> {
    let mut units = synthetic_aus(2);
    units[0].0 = SPS_STREAM.to_vec();
    mux_ts(&units).await
}

fn sink(dir: &Path) -> HlsSink {
    let at = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let mut sink = HlsSink::new(at("seg%05d.ts"))
        .with_playlist_location(at("index.m3u8"))
        .with_target_duration(1);
    sink.set_property("fairplay-key-uri", text(FAIRPLAY_URI))
        .unwrap();
    sink
}

async fn written_playlist(mut sink: HlsSink, dir: &Path) -> String {
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    for (bytes, timing) in ts_frames().await {
        sink.process(frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    std::fs::read_to_string(dir.join("index.m3u8")).unwrap()
}

#[tokio::test]
async fn a_fairplay_key_line_has_no_iv() {
    let dir = work_dir("fairplay");
    let playlist = written_playlist(sink(&dir), &dir).await;
    assert_eq!(playlist.matches("#EXT-X-KEY").count(), 1, "{playlist}");
    assert!(playlist.contains(FAIRPLAY_LINE), "{playlist}");
}

#[tokio::test]
async fn an_identity_key_beside_it_keeps_its_iv() {
    let dir = work_dir("both");
    let mut sink = sink(&dir);
    sink.set_property("key-uri", text("key.bin")).unwrap();
    sink.set_property("encryption-iv", text(hex_encode(&IV)))
        .unwrap();
    let playlist = written_playlist(sink, &dir).await;
    assert!(playlist.contains(FAIRPLAY_LINE), "{playlist}");
    let Playlist::Media(playlist) = parse(&playlist).unwrap() else {
        panic!("a media playlist");
    };
    let identity = &playlist.segments[0].keys[0];
    assert_eq!((identity.uri.as_str(), identity.iv), ("key.bin", Some(IV)));
}

#[test]
fn an_iv_that_no_key_line_would_carry_fails() {
    let dir = work_dir("iv");
    let mut sink = sink(&dir);
    sink.set_property("encryption-iv", text(hex_encode(&IV)))
        .unwrap();
    assert!(sink
        .configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .is_err());
}

#[tokio::test]
async fn a_multivariant_playlist_lists_the_fairplay_session_key() {
    let dir = work_dir("multivariant");
    let location = dir.join("multivariant.m3u8");
    let mut sink = HlsMultivariantSink::new(1);
    sink.set_property(
        "multivariant-playlist-location",
        text(location.to_string_lossy()),
    )
    .unwrap();
    sink.set_property("fairplay-key-uri", text(FAIRPLAY_URI))
        .unwrap();
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    for (bytes, timing) in ts_frames().await {
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(0, PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    let text = std::fs::read_to_string(location).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist: {text}");
    };
    assert_eq!(
        master.session_keys,
        [SegmentKey {
            method: KeyMethod::SampleAes,
            uri: FAIRPLAY_URI.into(),
            iv: None,
            key_id: None,
            key_format: Some("com.apple.streamingkeydelivery".into()),
        }]
    );
}
