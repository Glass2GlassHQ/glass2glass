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

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{AsyncElement, ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::hls::{parse, KeyMethod, Playlist, SegmentKey};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::textencoding::base64_encode;

use dash_fixture::{aac_caps, audio_access_units, work_dir};
use drm_fixture::{
    demux_first_stream, encrypting_mux, hls_sink, package_hls, playready_pssh, widevine_pssh,
    ByteQueue, KEY, KID_BYTES,
};
use hls_mux_fixture::{bytestream, frame, NullSink};

const KEY_FILE: &str = "k.key";
const FAIRPLAY_URI: &str = "skd://fairplay.example/key";
const WIDEVINE_KEY_FORMAT: &str = "urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed";
const PLAYREADY_KEY_FORMAT: &str = "com.microsoft.playready";
const FAIRPLAY_KEY_FORMAT: &str = "com.apple.streamingkeydelivery";
// the PlayReady pssh v0 header: size, type, version and flags, SystemID, DataSize
const PSSH_V0_HEADER_LEN: usize = 32;
const ACCESS_UNITS: usize = 60;

async fn track(scheme: &str, pssh: &[u8]) -> Vec<(Vec<u8>, FrameTiming)> {
    dash_fixture::mux(
        encrypting_mux(scheme, pssh),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await
}

fn first_segment_keys(dir: &std::path::Path) -> Vec<SegmentKey> {
    let text = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("expected a media playlist");
    };
    playlist.segments[0].keys.clone()
}

#[tokio::test]
async fn each_drm_system_gets_its_own_key_line() {
    let widevine = widevine_pssh();
    let playready = playready_pssh();
    let dir = work_dir("m2792", "systems");
    let mut sink = hls_sink(&dir);
    sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    package_hls(
        &mut sink,
        &track("cenc", &[widevine.clone(), playready.clone()].concat()).await,
    )
    .await
    .unwrap();

    let keys = first_segment_keys(&dir);
    assert!(keys.iter().all(|key| key.method == KeyMethod::SampleAesCtr));
    let by_format = |format: Option<&str>| {
        keys.iter()
            .find(|key| key.key_format.as_deref() == format)
            .unwrap_or_else(|| panic!("no key with KEYFORMAT {format:?}"))
    };
    let identity = by_format(None);
    assert_eq!(identity.uri, KEY_FILE);
    assert_eq!(identity.key_id, Some(KID_BYTES));
    let widevine_key = by_format(Some(WIDEVINE_KEY_FORMAT));
    assert_eq!(
        widevine_key.uri,
        format!("data:text/plain;base64,{}", base64_encode(&widevine))
    );
    assert_eq!(widevine_key.key_id, Some(KID_BYTES));
    let playready_key = by_format(Some(PLAYREADY_KEY_FORMAT));
    assert_eq!(
        playready_key.uri,
        format!(
            "data:text/plain;charset=UTF-16;base64,{}",
            base64_encode(&playready[PSSH_V0_HEADER_LEN..])
        )
    );
    assert_eq!(keys.len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn fairplay_signals_cbcs_and_refuses_cenc() {
    let dir = work_dir("m2792", "fairplay");
    let mut sink = hls_sink(&dir);
    sink.set_property("fairplay-key-uri", PropValue::Str(FAIRPLAY_URI.into()))
        .unwrap();
    package_hls(&mut sink, &track("cbcs", &[]).await)
        .await
        .unwrap();
    let keys = first_segment_keys(&dir);
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].uri, FAIRPLAY_URI);
    assert_eq!(keys[0].method, KeyMethod::SampleAes);
    assert_eq!(keys[0].key_format.as_deref(), Some(FAIRPLAY_KEY_FORMAT));

    let mut cenc_sink = hls_sink(&dir);
    cenc_sink
        .set_property("fairplay-key-uri", PropValue::Str(FAIRPLAY_URI.into()))
        .unwrap();
    assert!(package_hls(&mut cenc_sink, &track("cenc", &[]).await)
        .await
        .is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn hlssrc_plays_a_sample_aes_ctr_stream_with_drm_keys_beside_the_identity_key() {
    let dir = work_dir("m2792", "playback");
    let clear_track = dash_fixture::mux(
        dash_fixture::cmaf_mux(),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;
    let clear = demux_first_stream(&dash_fixture::concat(&clear_track), None).await;
    let mut sink = hls_sink(&dir);
    sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    package_hls(&mut sink, &track("cenc", &widevine_pssh()).await)
        .await
        .unwrap();
    let key_bytes = g2g_plugins::textencoding::hex_decode(KEY).unwrap();
    std::fs::write(dir.join(KEY_FILE), key_bytes).unwrap();

    let served = dir.clone();
    let url = http_routes::serve(move |path| {
        std::fs::read(served.join(path.trim_start_matches('/'))).ok()
    });
    let keys = new_key_handle();
    let mut src = HlsSrc::new(format!("{url}/index.m3u8")).with_sample_aes_key_handle(keys.clone());
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut queue = ByteQueue::default();
    src.run(&mut queue).await.unwrap();
    let played = demux_first_stream(&queue.0.concat(), Some(keys)).await;
    assert_eq!(played, clear);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_multivariant_playlist_lists_each_distinct_key_once_as_a_session_key() {
    let dir = work_dir("m2792", "session-keys");
    let mut sink = HlsMultivariantSink::new(2);
    let location = dir.join("multivariant.m3u8");
    let settings = [
        ("multivariant-playlist-location", location.to_str().unwrap()),
        ("fairplay-key-uri", FAIRPLAY_URI),
        ("sink0-uri", "high.m3u8"),
        ("sink1-uri", "low.m3u8"),
    ];
    for (name, value) in settings {
        sink.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    sink.set_property("target-duration", PropValue::Uint(1))
        .unwrap();
    let track = track("cbcs", &widevine_pssh()).await;
    for input in 0..2 {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        for (bytes, timing) in &track {
            sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    for input in 0..2 {
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }

    let text = std::fs::read_to_string(&location).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("expected a multivariant playlist");
    };
    let mut formats: Vec<Option<&str>> = master
        .session_keys
        .iter()
        .map(|key| key.key_format.as_deref())
        .collect();
    formats.sort();
    assert_eq!(
        formats,
        [Some(FAIRPLAY_KEY_FORMAT), Some(WIDEVINE_KEY_FORMAT)]
    );
    let _ = std::fs::remove_dir_all(&dir);
}
