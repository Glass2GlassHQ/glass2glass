// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "speke", feature = "dash", feature = "hls"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/speke_server.rs"]
mod speke_server;

use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::hls::{parse, Playlist};
use g2g_plugins::mpd::MP4_PROTECTION_SCHEME;
use g2g_plugins::textencoding::{base64_decode, base64_encode, uuid_text};

use dash_fixture::{aac_caps, audio_access_units, dash_sink, package, read_mpd, work_dir};
use drm_fixture::{
    demux_first_stream, hls_sink, package_hls, widevine_pssh, TARGET_DURATION_SECS, WIDEVINE_URN,
};
use speke_server::{key_for, key_server_mux, serve, Answer};

// 40 ms access units: two one-second fragments
const ACCESS_UNITS: usize = 50;
const WIDEVINE_KEY_FORMAT: &str = "urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed";

#[tokio::test]
async fn an_unrotated_stream_takes_one_key_fetched_at_its_start() {
    let clear_track = dash_fixture::mux(
        dash_fixture::cmaf_mux(),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;
    let clear = demux_first_stream(&dash_fixture::concat(&clear_track), None).await;
    let (url, requests) = serve(widevine_pssh(), |_| Answer::Key);
    let track = dash_fixture::mux(
        key_server_mux("cbcs", &url, 0),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;
    let requests = requests.lock().unwrap().clone();
    let [request] = &requests[..] else {
        panic!("one key request, got {requests:?}");
    };
    assert_eq!(request.period, None);
    let keys = new_key_handle();
    keys.lock()
        .unwrap()
        .insert_kid(request.kid, key_for(request.kid));
    assert_eq!(
        demux_first_stream(&dash_fixture::concat(&track), Some(keys)).await,
        clear
    );
}

#[tokio::test]
async fn dash_and_hls_signal_the_fetched_key_and_pssh() {
    let (url, requests) = serve(widevine_pssh(), |_| Answer::Key);
    let track = dash_fixture::mux(
        key_server_mux("cbcs", &url, 0),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;
    let kid = requests.lock().unwrap()[0].kid;

    let dir = work_dir("m2830", "mpd");
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    package(&mut sink, std::slice::from_ref(&track)).await;
    let mpd = read_mpd(&dir);
    let protections = &mpd.periods[0].adaptation_sets[0].content_protections;
    let mp4protection = protections
        .iter()
        .find(|p| p.scheme_id_uri == MP4_PROTECTION_SCHEME)
        .unwrap();
    assert_eq!(mp4protection.default_kid, Some(uuid_text(&kid)));
    let widevine = protections
        .iter()
        .find(|p| p.scheme_id_uri == WIDEVINE_URN)
        .unwrap();
    assert_eq!(
        base64_decode(widevine.pssh.as_deref().unwrap()).unwrap(),
        widevine_pssh()
    );
    let _ = std::fs::remove_dir_all(&dir);

    let dir = work_dir("m2830", "hls");
    package_hls(&mut hls_sink(&dir), &track).await.unwrap();
    let text = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("expected a media playlist");
    };
    let key = playlist.segments[0]
        .keys
        .iter()
        .find(|key| key.key_format.as_deref() == Some(WIDEVINE_KEY_FORMAT))
        .unwrap();
    assert_eq!(
        key.uri,
        format!("data:text/plain;base64,{}", base64_encode(&widevine_pssh()))
    );
    assert_eq!(key.key_id, Some(kid));
    let _ = std::fs::remove_dir_all(&dir);
}
