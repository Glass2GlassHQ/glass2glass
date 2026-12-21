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

use g2g_core::frame::FrameTiming;
use g2g_core::{AsyncElement, MultiInputElement, PropValue};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::hls::{parse, Playlist};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::mpd::MP4_PROTECTION_SCHEME;
use g2g_plugins::textencoding::{base64_encode, hex_encode};

use dash_fixture::{aac_caps, audio_access_units, dash_sink, package, read_mpd, work_dir};
use drm_fixture::{
    demux_first_stream, hls_sink, package_hls, try_demux_first_stream, KEY, KID, KID_BYTES,
    TARGET_DURATION_SECS, WIDEVINE_SYSTEM_ID, WIDEVINE_URN,
};

const SECOND_KEY: [u8; 16] = [0x5a; 16];
const SECOND_KID: [u8; 16] = [0xa5; 16];
const CRYPTO_PERIOD_MS: u64 = 1000;
// 40 ms access units: two one-second fragments, one per crypto period
const ACCESS_UNITS: usize = 50;
const WIDEVINE_KEY_FORMAT: &str = "urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed";

fn key_pairs() -> String {
    format!(
        "{KID}:{KEY},{}:{}",
        hex_encode(&SECOND_KID),
        hex_encode(&SECOND_KEY)
    )
}

// a version 1 Widevine pssh listing one key id, with an empty data field
fn widevine_v1_pssh(kid: [u8; 16]) -> Vec<u8> {
    let mut payload = vec![1, 0, 0, 0];
    payload.extend_from_slice(&WIDEVINE_SYSTEM_ID);
    payload.extend_from_slice(&1u32.to_be_bytes());
    payload.extend_from_slice(&kid);
    payload.extend_from_slice(&0u32.to_be_bytes());
    let mut pssh = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    pssh.extend_from_slice(b"pssh");
    pssh.extend_from_slice(&payload);
    pssh
}

fn rotating_mux(scheme: &str, keys: &str, pssh: &[u8]) -> Mp4MuxN {
    let mut mux = dash_fixture::cmaf_mux();
    for (name, value) in [
        ("encryption-scheme", scheme),
        ("encryption-keys", keys),
        ("encryption-pssh", &base64_encode(pssh)),
    ] {
        mux.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    mux.set_property("crypto-period-duration", PropValue::Uint(CRYPTO_PERIOD_MS))
        .unwrap();
    mux
}

fn both_widevine_boxes() -> Vec<u8> {
    [widevine_v1_pssh(KID_BYTES), widevine_v1_pssh(SECOND_KID)].concat()
}

async fn rotating_track(scheme: &str) -> Vec<(Vec<u8>, FrameTiming)> {
    dash_fixture::mux(
        rotating_mux(scheme, &key_pairs(), &both_widevine_boxes()),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await
}

#[tokio::test]
async fn each_crypto_period_decrypts_only_with_its_own_key() {
    let clear_track = dash_fixture::mux(
        dash_fixture::cmaf_mux(),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;
    let clear = demux_first_stream(&dash_fixture::concat(&clear_track), None).await;
    for scheme in ["cenc", "cbcs"] {
        let file = dash_fixture::concat(&rotating_track(scheme).await);
        let first_key: [u8; 16] = g2g_plugins::textencoding::hex_decode(KEY)
            .unwrap()
            .try_into()
            .unwrap();
        let keys = new_key_handle();
        keys.lock().unwrap().insert_kid(KID_BYTES, first_key);
        keys.lock().unwrap().insert_kid(SECOND_KID, SECOND_KEY);
        assert_eq!(
            demux_first_stream(&file, Some(keys)).await,
            clear,
            "{scheme}"
        );

        let first_only = new_key_handle();
        first_only.lock().unwrap().insert_kid(KID_BYTES, first_key);
        let played = try_demux_first_stream(&file, Some(first_only)).await;
        assert!(
            played.is_err(),
            "{scheme}: the second period needs the second key"
        );
    }
}

#[tokio::test]
async fn the_mpd_carries_no_key_under_in_band_rotation() {
    let dir = work_dir("m2793", "mpd");
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    package(&mut sink, &[rotating_track("cenc").await]).await;
    let mpd = read_mpd(&dir);
    let protections = &mpd.periods[0].adaptation_sets[0].content_protections;
    let mp4protection = protections
        .iter()
        .find(|p| p.scheme_id_uri == MP4_PROTECTION_SCHEME)
        .unwrap();
    assert_eq!(mp4protection.value.as_deref(), Some("cenc"));
    assert_eq!(mp4protection.default_kid, None);
    let widevine = protections
        .iter()
        .find(|p| p.scheme_id_uri == WIDEVINE_URN)
        .unwrap();
    assert_eq!(widevine.pssh, None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn each_hls_segment_signals_the_key_of_its_period() {
    let dir = work_dir("m2793", "hls");
    package_hls(&mut hls_sink(&dir), &rotating_track("cbcs").await)
        .await
        .unwrap();
    let text = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("expected a media playlist");
    };
    let widevine_kids: Vec<_> = playlist
        .segments
        .iter()
        .map(|segment| {
            let key = segment
                .keys
                .iter()
                .find(|key| key.key_format.as_deref() == Some(WIDEVINE_KEY_FORMAT))
                .unwrap();
            assert_eq!(
                key.uri,
                format!(
                    "data:text/plain;base64,{}",
                    base64_encode(&widevine_v1_pssh(key.key_id.unwrap()))
                )
            );
            key.key_id.unwrap()
        })
        .collect();
    assert_eq!(widevine_kids, [KID_BYTES, SECOND_KID]);

    let mut identity_sink = hls_sink(&dir);
    identity_sink
        .set_property("key-uri", PropValue::Str("k.key".into()))
        .unwrap();
    assert!(
        package_hls(&mut identity_sink, &rotating_track("cbcs").await)
            .await
            .is_err()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rotation_refuses_settings_it_cannot_honour() {
    let single_key_pssh = widevine_v1_pssh(KID_BYTES);
    let version_0_pssh = drm_fixture::widevine_pssh();
    let refused = [
        // version 0 boxes list no key, so they cannot be matched to a period
        rotating_mux("cenc", &key_pairs(), &version_0_pssh),
        // a box naming a key outside encryption-keys
        rotating_mux("cenc", &key_pairs(), &widevine_v1_pssh([0x77; 16])),
    ];
    for mut mux in refused {
        assert!(mux.configure_pipeline(0, &aac_caps()).is_err());
    }
    let mut both_key_forms = rotating_mux("cenc", &key_pairs(), &single_key_pssh);
    both_key_forms
        .set_property("encryption-kid", PropValue::Str(KID.into()))
        .unwrap();
    assert!(both_key_forms.configure_pipeline(0, &aac_caps()).is_err());

    // one key covers one period, so the second fragment has none
    let one_key = format!("{KID}:{KEY}");
    let mut mux = rotating_mux("cenc", &one_key, &single_key_pssh);
    mux.configure_pipeline(0, &aac_caps()).unwrap();
    let mut sink = hls_mux_fixture::CaptureSink::default();
    let mut result = Ok(());
    for (bytes, timing) in audio_access_units(ACCESS_UNITS) {
        result = mux
            .process(0, hls_mux_fixture::frame(bytes, timing), &mut sink)
            .await;
        if result.is_err() {
            break;
        }
    }
    assert!(result.is_err());
}
