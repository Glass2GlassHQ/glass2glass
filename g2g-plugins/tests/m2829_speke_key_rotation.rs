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

use std::time::Duration;

use g2g_core::{G2gError, MultiInputElement, PipelinePacket, PropValue};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::mp4muxn::Mp4MuxN;

use dash_fixture::{aac_caps, audio_access_units};
use drm_fixture::{demux_first_stream, try_demux_first_stream, widevine_pssh};
use speke_server::{key_for, key_server_mux, serve, Answer, CONTENT_ID, WIDEVINE_SYSTEM_UUID};

const CRYPTO_PERIOD_MS: u64 = 1000;
// 40 ms access units: two one-second fragments, one per crypto period
const ACCESS_UNITS: usize = 50;

async fn try_mux(mut mux: Mp4MuxN) -> Result<Vec<u8>, G2gError> {
    mux.configure_pipeline(0, &aac_caps())?;
    let mut sink = hls_mux_fixture::CaptureSink::default();
    for (bytes, timing) in audio_access_units(ACCESS_UNITS) {
        mux.process(0, hls_mux_fixture::frame(bytes, timing), &mut sink)
            .await?;
    }
    mux.process(0, PipelinePacket::Eos, &mut sink).await?;
    Ok(dash_fixture::concat(&sink.frames))
}

fn occurrences(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

#[tokio::test]
async fn each_crypto_period_takes_the_key_the_server_returned_for_it() {
    let clear_track = dash_fixture::mux(
        dash_fixture::cmaf_mux(),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;
    let clear = demux_first_stream(&dash_fixture::concat(&clear_track), None).await;
    for scheme in ["cenc", "cbcs"] {
        let (url, requests) = serve(widevine_pssh(), |_| Answer::Key);
        let file = try_mux(key_server_mux(scheme, &url, CRYPTO_PERIOD_MS))
            .await
            .unwrap();
        let requests = requests.lock().unwrap().clone();
        let periods: Vec<_> = requests.iter().map(|request| request.period).collect();
        assert_eq!(periods[..2], [Some(0), Some(1)], "{scheme}");
        for request in &requests {
            assert_eq!(request.content_id, CONTENT_ID);
            assert_eq!(request.scheme, scheme);
            assert_eq!(request.system_ids, [WIDEVINE_SYSTEM_UUID]);
            assert_eq!(request.speke_version.as_deref(), Some("2.0"));
        }
        let (first, second) = (requests[0].kid, requests[1].kid);
        assert_ne!(first, second);

        let keys = new_key_handle();
        for kid in [first, second] {
            keys.lock().unwrap().insert_kid(kid, key_for(kid));
        }
        assert_eq!(
            demux_first_stream(&file, Some(keys)).await,
            clear,
            "{scheme}"
        );
        let first_only = new_key_handle();
        first_only.lock().unwrap().insert_kid(first, key_for(first));
        assert!(
            try_demux_first_stream(&file, Some(first_only))
                .await
                .is_err(),
            "{scheme}: the second period needs the second key"
        );
        // the moov and each period's moof carry the server's Widevine box
        assert_eq!(occurrences(&file, &widevine_pssh()), 3, "{scheme}");
    }
}

#[tokio::test]
async fn a_key_server_that_fails_or_answers_late_stops_the_mux() {
    let failing = serve(widevine_pssh(), |period| match period {
        Some(0) => Answer::Key,
        _ => Answer::Status(422),
    });
    let late = serve(widevine_pssh(), |period| match period {
        Some(0) => Answer::Key,
        _ => Answer::Late(Duration::from_millis(3 * CRYPTO_PERIOD_MS)),
    });
    let answers = [
        (
            failing,
            G2gError::Hardware(g2g_core::HardwareError::Http(422)),
        ),
        (late, G2gError::Timeout),
    ];
    for ((url, _), error) in answers {
        let muxed = try_mux(key_server_mux("cenc", &url, CRYPTO_PERIOD_MS)).await;
        assert_eq!(muxed.unwrap_err(), error);
    }
}

#[test]
fn a_key_server_refuses_static_keys_and_needs_its_request_fields() {
    let url = "http://127.0.0.1:9/speke";
    let mut with_static_keys = key_server_mux("cenc", url, CRYPTO_PERIOD_MS);
    with_static_keys
        .set_property(
            "encryption-keys",
            PropValue::Str(format!("{}:{}", drm_fixture::KID, drm_fixture::KEY)),
        )
        .unwrap();
    let mut without_content_id = key_server_mux("cenc", url, CRYPTO_PERIOD_MS);
    without_content_id
        .set_property("content-id", PropValue::Str(String::new()))
        .unwrap();
    let mut without_systems = key_server_mux("cenc", url, CRYPTO_PERIOD_MS);
    without_systems
        .set_property("drm-system-ids", PropValue::Str(String::new()))
        .unwrap();
    for mut mux in [with_static_keys, without_content_id, without_systems] {
        assert!(mux.configure_pipeline(0, &aac_caps()).is_err());
    }
    assert!(key_server_mux("cenc", url, CRYPTO_PERIOD_MS)
        .set_property("drm-system-ids", PropValue::Str("edef8ba9".into()))
        .is_err());
}
