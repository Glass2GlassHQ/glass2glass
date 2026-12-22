// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "speke")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/speke_server.rs"]
mod speke_server;

use g2g_core::{G2gError, MultiInputElement, PropValue};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::textencoding::{hex_array, uuid_bytes};

use cenc_fixture::{av_source, demux, fixture, frame_bytes, mux};
use speke_server::{serve, Answer, CpixRequest, CONTENT_ID, WIDEVINE_SYSTEM_UUID};

// AWS's speke-reference-server answered a CONTENT_ID request that carried ENCRYPTOR_PEM's certificate with this
const WRAPPED_KEYS_RESPONSE: &str = "speke/wrapped_keys_response.xml";
const ENCRYPTOR_PEM: &str = "speke/encryptor.pem";
// the keys it wrapped, by RFC 9562 version 5 KID of ":VIDEO:abc123" and ":AUDIO:abc123"
const WRAPPED_KEYS: [(&str, &str); 2] = [
    (
        "23630807-16d6-518d-b6fe-c5c1d92c8633",
        "8b3edeb30ccdcfa9d175b9b329ec40b5",
    ),
    (
        "d8e49471-19e4-555c-b549-fb4e0e33d73a",
        "8f29995e19f76680103db0602c2177a8",
    ),
];
const DAY_MS: u64 = 24 * 60 * 60 * 1000;

fn fixture_path(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn wrapped_response() -> String {
    String::from_utf8(fixture(WRAPPED_KEYS_RESPONSE)).unwrap()
}

fn av_mux(url: &str, scheme: &str, properties: &[(&str, &str)]) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(2);
    for (name, value) in [
        ("encryption-scheme", scheme),
        ("key-server-url", url),
        ("content-id", CONTENT_ID),
        ("drm-system-ids", WIDEVINE_SYSTEM_UUID),
        ("key-usage-rules", "VIDEO:video,AUDIO:audio"),
    ]
    .iter()
    .chain(properties)
    {
        mux.set_property(name, PropValue::Str((*value).into()))
            .unwrap();
    }
    mux
}

async fn mux_with_response(
    response: String,
    properties: &[(&str, &str)],
) -> (Result<Vec<u8>, G2gError>, Vec<CpixRequest>, String) {
    let (url, requests) = serve(Vec::new(), move |_| Answer::Document(response.clone()));
    // the recorded response answers a cbcs request
    let muxer = av_mux(&url, "cbcs", properties);
    let debug = format!("{muxer:?}");
    let file = mux(muxer, &av_source().await)
        .await
        .map(|fragments| fragments.concat());
    let requests = requests.lock().unwrap().clone();
    (file, requests, debug)
}

#[tokio::test]
async fn keys_the_reference_server_wrapped_for_the_certificate_encrypt_the_tracks() {
    let clear_file = mux(Mp4MuxN::new(2), &av_source().await)
        .await
        .unwrap()
        .concat();
    let clear = frame_bytes(&demux(&clear_file, &[]).await);
    let pem = fixture_path(ENCRYPTOR_PEM);
    let (file, requests, debug) =
        mux_with_response(wrapped_response(), &[("key-server-pem", &pem)]).await;
    let keys = WRAPPED_KEYS.map(|(kid, key)| (uuid_bytes(kid).unwrap(), hex_array(key).unwrap()));
    assert_eq!(frame_bytes(&demux(&file.unwrap(), &keys).await), clear);
    let requested: Vec<_> = requests[0].keys.iter().map(|key| key.kid).collect();
    assert_eq!(requested, keys.map(|(kid, _)| kid));
    assert!(!debug.contains("PRIVATE KEY"));
}

#[tokio::test]
async fn a_wrapped_key_that_does_not_verify_is_refused() {
    let pem = fixture_path(ENCRYPTOR_PEM);
    let response = wrapped_response();
    // the MAC of the first content key follows the last DeliveryData key
    let mac_at = response.rfind("ValueMAC>").unwrap();
    let mac_at = response[..mac_at - 20].rfind("ValueMAC>").unwrap() - 12;
    let mut forged_mac = response.clone().into_bytes();
    forged_mac[mac_at] = if forged_mac[mac_at] == b'A' {
        b'B'
    } else {
        b'A'
    };
    let forged_mac = String::from_utf8(forged_mac).unwrap();
    let another_certificate = response.replacen("X509Certificate>MII", "X509Certificate>MIJ", 1);
    let weaker_mac = response.replace("hmac-sha512", "hmac-sha1");
    for refused in [forged_mac, another_certificate, weaker_mac] {
        assert_ne!(refused, response);
        let (file, ..) = mux_with_response(refused, &[("key-server-pem", &pem)]).await;
        assert!(file.is_err());
    }
    // without the certificate the wrapped keys cannot be read
    assert!(mux_with_response(response, &[]).await.0.is_err());
}

#[tokio::test]
async fn a_plain_key_is_refused_once_a_certificate_asked_for_wrapped_ones() {
    let (url, _) = serve(Vec::new(), |_| Answer::Key);
    let pem = fixture_path(ENCRYPTOR_PEM);
    let muxer = av_mux(&url, "cenc", &[("key-server-pem", &pem)]);
    assert!(mux(muxer, &av_source().await).await.is_err());
}

async fn requests_of(content_id: &str, origin: &str, period_ms: u64) -> Vec<CpixRequest> {
    let pssh = g2g_plugins::textencoding::base64_decode(WIDEVINE_PSSH).unwrap();
    let (url, requests) = serve(pssh, |_| Answer::Key);
    let mut muxer = av_mux(
        &url,
        "cenc",
        &[("content-id", content_id), ("crypto-period-origin", origin)],
    );
    muxer
        .set_property("crypto-period-duration", PropValue::Uint(period_ms))
        .unwrap();
    mux(muxer, &av_source().await).await.unwrap();
    let requests = requests.lock().unwrap().clone();
    requests
}

// a version 0 Widevine box without data
const WIDEVINE_PSSH: &str = "AAAAIHBzc2gAAAAA7e+LqXnWSs6jyCfc1R0h7QAAAAA=";

fn kids(request: &CpixRequest) -> Vec<[u8; 16]> {
    request.keys.iter().map(|key| key.kid).collect()
}

#[tokio::test]
async fn a_restarted_encoder_asks_for_the_same_keys_in_the_same_period() {
    let days_since_1970 = || {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        now.as_millis() as u64 / DAY_MS
    };
    let before = days_since_1970();
    let first = requests_of(CONTENT_ID, "unix-epoch", DAY_MS).await;
    let restarted = requests_of(CONTENT_ID, "unix-epoch", DAY_MS).await;
    if days_since_1970() == before {
        assert_eq!(first[0].period, Some(before));
        assert_eq!(restarted[0].period, first[0].period);
        assert_eq!(kids(&restarted[0]), kids(&first[0]));
    }

    let from_stream_start = requests_of(CONTENT_ID, "stream", DAY_MS).await;
    assert_eq!(from_stream_start[0].period, Some(0));
    assert_ne!(kids(&from_stream_start[0]), kids(&first[0]));
    let other_content = requests_of("other", "stream", DAY_MS).await;
    assert_ne!(kids(&other_content[0]), kids(&from_stream_start[0]));
    let unrotated = requests_of(CONTENT_ID, "stream", 0).await;
    assert_ne!(kids(&unrotated[0]), kids(&from_stream_start[0]));
}

#[test]
fn settings_that_contradict_each_other_fail_configure() {
    let url = "http://127.0.0.1:9/";
    let refused = [
        (
            "http://user:pass@127.0.0.1:9/",
            ("key-server-aws-region", "us-east-1"),
        ),
        (url, ("crypto-period-origin", "unix-epoch")),
        (url, ("key-server-pem", "no-such-file.pem")),
        (url, ("encryption-iv", "0a610676cb88f302")),
        ("not a url", ("key-server-pem", "")),
    ];
    let caps = g2g_core::Caps::Audio {
        format: g2g_core::AudioFormat::Opus,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    };
    assert!(av_mux(url, "cenc", &[])
        .configure_pipeline(1, &caps)
        .is_ok());
    for (url, property) in refused {
        let mut mux = av_mux(url, "cenc", &[property]);
        assert!(
            mux.configure_pipeline(1, &caps).is_err(),
            "{url} {property:?}"
        );
    }
}
