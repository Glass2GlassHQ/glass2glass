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

use g2g_core::{Caps, Dim, MultiInputElement, PropValue};
use g2g_plugins::mp4muxn::Mp4MuxN;

use cenc_fixture::{av_source, demux, frame_bytes, mux, try_demux, Track};
use speke_server::{
    key_for, serve, Answer, CpixRequest, RequestedKey, CONTENT_ID, WIDEVINE_SYSTEM_UUID,
};

// the fixture is 320x240 video with stereo AAC
const VIDEO_AND_AUDIO: &str = "VIDEO:video,AUDIO:audio";
const BY_RESOLUTION: &str = "SD:video:maxPixels=589824,HD:video:minPixels=589825,AUDIO:audio";
const API_KEY: &str = "test-api-key";
// a version 1 Widevine pssh listing no key would be refused, so this one is version 0
const WIDEVINE_PSSH: [u8; 32] = [
    0, 0, 0, 32, b'p', b's', b's', b'h', 0, 0, 0, 0, 0xed, 0xef, 0x8b, 0xa9, 0x79, 0xd6, 0x4a,
    0xce, 0xa3, 0xc8, 0x27, 0xdc, 0xd5, 0x1d, 0x21, 0xed, 0, 0, 0, 0,
];

fn av_mux(url: &str, properties: &[(&str, &str)]) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(2);
    for (name, value) in [
        ("encryption-scheme", "cenc"),
        ("key-server-url", url),
        ("content-id", CONTENT_ID),
        ("drm-system-ids", WIDEVINE_SYSTEM_UUID),
    ]
    .iter()
    .chain(properties)
    {
        mux.set_property(name, PropValue::Str((*value).into()))
            .unwrap();
    }
    mux
}

async fn encrypt(properties: &[(&str, &str)], period_ms: u64) -> (Vec<u8>, Vec<CpixRequest>) {
    let (url, requests) = serve(WIDEVINE_PSSH.to_vec(), |_| Answer::Key);
    let mut muxer = av_mux(&url, properties);
    muxer
        .set_property("crypto-period-duration", PropValue::Uint(period_ms))
        .unwrap();
    let file = mux(muxer, &av_source().await).await.unwrap().concat();
    let requests = requests.lock().unwrap().clone();
    (file, requests)
}

async fn clear_tracks() -> Vec<Vec<Vec<u8>>> {
    let file = mux(Mp4MuxN::new(2), &av_source().await)
        .await
        .unwrap()
        .concat();
    frame_bytes(&demux(&file, &[]).await)
}

fn key_pair(key: &RequestedKey) -> ([u8; 16], [u8; 16]) {
    (key.kid, key_for(key.kid))
}

fn count(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

#[tokio::test]
async fn each_track_type_takes_its_own_key() {
    let clear = clear_tracks().await;
    let (file, requests) = encrypt(&[("key-usage-rules", VIDEO_AND_AUDIO)], 0).await;
    let [request] = &requests[..] else {
        panic!("one request for both keys, got {requests:?}");
    };
    let [video, audio] = &request.keys[..] else {
        panic!("a key per rule, got {:?}", request.keys);
    };
    assert_eq!(
        (&video.track_type[..], &audio.track_type[..]),
        ("VIDEO", "AUDIO")
    );
    assert_eq!(video.filters, "<cpix:VideoFilter/>");
    assert_eq!(audio.filters, "<cpix:AudioFilter/>");
    assert_ne!(video.kid, audio.kid);

    let both = [key_pair(video), key_pair(audio)];
    assert_eq!(frame_bytes(&demux(&file, &both).await), clear);
    for only in both {
        assert!(try_demux(&file, &[only]).await.is_err());
    }
    // the moov has one box for the two keys, as the server returned the same one for each
    assert_eq!(count(&file, &WIDEVINE_PSSH), 1);
}

#[tokio::test]
async fn each_crypto_period_takes_a_key_per_track_type() {
    let clear = clear_tracks().await;
    let (file, requests) = encrypt(&[("key-usage-rules", VIDEO_AND_AUDIO)], 80).await;
    assert!(
        requests.len() > 2,
        "several periods, got {}",
        requests.len()
    );
    assert!(requests.iter().all(|request| request.keys.len() == 2));
    let keys: Vec<_> = requests
        .iter()
        .flat_map(|request| &request.keys)
        .map(key_pair)
        .collect();
    assert_eq!(frame_bytes(&demux(&file, &keys).await), clear);
    let video_keys: Vec<_> = keys.iter().copied().step_by(2).collect();
    assert!(try_demux(&file, &video_keys).await.is_err());
}

#[tokio::test]
async fn the_track_size_picks_the_rule() {
    let clear = clear_tracks().await;
    let (file, requests) = encrypt(&[("key-usage-rules", BY_RESOLUTION)], 0).await;
    let [sd, hd, audio] = &requests[0].keys[..] else {
        panic!("a key per rule");
    };
    assert_eq!(sd.filters, r#"<cpix:VideoFilter maxPixels="589824"/>"#);
    assert_eq!(hd.filters, r#"<cpix:VideoFilter minPixels="589825"/>"#);
    let keys = [key_pair(sd), key_pair(audio)];
    assert_eq!(frame_bytes(&demux(&file, &keys).await), clear);
    assert_eq!(count(&file, &hd.kid), 0, "no track is HD");
}

#[tokio::test]
async fn a_track_no_rule_covers_fails_instead_of_staying_clear() {
    for rules in ["VIDEO:video", "HD:video:minPixels=589825,AUDIO:audio"] {
        let (url, _) = serve(WIDEVINE_PSSH.to_vec(), |_| Answer::Key);
        let muxer = av_mux(&url, &[("key-usage-rules", rules)]);
        assert!(mux(muxer, &av_source().await).await.is_err(), "{rules}");
    }
}

// a demuxer first configures the mux at a placeholder size
#[tokio::test]
async fn the_rule_follows_the_size_the_first_frame_has() {
    let (url, requests) = serve(WIDEVINE_PSSH.to_vec(), |_| Answer::Key);
    let mut muxer = av_mux(&url, &[("key-usage-rules", BY_RESOLUTION)]);
    let mut source = av_source().await;
    muxer.configure_pipeline(0, &source[0].caps).unwrap();
    let Track { caps, .. } = &mut source[0];
    if let Caps::CompressedVideo { width, height, .. } = caps {
        (*width, *height) = (Dim::Fixed(1920), Dim::Fixed(1080));
    }
    let file = mux(muxer, &source).await.unwrap().concat();
    let request = requests.lock().unwrap()[0].clone();
    let [sd, hd, _] = &request.keys[..] else {
        panic!("a key per rule");
    };
    assert_eq!(count(&file, &sd.kid), 0);
    assert!(count(&file, &hd.kid) > 0);
}

#[tokio::test]
async fn the_key_request_carries_the_extra_headers() {
    let headers = format!("X-Api-Key: {API_KEY}\nX-Tenant: a:b");
    let (_, requests) = encrypt(&[("key-server-headers", &headers)], 0).await;
    for header in [("x-api-key", API_KEY), ("x-tenant", "a:b")] {
        let sent = requests[0]
            .headers
            .iter()
            .filter(|(name, value)| (&name[..], &value[..]) == header)
            .count();
        assert_eq!(sent, 1, "{header:?}");
    }
    assert_eq!(requests[0].speke_version.as_deref(), Some("2.0"));

    let mux = av_mux("http://127.0.0.1:9/", &[("key-server-headers", &headers)]);
    assert_eq!(mux.get_property("key-server-headers"), None);
    assert!(!format!("{mux:?}").contains(API_KEY));
}

#[test]
fn malformed_rules_and_headers_are_refused() {
    let mut mux = av_mux("http://127.0.0.1:9/", &[]);
    mux.set_property("key-usage-rules", PropValue::Str(BY_RESOLUTION.into()))
        .unwrap();
    assert_eq!(
        mux.get_property("key-usage-rules"),
        Some(PropValue::Str(BY_RESOLUTION.into()))
    );
    for rules in [
        "VIDEO",
        "ALL:video",
        "SD+HD:video",
        ":video",
        "TEXT:text",
        "VIDEO:video,VIDEO:video:maxPixels=1",
        "VIDEO:video:maxChannels=2",
        "VIDEO:video:maxPixels=big",
        "VIDEO:video:maxPixels=1:maxPixels=2",
    ] {
        let refused = mux.set_property("key-usage-rules", PropValue::Str(rules.into()));
        assert!(refused.is_err(), "{rules}");
    }
    for headers in [
        "no colon",
        "bad name: value",
        "X-Speke-Version: 1.0",
        "Content-Type: text/plain",
    ] {
        let refused = mux.set_property("key-server-headers", PropValue::Str(headers.into()));
        assert!(refused.is_err(), "{headers}");
    }
}
