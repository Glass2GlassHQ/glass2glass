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

use g2g_core::runtime::SourceLoop;
use g2g_core::{AsyncElement, ByteStreamEncoding, PropValue};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::mpd::MP4_PROTECTION_SCHEME;
use g2g_plugins::textencoding::base64_decode;

use dash_fixture::{dash_sink, package, read_mpd, work_dir};
use drm_fixture::{
    cmaf_track, demux_first_stream, hls_sink, package_hls, ByteQueue, KEY, KID, KID_BYTES,
    TARGET_DURATION_SECS,
};
use hls_mux_fixture::bytestream;

const KEY_BYTES: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
const KID_UUID: &str = "10213243-5465-7687-98a9-bacbdcedfe0f";
const COMMON_SYSTEM_URN: &str = "urn:uuid:1077efec-c0b2-4d02-ace3-3c1e52e2fb4b";
const KEY_FILE: &str = "k.key";

#[tokio::test]
async fn hlssrc_plays_a_cbcs_hls_stream_back_to_the_clear_access_units() {
    let dir = work_dir("m2784", "hls");
    let clear = demux_first_stream(&dash_fixture::concat(&cmaf_track("none").await), None).await;
    let mut sink = hls_sink(&dir);
    sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    package_hls(&mut sink, &cmaf_track("cbcs").await)
        .await
        .unwrap();
    std::fs::write(dir.join(KEY_FILE), KEY_BYTES).unwrap();

    let playlist = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let key_tag = format!("#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"{KEY_FILE}\",KEYID=0x{KID}");
    assert!(playlist.contains(&key_tag), "{playlist}");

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
async fn hlssink_refuses_what_it_cannot_signal() {
    let dir = work_dir("m2784", "hls-refusals");
    let without_key_uri = package_hls(&mut hls_sink(&dir), &cmaf_track("cbcs").await).await;
    assert!(without_key_uri.is_err());

    let mut ts_sink = hls_sink(&dir);
    ts_sink
        .set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    assert!(ts_sink
        .configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_mpd_names_the_scheme_key_id_and_original_codec() {
    for scheme in ["cenc", "cbcs"] {
        let dir = work_dir("m2784", scheme);
        let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
        package(&mut sink, &[cmaf_track(scheme).await]).await;
        let mpd = read_mpd(&dir);
        let set = &mpd.periods[0].adaptation_sets[0];
        let representation = &set.representations[0];
        assert!(representation
            .codecs
            .as_deref()
            .unwrap()
            .starts_with("avc1."));
        let protections = &set.content_protections;
        let mp4protection = protections
            .iter()
            .find(|p| p.scheme_id_uri == MP4_PROTECTION_SCHEME)
            .unwrap();
        assert_eq!(mp4protection.value.as_deref(), Some(scheme));
        assert_eq!(mp4protection.default_kid.as_deref(), Some(KID_UUID));
        let common = protections
            .iter()
            .find(|p| p.scheme_id_uri == COMMON_SYSTEM_URN)
            .unwrap();
        let pssh = base64_decode(common.pssh.as_deref().unwrap()).unwrap();
        assert_eq!(&pssh[4..8], b"pssh");
        assert!(pssh.windows(16).any(|w| w == KID_BYTES));
        let mpd_text = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
        assert!(!mpd_text.contains(KEY), "the MPD never carries the key");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
