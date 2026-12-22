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

use std::path::Path;

use g2g_core::frame::FrameTiming;
use g2g_core::runtime::SourceLoop;
use g2g_core::{AsyncElement, ByteStreamEncoding, PropValue};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::hls::{parse, MediaPlaylist, Playlist, SegmentKey};
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::textencoding::{hex_decode, hex_encode};

use dash_fixture::{aac_caps, audio_access_units, work_dir};
use drm_fixture::{
    both_widevine_boxes, demux_first_stream, hls_sink, key_pairs, package_hls, rotating_mux,
    ByteQueue, KEY, KID, KID_BYTES, ROTATION_ACCESS_UNITS, SECOND_KEY, SECOND_KID,
};
use hls_mux_fixture::{bytestream, frame, NullSink};

const KEY_URI: &str = "$KID$.key";
const FAIRPLAY_URI: &str = "skd://keys.example/$KID$";
const FAIRPLAY_KEY_FORMAT: &str = "com.apple.streamingkeydelivery";
const PART_TARGET_MS: u64 = 500;
const CHUNK_DURATION_MS: u64 = 400;

async fn track(mux: Mp4MuxN) -> Vec<(Vec<u8>, FrameTiming)> {
    dash_fixture::mux(mux, &aac_caps(), &audio_access_units(ROTATION_ACCESS_UNITS)).await
}

fn keyed_sink(dir: &Path, property: &str, uri: &str) -> HlsSink {
    let mut sink = hls_sink(dir);
    sink.set_property(property, PropValue::Str(uri.into()))
        .unwrap();
    sink
}

fn read_playlist(dir: &Path) -> MediaPlaylist {
    let text = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("expected a media playlist: {text}");
    };
    playlist
}

fn key_of_format<'a>(segment_keys: &'a [SegmentKey], format: Option<&str>) -> &'a SegmentKey {
    segment_keys
        .iter()
        .find(|key| key.key_format.as_deref() == format)
        .unwrap_or_else(|| panic!("no key with KEYFORMAT {format:?}"))
}

#[tokio::test]
async fn hlssrc_fetches_each_crypto_period_key_from_its_own_uri() {
    let dir = work_dir("m2795", "identity");
    let clear = demux_first_stream(
        &dash_fixture::concat(&track(dash_fixture::cmaf_mux()).await),
        None,
    )
    .await;
    let mut sink = keyed_sink(&dir, "key-uri", KEY_URI);
    package_hls(
        &mut sink,
        &track(rotating_mux("cbcs", &key_pairs(), &[])).await,
    )
    .await
    .unwrap();

    let playlist = read_playlist(&dir);
    let identity: Vec<(String, Option<[u8; 16]>)> = playlist
        .segments
        .iter()
        .map(|segment| {
            let key = key_of_format(&segment.keys, None);
            (key.uri.clone(), key.key_id)
        })
        .collect();
    let second_kid = hex_encode(&SECOND_KID);
    assert_eq!(
        identity,
        [
            (format!("{KID}.key"), Some(KID_BYTES)),
            (format!("{second_kid}.key"), Some(SECOND_KID)),
        ]
    );

    std::fs::write(dir.join(format!("{KID}.key")), hex_decode(KEY).unwrap()).unwrap();
    std::fs::write(dir.join(format!("{second_kid}.key")), SECOND_KEY).unwrap();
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
async fn fairplay_names_each_key_by_its_kid() {
    let dir = work_dir("m2795", "fairplay");
    let rotating = track(rotating_mux("cbcs", &key_pairs(), &[])).await;
    let mut sink = keyed_sink(&dir, "fairplay-key-uri", FAIRPLAY_URI);
    package_hls(&mut sink, &rotating).await.unwrap();
    let uris: Vec<String> = read_playlist(&dir)
        .segments
        .iter()
        .map(|segment| {
            key_of_format(&segment.keys, Some(FAIRPLAY_KEY_FORMAT))
                .uri
                .clone()
        })
        .collect();
    assert_eq!(
        uris,
        [
            format!("skd://keys.example/{KID}"),
            format!("skd://keys.example/{}", hex_encode(&SECOND_KID)),
        ]
    );

    let mut one_uri = keyed_sink(&dir, "fairplay-key-uri", "skd://keys.example/one");
    assert!(package_hls(&mut one_uri, &rotating).await.is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_parts_of_a_segment_follow_the_key_line_of_its_period() {
    let dir = work_dir("m2795", "parts");
    let mux = rotating_mux("cbcs", &key_pairs(), &both_widevine_boxes())
        .with_chunk_duration_ms(CHUNK_DURATION_MS);
    let mut sink = keyed_sink(&dir, "key-uri", KEY_URI);
    sink.set_property("part-target", PropValue::Uint(PART_TARGET_MS))
        .unwrap();
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    for (bytes, timing) in track(mux).await {
        sink.process(frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }

    let playlist = read_playlist(&dir);
    let [whole, open] = &playlist.segments[..] else {
        panic!("one whole segment and one being written");
    };
    assert!(open.incomplete() && !open.parts.is_empty());
    assert_eq!(key_of_format(&whole.keys, None).key_id, Some(KID_BYTES));
    assert_eq!(key_of_format(&open.keys, None).key_id, Some(SECOND_KID));

    let text = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let line_with = |needle: &str| {
        lines
            .iter()
            .position(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("no line with {needle}: {text}"))
    };
    let second_key_line = line_with(&format!("KEYID=0x{}", hex_encode(&SECOND_KID)));
    let first_part_line = line_with(&open.parts[0].uri);
    let last_whole_line = line_with(&whole.uri);
    assert!(
        last_whole_line < second_key_line && second_key_line < first_part_line,
        "{text}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_segment_spanning_two_crypto_periods_fails() {
    let dir = work_dir("m2795", "straddle");
    let mut sink = keyed_sink(&dir, "key-uri", KEY_URI).with_target_duration(2);
    let rotating = track(rotating_mux("cenc", &key_pairs(), &[])).await;
    assert!(package_hls(&mut sink, &rotating).await.is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
