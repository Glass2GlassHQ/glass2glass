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

use g2g_core::{AsyncElement, PropValue};

use dash_fixture::{aac_caps, audio_access_units, work_dir};
use drm_fixture::{encrypting_mux, hls_sink, package_hls, widevine_pssh};

const ACCESS_UNITS: usize = 60;

#[tokio::test]
async fn the_init_segment_is_declared_before_any_key_line() {
    let dir = work_dir("m2794", "order");
    let track = dash_fixture::mux(
        encrypting_mux("cbcs", &widevine_pssh()),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;
    let mut sink = hls_sink(&dir);
    sink.set_property("key-uri", PropValue::Str("k.key".into()))
        .unwrap();
    package_hls(&mut sink, &track).await.unwrap();

    let playlist = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let lines: Vec<&str> = playlist.lines().collect();
    let position = |tag: &str| lines.iter().position(|line| line.starts_with(tag));
    let map = position("#EXT-X-MAP:").expect("a map line");
    let first_key = position("#EXT-X-KEY:").expect("a key line");
    assert!(map < first_key, "{playlist}");
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.starts_with("#EXT-X-KEY:"))
            .count(),
        2,
        "one identity and one Widevine key line: {playlist}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
