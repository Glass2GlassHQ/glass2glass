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
#[path = "common/hls_ts_fixture.rs"]
mod hls_ts_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use hls_ts_fixture::{clear_segments, clear_units, serve_playlist};
use launch::try_launch_sinks;
use sample_aes_fixture::unit_bytes;

#[tokio::test]
async fn named_pads_behind_a_network_source_carry_their_kind_into_an_any_caps_sink() {
    let origin = serve_playlist(clear_segments(1).await);
    let source = format!("hlssrc location={origin}/index.m3u8 ! tsdemux name=d");
    let clear = clear_units();
    let [video, audio] = [&clear.video, &clear.audio].map(|units| unit_bytes(units).concat());

    for (line, expected) in [
        ("d.video_0 ! {sink} d.audio_0 ! {sink}", [&video, &audio]),
        ("d.audio_0 ! {sink} d.video_0 ! {sink}", [&audio, &video]),
        (
            "d.video_0 ! h264parse ! {sink} d.audio_0 ! {sink}",
            [&video, &audio],
        ),
    ] {
        let received = try_launch_sinks(&format!("{source} {line}")).await.unwrap();
        let received: Vec<Vec<u8>> = received.iter().map(|units| units.concat()).collect();
        assert!(
            received.iter().eq(expected),
            "{line}: {:?} bytes",
            received.iter().map(Vec::len).collect::<Vec<_>>()
        );
    }
}
