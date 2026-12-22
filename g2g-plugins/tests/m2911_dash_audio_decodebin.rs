// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "mp4-cenc",
    feature = "dash",
    feature = "hls",
    feature = "aac-decode",
    any(
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "windows", feature = "mf-decode")
    )
))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use dash_fixture::work_dir;
use launch::{launch, APPSINK_SPACER};
use separate_audio::{package, source_tracks, CONTAINERS};

const LOUD_SAMPLE: u16 = 1_000;

fn is_audible(packets: &[Vec<u8>]) -> bool {
    let mut samples = packets.iter().flat_map(|packet| packet.as_chunks().0);
    samples.any(|sample| i16::from_le_bytes(*sample).unsigned_abs() > LOUD_SAMPLE)
}

#[tokio::test]
async fn decodebin_decodes_the_audio_adaptation_set_dashsrc_plays() {
    let tracks = source_tracks().await;
    for (encoding, demuxer) in CONTAINERS.into_iter().zip(["qtdemux", "tsdemux"]) {
        let dir = work_dir("m2911", &format!("{encoding:?}"));
        let source = format!(
            "dashsrc location={} content-type=audio",
            package(&dir, encoding, &tracks, &["eng"]).await
        );
        let named = launch(&format!(
            "{source} ! {demuxer} stream=aac ! aacparse ! decodebin ! {APPSINK_SPACER}"
        ))
        .await;
        assert!(is_audible(&named), "{encoding:?}");
        for bin in ["decodebin", &format!("{demuxer} ! decodebin")] {
            let decoded = launch(&format!("{source} ! {bin} ! {APPSINK_SPACER}")).await;
            assert!(decoded == named, "{encoding:?} {bin}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
