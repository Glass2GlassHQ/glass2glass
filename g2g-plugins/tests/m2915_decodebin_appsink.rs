// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "aac-decode"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;

use std::path::Path;

use launch::{file_uri, fixture, launch};

#[tokio::test]
async fn an_appsink_right_after_a_bin_receives_the_stream() {
    let path = fixture("av_h264_aac.mp4");
    let uri = file_uri(Path::new(&path));
    for bin in [
        format!("filesrc location={path} ! decodebin current-audio=0"),
        format!("filesrc location={path} ! parsebin"),
        format!("uridecodebin uri={uri} name=d d.audio_0"),
    ] {
        let through_identity = launch(&format!("{bin} ! identity")).await;
        assert!(!through_identity.is_empty(), "{bin}");
        assert!(launch(&bin).await == through_identity, "{bin}");
    }
}
