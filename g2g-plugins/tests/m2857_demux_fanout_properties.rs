// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/encrypted_av_file.rs"]
mod encrypted_av_file;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;

use g2g_core::runtime::{parse_launch, ParseError};
use g2g_plugins::registry::default_registry;

use dash_fixture::work_dir;
use drm_fixture::{KEY, KID};
use encrypted_av_file::{av_file, GPAC_FILES};
use launch::{fixture, try_launch_sinks};

const BRANCHES: &str = "d.video_0 ! {sink} d.audio_0 ! {sink}";

#[tokio::test]
async fn a_multi_branch_qtdemux_decrypts_with_the_keys_set_on_it() {
    let dir = work_dir("m2857", "fanout");
    let clear = av_file(&dir, "none").await;
    let clear_line = format!("filesrc location={clear} ! qtdemux name=d {BRANCHES}");
    let clear_packets = try_launch_sinks(&clear_line).await.unwrap();
    assert!(clear_packets.iter().all(|packets| !packets.is_empty()));
    for scheme in ["cenc", "cbcs"] {
        let file = av_file(&dir, scheme).await;
        let with = |properties: &str| {
            format!("filesrc location={file} ! qtdemux name=d {properties} {BRANCHES}")
        };
        for keys in [
            format!("decryption-key={KEY}"),
            format!("decryption-keys={KID}:{KEY}"),
        ] {
            let packets = try_launch_sinks(&with(&keys)).await.unwrap();
            assert_eq!(packets, clear_packets, "{scheme} {keys}");
        }
        assert!(try_launch_sinks(&with("")).await.is_err(), "{scheme}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_multi_branch_qtdemux_decrypts_files_with_no_senc() {
    let line = |file: &str, keys: &str| {
        format!(
            "filesrc location={} ! qtdemux name=d {keys} {BRANCHES}",
            fixture(file)
        )
    };
    let clear = try_launch_sinks(&line("av_h264_aac.mp4", ""))
        .await
        .unwrap();
    let keys = format!("decryption-keys={KID}:{KEY}");
    for file in GPAC_FILES {
        assert!(
            try_launch_sinks(&line(file, &keys)).await.unwrap() == clear,
            "{file}"
        );
        assert!(try_launch_sinks(&line(file, "")).await.is_err(), "{file}");
    }
}

#[tokio::test]
async fn a_named_pad_qtdemux_drops_the_tiles_set_on_it() {
    let file = fixture("h265_320x192_tiles_2x2_gpac.mp4");
    let demuxed = |demux: &str| format!("filesrc location={file} ! qtdemux {demux} ! {{sink}}");
    let one_output = try_launch_sinks(&demuxed("tile-drop=0,3")).await.unwrap();
    let named_pad = try_launch_sinks(&demuxed("name=d tile-drop=0,3 d.video_0"))
        .await
        .unwrap();
    let whole = try_launch_sinks(&demuxed("name=d d.video_0"))
        .await
        .unwrap();
    assert!(named_pad == one_output);
    assert!(named_pad != whole);
}

#[tokio::test]
async fn a_multi_branch_demux_refuses_a_property_it_lacks() {
    let dir = work_dir("m2857", "unknown");
    let file = av_file(&dir, "none").await;
    let line = format!("filesrc location={file} ! qtdemux name=d no-such-property=1 {BRANCHES}")
        .replace("{sink}", "fakesink");
    let error = parse_launch(&default_registry(), &line).unwrap_err();
    assert!(
        matches!(&error, ParseError::UnknownProperty { key, .. } if key == "no-such-property"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
