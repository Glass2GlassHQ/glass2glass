// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]

mod framemd5_common;
use framemd5_common::{decoded_i420_md5s, ffmpeg_frame_md5s, pipeline_i420_md5s};

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

#[tokio::test]
async fn enhanced_flv_video_decodes_like_ffmpeg() {
    for name in [
        "flv_hvc1_128x96.flv",
        "flv_av01_128x96.flv",
        "flv_vp09_128x96.flv",
    ] {
        let fixture = fixture(name);
        let expected = ffmpeg_frame_md5s(&fixture);
        assert_eq!(
            decoded_i420_md5s(&fixture, expected.frame_size).await,
            expected.md5s,
            "{name}"
        );
    }
}

#[tokio::test]
async fn each_multitrack_video_track_decodes_like_ffmpeg() {
    let fixture = fixture("flv_two_video_tracks_gst.flv");
    for (track, decoder) in [(0, "h264parse ! avdec_h264"), (1, "h265parse ! avdec_h265")] {
        let expected = ffmpeg_frame_md5s(&format!("{fixture}.track{track}"));
        let decode =
            format!("filesrc location={fixture} ! flvdemux name=d d.video_{track} ! {decoder}");
        assert_eq!(
            pipeline_i420_md5s(&decode, expected.frame_size).await,
            expected.md5s,
            "track {track}"
        );
    }
}
