// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "std",
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]

mod framemd5_common;
use framemd5_common::{decoded_md5s, ffmpeg_frame_md5s, pipeline_md5s};

const ELEMENTARY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h266_322x182_main10.266"
);
const MP4: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h266_322x182_main10_ffmpeg.mp4"
);
// the stream is Main 10, which libavcodec decodes to 10-bit planar 4:2:0
const DECODED_FORMAT: &str = "I420_10LE";

#[tokio::test]
async fn ffmpegdec_decodes_a_vvc_stream_like_ffmpeg() {
    let expected = ffmpeg_frame_md5s(ELEMENTARY);
    let decoded = pipeline_md5s(
        &format!("filesrc location={ELEMENTARY} ! h266parse ! ffmpegdec"),
        DECODED_FORMAT,
        expected.frame_size,
    )
    .await;
    assert_eq!(decoded, expected.md5s);
}

#[tokio::test]
async fn decodebin_plugs_a_vvc_decoder_for_an_mp4() {
    // ffmpeg's mp4 muxer wrote an edit list that cuts one picture of the stream
    let expected = ffmpeg_frame_md5s(MP4);
    let decoded = decoded_md5s(MP4, DECODED_FORMAT, expected.frame_size).await;
    assert_eq!(decoded, expected.md5s);
}
