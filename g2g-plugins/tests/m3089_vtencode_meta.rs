// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "macos", feature = "vtencode", feature = "metadata"))]

#[path = "common/encoder_meta.rs"]
mod encoder_meta;
use encoder_meta::assert_meta_stays_on_its_picture;

use g2g_core::VideoCodec;
use g2g_plugins::vtencode::VtEncode;

#[tokio::test]
async fn an_h264_encoder_keeps_captions_and_hdr10_plus_on_their_picture() {
    assert_meta_stays_on_its_picture(VtEncode::h264(), VideoCodec::H264).await;
}

#[tokio::test]
async fn an_h265_encoder_keeps_captions_and_hdr10_plus_on_their_picture() {
    assert_meta_stays_on_its_picture(VtEncode::h265(), VideoCodec::H265).await;
}
