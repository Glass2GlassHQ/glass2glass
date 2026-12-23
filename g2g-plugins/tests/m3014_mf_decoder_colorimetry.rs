// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-decode"))]

#[path = "common/picture_colorimetry.rs"]
mod picture_colorimetry;
use picture_colorimetry::assert_decoded_colorimetry;

use g2g_core::runtime::GraphNode;
use g2g_core::Colorimetry;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::mfdecode::MfDecode;

#[tokio::test]
async fn decoded_pictures_have_the_colorimetry_of_the_stream() {
    for (clip, expected) in [
        ("h264_640x480_bt709.h264", Colorimetry::BT709),
        ("h264_640x480.h264", Colorimetry::UNKNOWN),
    ] {
        let elements = vec![
            GraphNode::element(H264Parse::new()),
            GraphNode::element(MfDecode::new()),
        ];
        assert_decoded_colorimetry(clip, (640, 480), elements, expected).await;
    }
}
