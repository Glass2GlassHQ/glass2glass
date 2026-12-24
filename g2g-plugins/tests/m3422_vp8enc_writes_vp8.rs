// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "vpx"))]

#[path = "common/launch.rs"]
mod launch;

use launch::launch;

#[tokio::test]
async fn vp8enc_writes_vp8() {
    const VP8_KEYFRAME_START_CODE: [u8; 3] = [0x9d, 0x01, 0x2a];
    let frames = launch("videotestsrc num-buffers=1 ! videoconvert ! vp8enc").await;
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0][3..6], VP8_KEYFRAME_START_CODE);
}
