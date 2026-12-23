// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use launch::{fixture, launch};

const QUAD_WAV: &str = "quad_back_left_only_8000.wav";
const CHANNELS: usize = 4;

#[tokio::test]
async fn a_picked_channel_has_that_channel_s_samples() {
    let source = format!(
        "filesrc location={} ! wavparse ! audio/x-raw,format=S16LE,rate=8000,channels={CHANNELS}",
        fixture(QUAD_WAV)
    );
    let interleaved = launch(&source).await.concat();
    for channel in 0..CHANNELS {
        let expected: Vec<u8> = interleaved
            .as_chunks::<{ 2 * CHANNELS }>()
            .0
            .iter()
            .flat_map(|frame| [frame[2 * channel], frame[2 * channel + 1]])
            .collect();
        let picked = launch(&format!("{source} ! deinterleave channel={channel}"))
            .await
            .concat();
        assert!(picked == expected, "channel {channel}");
    }
}
