// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use g2g_core::{AudioFormat, Caps};
use g2g_plugins::mxfdemux::forwardable_tracks;
use launch::{fixture, launch, try_launch_sinks};

// written by tools/mxf-fixtures.sh
const FILE: &str = "mxf_alaw_gst.mxf";
const SAMPLES: usize = 4800;

fn read(suffix: &str) -> Vec<u8> {
    std::fs::read(fixture(&format!("{FILE}{suffix}"))).unwrap()
}

#[tokio::test]
async fn alaw_sound_leaves_the_demuxer_as_ffmpeg_copies_it() {
    let file = read("");
    let tracks = forwardable_tracks(&file);
    assert_eq!(tracks.len(), 1);
    assert!(matches!(
        tracks[0].caps,
        Caps::Audio {
            format: AudioFormat::Alaw,
            channels: 1,
            sample_rate: 8000,
            ..
        }
    ));
    let expected = read(".a.data");
    assert_eq!(expected.len(), SAMPLES);
    for demuxer in ["mxfdemux stream=alaw", "mxfdemux name=d d.audio_0"] {
        let pieces = launch(&format!("filesrc location={} ! {demuxer}", fixture(FILE))).await;
        assert!(pieces.concat() == expected, "{demuxer}");
    }
}

#[tokio::test]
async fn decodebin_decodes_it_to_ffmpegs_pcm() {
    let line = format!("filesrc location={} ! decodebin ! {{sink}}", fixture(FILE));
    let decoded = try_launch_sinks(&line).await.unwrap().concat().concat();
    assert!(decoded == read(".s16le"));
}
