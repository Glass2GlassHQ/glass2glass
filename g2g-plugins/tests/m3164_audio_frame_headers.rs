// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use launch::{fixture, launch};

const PCE_ADTS: &str = "aac_2_1_first_frame_pce_48000.aac";
// ffprobe's packet count
const PCE_FRAMES: usize = 11;

#[cfg(feature = "opus")]
#[tokio::test]
async fn opus_packets_of_one_pes_leave_no_gap_to_conceal() {
    // ffprobe's packet count, each packet 20 ms of mono S16 at 48 kHz
    const PACKETS: usize = 26;
    const PACKET_PCM_BYTES: usize = 960 * 2;
    let pcm = launch(&format!(
        "filesrc location={} ! tsdemux ! opusdec plc=true ! audio/x-raw,format=S16LE",
        fixture("opus_mono_five_packets_per_pes.ts")
    ))
    .await
    .concat();
    assert_eq!(pcm.len(), PACKETS * PACKET_PCM_BYTES);
}

#[tokio::test]
async fn adts_with_its_program_config_in_the_first_frame_is_split() {
    let path = fixture(PCE_ADTS);
    let frames = launch(&format!("filesrc location={path} ! aacparse")).await;
    assert_eq!(frames.len(), PCE_FRAMES);
    let file = std::fs::read(path).expect("the fixture");
    assert!(frames.concat() == file);
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn adts_with_its_program_config_in_the_first_frame_decodes() {
    const PCM_BYTES: usize = PCE_FRAMES * 1_024 * 3 * 2;
    let sources = [
        format!("filesrc location={} ! aacparse", fixture(PCE_ADTS)),
        format!(
            "filesrc location={} ! tsdemux",
            fixture("aac_2_1_first_frame_pce_48000.ts")
        ),
    ];
    for source in sources {
        let pcm = launch(&format!("{source} ! ffmpegaudiodec")).await.concat();
        assert_eq!(pcm.len(), PCM_BYTES, "{source}");
    }
}
