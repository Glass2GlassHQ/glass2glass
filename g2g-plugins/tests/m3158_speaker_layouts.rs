// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use launch::{fixture, launch};

struct StereoPeaks {
    left: u16,
    right: u16,
}

async fn stereo_peaks(source: &str) -> StereoPeaks {
    let buffers = launch(&format!(
        "{source} ! audioconvert ! audio/x-raw,format=S16LE,channels=2"
    ))
    .await;
    let pcm = buffers.concat();
    let samples: Vec<i16> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| i16::from_le_bytes(bytes))
        .collect();
    let peak = |channel: usize| {
        samples
            .iter()
            .skip(channel)
            .step_by(2)
            .map(|sample| sample.unsigned_abs())
            .max()
            .expect("decoded samples")
    };
    StereoPeaks {
        left: peak(0),
        right: peak(1),
    }
}

#[cfg(any(feature = "ffmpeg", all(windows, feature = "mf-aac")))]
async fn assert_center_reaches_both_speakers(file: &str, parser: &str, decoder: &str) {
    // the sine's amplitude is 4096
    const AUDIBLE_PEAK: u16 = 1_000;
    let peaks = stereo_peaks(&format!(
        "filesrc location={} ! {parser} ! {decoder}",
        fixture(file)
    ))
    .await;
    assert!(peaks.left > AUDIBLE_PEAK, "left peak {}", peaks.left);
    assert!(peaks.right > AUDIBLE_PEAK, "right peak {}", peaks.right);
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn ffmpeg_keeps_the_center_of_three_channels() {
    for (file, parser) in [
        ("ac3_3_0_center_only_48000.ac3", "ac3parse"),
        ("aac_3_0_center_only_48000.aac", "aacparse"),
    ] {
        assert_center_reaches_both_speakers(file, parser, "ffmpegaudiodec").await;
    }
}

#[cfg(all(windows, feature = "mf-aac"))]
#[tokio::test]
async fn media_foundation_keeps_the_center_of_three_channels() {
    assert_center_reaches_both_speakers("aac_3_0_center_only_48000.aac", "aacparse", "mfaacdec")
        .await;
}

#[tokio::test]
async fn filters_keep_a_back_left_speaker_on_the_left() {
    for filter in [
        "audioresample samplerate=48000",
        "audiorate",
        "audioreverse",
    ] {
        let peaks = stereo_peaks(&format!(
            "filesrc location={} ! wavparse ! {filter}",
            fixture("quad_back_left_only_8000.wav")
        ))
        .await;
        assert!(peaks.left > 0, "{filter} left");
        assert_eq!(peaks.right, 0, "{filter} right");
    }
}
