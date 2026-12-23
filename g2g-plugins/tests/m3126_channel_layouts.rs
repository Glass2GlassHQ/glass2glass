// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

mod parserfeed;
use parserfeed::{run_line, slashed};

const CHANNELS: u16 = 4;
const SAMPLE_BYTES: u16 = 2;
// front left, front right, front center, back center
const FOUR_POINT_ZERO_MASK: u32 = 0x107;

fn four_channel_wav(samples: [i16; CHANNELS as usize]) -> Vec<u8> {
    const RATE: u32 = 48_000;
    const FRAMES: usize = 100;
    const EXTENSIBLE: u16 = 0xFFFE;
    const EXTENSION_LEN: u16 = 22;
    const PCM_SUBTYPE: [u8; 16] = [
        1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71,
    ];
    let block_align = CHANNELS * SAMPLE_BYTES;
    let mut format = Vec::new();
    format.extend(EXTENSIBLE.to_le_bytes());
    format.extend(CHANNELS.to_le_bytes());
    format.extend(RATE.to_le_bytes());
    format.extend((RATE * u32::from(block_align)).to_le_bytes());
    format.extend(block_align.to_le_bytes());
    format.extend((SAMPLE_BYTES * 8).to_le_bytes());
    format.extend(EXTENSION_LEN.to_le_bytes());
    format.extend((SAMPLE_BYTES * 8).to_le_bytes());
    format.extend(FOUR_POINT_ZERO_MASK.to_le_bytes());
    format.extend(PCM_SUBTYPE);
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect::<Vec<u8>>()
        .repeat(FRAMES);
    let mut body = b"WAVE".to_vec();
    for (name, chunk) in [(b"fmt ", format), (b"data", data)] {
        body.extend(name);
        body.extend((chunk.len() as u32).to_le_bytes());
        body.extend(chunk);
    }
    let mut wav = b"RIFF".to_vec();
    wav.extend((body.len() as u32).to_le_bytes());
    wav.extend(body);
    wav
}

async fn converted_frame(channel_mask: u32) -> Vec<i16> {
    let input = std::env::temp_dir().join(format!(
        "g2g_m3126_{channel_mask:x}_{}.wav",
        std::process::id()
    ));
    let output = input.with_extension("raw");
    std::fs::write(&input, four_channel_wav([1_000, 2_000, 3_000, 4_000])).unwrap();
    run_line(&format!(
        "filesrc location=\"{}\" ! wavparse ! audioconvert ! audio/x-raw,channels=4,channel-mask={channel_mask:#x} ! filesink location=\"{}\"",
        slashed(&input),
        slashed(&output)
    ))
    .await;
    let bytes = std::fs::read(&output).unwrap();
    for path in [input, output] {
        std::fs::remove_file(path).unwrap();
    }
    bytes
        .as_chunks::<{ SAMPLE_BYTES as usize }>()
        .0
        .iter()
        .take(CHANNELS.into())
        .map(|sample| i16::from_le_bytes(*sample))
        .collect()
}

#[tokio::test]
async fn audioconvert_remixes_to_other_speakers_of_the_same_count() {
    const QUAD_MASK: u32 = 0x33;
    // ffmpeg -af aformat=channel_layouts=quad on the same samples
    const EXPECTED: [i16; CHANNELS as usize] = [1_828, 2_414, 1_657, 1_657];
    let quad = converted_frame(QUAD_MASK).await;
    assert_eq!(quad.len(), EXPECTED.len());
    for (sample, expected) in quad.iter().zip(EXPECTED) {
        assert!(sample.abs_diff(expected) <= 1, "{quad:?}");
    }
}

#[tokio::test]
async fn audioconvert_leaves_the_same_speakers_alone() {
    // gst's channel-mask has the back center at bit 8, as WAV does
    let same = converted_frame(FOUR_POINT_ZERO_MASK).await;
    assert_eq!(same, [1_000, 2_000, 3_000, 4_000]);
}
