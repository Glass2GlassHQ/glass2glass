// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::Frame;
use g2g_core::time::ticks_to_ns;
use g2g_core::{AsyncElement, AudioFormat, FrameTiming, PipelinePacket};
use g2g_plugins::flacparse::FlacParse;
use g2g_plugins::typefind::elementary_audio_caps;
use g2g_plugins::wavpackparse::WavpackParse;

mod ffprobe;
mod parserfeed;
use ffprobe::fixture_path;
use parserfeed::collect_sink::CollectSink;
use parserfeed::{feed, Captured};

// ffmpeg wrote six frames of 1152 samples and one of 1088
const FLAC: &str = "flac_mono_8000.flac";
const FLAC_RATE: u32 = 8_000;
const FLAC_FRAME_SAMPLES: u64 = 1_152;

// frames that open at samples 0, 2048 and 3424
const WAVPACK: &str = "wavpack_5_1_48000.wv";
const WAVPACK_RATE: u32 = 48_000;

fn starts(out: &Captured) -> Vec<u64> {
    out.frames.iter().map(|frame| frame.timing.pts_ns).collect()
}

fn buffers(out: Captured) -> Vec<Vec<u8>> {
    out.frames
        .iter()
        .map(|frame| frame.domain.as_system_slice().unwrap().to_vec())
        .collect()
}

async fn flac_buffers() -> Vec<Vec<u8>> {
    let bytes = std::fs::read(fixture_path(FLAC)).unwrap();
    let buffers = buffers(feed(&mut FlacParse::new(), AudioFormat::Flac, &bytes).await);
    assert_eq!(buffers.len(), 8, "the header and seven frames");
    buffers
}

async fn wavpack_buffers() -> Vec<Vec<u8>> {
    let bytes = std::fs::read(fixture_path(WAVPACK)).unwrap();
    let buffers = buffers(feed(&mut WavpackParse::new(), AudioFormat::Wavpack, &bytes).await);
    assert_eq!(buffers.len(), 3);
    buffers
}

#[tokio::test]
async fn the_frames_after_a_lost_flac_frame_keep_their_times() {
    let mut buffers = flac_buffers().await;
    // the header is buffer 0, so these are frames 2 and 5
    buffers.remove(6);
    buffers.remove(3);
    let out = feed(&mut FlacParse::new(), AudioFormat::Flac, &buffers.concat()).await;
    assert_eq!(
        starts(&out)[1..],
        [0, 1, 3, 4, 6].map(|frame| ticks_to_ns(frame * FLAC_FRAME_SAMPLES, FLAC_RATE))
    );
}

#[tokio::test]
async fn the_frame_after_a_lost_wavpack_frame_keeps_its_time() {
    let mut buffers = wavpack_buffers().await;
    buffers.remove(1);
    let out = feed(
        &mut WavpackParse::new(),
        AudioFormat::Wavpack,
        &buffers.concat(),
    )
    .await;
    assert_eq!(starts(&out), [0, ticks_to_ns(3_424, WAVPACK_RATE)]);
}

async fn parse_timed(
    parser: &mut impl AsyncElement,
    format: AudioFormat,
    chunks: &[(Vec<u8>, u64)],
) -> Captured {
    parser
        .configure_pipeline(&elementary_audio_caps(format))
        .unwrap();
    let mut out = CollectSink::default();
    for (bytes, pts_ns) in chunks {
        let timing = FrameTiming {
            pts_ns: *pts_ns,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(bytes.clone(), timing, 0);
        parser
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    parser.process(PipelinePacket::Eos, &mut out).await.unwrap();
    out.into()
}

#[tokio::test]
async fn upstream_timestamps_win_over_the_numbers_in_the_stream() {
    let buffers = wavpack_buffers().await;
    let chunks = [
        (buffers[0].clone(), 5_000_000_000),
        (buffers[2].clone(), 5_040_000_000),
    ];
    let out = parse_timed(&mut WavpackParse::new(), AudioFormat::Wavpack, &chunks).await;
    assert_eq!(starts(&out), [5_000_000_000, 5_040_000_000]);
}

#[tokio::test]
async fn a_timestamp_stays_with_its_flac_frame_past_a_dropped_one() {
    const SECOND_NS: u64 = 1_000_000_000;
    let buffers = flac_buffers().await;
    let mut chunks: Vec<(Vec<u8>, u64)> = buffers[1..]
        .iter()
        .zip(10..)
        .map(|(frame, seconds)| (frame.clone(), seconds * SECOND_NS))
        .collect();
    chunks[0].0.splice(..0, buffers[0].iter().copied());
    // a broken header checksum drops this frame and the one it leaves without an end
    chunks[2].0[4] ^= 1;
    let out = parse_timed(&mut FlacParse::new(), AudioFormat::Flac, &chunks).await;
    assert_eq!(
        starts(&out)[1..],
        [10, 13, 14, 15, 16].map(|seconds| seconds * SECOND_NS)
    );
}
