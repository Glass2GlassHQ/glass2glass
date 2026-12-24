// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(
    feature = "ffmpeg",
    all(target_os = "windows", feature = "mf-aac"),
    all(target_os = "macos", feature = "audiotoolbox-aac")
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/runner_order.rs"]
mod runner_order;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout};
use runner_order::RunnerOrder;

const SAMPLE_RATE: u32 = 48_000;
const BUFFER_SAMPLES: usize = 4_800;
const BUFFER_NS: u64 = 100_000_000;
const BUFFERS: u64 = 5;
const AAC_FRAME_NS: u64 = 1_024 * 1_000_000_000 / SAMPLE_RATE as u64;

async fn encode(
    encoder: &mut RunnerOrder<impl AsyncElement>,
    start_ns: u64,
    end: PipelinePacket,
    sink: &mut CollectSink,
) {
    for index in 0..BUFFERS {
        let timing = FrameTiming {
            pts_ns: start_ns + index * BUFFER_NS,
            ..FrameTiming::default()
        };
        let silence = vec![0; BUFFER_SAMPLES * size_of::<i16>()];
        let frame = Frame::from_system_bytes(silence, timing, index);
        encoder
            .process(PipelinePacket::DataFrame(frame), sink)
            .await
            .expect("encode");
    }
    encoder.process(end, sink).await.expect("end");
}

fn unit_times(packets: &[PipelinePacket]) -> Vec<u64> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
            _ => None,
        })
        .collect()
}

async fn assert_keeps_input_timestamps(encoder: impl AsyncElement) {
    const FIRST_START_NS: u64 = 1_400_000_000;
    const SEEK_TARGET_NS: u64 = 700_000_000;
    // an encoder adds a partial unit and its delay
    const TOLERANCE_NS: u64 = 3 * AAC_FRAME_NS;
    let caps = Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: SAMPLE_RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let mut encoder = RunnerOrder::new(encoder);
    encoder.configure_pipeline(&caps).expect("configure");
    let mut sink = CollectSink::default();
    encode(
        &mut encoder,
        FIRST_START_NS,
        PipelinePacket::Flush,
        &mut sink,
    )
    .await;
    assert_eq!(unit_times(&sink.packets).first(), Some(&FIRST_START_NS));

    let mut sink = CollectSink::default();
    encode(&mut encoder, SEEK_TARGET_NS, PipelinePacket::Eos, &mut sink).await;
    let times = unit_times(&sink.packets);
    assert_eq!(times.first(), Some(&SEEK_TARGET_NS));
    let end_ns = SEEK_TARGET_NS + BUFFERS * BUFFER_NS;
    let last = *times.last().expect("coded audio");
    assert!(
        last.abs_diff(end_ns) <= TOLERANCE_NS,
        "the audio ends at {end_ns}, its last access unit is at {last}"
    );
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn ffmpeg_aac_keeps_the_timestamps_of_its_input() {
    assert_keeps_input_timestamps(g2g_plugins::ffmpegaacenc::FfmpegAacEnc::new()).await;
}

#[cfg(all(target_os = "windows", feature = "mf-aac"))]
#[tokio::test]
async fn media_foundation_aac_keeps_the_timestamps_of_its_input() {
    assert_keeps_input_timestamps(g2g_plugins::mfaacencode::MfAacEncode::new()).await;
}

#[cfg(all(target_os = "macos", feature = "audiotoolbox-aac"))]
#[tokio::test]
async fn audio_toolbox_aac_keeps_the_timestamps_of_its_input() {
    assert_keeps_input_timestamps(g2g_plugins::atenc::AtEnc::new()).await;
}
