// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(
    feature = "ffmpeg",
    feature = "mp3-encode",
    feature = "opus",
    all(target_os = "windows", feature = "mf-aac"),
    all(target_os = "macos", feature = "audiotoolbox-aac")
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/runner_order.rs"]
mod runner_order;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, Segment};
use runner_order::RunnerOrder;

const SAMPLE_RATE: u32 = 48_000;
const BUFFER_SAMPLES: usize = 4_800;
const BUFFER_NS: u64 = 100_000_000;
const BUFFERS: u64 = 5;
const FIRST_NS: u64 = 1_000_000_000;
const FIRST_END_NS: u64 = FIRST_NS + BUFFERS * BUFFER_NS;
const SECOND_NS: u64 = 3_000_000_000;
// a stream ends on a padded unit and the encoder's delay
const LONGEST_TAIL_NS: u64 = 100_000_000;

fn pcm(pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    let silence = vec![0; BUFFER_SAMPLES * size_of::<i16>()];
    PipelinePacket::DataFrame(Frame::from_system_bytes(silence, timing, 0))
}

fn buffers_from(start_ns: u64) -> impl Iterator<Item = u64> {
    (0..BUFFERS).map(move |index| start_ns + index * BUFFER_NS)
}

async fn unit_times(encoder: impl AsyncElement, packets: Vec<PipelinePacket>) -> Vec<u64> {
    let caps = Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: SAMPLE_RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let mut encoder = RunnerOrder::new(encoder);
    encoder.configure_pipeline(&caps).expect("configure");
    let mut sink = CollectSink::default();
    for packet in packets {
        encoder.process(packet, &mut sink).await.expect("process");
    }
    encoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("end");
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
            _ => None,
        })
        .collect()
}

fn assert_streams_start_at(times: &[u64], second_ns: u64) {
    let restart = times
        .windows(2)
        .position(|pair| pair[1].abs_diff(pair[0]) > LONGEST_TAIL_NS)
        .expect("the gap stays")
        + 1;
    assert_eq!(times[0], FIRST_NS);
    assert_eq!(times[restart], second_ns);
    let last_ns = times[restart - 1];
    assert!(
        (FIRST_END_NS - LONGEST_TAIL_NS..=FIRST_END_NS + LONGEST_TAIL_NS).contains(&last_ns),
        "the audio before the gap ends at {last_ns}"
    );
}

async fn assert_keeps_gaps_and_ignores_jitter<E: AsyncElement>(new_encoder: impl Fn() -> E) {
    const JITTER_NS: u64 = 30_000_000;
    let gapped = buffers_from(FIRST_NS)
        .chain(buffers_from(SECOND_NS))
        .map(pcm)
        .collect();
    assert_streams_start_at(&unit_times(new_encoder(), gapped).await, SECOND_NS);

    let looped = Segment {
        base: FIRST_END_NS,
        ..Segment::new()
    };
    let mut replayed: Vec<PipelinePacket> = buffers_from(FIRST_NS).map(pcm).collect();
    replayed.push(PipelinePacket::Segment(looped));
    replayed.extend(buffers_from(0).map(pcm));
    assert_streams_start_at(&unit_times(new_encoder(), replayed).await, 0);

    let steady = buffers_from(FIRST_NS).map(pcm).collect();
    let jittered = buffers_from(FIRST_NS)
        .enumerate()
        .map(|(index, pts_ns)| pcm(pts_ns + index as u64 % 2 * JITTER_NS))
        .collect();
    assert_eq!(
        unit_times(new_encoder(), jittered).await,
        unit_times(new_encoder(), steady).await
    );
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn ffmpeg_aac() {
    assert_keeps_gaps_and_ignores_jitter(g2g_plugins::ffmpegaacenc::FfmpegAacEnc::new).await;
}

#[cfg(all(target_os = "windows", feature = "mf-aac"))]
#[tokio::test]
async fn media_foundation_aac() {
    assert_keeps_gaps_and_ignores_jitter(g2g_plugins::mfaacencode::MfAacEncode::new).await;
}

#[cfg(all(target_os = "macos", feature = "audiotoolbox-aac"))]
#[tokio::test]
async fn audio_toolbox_aac() {
    assert_keeps_gaps_and_ignores_jitter(g2g_plugins::atenc::AtEnc::new).await;
}

#[cfg(feature = "opus")]
#[tokio::test]
async fn opus() {
    assert_keeps_gaps_and_ignores_jitter(g2g_plugins::opusenc::OpusEnc::new).await;
}

#[cfg(feature = "mp3-encode")]
#[tokio::test]
async fn lame_mp3() {
    use g2g_plugins::lamemp3enc::{missing_library, LameMp3Enc};
    if let Some(library) = missing_library() {
        eprintln!("skipping: {library} is not installed");
        return;
    }
    assert_keeps_gaps_and_ignores_jitter(LameMp3Enc::new).await;
}
