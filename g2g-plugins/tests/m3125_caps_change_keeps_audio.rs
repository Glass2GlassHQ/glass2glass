// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

#[path = "common/runner_order.rs"]
mod runner_order;
use runner_order::RunnerOrder;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::time::ticks_to_ns;
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, Segment};
use g2g_plugins::audiobuffersplit::AudioBufferSplit;
use g2g_plugins::scaletempo::ScaleTempo;

const FIRST_RATE: u32 = 48_000;
const SECOND_RATE: u32 = 44_100;

fn mono_caps(sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn pcm(samples: u64, pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    let bytes = vec![0; samples as usize * size_of::<i16>()];
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

async fn change_caps(
    element: &mut RunnerOrder<impl AsyncElement>,
    sample_rate: u32,
    out: &mut CollectSink,
) {
    element
        .process(PipelinePacket::CapsChanged(mono_caps(sample_rate)), out)
        .await
        .unwrap();
}

// (pts, samples) of the frames under each caps
fn frames_by_rate(out: &CollectSink) -> Vec<(u32, Vec<(u64, u64)>)> {
    let mut by_rate = Vec::new();
    for packet in &out.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::Audio { sample_rate, .. }) => {
                by_rate.push((*sample_rate, Vec::new()));
            }
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice().unwrap();
                let (_, frames) = by_rate.last_mut().expect("caps come first");
                frames.push((frame.timing.pts_ns, (bytes.len() / size_of::<i16>()) as u64));
            }
            _ => {}
        }
    }
    by_rate
}

#[tokio::test]
async fn scaletempo_plays_its_queue_out_before_new_caps() {
    const PLAYBACK_RATE: u64 = 2;
    const SECONDS: u64 = 2;
    // the samples left over from the last stride go out unstretched
    const LONGEST_REST_NS: u64 = 36_000_000;
    let mut element = RunnerOrder::new(ScaleTempo::new());
    let mut out = CollectSink::default();
    element.configure_pipeline(&mono_caps(FIRST_RATE)).unwrap();
    let segment = Segment {
        rate: PLAYBACK_RATE as f64,
        ..Segment::new()
    };
    let change_ns = ticks_to_ns(SECONDS, 1);
    for packet in [
        PipelinePacket::Segment(segment),
        pcm(SECONDS * u64::from(FIRST_RATE), 0),
    ] {
        element.process(packet, &mut out).await.unwrap();
    }
    change_caps(&mut element, SECOND_RATE, &mut out).await;
    for packet in [
        pcm(SECONDS * u64::from(SECOND_RATE), change_ns),
        PipelinePacket::Eos,
    ] {
        element.process(packet, &mut out).await.unwrap();
    }

    let by_rate = frames_by_rate(&out);
    let rates: Vec<u32> = by_rate.iter().map(|(rate, _)| *rate).collect();
    assert_eq!(rates, [FIRST_RATE, SECOND_RATE]);
    let (last_pts_ns, last_samples) = *by_rate[0].1.last().unwrap();
    let first_end_ns = last_pts_ns + ticks_to_ns(last_samples, FIRST_RATE);
    let presented_ns = change_ns / PLAYBACK_RATE;
    assert!(
        (presented_ns..=presented_ns + LONGEST_REST_NS).contains(&first_end_ns),
        "the first {change_ns} ns end at {first_end_ns}"
    );
    assert_eq!(by_rate[1].1[0].0, presented_ns);
}

#[tokio::test]
async fn audiobuffersplit_sends_its_partial_buffer_before_new_caps() {
    const SAMPLES: u64 = 10_000;
    const HALF_SECOND: u64 = SECOND_RATE as u64 / 2;
    for (strict, first_frames) in [(false, vec![(0, SAMPLES)]), (true, Vec::new())] {
        let split = AudioBufferSplit::new()
            .with_output_buffer_duration(1, 2)
            .with_strict_buffer_size(strict);
        let mut element = RunnerOrder::new(split);
        let mut out = CollectSink::default();
        element.configure_pipeline(&mono_caps(FIRST_RATE)).unwrap();
        element.process(pcm(SAMPLES, 0), &mut out).await.unwrap();
        change_caps(&mut element, SECOND_RATE, &mut out).await;
        let change_ns = ticks_to_ns(SAMPLES, FIRST_RATE);
        for packet in [pcm(HALF_SECOND, change_ns), PipelinePacket::Eos] {
            element.process(packet, &mut out).await.unwrap();
        }
        let mut expected = vec![(SECOND_RATE, vec![(change_ns, HALF_SECOND)])];
        if !first_frames.is_empty() {
            expected.insert(0, (FIRST_RATE, first_frames));
        }
        assert_eq!(
            frames_by_rate(&out),
            expected,
            "strict-buffer-size={strict}"
        );
    }
}
