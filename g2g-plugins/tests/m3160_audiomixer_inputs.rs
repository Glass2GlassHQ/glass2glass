// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, Caps, ChannelLayout, MultiInputElement};
use g2g_plugins::audiomixer::AudioMixer;
use launch::try_launch;

// one sample frame lasts a millisecond
const RATE: u32 = 1_000;
const MS: u64 = 1_000_000;

fn mixer(inputs: usize) -> AudioMixer {
    AudioMixer::new(
        inputs,
        Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 1,
            sample_rate: RATE,
            channel_layout: ChannelLayout::UNSPECIFIED,
        },
    )
}

fn frame(pts_ns: u64, samples: &[i16]) -> PipelinePacket {
    let bytes = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

async fn mixed(
    mixer: &mut AudioMixer,
    packets: impl IntoIterator<Item = (usize, PipelinePacket)>,
) -> Vec<(u64, Vec<i16>)> {
    let mut sink = CollectSink::default();
    for (input, packet) in packets {
        mixer
            .process(input, packet, &mut sink)
            .await
            .expect("process");
    }
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice().expect("system");
                let samples = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&sample| i16::from_le_bytes(sample))
                    .collect();
                Some((frame.timing.pts_ns / MS, samples))
            }
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn an_input_at_another_rate_or_channel_count_is_refused() {
    for (rate, channels) in [(44_100, 2), (48_000, 1)] {
        let line = format!(
            "audiotestsrc num-buffers=4 ! audioresample ! audioconvert \
             ! audio/x-raw,format=S16LE,rate={rate},channels={channels} ! audiomixer"
        );
        assert!(try_launch(&line).await.is_err(), "{rate} Hz, {channels}");
    }
    let converted = "audiotestsrc num-buffers=4 ! audioresample ! audioconvert \
         ! audio/x-raw,format=S16LE,rate=48000,channels=2 ! audiomixer";
    assert!(!try_launch(converted).await.expect("mixes").is_empty());
}

#[tokio::test]
async fn inputs_that_restart_at_different_times_after_a_seek_mix() {
    let mut mixer = mixer(2);
    let before_seek = [(0, frame(0, &[1, 1])), (1, frame(0, &[1, 1]))];
    assert_eq!(mixed(&mut mixer, before_seek).await, [(0, vec![2, 2])]);
    let after_seek = [
        (0, PipelinePacket::Flush),
        (1, PipelinePacket::Flush),
        (0, frame(5_002 * MS, &[3, 3])),
        (1, frame(5_000 * MS, &[4, 4, 4, 4])),
    ];
    assert_eq!(
        mixed(&mut mixer, after_seek).await,
        [(5_000, vec![4, 4, 7, 7])]
    );
}

#[tokio::test]
async fn a_second_input_s_flush_keeps_what_the_first_sent_after_its_own() {
    let mut mixer = mixer(2);
    let before_seek = [(0, frame(0, &[1])), (1, frame(0, &[1]))];
    mixed(&mut mixer, before_seek).await;
    let after_seek = [
        (0, PipelinePacket::Flush),
        (0, frame(5_000 * MS, &[3])),
        (1, PipelinePacket::Flush),
        (1, frame(5_000 * MS, &[4])),
    ];
    assert_eq!(mixed(&mut mixer, after_seek).await, [(5_000, vec![7])]);
}

#[tokio::test]
async fn a_buffer_without_a_timestamp_follows_the_one_before() {
    let packets = [(0, frame(0, &[1])), (0, frame(FrameTiming::PTS_NONE, &[2]))];
    assert_eq!(
        mixed(&mut mixer(1), packets).await,
        [(0, vec![1]), (1, vec![2])]
    );
}
