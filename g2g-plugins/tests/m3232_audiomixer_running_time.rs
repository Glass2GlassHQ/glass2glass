// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/fan_in_output.rs"]
mod fan_in_output;

use fan_in_output::sent;
use g2g_core::frame::Frame;
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, FrameTiming, MultiInputElement, PipelinePacket, Seek, Segment,
};
use g2g_plugins::audiomixer::AudioMixer;

// one sample lasts a millisecond
const RATE: u32 = 1_000;
const MS: u64 = 1_000_000;
const TS_START_MS: u64 = 1_400;
const YEAR_MS: u64 = 365 * 24 * 60 * 60 * 1_000;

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

fn samples(pts_ms: u64, values: &[i16]) -> PipelinePacket {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let timing = FrameTiming {
        pts_ns: pts_ms * MS,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn segment(start_ms: u64, base_ms: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start: start_ms * MS,
        base: base_ms * MS,
        ..Segment::new()
    })
}

// timestamp in milliseconds and samples of each frame
fn mixed(packets: &[PipelinePacket]) -> Vec<(u64, Vec<i16>)> {
    let frames = packets.iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame),
        _ => None,
    });
    frames
        .map(|frame| {
            let bytes = frame.domain.as_system_slice().unwrap();
            let samples = bytes.as_chunks::<2>().0.iter();
            let samples = samples.map(|&sample| i16::from_le_bytes(sample)).collect();
            (frame.timing.pts_ns / MS, samples)
        })
        .collect()
}

#[tokio::test]
async fn inputs_whose_segments_start_apart_mix_from_the_start_of_each() {
    let packets = [
        (0, segment(0, 0)),
        (1, segment(TS_START_MS, 0)),
        (0, samples(0, &[1, 2])),
        (1, samples(TS_START_MS, &[10, 20])),
    ];
    assert_eq!(
        mixed(&sent(&mut mixer(2), packets).await),
        [(0, vec![11, 22])]
    );
}

#[tokio::test]
async fn a_buffer_across_the_segment_edges_is_cut_there() {
    const START_MS: u64 = 1_000;
    let segment = PipelinePacket::Segment(Segment {
        start: START_MS * MS,
        stop: Some((START_MS + 5) * MS),
        ..Segment::new()
    });
    let packets = [
        (0, segment),
        (0, samples(START_MS - 4, &[1, 2])),
        (0, samples(START_MS - 2, &[3, 4, 5, 6])),
        (0, samples(START_MS + 2, &[7, 8, 9, 10])),
    ];
    let output: Vec<i16> = mixed(&sent(&mut mixer(1), packets).await)
        .into_iter()
        .flat_map(|(_, values)| values)
        .collect();
    assert_eq!(output, [5, 6, 7, 8, 9]);
}

#[tokio::test]
async fn a_segment_whose_timestamps_start_over_plays_behind_the_last() {
    let packets = [
        (0, segment(0, 0)),
        (0, samples(0, &[1, 2])),
        (0, segment(0, 3)),
        (0, samples(0, &[3])),
    ];
    assert_eq!(
        mixed(&sent(&mut mixer(1), packets).await),
        [(0, vec![1, 2]), (2, vec![0, 3])]
    );
}

#[tokio::test]
async fn samples_after_a_seek_keep_their_stream_time() {
    const SEEK_MS: u64 = 60_000;
    let seeked = Segment::for_flush_seek(&Seek::flush_to(SEEK_MS * MS), None);
    let mut mixer = mixer(2);
    let before = [(0, samples(0, &[1])), (1, samples(0, &[1]))];
    sent(&mut mixer, before).await;
    let after = [
        (0, PipelinePacket::Flush),
        (1, PipelinePacket::Flush),
        (0, PipelinePacket::Segment(seeked)),
        (1, segment(TS_START_MS, 0)),
        (0, samples(SEEK_MS, &[1])),
        (1, samples(TS_START_MS, &[2])),
    ];
    let packets = sent(&mut mixer, after).await;
    let [PipelinePacket::Flush, PipelinePacket::Segment(segment), PipelinePacket::DataFrame(frame)] =
        packets.as_slice()
    else {
        panic!("{packets:?}");
    };
    assert_eq!(segment.to_running_time(frame.timing.pts_ns), Some(0));
    assert_eq!(
        segment.to_stream_time(frame.timing.pts_ns),
        Some(SEEK_MS * MS)
    );
    assert_eq!(mixed(&packets), [(SEEK_MS, vec![3])]);
}

#[tokio::test]
async fn a_far_timestamp_is_waited_for_and_not_allocated() {
    let mut mixer = mixer(2);
    let far = [(0, samples(0, &[1])), (1, samples(YEAR_MS, &[1]))];
    assert_eq!(mixed(&sent(&mut mixer, far).await), [(0, vec![1])]);
    assert!(mixer.may_read_input(0) && !mixer.may_read_input(1));
    let next = [(0, samples(1, &[2]))];
    assert_eq!(mixed(&sent(&mut mixer, next).await), [(1, vec![2])]);
}

#[tokio::test]
async fn a_long_hole_goes_out_in_frames_of_a_second() {
    let packets = [(0, samples(0, &[1])), (0, samples(2_500, &[2]))];
    let packets = sent(&mut mixer(1), packets).await;
    let lengths: Vec<(u64, usize)> = mixed(&packets)
        .iter()
        .map(|(pts_ms, samples)| (*pts_ms, samples.len()))
        .collect();
    assert_eq!(lengths, [(0, 1), (1, 1_000), (1_001, 1_000), (2_001, 500)]);
}
