// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use collect_sink::CollectSink;
use g2g_core::frame::Frame;
use g2g_core::{FrameTiming, MultiInputElement, PipelinePacket, PropValue, Segment};
use g2g_launch::written_bytes;
use g2g_plugins::audiointerleave::AudioInterleave;

const MS: u64 = 1_000_000;
// 1 kHz, so one sample is one millisecond
const RATE: u64 = 1_000;
const SILENCE: u8 = 0x80;

fn element(properties: &[(&str, u64)]) -> AudioInterleave {
    let mut element = AudioInterleave::new(2);
    element
        .set_property("format", PropValue::Str("U8".into()))
        .unwrap();
    element.set_property("rate", PropValue::Uint(RATE)).unwrap();
    for (name, value) in properties {
        element.set_property(name, PropValue::Uint(*value)).unwrap();
    }
    element
}

fn samples(pts_ms: u64, bytes: &[u8]) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: pts_ms * MS,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes.to_vec(), timing, 0))
}

// each channel of the output, and the (pts, duration) of its buffers in milliseconds
async fn interleaved(
    mut element: AudioInterleave,
    packets: Vec<(usize, PipelinePacket)>,
) -> ([Vec<u8>; 2], Vec<(u64, u64)>) {
    let mut out = CollectSink::default();
    let ends = [(0, PipelinePacket::Eos), (1, PipelinePacket::Eos)];
    for (input, packet) in packets.into_iter().chain(ends) {
        element.process(input, packet, &mut out).await.unwrap();
    }
    let mut channels = [Vec::new(), Vec::new()];
    let mut times = Vec::new();
    let is_flush = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::Flush);
    for packet in out.packets.iter().filter(|packet| !is_flush(packet)) {
        let PipelinePacket::DataFrame(frame) = packet else {
            panic!("{packet:?}");
        };
        times.push((frame.timing.pts_ns / MS, frame.timing.duration_ns / MS));
        for sample_frame in frame.domain.as_system_slice().unwrap().as_chunks::<2>().0 {
            channels[0].push(sample_frame[0]);
            channels[1].push(sample_frame[1]);
        }
    }
    (channels, times)
}

#[tokio::test]
async fn a_pad_that_starts_late_is_silent_until_its_first_buffer() {
    let packets = vec![(0, samples(0, &[1; 25])), (1, samples(12, &[2; 13]))];
    let (channels, times) = interleaved(element(&[]), packets).await;
    assert_eq!(channels[0], [1; 25]);
    assert_eq!(channels[1], [[SILENCE; 12].as_slice(), &[2; 13]].concat());
    assert_eq!(times, [(0, 10), (10, 10), (20, 5)]);
}

#[tokio::test]
async fn pads_are_aligned_by_the_running_time_of_their_segments() {
    let segment = Segment {
        start: 5_000 * MS,
        ..Segment::default()
    };
    let packets = vec![
        (1, PipelinePacket::Segment(segment)),
        (0, samples(0, &[1; 10])),
        (1, samples(5_000, &[2; 10])),
    ];
    let (channels, _) = interleaved(element(&[]), packets).await;
    assert_eq!(channels, [vec![1; 10], vec![2; 10]]);
}

#[tokio::test]
async fn a_buffer_across_the_segment_start_is_cut_there() {
    let segment = Segment {
        start: 5_000 * MS,
        ..Segment::default()
    };
    let packets = vec![
        (1, PipelinePacket::Segment(segment)),
        (0, samples(0, &[1; 10])),
        (1, samples(4_997, &[2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3])),
    ];
    let (channels, _) = interleaved(element(&[]), packets).await;
    assert_eq!(channels, [vec![1; 10], vec![3; 10]]);
}

#[tokio::test]
async fn a_hole_longer_than_discont_wait_becomes_silence_and_jitter_does_not() {
    let packets = || {
        vec![
            (0, samples(0, &[1; 100])),
            (1, samples(0, &[2; 10])),
            // 3 ms off the sample count
            (1, samples(13, &[3; 10])),
            // 40 ms off it
            (1, samples(60, &[4; 40])),
        ]
    };
    let aligned = [("alignment-threshold", 5 * MS), ("discont-wait", 0)];
    let (channels, _) = interleaved(element(&aligned), packets()).await;
    let expected = [[2; 10].as_slice(), &[3; 10], &[SILENCE; 40], &[4; 40]].concat();
    assert_eq!(channels[1], expected);

    let patient = [
        ("alignment-threshold", 5 * MS),
        ("discont-wait", 1_000 * MS),
    ];
    let (channels, _) = interleaved(element(&patient), packets()).await;
    let expected = [[2; 10].as_slice(), &[3; 10], &[4; 40], &[SILENCE; 40]].concat();
    assert_eq!(channels[1], expected);
}

#[tokio::test]
async fn a_second_pad_s_flush_keeps_what_the_first_sent_after_its_own() {
    let packets = vec![
        (0, samples(0, &[1; 10])),
        (0, PipelinePacket::Flush),
        (0, samples(0, &[2; 10])),
        (1, PipelinePacket::Flush),
        (1, samples(0, &[3; 10])),
    ];
    let (channels, times) = interleaved(element(&[]), packets).await;
    assert_eq!(channels, [vec![2; 10], vec![3; 10]]);
    assert_eq!(times, [(0, 10)]);
}

#[test]
fn a_launch_line_makes_a_stereo_stream_of_two_mono_ones() {
    let pcm = written_bytes(
        "audiotestsrc channels=1 wave=silence num-buffers=10 ! i.sink_0 \
         audiotestsrc channels=1 wave=saw num-buffers=10 ! i.sink_1 \
         audiointerleave name=i",
        "m3066.pcm",
    );
    let stereo = pcm.as_chunks::<4>().0;
    assert!(stereo.len() > 1_000);
    assert!(stereo.iter().all(|[low, high, ..]| [*low, *high] == [0, 0]));
    assert!(stereo.iter().any(|[.., low, high]| [*low, *high] != [0, 0]));
}
