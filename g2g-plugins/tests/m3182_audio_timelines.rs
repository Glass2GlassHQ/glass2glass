// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

#[path = "common/scripted_source.rs"]
mod scripted_source;
use scripted_source::ScriptedSource;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::run_source_transform_sink;
use g2g_core::time::ticks_to_ns;
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, PipelineClock, Segment};
use g2g_plugins::audiobuffersplit::AudioBufferSplit;
use g2g_plugins::scaletempo::ScaleTempo;

const FIRST_RATE: u32 = 48_000;
const SECOND_RATE: u32 = 44_100;
const PLAYBACK_RATE: u64 = 2;
const SECONDS: u64 = 2;
const PARTIAL_SAMPLES: u64 = 10_000;
// 551.25 samples a buffer at `SECOND_RATE`
const FRACTIONAL_BUFFERS_PER_SECOND: i32 = 80;
// the samples left over from the last stride go out unstretched
const LONGEST_REST_NS: u64 = 36_000_000;

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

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

fn segment(start: u64, rate: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start,
        rate: rate as f64,
        ..Segment::new()
    })
}

#[derive(Debug, PartialEq)]
struct Section {
    sample_rate: u32,
    segment: Segment,
    // (pts, samples)
    frames: Vec<(u64, u64)>,
}

impl Section {
    fn end_ns(&self) -> u64 {
        let (pts_ns, samples) = *self.frames.last().expect("a section has frames");
        pts_ns + ticks_to_ns(samples, self.sample_rate)
    }
}

// the frames that leave the element in a running graph, by the caps and segment in force
async fn played(mut element: impl AsyncElement, packets: Vec<PipelinePacket>) -> Vec<Section> {
    let mut source = ScriptedSource {
        caps: mono_caps(FIRST_RATE),
        packets,
    };
    let mut sink = CollectSink::default();
    run_source_transform_sink(&mut source, &mut element, &mut sink, &NullClock, 4)
        .await
        .unwrap();
    let mut in_force = (FIRST_RATE, Segment::new());
    let mut sections: Vec<Section> = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::Audio { sample_rate, .. }) => {
                in_force.0 = *sample_rate;
            }
            PipelinePacket::Segment(segment) => in_force.1 = *segment,
            PipelinePacket::DataFrame(frame) => {
                let (sample_rate, segment) = in_force;
                let samples = frame.domain.as_system_slice().unwrap().len() / size_of::<i16>();
                let sent = (frame.timing.pts_ns, samples as u64);
                match sections.last_mut() {
                    Some(section)
                        if section.sample_rate == sample_rate && section.segment == segment =>
                    {
                        section.frames.push(sent);
                    }
                    _ => sections.push(Section {
                        sample_rate,
                        segment,
                        frames: vec![sent],
                    }),
                }
            }
            _ => {}
        }
    }
    sections
}

fn half_second_split() -> AudioBufferSplit {
    AudioBufferSplit::new().with_output_buffer_duration(1, 2)
}

#[tokio::test]
async fn scaletempo_plays_its_queue_out_before_new_caps() {
    let change_ns = ticks_to_ns(SECONDS, 1);
    let sections = played(
        ScaleTempo::new(),
        vec![
            segment(0, PLAYBACK_RATE),
            pcm(SECONDS * u64::from(FIRST_RATE), 0),
            PipelinePacket::CapsChanged(mono_caps(SECOND_RATE)),
            pcm(SECONDS * u64::from(SECOND_RATE), change_ns),
            PipelinePacket::Eos,
        ],
    )
    .await;
    let rates: Vec<u32> = sections.iter().map(|section| section.sample_rate).collect();
    assert_eq!(rates, [FIRST_RATE, SECOND_RATE]);
    let presented_ns = change_ns / PLAYBACK_RATE;
    let first_end_ns = sections[0].end_ns();
    assert!(
        (presented_ns..=presented_ns + LONGEST_REST_NS).contains(&first_end_ns),
        "the first {change_ns} ns end at {first_end_ns}"
    );
    assert_eq!(sections[1].frames[0].0, presented_ns);
}

#[tokio::test]
async fn scaletempo_plays_its_queue_out_before_a_new_segment() {
    let samples = SECONDS * u64::from(FIRST_RATE);
    let later_ns = ticks_to_ns(2 * SECONDS, 1);
    let sections = played(
        ScaleTempo::new(),
        vec![
            segment(0, PLAYBACK_RATE),
            pcm(samples, 0),
            segment(later_ns, PLAYBACK_RATE),
            pcm(samples, later_ns),
            PipelinePacket::Eos,
        ],
    )
    .await;
    let starts: Vec<u64> = sections
        .iter()
        .map(|section| section.segment.start)
        .collect();
    assert_eq!(starts, [0, later_ns]);
    let presented_ns = ticks_to_ns(SECONDS, PLAYBACK_RATE as u32);
    assert!((presented_ns..=presented_ns + LONGEST_REST_NS).contains(&sections[0].end_ns()));
    assert_eq!(sections[1].frames[0].0, later_ns);
}

#[tokio::test]
async fn scaletempo_retimes_its_queue_to_a_lowered_start() {
    let start_ns = ticks_to_ns(1, 1);
    let samples = u64::from(FIRST_RATE);
    let sections = played(
        ScaleTempo::new(),
        vec![
            segment(start_ns, PLAYBACK_RATE),
            pcm(samples, start_ns),
            segment(0, PLAYBACK_RATE),
            pcm(samples, 2 * start_ns),
            PipelinePacket::Eos,
        ],
    )
    .await;
    let [before, after] = &sections[..] else {
        panic!("{sections:?}");
    };
    // the media behind the first frame after the change
    let played_samples: u64 = before.frames.iter().map(|(_, samples)| samples).sum();
    let media_ns = start_ns + PLAYBACK_RATE * ticks_to_ns(played_samples, FIRST_RATE);
    assert_eq!(after.frames[0].0, media_ns / PLAYBACK_RATE);
}

#[tokio::test]
async fn audiobuffersplit_sends_its_partial_buffer_before_new_caps() {
    let half_second = u64::from(SECOND_RATE) / 2;
    let change_ns = ticks_to_ns(PARTIAL_SAMPLES, FIRST_RATE);
    for strict in [false, true] {
        let sections = played(
            half_second_split().with_strict_buffer_size(strict),
            vec![
                pcm(PARTIAL_SAMPLES, 0),
                PipelinePacket::CapsChanged(mono_caps(SECOND_RATE)),
                pcm(half_second, change_ns),
                PipelinePacket::Eos,
            ],
        )
        .await;
        let frames: Vec<_> = sections
            .iter()
            .map(|section| (section.sample_rate, section.frames.clone()))
            .collect();
        let mut expected = vec![
            (FIRST_RATE, vec![(0, PARTIAL_SAMPLES)]),
            (SECOND_RATE, vec![(change_ns, half_second)]),
        ];
        if strict {
            expected.remove(0);
        }
        assert_eq!(frames, expected, "strict-buffer-size={strict}");
    }
}

#[tokio::test]
async fn audiobuffersplit_sends_its_partial_buffer_before_a_new_segment() {
    let later_ns = ticks_to_ns(100, 1);
    for (first_start, second_start) in [(0, later_ns), (later_ns, 0)] {
        let sections = played(
            half_second_split(),
            vec![
                segment(first_start, 1),
                pcm(PARTIAL_SAMPLES, first_start),
                PipelinePacket::Segment(Segment {
                    start: second_start,
                    base: later_ns,
                    ..Segment::new()
                }),
                pcm(PARTIAL_SAMPLES, second_start),
                PipelinePacket::Eos,
            ],
        )
        .await;
        let frames: Vec<_> = sections
            .iter()
            .map(|section| (section.segment.start, section.frames.clone()))
            .collect();
        assert_eq!(
            frames,
            [
                (first_start, vec![(first_start, PARTIAL_SAMPLES)]),
                (second_start, vec![(second_start, PARTIAL_SAMPLES)]),
            ]
        );
    }
}

#[tokio::test]
async fn a_flush_drops_what_audiobuffersplit_holds() {
    let target_ns = ticks_to_ns(5, 1);
    let sections = played(
        half_second_split(),
        vec![
            pcm(PARTIAL_SAMPLES, 0),
            PipelinePacket::Flush,
            segment(target_ns, 1),
            pcm(PARTIAL_SAMPLES, target_ns),
            PipelinePacket::Eos,
        ],
    )
    .await;
    let frames: Vec<_> = sections
        .iter()
        .flat_map(|section| section.frames.clone())
        .collect();
    assert_eq!(frames, [(target_ns, PARTIAL_SAMPLES)]);
}

#[tokio::test]
async fn repeated_caps_do_not_shift_the_cuts_of_audiobuffersplit() {
    let split =
        || AudioBufferSplit::new().with_output_buffer_duration(1, FRACTIONAL_BUFFERS_PER_SECOND);
    let blocks = |repeat_caps: bool| {
        let mut packets = vec![PipelinePacket::CapsChanged(mono_caps(SECOND_RATE))];
        for block in 0..10 {
            let first = block * 700;
            packets.push(pcm(700, ticks_to_ns(first, SECOND_RATE)));
            if repeat_caps {
                packets.push(PipelinePacket::CapsChanged(mono_caps(SECOND_RATE)));
            }
        }
        packets.push(PipelinePacket::Eos);
        packets
    };
    assert_eq!(
        played(split(), blocks(true)).await,
        played(split(), blocks(false)).await
    );
}
