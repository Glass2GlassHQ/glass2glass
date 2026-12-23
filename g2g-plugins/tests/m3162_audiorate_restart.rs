// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, Segment};
use g2g_plugins::audiorate::AudioRate;

const BYTES_PER_FRAME: usize = 2;
const BUFFER_NS: u64 = 100_000_000;
const BUFFERS: u64 = 100;

fn mono(sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

// `BUFFERS` buffers of 100 ms from `start_ns` on
async fn feed(rate: &mut AudioRate, sample_rate: u32, start_ns: u64, sink: &mut CollectSink) {
    for index in 0..BUFFERS {
        let timing = FrameTiming {
            pts_ns: start_ns + index * BUFFER_NS,
            ..FrameTiming::default()
        };
        let bytes = vec![0u8; sample_rate as usize / 10 * BYTES_PER_FRAME];
        let frame = Frame::from_system_bytes(bytes, timing, index);
        rate.process(PipelinePacket::DataFrame(frame), sink)
            .await
            .expect("process");
    }
}

fn first_and_last_pts(packets: &[PipelinePacket]) -> (u64, u64) {
    let mut stamps = packets.iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
        _ => None,
    });
    let first = stamps.next().expect("a buffer");
    (first, stamps.next_back().expect("more buffers"))
}

#[tokio::test]
async fn a_new_sample_rate_adds_and_drops_nothing() {
    for (first, second) in [(48_000, 44_100), (44_100, 48_000)] {
        let mut rate = AudioRate::new();
        let mut sink = CollectSink::default();
        rate.configure_pipeline(&mono(first)).expect("configure");
        rate.process(PipelinePacket::Segment(Segment::new()), &mut sink)
            .await
            .expect("segment");
        feed(&mut rate, first, 0, &mut sink).await;
        rate.configure_pipeline(&mono(second)).expect("configure");
        rate.process(PipelinePacket::CapsChanged(mono(second)), &mut sink)
            .await
            .expect("caps");
        feed(&mut rate, second, BUFFERS * BUFFER_NS, &mut sink).await;

        let (samples_in, samples_out, added, dropped) = rate.counters();
        assert_eq!((added, dropped), (0, 0), "{first} to {second}");
        assert_eq!(samples_in, samples_out);
        let last_ns = (2 * BUFFERS - 1) * BUFFER_NS;
        assert_eq!(first_and_last_pts(&sink.packets), (0, last_ns));
    }
}

#[tokio::test]
async fn a_loop_back_to_the_start_drops_nothing() {
    const SAMPLE_RATE: u32 = 48_000;
    let mut rate = AudioRate::new();
    rate.configure_pipeline(&mono(SAMPLE_RATE))
        .expect("configure");
    for base in [0, BUFFERS * BUFFER_NS] {
        let mut sink = CollectSink::default();
        let segment = Segment {
            base,
            ..Segment::new()
        };
        rate.process(PipelinePacket::Segment(segment), &mut sink)
            .await
            .expect("segment");
        feed(&mut rate, SAMPLE_RATE, 0, &mut sink).await;
        let last_ns = (BUFFERS - 1) * BUFFER_NS;
        assert_eq!(first_and_last_pts(&sink.packets), (0, last_ns));
    }
    let (_, _, added, dropped) = rate.counters();
    assert_eq!((added, dropped), (0, 0));
}
