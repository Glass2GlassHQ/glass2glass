// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/text_overlay.rs"]
mod text_overlay;

use std::time::Duration;

use collect_sink::CollectSink;
use g2g_core::frame::Frame;
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, ClosedCaptionFormat, FrameTiming, MultiInputElement,
    PipelinePacket, Segment, MOST_FRAMES_BEFORE_A_RESTART,
};
use g2g_plugins::audiomixer::AudioMixer;
use g2g_plugins::cea608mux::Cea608Mux;
use text_overlay::{at, black_picture, overlay, PICTURE_NS};

const PLAYING: usize = 0;
const QUIET: usize = 1;
const GAPS: usize = MOST_FRAMES_BEFORE_A_RESTART + 1;
const HANG: Duration = Duration::from_secs(10);

fn frame(pts_ns: u64, bytes: Vec<u8>) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn gap(index: usize) -> PipelinePacket {
    PipelinePacket::Gap {
        pts_ns: at(index),
        duration_ns: PICTURE_NS,
    }
}

async fn sent(
    element: &mut impl MultiInputElement,
    packets: impl IntoIterator<Item = (usize, PipelinePacket)>,
) -> Vec<PipelinePacket> {
    let mut sink = CollectSink::default();
    for (input, packet) in packets {
        element.process(input, packet, &mut sink).await.unwrap();
    }
    sink.packets
}

fn has_frame(packets: &[PipelinePacket]) -> bool {
    let is_frame = |packet: &PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
    packets.iter().any(is_frame)
}

#[tokio::test]
async fn a_mixer_input_that_flushes_alone_plays_on_beside_gaps() {
    let caps = Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: 1_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let mut mixer = AudioMixer::new(2, caps);
    let sample = |index| frame(at(index), vec![1, 0]);
    sent(&mut mixer, [(PLAYING, sample(0)), (QUIET, gap(0))]).await;
    sent(
        &mut mixer,
        [(PLAYING, PipelinePacket::Flush), (PLAYING, sample(1))],
    )
    .await;
    assert!(!mixer.may_read_input(PLAYING));
    let gaps = (1..=GAPS).map(|index| (QUIET, gap(index)));
    assert!(has_frame(&sent(&mut mixer, gaps).await));
    assert!(mixer.may_read_input(PLAYING));
}

#[tokio::test]
async fn video_that_flushes_alone_goes_on_beside_a_text_input_that_sends_gaps() {
    let pictures = || (0..3).map(|index| (0, black_picture(at(index))));
    // once the first three have been shown
    let flush = (3, PipelinePacket::Flush);
    let video = pictures().chain([flush]).chain(pictures()).collect();
    let gaps = |shown: usize, count: usize| (0..count).map(move |index| (shown, gap(index)));
    // more than the links hold of them count after the flush, and the last one waits for every picture
    let text = gaps(0, 3)
        .chain(gaps(3, 2 * GAPS))
        .chain(gaps(6, 1))
        .collect();
    let shown = tokio::time::timeout(HANG, overlay(video, text))
        .await
        .expect("the video stopped");
    assert_eq!(shown.len(), 6);
}

#[tokio::test]
async fn a_caption_field_that_loops_alone_goes_on_beside_gaps() {
    let mut mux = Cea608Mux::new(2);
    for input in [PLAYING, QUIET] {
        let format = ClosedCaptionFormat::Cea608Raw;
        mux.configure_pipeline(input, &Caps::ClosedCaption { format })
            .unwrap();
    }
    let segment = |base_ns| {
        PipelinePacket::Segment(Segment {
            base: base_ns,
            ..Segment::new()
        })
    };
    let pair = |index| frame(at(index), vec![0xC1, 0x61]);
    let first_pass = [
        (PLAYING, segment(0)),
        (PLAYING, pair(0)),
        (QUIET, gap(0)),
        (PLAYING, segment(PICTURE_NS)),
        (PLAYING, pair(0)),
    ];
    sent(&mut mux, first_pass).await;
    let gaps: Vec<_> = (1..=GAPS).map(|index| (QUIET, gap(index))).collect();
    let packets = sent(&mut mux, gaps).await;
    let has_segment = packets
        .iter()
        .any(|packet| matches!(packet, PipelinePacket::Segment(_)));
    assert!(has_segment, "{} packets", packets.len());
}
