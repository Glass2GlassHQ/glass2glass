// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "vpx")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/element_in_a_graph.rs"]
mod element_in_a_graph;
#[path = "common/scripted_source.rs"]
mod scripted_source;
#[path = "common/splice_cue.rs"]
mod splice_cue;

use element_in_a_graph::sent_in_a_graph;
use g2g_core::{
    Caps, Colorimetry, Dim, Frame, FrameTiming, Interlace, PipelinePacket, PixelAspect, Rate,
    RawVideoFormat, VideoCodec,
};
use g2g_plugins::vpxenc::VpxEnc;
use splice_cue::{splice_packet, time_signal};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAME_NS: u64 = 40_000_000;
const PICTURES: u64 = 40;
const SPLICE: u64 = 15;

fn picture(index: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * FRAME_NS,
        ..FrameTiming::default()
    };
    let pixels = vec![(index * 5) as u8; (WIDTH * HEIGHT * 3 / 2) as usize];
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, index))
}

#[tokio::test]
async fn the_pictures_ahead_of_a_splice_are_coded() {
    let caps = Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::SQUARE,
    };
    for codec in [VideoCodec::Vp8, VideoCodec::Vp9] {
        let splice_secs = (SPLICE * FRAME_NS) as f64 / 1e9;
        let mut packets = vec![splice_packet(time_signal(splice_secs), 0)];
        packets.extend((0..PICTURES).map(picture));
        packets.push(PipelinePacket::Eos);
        let sent = sent_in_a_graph(VpxEnc::new().with_codec(codec), &caps, packets).await;
        let coded: Vec<(u64, bool)> = sent
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => {
                    Some((frame.timing.pts_ns / FRAME_NS, frame.timing.keyframe))
                }
                _ => None,
            })
            .collect();
        let expected: Vec<(u64, bool)> = (0..PICTURES)
            .map(|index| (index, index == 0 || index == SPLICE))
            .collect();
        assert_eq!(coded, expected, "{codec:?}");
    }
}
