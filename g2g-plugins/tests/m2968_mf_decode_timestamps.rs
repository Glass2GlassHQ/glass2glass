// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-decode"))]

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, Frame, FrameTiming, PipelinePacket,
    PixelAspect, Rate, Segment, VideoCodec,
};
use g2g_plugins::mfdecode::MfDecode;

const STREAM: &[u8] = include_bytes!("fixtures/h264_640x480.h264");
// no multiple of the 100 ns Media Foundation counts in, and neither is the period
const START_NS: u64 = 1_000_000_033;
const FRAME_PERIOD_NS: u64 = 33_366_667;

#[test]
fn pictures_keep_the_input_timestamps() {
    let mut decoder = MfDecode::new();
    decoder
        .configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        })
        .expect("the Media Foundation decoder opens");
    let access_units = annexb::access_units(STREAM);
    let input: Vec<u64> = (0..access_units.len() as u64)
        .map(|index| START_NS + index * FRAME_PERIOD_NS)
        .collect();
    let mut segment = Segment::new();
    segment.start = START_NS;
    let frames = access_units.into_iter().zip(&input).map(|(unit, &pts_ns)| {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(unit, timing, 0))
    });
    let mut sink = CollectSink::default();
    for packet in [PipelinePacket::Segment(segment)]
        .into_iter()
        .chain(frames)
        .chain([PipelinePacket::Eos])
    {
        block_on(decoder.process(packet, &mut sink)).expect("decode");
    }
    let output: Vec<u64> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
            _ => None,
        })
        .collect();
    assert_eq!(output, input);
}
