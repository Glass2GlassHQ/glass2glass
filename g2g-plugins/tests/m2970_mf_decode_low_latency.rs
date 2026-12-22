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
    PixelAspect, PropValue, Rate, VideoCodec,
};
use g2g_plugins::mfdecode::MfDecode;

const FRAME_PERIOD_NS: u64 = 40_000_000;
const FRAMES_PER_SECOND_Q16: u32 = 25 << 16;
// no B-frames
const IN_ORDER: &[u8] = include_bytes!("fixtures/h264_640x480.h264");
// a B-pyramid, two pictures of reordering
const REORDERED: &[u8] = include_bytes!("fixtures/h264_bpyramid_320x240.h264");
const REORDER_DEPTH: u64 = 2;

struct Decode {
    pictures: usize,
    // the most pictures inside the decoder after any access unit
    most_held: usize,
    latency_ns: u64,
}

fn decode(stream: &[u8], (width, height): (u32, u32), low_latency: Option<bool>) -> Decode {
    let mut decoder = MfDecode::new();
    if let Some(low_latency) = low_latency {
        decoder
            .set_property("low-latency", PropValue::Bool(low_latency))
            .expect("a bool property");
    }
    let caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(FRAMES_PER_SECOND_Q16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    };
    decoder
        .configure_pipeline(&caps)
        .expect("the decoder opens");
    let mut sink = CollectSink::default();
    block_on(decoder.process(PipelinePacket::CapsChanged(caps), &mut sink)).expect("caps");
    let pictures = |sink: &CollectSink| {
        let frame = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
        sink.packets.iter().filter(frame).count()
    };
    let mut most_held = 0;
    for (index, unit) in annexb::access_units(stream).into_iter().enumerate() {
        let timing = FrameTiming {
            pts_ns: index as u64 * FRAME_PERIOD_NS,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(unit, timing, index as u64);
        block_on(decoder.process(PipelinePacket::DataFrame(frame), &mut sink)).expect("decode");
        most_held = most_held.max(index + 1 - pictures(&sink));
    }
    block_on(decoder.process(PipelinePacket::Eos, &mut sink)).expect("eos");
    Decode {
        pictures: pictures(&sink),
        most_held,
        latency_ns: decoder.latency().min_ns,
    }
}

#[test]
fn a_stream_without_reordering_leaves_picture_by_picture() {
    let units = annexb::access_units(IN_ORDER).len();
    let decoded = decode(IN_ORDER, (640, 480), None);
    assert_eq!(decoded.pictures, units);
    assert_eq!(decoded.most_held, 0);
    assert_eq!(decoded.latency_ns, 0);
}

#[test]
fn the_reported_latency_is_the_reordering_of_the_stream() {
    let units = annexb::access_units(REORDERED).len();
    let decoded = decode(REORDERED, (320, 240), None);
    assert_eq!(decoded.pictures, units);
    assert_eq!(decoded.most_held as u64, REORDER_DEPTH);
    assert_eq!(decoded.latency_ns, REORDER_DEPTH * FRAME_PERIOD_NS);
}

#[test]
fn turning_it_off_keeps_every_picture() {
    let units = annexb::access_units(IN_ORDER).len();
    let decoded = decode(IN_ORDER, (640, 480), Some(false));
    assert_eq!(decoded.pictures, units);
    assert!(decoded.most_held > 0, "frame threads hold pictures back");
}
