// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "gif")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, Dim, Interlace, PropError, PropValue, Rate, RawVideoFormat, VideoCodec,
};
use g2g_plugins::gifenc::GifEnc;
use gif::{ColorOutput, DecodeOptions, Repeat};

const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
const FRAME_RATE: u64 = 30;
const TRAILER: &[u8] = &[0x3B];

fn raw_caps(format: RawVideoFormat, width: u32) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed((FRAME_RATE as u32) << 16),
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

fn picture(index: u64, width: u32, samples: usize) -> Vec<u8> {
    (0..width * HEIGHT)
        .flat_map(|pixel| {
            let [red, green] = [pixel as u8, (index * 9) as u8];
            [red, green, 200, u8::MAX].into_iter().take(samples)
        })
        .collect()
}

fn frame(pixels: Vec<u8>, index: u64) -> PipelinePacket {
    let time_ns = |index| index * 1_000_000_000 / FRAME_RATE;
    let timing = FrameTiming {
        pts_ns: time_ns(index),
        duration_ns: time_ns(index + 1) - time_ns(index),
        ..Default::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, index))
}

fn buffers(sink: &CollectSink) -> Vec<&[u8]> {
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .collect()
}

struct Decoded {
    repeat: Repeat,
    delays: Vec<u16>,
    pictures: Vec<Vec<u8>>,
}

fn decode(gif: &[u8]) -> Decoded {
    let mut options = DecodeOptions::new();
    options.set_color_output(ColorOutput::RGBA);
    let mut decoder = options.read_info(gif).unwrap();
    let (mut delays, mut pictures) = (Vec::new(), Vec::new());
    while let Some(frame) = decoder.read_next_frame().unwrap() {
        delays.push(frame.delay);
        pictures.push(frame.buffer.to_vec());
    }
    Decoded {
        repeat: decoder.repeat(),
        delays,
        pictures,
    }
}

#[tokio::test]
async fn thirty_frames_a_second_average_out_over_whole_centiseconds() {
    let mut element = GifEnc::new();
    element.set_property("repeat", PropValue::Int(-1)).unwrap();
    element
        .configure_pipeline(&raw_caps(RawVideoFormat::Rgb8, WIDTH))
        .unwrap();
    let mut out = CollectSink::default();
    for index in 0..6 {
        element
            .process(frame(picture(index, WIDTH, 3), index), &mut out)
            .await
            .unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();

    assert!(matches!(
        &out.packets[0],
        PipelinePacket::CapsChanged(Caps::CompressedVideo {
            codec: VideoCodec::Gif,
            width: Dim::Fixed(WIDTH),
            height: Dim::Fixed(HEIGHT),
            ..
        })
    ));
    let buffers = buffers(&out);
    assert_eq!(buffers.len(), 7);
    assert_eq!(buffers[6], TRAILER);

    let decoded = decode(&buffers.concat());
    assert_eq!(decoded.repeat, Repeat::Infinite);
    assert_eq!(decoded.delays, [3, 4, 3, 3, 4, 3]);
    let expected: Vec<Vec<u8>> = (0..6).map(|index| picture(index, WIDTH, 4)).collect();
    assert_eq!(decoded.pictures, expected);
}

#[tokio::test]
async fn transparent_pixels_survive_and_uncover_the_background() {
    let mut element = GifEnc::new();
    element
        .configure_pipeline(&raw_caps(RawVideoFormat::Rgba8, WIDTH))
        .unwrap();
    let mut pixels = picture(0, WIDTH, 4);
    pixels[..4].copy_from_slice(&[9, 9, 9, 0]);
    let mut out = CollectSink::default();
    element.process(frame(pixels, 0), &mut out).await.unwrap();
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();

    let gif = buffers(&out).concat();
    let mut decoder = DecodeOptions::new().read_info(gif.as_slice()).unwrap();
    let frame = decoder.read_next_frame().unwrap().unwrap();
    assert_eq!(frame.dispose, gif::DisposalMethod::Background);
    assert_eq!(frame.transparent, Some(frame.buffer[0]));
    assert_ne!(frame.buffer[1], frame.buffer[0]);
}

#[tokio::test]
async fn a_new_size_ends_one_animation_and_starts_another() {
    let mut element = GifEnc::new();
    let mut out = CollectSink::default();
    for (index, width) in [(0, WIDTH), (1, 2 * WIDTH)] {
        element
            .configure_pipeline(&raw_caps(RawVideoFormat::Rgb8, width))
            .unwrap();
        element
            .process(frame(picture(index, width, 3), index), &mut out)
            .await
            .unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    let buffers = buffers(&out);
    assert_eq!(buffers.len(), 4);
    let first = decode(&buffers[..2].concat());
    let second = decode(&buffers[2..].concat());
    assert_eq!(first.pictures, [picture(0, WIDTH, 4)]);
    assert_eq!(second.pictures, [picture(1, 2 * WIDTH, 4)]);
}

#[test]
fn property_ranges_are_enforced() {
    let mut element = GifEnc::new();
    for (name, value) in [
        ("repeat", -2),
        ("repeat", 65536),
        ("speed", 0),
        ("speed", 31),
    ] {
        assert_eq!(
            element.set_property(name, PropValue::Int(value)),
            Err(PropError::Value)
        );
    }
}
