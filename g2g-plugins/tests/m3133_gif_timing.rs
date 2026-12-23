// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "gif")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, Rate, RawVideoFormat, Segment,
    VideoCodec,
};
use g2g_plugins::gifdec::{GifDec, GifLoop};
use g2g_plugins::gifenc::GifEnc;
use g2g_plugins::typefind::elementary_video_caps;
use gif::DecodeOptions;

const FFMPEG_GIF: &[u8] = include_bytes!("fixtures/gif_ffmpeg_testsrc2.gif");
const TRAILER: &[u8] = &[0x3B];
const SIDE: u32 = 4;
const FRAME_MS: u64 = 40;
const NS_PER_MS: u64 = 1_000_000;

fn configure(element: &mut GifEnc, width: u32) {
    let caps = Caps::RawVideo {
        format: RawVideoFormat::Rgb8,
        width: Dim::Fixed(width),
        height: Dim::Fixed(SIDE),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    };
    element.configure_pipeline(&caps).unwrap();
}

fn picture(pts_ms: u64, width: u32) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: pts_ms * NS_PER_MS,
        duration_ns: FRAME_MS * NS_PER_MS,
        ..FrameTiming::default()
    };
    let pixels = vec![pts_ms as u8; (width * SIDE * 3) as usize];
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, 0))
}

fn segment(base_ms: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        base: base_ms * NS_PER_MS,
        ..Segment::new()
    })
}

fn data_frames(sink: &CollectSink) -> Vec<&Frame> {
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

fn buffers(sink: &CollectSink) -> Vec<&[u8]> {
    data_frames(sink)
        .iter()
        .map(|frame| frame.domain.as_system_slice().unwrap())
        .collect()
}

async fn encoded(packets: Vec<PipelinePacket>) -> CollectSink {
    let mut element = GifEnc::new();
    configure(&mut element, SIDE);
    let mut out = CollectSink::default();
    for packet in packets {
        element.process(packet, &mut out).await.unwrap();
    }
    out
}

fn delays(gif: &[u8]) -> Vec<u16> {
    let mut decoder = DecodeOptions::new().read_info(gif).unwrap();
    let mut delays = Vec::new();
    while let Some(frame) = decoder.read_next_frame().unwrap() {
        delays.push(frame.delay);
    }
    delays
}

// ffmpeg 8 gives the same two pictures delays of 1.0 and 0.04 seconds
#[tokio::test]
async fn a_picture_is_shown_until_the_next_one_starts() {
    let packets = vec![picture(0, SIDE), picture(1000, SIDE), PipelinePacket::Eos];
    let out = encoded(packets).await;
    assert_eq!(delays(&buffers(&out).concat()), [100, 4]);
}

#[tokio::test]
async fn the_second_pass_of_a_segment_loop_keeps_its_delays() {
    let pass = |base_ms| {
        let pictures = (0..3).map(|index| picture(index * FRAME_MS, SIDE));
        core::iter::once(segment(base_ms)).chain(pictures)
    };
    let packets = pass(0)
        .chain(pass(3 * FRAME_MS))
        .chain([PipelinePacket::Eos]);
    let out = encoded(packets.collect()).await;
    assert_eq!(delays(&buffers(&out).concat()), [4; 6]);
    let ahead_of_the_second_segment = out
        .packets
        .iter()
        .filter(|packet| !matches!(packet, PipelinePacket::CapsChanged(_)))
        .skip(1)
        .take_while(|packet| matches!(packet, PipelinePacket::DataFrame(_)));
    assert_eq!(ahead_of_the_second_segment.count(), 3);
}

#[tokio::test]
async fn two_size_changes_in_a_row_leave_the_trailer_in_place() {
    let mut element = GifEnc::new();
    let mut out = CollectSink::default();
    configure(&mut element, SIDE);
    element.process(picture(0, SIDE), &mut out).await.unwrap();
    configure(&mut element, 2 * SIDE);
    configure(&mut element, 3 * SIDE);
    element
        .process(picture(FRAME_MS, 3 * SIDE), &mut out)
        .await
        .unwrap();
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    let buffers = buffers(&out);
    assert_eq!(buffers.len(), 4);
    assert_eq!([buffers[1], buffers[3]], [TRAILER; 2]);
}

#[tokio::test]
async fn a_size_change_at_the_end_still_ends_the_animation() {
    let mut element = GifEnc::new();
    let mut out = CollectSink::default();
    configure(&mut element, SIDE);
    element.process(picture(0, SIDE), &mut out).await.unwrap();
    configure(&mut element, 2 * SIDE);
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    assert_eq!(buffers(&out).last(), Some(&TRAILER));
}

#[tokio::test]
async fn gifdec_starts_again_at_zero_after_a_flush() {
    let mut element = GifDec::new().with_loop(GifLoop::ForceNo);
    element
        .configure_pipeline(&elementary_video_caps(VideoCodec::Gif))
        .unwrap();
    let mut passes = Vec::new();
    for _ in 0..2 {
        let mut out = CollectSink::default();
        for packet in [
            PipelinePacket::Flush,
            PipelinePacket::DataFrame(Frame::from_system_bytes(
                FFMPEG_GIF.to_vec(),
                FrameTiming::default(),
                0,
            )),
        ] {
            element.process(packet, &mut out).await.unwrap();
        }
        let timestamps: Vec<u64> = data_frames(&out)
            .iter()
            .map(|frame| frame.timing.pts_ns)
            .collect();
        passes.push(timestamps);
    }
    assert_eq!(passes[0][0], 0);
    assert_eq!(passes[1], passes[0]);
}
