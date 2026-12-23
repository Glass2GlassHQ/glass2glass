// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, Rate, RawVideoFormat, Segment,
};
use g2g_plugins::interlace::Interlacer;

const SIDE: usize = 4;
const FILM_RATE: u64 = 24;
const ODD_CLIP_FRAMES: u64 = 3;

fn film_time_ns(frame: u64) -> u64 {
    frame * 1_000_000_000 / FILM_RATE
}

fn film_frame(index: u64, shade: u8) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: film_time_ns(index),
        duration_ns: film_time_ns(1),
        ..FrameTiming::default()
    };
    let pixels = vec![shade; SIDE * SIDE * 3 / 2];
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, index))
}

fn segment(start: u64, base: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start,
        base,
        ..Segment::new()
    })
}

// the pts and the shades of the two fields of each output, one list per segment
async fn woven(packets: Vec<PipelinePacket>) -> Vec<Vec<(u64, [u8; 2])>> {
    let mut element = Interlacer::new();
    element
        .configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(SIDE as u32),
            height: Dim::Fixed(SIDE as u32),
            framerate: Rate::Fixed((FILM_RATE as u32) << 16),
            interlace: Interlace::Progressive,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        })
        .unwrap();
    let mut out = CollectSink::default();
    for packet in packets {
        element.process(packet, &mut out).await.unwrap();
    }
    let mut segments: Vec<Vec<(u64, [u8; 2])>> = Vec::new();
    for packet in &out.packets {
        match packet {
            PipelinePacket::Segment(_) => segments.push(Vec::new()),
            PipelinePacket::DataFrame(frame) => {
                let luma = frame.domain.as_system_slice().unwrap();
                segments
                    .last_mut()
                    .expect("a segment opens the stream")
                    .push((frame.timing.pts_ns, [luma[0], luma[SIDE]]));
            }
            _ => {}
        }
    }
    segments
}

fn clip(shades: core::ops::Range<u8>) -> Vec<PipelinePacket> {
    (0..ODD_CLIP_FRAMES)
        .zip(shades)
        .map(|(index, shade)| film_frame(index, shade))
        .collect()
}

#[tokio::test]
async fn the_second_pass_of_a_segment_loop_is_timed_like_the_first() {
    let mut packets = vec![segment(0, 0)];
    packets.extend(clip(0..3));
    packets.push(segment(0, film_time_ns(ODD_CLIP_FRAMES)));
    packets.extend(clip(10..13));
    let segments = woven(packets).await;
    let expected: Vec<(u64, [u8; 2])> = segments[0]
        .iter()
        .map(|(pts, [top, bottom])| (*pts, [top + 10, bottom + 10]))
        .collect();
    assert_eq!(segments[1], expected);
}

#[tokio::test]
async fn a_lowered_start_keeps_the_field_that_waits_for_its_partner() {
    let opening = || core::iter::once(segment(film_time_ns(1), 0)).chain(clip(0..2));
    let uninterrupted = woven(opening().chain([film_frame(2, 2)]).collect()).await;
    let lowered = opening().chain([segment(0, 0), film_frame(2, 2)]);
    assert_eq!(
        woven(lowered.collect()).await.concat(),
        uninterrupted.concat()
    );
}
