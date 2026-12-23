// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    Caps, Colorimetry, Dim, Interlace, MultiInputElement, PixelAspect, Rate, RawVideoFormat,
    Segment,
};
use g2g_plugins::codecalpha::AlphaCombine;
use g2g_plugins::smpte::Smpte;

const SIDE: usize = 8;
const LUMA: usize = SIDE * SIDE;
const FRAME_NS: u64 = 100_000_000;
const PASS_FRAMES: u64 = 4;
const PASS_NS: u64 = PASS_FRAMES * FRAME_NS;

fn i420_caps(framerate: Rate) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(SIDE as u32),
        height: Dim::Fixed(SIDE as u32),
        framerate,
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn picture(index: u64, shade: u8) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * FRAME_NS,
        duration_ns: FRAME_NS,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        vec![shade; LUMA * 3 / 2],
        timing,
        index,
    ))
}

fn segment(base: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        base,
        ..Segment::new()
    })
}

fn pass(base: u64, first_shade: u8) -> Vec<PipelinePacket> {
    let pictures = (0..PASS_FRAMES).map(|index| picture(index, first_shade + index as u8));
    core::iter::once(segment(base)).chain(pictures).collect()
}

async fn feed(
    element: &mut impl MultiInputElement,
    input: usize,
    packets: Vec<PipelinePacket>,
    out: &mut CollectSink,
) {
    for packet in packets {
        element.process(input, packet, out).await.unwrap();
    }
}

// each segment's base and the pts and last byte of the pictures behind it
fn played(out: &CollectSink) -> Vec<(u64, Vec<(u64, u8)>)> {
    let mut played: Vec<(u64, Vec<(u64, u8)>)> = Vec::new();
    for packet in &out.packets {
        match packet {
            PipelinePacket::Segment(segment) => played.push((segment.base, Vec::new())),
            PipelinePacket::DataFrame(frame) => {
                let last = *frame.domain.as_system_slice().unwrap().last().unwrap();
                let (_, pictures) = played.last_mut().expect("a segment opens the stream");
                pictures.push((frame.timing.pts_ns / FRAME_NS, last));
            }
            _ => {}
        }
    }
    played
}

const COLOR: usize = 0;
const ALPHA: usize = 1;

fn alpha_combine() -> AlphaCombine {
    let mut element = AlphaCombine::new();
    for input in [COLOR, ALPHA] {
        element
            .configure_pipeline(input, &i420_caps(Rate::Any))
            .unwrap();
    }
    element
}

#[tokio::test]
async fn alpha_of_the_second_pass_is_waited_for_when_colour_arrives_first() {
    let mut element = alpha_combine();
    let mut out = CollectSink::default();
    feed(&mut element, ALPHA, pass(0, 10), &mut out).await;
    feed(&mut element, COLOR, pass(0, 0), &mut out).await;
    feed(&mut element, COLOR, pass(PASS_NS, 0), &mut out).await;
    feed(&mut element, ALPHA, pass(PASS_NS, 20), &mut out).await;
    let alphas = |first: u8| (0..4).map(|i| (u64::from(i), first + i)).collect();
    assert_eq!(played(&out), [(0, alphas(10)), (PASS_NS, alphas(20))]);
}

#[tokio::test]
async fn colour_of_the_first_pass_takes_its_own_alpha_when_alpha_arrives_first() {
    let mut element = alpha_combine();
    let mut out = CollectSink::default();
    feed(&mut element, ALPHA, pass(0, 10), &mut out).await;
    feed(&mut element, ALPHA, pass(PASS_NS, 20), &mut out).await;
    feed(&mut element, COLOR, pass(0, 0), &mut out).await;
    feed(&mut element, COLOR, pass(PASS_NS, 0), &mut out).await;
    let alphas = |first: u8| (0..4).map(|i| (u64::from(i), first + i)).collect();
    assert_eq!(played(&out), [(0, alphas(10)), (PASS_NS, alphas(20))]);
}

#[tokio::test]
async fn alpha_from_a_source_without_segments_is_still_used() {
    let mut element = alpha_combine();
    let mut out = CollectSink::default();
    feed(&mut element, COLOR, pass(0, 0), &mut out).await;
    feed(&mut element, ALPHA, pass(0, 10).split_off(1), &mut out).await;
    assert_eq!(played(&out)[0].1.len() as u64, PASS_FRAMES);
}

const OUTGOING: usize = 0;
const INCOMING: usize = 1;

fn smpte(framerate: Rate) -> Smpte {
    let mut element = Smpte::new().with_duration_ns(PASS_NS);
    for input in [OUTGOING, INCOMING] {
        element
            .configure_pipeline(input, &i420_caps(framerate.clone()))
            .unwrap();
    }
    element
}

#[tokio::test]
async fn smpte_times_the_second_pass_of_its_first_input_from_the_start() {
    let mut element = smpte(Rate::Fixed(10 << 16));
    let mut out = CollectSink::default();
    // the first input is a whole pass ahead, so its second segment waits behind queued pictures
    feed(&mut element, OUTGOING, pass(0, 0), &mut out).await;
    feed(&mut element, OUTGOING, pass(PASS_NS, 0), &mut out).await;
    feed(&mut element, INCOMING, pass(0, 0), &mut out).await;
    feed(&mut element, INCOMING, pass(PASS_NS, 0), &mut out).await;
    let timestamps: Vec<(u64, Vec<u64>)> = played(&out)
        .into_iter()
        .map(|(base, pictures)| (base, pictures.into_iter().map(|(pts, _)| pts).collect()))
        .collect();
    let every_picture: Vec<u64> = (0..PASS_FRAMES).collect();
    assert_eq!(
        timestamps,
        [(0, every_picture.clone()), (PASS_NS, every_picture)]
    );
}

#[tokio::test]
async fn smpte_keeps_input_timestamps_when_the_caps_have_no_frame_rate() {
    let mut element = smpte(Rate::Any);
    let mut out = CollectSink::default();
    feed(&mut element, OUTGOING, pass(0, 0), &mut out).await;
    feed(&mut element, INCOMING, pass(0, 0), &mut out).await;
    let timestamps: Vec<u64> = played(&out)[0].1.iter().map(|(pts, _)| *pts).collect();
    assert_eq!(timestamps, (0..PASS_FRAMES).collect::<Vec<_>>());
}
