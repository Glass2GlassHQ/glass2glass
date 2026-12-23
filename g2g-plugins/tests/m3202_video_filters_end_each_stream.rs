// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/element_in_a_graph.rs"]
mod element_in_a_graph;
#[path = "common/scripted_source.rs"]
mod scripted_source;
#[path = "common/timeline_ends.rs"]
mod timeline_ends;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::deinterlace::Deinterlace;
use g2g_plugins::videorate::VideoRate;
use timeline_ends::{assert_ends_before_a_segment, assert_ends_before_new_caps, assert_runs_on};

const FPS: u32 = 25;
const FRAME_NS: u64 = 40_000_000;
const PICTURES: u64 = 5;
const HEIGHT: u32 = 16;

fn i420_caps(width: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(width),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(FPS << 16),
        interlace: Interlace::Interleaved,
        colorimetry: Colorimetry::BT601,
        pixel_aspect: PixelAspect::SQUARE,
    }
}

// each picture has another grey level on each line
fn pictures(width: u32) -> Vec<PipelinePacket> {
    let pixels = width * HEIGHT * 3 / 2;
    (0..PICTURES)
        .map(|index| {
            let timing = FrameTiming {
                pts_ns: index * FRAME_NS,
                dts_ns: index * FRAME_NS,
                duration_ns: FRAME_NS,
                ..FrameTiming::default()
            };
            let picture = (0..pixels)
                .map(|pixel| (pixel / width * 7 + index as u32 * 13) as u8)
                .collect();
            PipelinePacket::DataFrame(Frame::from_system_bytes(picture, timing, index))
        })
        .collect()
}

async fn assert_sends_each_picture<E: AsyncElement>(new_element: impl Fn() -> E) {
    const NARROW: u32 = 16;
    const WIDE: u32 = 32;
    let caps = i420_caps(NARROW);
    let input = || pictures(NARROW);
    assert_ends_before_a_segment(&new_element, &caps, input).await;
    assert_runs_on(&new_element, &caps, input).await;
    let resized = i420_caps(WIDE);
    let after = || pictures(WIDE);
    assert_ends_before_new_caps(&new_element, [(&caps, &input), (&resized, &after)]).await;
}

#[tokio::test]
async fn deinterlace() {
    assert_sends_each_picture(Deinterlace::new).await;
}

#[tokio::test]
async fn videorate() {
    assert_sends_each_picture(|| VideoRate::new(f64::from(FPS))).await;
}
