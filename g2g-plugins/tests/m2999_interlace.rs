// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, Dim, G2gError, Interlace, PropValue, Rate, RawVideoFormat};
use g2g_plugins::interlace::Interlacer;

const WIDTH: usize = 4;
const HEIGHT: usize = 4;
const LUMA_BYTES: usize = WIDTH * HEIGHT;
const FRAME_BYTES: usize = LUMA_BYTES * 3 / 2;
const FILM_RATE: u32 = 24;

fn film_time_ns(frame: u8) -> u64 {
    u64::from(frame) * 1_000_000_000 / u64::from(FILM_RATE)
}

fn film_caps(interlace: Interlace) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(WIDTH as u32),
        height: Dim::Fixed(HEIGHT as u32),
        framerate: Rate::Fixed(FILM_RATE << 16),
        interlace,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

async fn interlaced(pattern: &str, offset: u64, top_field_first: bool, frames: u8) -> CollectSink {
    let mut element = Interlacer::new();
    for (name, value) in [
        ("field-pattern", PropValue::Str(pattern.into())),
        ("pattern-offset", PropValue::Uint(offset)),
        ("top-field-first", PropValue::Bool(top_field_first)),
    ] {
        element.set_property(name, value).unwrap();
    }
    element
        .configure_pipeline(&film_caps(Interlace::Progressive))
        .unwrap();
    let mut out = CollectSink::default();
    for index in 0..frames {
        let timing = FrameTiming {
            pts_ns: film_time_ns(index),
            duration_ns: film_time_ns(1),
            ..Default::default()
        };
        let frame = Frame::from_system_bytes(vec![index; FRAME_BYTES], timing, index.into());
        element
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    out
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

// the input frames the top and bottom field of each output came from, as "top/bottom"
fn field_sources(sink: &CollectSink) -> String {
    let pairs: Vec<String> = data_frames(sink)
        .into_iter()
        .map(|frame| {
            let bytes = frame.domain.as_system_slice().unwrap();
            let (luma, chroma) = bytes.split_at(LUMA_BYTES);
            for (plane, width) in [(luma, WIDTH), (chroma, WIDTH / 2)] {
                for (row, samples) in plane.chunks(width).enumerate() {
                    assert!(samples.iter().all(|&s| s == bytes[(row % 2) * WIDTH]));
                }
            }
            format!("{}/{}", bytes[0], bytes[WIDTH])
        })
        .collect();
    pairs.join(" ")
}

// recorded from gst-launch-1.0 1.28 `interlace` over numbered flat frames
#[tokio::test]
async fn cadences_match_gstreamer() {
    let recorded = [
        ("1:1", 0, false, "1/0 3/2 5/4 7/6"),
        ("2:2", 0, false, "0/0 1/1 2/2 3/3 4/4 5/5 6/6 7/7 8/8"),
        (
            "2:3",
            0,
            false,
            "0/0 1/1 2/1 3/2 3/3 4/4 5/5 6/5 7/6 7/7 8/8",
        ),
        (
            "2:3",
            0,
            true,
            "0/0 1/1 1/2 2/3 3/3 4/4 5/5 5/6 6/7 7/7 8/8",
        ),
        (
            "2:3",
            1,
            false,
            "0/0 1/0 2/1 2/2 3/3 4/4 5/4 6/5 6/6 7/7 8/8",
        ),
        (
            "2:3:3:2",
            0,
            true,
            "0/0 1/1 1/2 2/2 3/3 4/4 5/5 5/6 6/6 7/7 8/8",
        ),
        (
            "2:3:3:2",
            2,
            true,
            "0/0 0/1 1/2 2/3 3/3 4/4 4/5 5/6 6/7 7/7 8/8",
        ),
        (
            "3:4-3",
            0,
            false,
            "0/0 1/0 1/1 2/1 2/2 3/2 3/3 4/3 4/4 5/5 5/5 6/6 6/6 7/7 7/7 8/8",
        ),
        (
            "3-7:4",
            1,
            false,
            "0/0 1/0 1/1 2/2 3/2 3/3 4/4 5/4 5/5 6/6 6/6 7/7 8/7 8/8",
        ),
        (
            "3:3:4",
            0,
            false,
            "0/0 1/0 1/1 2/2 2/2 3/3 4/3 4/4 5/5 5/5 6/6 7/6 7/7 8/8 8/8",
        ),
        (
            "3:3",
            0,
            true,
            "0/0 0/1 1/1 2/2 2/3 3/3 4/4 4/5 5/5 6/6 6/7 7/7 8/8",
        ),
        ("3:2-4", 0, false, "0/0 1/0 2/1 3/2 4/3 5/4 5/5 6/6 7/7 8/8"),
        ("1:2-4", 0, false, "1/0 2/1 3/2 4/3 5/4 6/6 7/7 8/8"),
        ("1:2-4", 1, true, "0/0 1/1 2/2 3/3 4/5 5/6 6/7 7/8"),
    ];
    for (pattern, offset, top_field_first, expected) in recorded {
        let out = interlaced(pattern, offset, top_field_first, 9).await;
        assert_eq!(
            field_sources(&out),
            expected,
            "{pattern} offset {offset} top-field-first {top_field_first}"
        );
    }
}

#[tokio::test]
async fn the_long_euro_pattern_repeats_one_field_in_twelve_frames() {
    let out = interlaced("2-11:3", 0, false, 14).await;
    assert_eq!(
        field_sources(&out),
        "0/0 1/1 2/2 3/3 4/4 5/5 6/6 7/7 8/8 9/9 10/10 11/11 12/11 13/12"
    );
}

#[tokio::test]
async fn telecine_declares_its_rate_order_and_even_timestamps() {
    let out = interlaced("2:3", 0, false, 5).await;
    let Some(PipelinePacket::CapsChanged(Caps::RawVideo {
        framerate,
        interlace,
        ..
    })) = out.packets.first()
    else {
        panic!("caps come before the first frame");
    };
    assert_eq!(*framerate, Rate::Fixed(30 << 16));
    assert_eq!(*interlace, Interlace::InterleavedBottomFieldFirst);

    // recorded from gst, the last one is input frame 4's own timestamp
    let recorded = [
        0,
        33_333_333,
        66_666_666,
        100_000_000,
        133_333_333,
        film_time_ns(4),
    ];
    let frames = data_frames(&out);
    assert_eq!(frames.len(), recorded.len());
    for (frame, recorded) in frames.iter().zip(recorded) {
        assert!(frame.timing.pts_ns.abs_diff(recorded) <= 1);
    }
    assert!(data_frames(&out)
        .iter()
        .all(|frame| frame.timing.duration_ns == 33_333_333));
}

#[test]
fn interlaced_input_is_refused() {
    let caps = film_caps(Interlace::Interleaved);
    let mut element = Interlacer::new();
    assert_eq!(element.intercept_caps(&caps), Err(G2gError::CapsMismatch));
    assert!(element.configure_pipeline(&caps).is_err());
}
