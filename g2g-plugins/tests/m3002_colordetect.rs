// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "colordetect")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Bus, BusMessage, Caps, Dim, Interlace, PropError, PropValue, Rate, RawVideoFormat,
};
use g2g_plugins::colordetect::ColorDetect;

const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const STRIPE_START: usize = 48;
const STRIPE: [u8; 3] = [200, 200, 60];
const TOMATO: [u8; 3] = [255, 99, 71];
const NAVY: [u8; 3] = [0, 0, 128];
const WHITE: [u8; 3] = [255; 3];

fn caps(format: RawVideoFormat) -> Caps {
    sized_caps(format, WIDTH as u32, HEIGHT as u32)
}

fn sized_caps(format: RawVideoFormat, width: u32, height: u32) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(4 << 16),
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

fn striped(color: [u8; 3], stripe: [u8; 3], bgra: bool) -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .map(|index| match index % WIDTH < STRIPE_START {
            true => color,
            false => stripe,
        })
        .flat_map(|[r, g, b]| match bgra {
            true => vec![b, g, r, u8::MAX],
            false => vec![r, g, b],
        })
        .collect()
}

async fn detected(
    mut element: ColorDetect,
    format: RawVideoFormat,
    frames: Vec<Vec<u8>>,
) -> Vec<(u64, String, Vec<[u8; 3]>)> {
    let (bus, handle) = Bus::new(16);
    element.set_bus(handle);
    element.configure_pipeline(&caps(format)).unwrap();
    let mut out = CollectSink::default();
    let count = frames.len();
    for (index, pixels) in (0..).zip(frames) {
        let timing = FrameTiming {
            pts_ns: index,
            ..Default::default()
        };
        let frame = Frame::from_system_bytes(pixels, timing, index);
        element
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    assert_eq!(out.packets.len(), count);
    std::iter::from_fn(|| bus.try_recv())
        .map(|message| match message {
            BusMessage::ColorDetect {
                pts_ns,
                dominant_color,
                palette,
                ..
            } => (pts_ns, dominant_color, palette),
            other => panic!("{other:?}"),
        })
        .collect()
}

// recorded from gst-plugins-rs' `colordetect` over the same frames
#[tokio::test]
async fn a_changed_dominant_color_is_posted_once_with_gstreamers_palette() {
    let frames = [TOMATO, TOMATO, NAVY, WHITE]
        .map(|color| striped(color, STRIPE, false))
        .to_vec();
    assert_eq!(
        detected(ColorDetect::new(), RawVideoFormat::Rgb8, frames).await,
        [
            (0, "tomato".into(), vec![[252, 100, 68], [204, 204, 60]]),
            (2, "goldenrod".into(), vec![[204, 204, 60], [4, 4, 132]]),
        ]
    );
}

#[tokio::test]
async fn channel_order_and_max_colors_apply() {
    let mut element = ColorDetect::new();
    element
        .set_property("max-colors", PropValue::Uint(5))
        .unwrap();
    element.set_property("quality", PropValue::Uint(1)).unwrap();
    let frames = vec![striped(TOMATO, STRIPE, true)];
    let posted = detected(element, RawVideoFormat::Bgra8, frames).await;
    assert_eq!(posted.len(), 1);
    assert_eq!(posted[0].1, "tomato");
    assert_eq!(posted[0].2.len(), 5);
    assert_eq!(posted[0].2[..2], [[252, 100, 68], [204, 204, 60]]);
}

#[tokio::test]
async fn pictures_of_one_color_are_named() {
    let frames = [WHITE, [0; 3], NAVY]
        .map(|color| striped(color, color, false))
        .to_vec();
    let names: Vec<String> = detected(ColorDetect::new(), RawVideoFormat::Rgb8, frames)
        .await
        .into_iter()
        .map(|(_, name, _)| name)
        .collect();
    assert_eq!(names, ["white", "black", "navy"]);
}

#[test]
fn values_color_thief_panics_on_are_refused() {
    let mut element = ColorDetect::new();
    for (name, value) in [("quality", 0), ("quality", 11), ("max-colors", 1)] {
        assert_eq!(
            element.set_property(name, PropValue::Uint(value)),
            Err(PropError::Value)
        );
    }
}

#[tokio::test]
async fn a_bright_8k_picture_keeps_its_color_at_the_lowest_quality() {
    const UHD_8K: (u32, u32) = (7680, 4320);
    let pixels = UHD_8K.0 as usize * UHD_8K.1 as usize;
    // yellow in one histogram bin of color-thief, then in two
    for second_blue in [0, 8] {
        let mut element = ColorDetect::new();
        element.set_property("quality", PropValue::Uint(1)).unwrap();
        let (bus, handle) = Bus::new(1);
        element.set_bus(handle);
        element
            .configure_pipeline(&sized_caps(RawVideoFormat::Rgb8, UHD_8K.0, UHD_8K.1))
            .unwrap();
        // seven pixels repeat, which no sampling step here is a multiple of
        let bytes: Vec<u8> = [[255, 255, 0].repeat(4), [255, 255, second_blue].repeat(3)]
            .concat()
            .into_iter()
            .cycle()
            .take(pixels * 3)
            .collect();
        let frame = Frame::from_system_bytes(bytes, FrameTiming::default(), 0);
        element
            .process(
                PipelinePacket::DataFrame(frame),
                &mut CollectSink::default(),
            )
            .await
            .unwrap();
        let Some(BusMessage::ColorDetect {
            dominant_color,
            palette,
            ..
        }) = bus.try_recv()
        else {
            panic!("no color for blue {second_blue}");
        };
        assert_eq!(dominant_color, "yellow");
        assert_eq!(palette[0][..2], [252, 252]);
    }
}

#[test]
fn a_picture_too_large_for_any_quality_is_refused() {
    let largest_side = 16384;
    let mut element = ColorDetect::new();
    let caps = |format| sized_caps(format, largest_side, largest_side);
    assert!(element
        .configure_pipeline(&caps(RawVideoFormat::Rgb8))
        .is_err());
    assert!(element
        .configure_pipeline(&caps(RawVideoFormat::Rgba8))
        .is_ok());
}
