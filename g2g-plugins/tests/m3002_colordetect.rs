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
    Caps::RawVideo {
        format,
        width: Dim::Fixed(WIDTH as u32),
        height: Dim::Fixed(HEIGHT as u32),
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
