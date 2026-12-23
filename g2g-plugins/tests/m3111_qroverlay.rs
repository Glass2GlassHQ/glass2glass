// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "qroverlay")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AllocationParams, AsyncElement, Caps, Colorimetry, Dim, Interlace, OverlayCompositionMeta,
    PixelAspect, PropError, PropValue, Rate, RawVideoFormat,
};
use g2g_plugins::qroverlay::{DebugQrOverlay, FrameDescription, QrContent, QrOverlay};

const WIDTH: usize = 640;
const HEIGHT: usize = 360;
const FRAME_PERIOD_NS: u64 = 33_333_333;
const BLUE: [u8; 4] = [0, 0, 255, 255];

// gst's zxing reads DATA out of these modules, one row per line
const DATA: &str = "https://example.com/a?b=c";
const MODULES: &str = "\
#######..###.#..#.#######\n\
#.....#...#.#####.#.....#\n\
#.###.#.#.###.#...#.###.#\n\
#.###.#.#....###..#.###.#\n\
#.###.#.#..###..#.#.###.#\n\
#.....#.#.###.##..#.....#\n\
#######.#.#.#.#.#.#######\n\
........#...#.#.#........\n\
#.#####...##.#....#####..\n\
#.#.#...###..#...#.#...#.\n\
#####.#.#.#.#####..#.#.##\n\
####.#.....#..###.##....#\n\
.####.##.##.####.##.#.###\n\
#.####.#........#..#.#.#.\n\
#...#.##.####..#..####.##\n\
#..##...####..#######...#\n\
#.##..##.#.###..#####.#..\n\
........#.#.#####...##...\n\
#######..#...##.#.#.#.###\n\
#.....#.#####.#.#...##.##\n\
#.###.#.###.#########.#..\n\
#.###.#.#..#...#.##.#####\n\
#.###.#.###..#.#.....##.#\n\
#.....#..##.....##.###..#\n\
#######.####.#...########";
// where gst puts them with x=25 y=75 size=50
const GST_LEFT: usize = 114;
const GST_TOP: usize = 132;
const GST_SIDE: usize = 180;

fn configured<E: AsyncElement>(mut overlay: E, properties: &[(&str, PropValue)]) -> E {
    for (name, value) in properties {
        overlay.set_property(name, value.clone()).unwrap();
    }
    overlay
        .configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(WIDTH as u32),
            height: Dim::Fixed(HEIGHT as u32),
            framerate: Rate::Fixed(30 << 16),
            interlace: Interlace::Progressive,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        })
        .unwrap();
    overlay
}

async fn drawn(overlay: &mut impl AsyncElement, index: u64) -> Frame {
    let timing = FrameTiming {
        pts_ns: index * FRAME_PERIOD_NS,
        ..FrameTiming::default()
    };
    let frame = Frame::from_system_bytes(BLUE.repeat(WIDTH * HEIGHT), timing, index);
    let mut sink = CollectSink::default();
    overlay
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    match sink.packets.pop() {
        Some(PipelinePacket::DataFrame(frame)) => frame,
        other => panic!("{other:?}"),
    }
}

fn modules(pixels: &[u8], stride: usize, (left, top, side): (usize, usize, usize)) -> String {
    let across = MODULES.lines().count() + 2;
    let centre = |module: usize| (2 * module + 1) * side / (2 * across);
    let rows = (1..across - 1).map(|row| {
        (1..across - 1)
            .map(|column| {
                let pixel = (top + centre(row)) * stride + left + centre(column);
                match pixels[pixel * 4] {
                    0 => '#',
                    _ => '.',
                }
            })
            .collect::<String>()
    });
    rows.collect::<Vec<_>>().join("\n")
}

fn placed() -> Vec<(&'static str, PropValue)> {
    Vec::from([
        ("data", PropValue::Str(DATA.into())),
        ("case-sensitive", PropValue::Bool(true)),
        ("x", PropValue::Double(25.0)),
        ("y", PropValue::Double(75.0)),
        ("size", PropValue::Double(50.0)),
    ])
}

#[tokio::test]
async fn the_code_is_readable_and_where_gst_puts_it() {
    let mut overlay = configured(QrOverlay::new(), &placed());
    let frame = drawn(&mut overlay, 0).await;
    let pixels = frame.domain.as_system_slice().unwrap();
    for (index, pixel) in pixels.chunks(4).enumerate() {
        let (x, y) = (index % WIDTH, index / WIDTH);
        let inside = (GST_LEFT..GST_LEFT + GST_SIDE).contains(&x)
            && (GST_TOP..GST_TOP + GST_SIDE).contains(&y);
        assert_eq!(pixel != BLUE, inside, "pixel {x},{y}");
    }
    assert_eq!(
        modules(pixels, WIDTH, (GST_LEFT, GST_TOP, GST_SIDE)),
        MODULES
    );
}

#[tokio::test]
async fn a_sink_that_renders_overlays_gets_the_bitmap_and_the_untouched_picture() {
    let mut overlay = configured(QrOverlay::new(), &placed());
    let requests = overlay.meta_requests();
    overlay.configure_allocation(&AllocationParams::meta_demand(requests));
    let frame = drawn(&mut overlay, 0).await;
    let pixels = frame.domain.as_system_slice().unwrap();
    assert!(pixels.chunks(4).all(|pixel| pixel == BLUE));
    let composition = frame.meta.get::<OverlayCompositionMeta>().unwrap();
    let [rectangle] = composition.rectangles() else {
        panic!("{composition:?}")
    };
    let side = rectangle.pixel_size().0 as usize;
    assert_eq!(modules(rectangle.pixels(), side, (0, 0, side)), MODULES);
}

#[tokio::test]
async fn new_data_replaces_the_code_and_no_data_draws_nothing() {
    let mut overlay = configured(QrOverlay::new(), &placed());
    let before = drawn(&mut overlay, 0).await;
    overlay
        .set_property("data", PropValue::Str("other".into()))
        .unwrap();
    let after = drawn(&mut overlay, 1).await;
    assert_ne!(
        before.domain.as_system_slice(),
        after.domain.as_system_slice()
    );
    // a QR code has room for 2953 bytes at most
    for data in [String::new(), "x".repeat(3000)] {
        overlay.set_property("data", PropValue::Str(data)).unwrap();
        let empty = drawn(&mut overlay, 2).await;
        assert_eq!(
            empty.domain.as_system_slice().unwrap(),
            BLUE.repeat(WIDTH * HEIGHT)
        );
    }
}

#[test]
fn debugqroverlay_describes_each_frame_as_gst_does() {
    let mut description = FrameDescription::default();
    for (name, value) in [
        ("extra-data-name", PropValue::Str("BITRATE".into())),
        ("extra-data-array", PropValue::Str("240,480".into())),
        ("extra-data-interval-buffers", PropValue::Uint(2)),
    ] {
        description.set_property(name, value).unwrap();
    }
    // read by gst's zxing out of the pictures of gst's debugqroverlay
    let expected = [
        r#"{"TIMESTAMP":0,"BUFFERCOUNT":1,"FRAMERATE":"30/1","NAME":"debugqroverlay0","BITRATE":"240"}"#,
        r#"{"TIMESTAMP":33333333,"BUFFERCOUNT":2,"FRAMERATE":"30/1","NAME":"debugqroverlay0"}"#,
        r#"{"TIMESTAMP":66666666,"BUFFERCOUNT":3,"FRAMERATE":"30/1","NAME":"debugqroverlay0","BITRATE":"480"}"#,
    ];
    for (index, expected) in expected.into_iter().enumerate() {
        let timing = FrameTiming {
            pts_ns: index as u64 * FRAME_PERIOD_NS,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(Vec::new(), timing, 0);
        let text = description.next_text(&frame, &Rate::Fixed(30 << 16), "debugqroverlay0");
        assert_eq!(text.as_deref(), Some(expected));
    }
}

#[test]
fn each_overlay_is_logged_under_the_name_of_its_type() {
    let categories = [
        QrOverlay::new().log_category(),
        DebugQrOverlay::new().log_category(),
    ];
    assert_eq!(categories, ["QrOverlay", "DebugQrOverlay"]);
}

#[test]
fn values_out_of_range_are_refused() {
    let mut overlay = DebugQrOverlay::new();
    for (name, value) in [
        ("size", PropValue::Double(100.5)),
        ("x", PropValue::Double(-1.0)),
        ("qrcode-error-correction", PropValue::Uint(4)),
        ("extra-data-interval-buffers", PropValue::Uint(0)),
    ] {
        assert_eq!(overlay.set_property(name, value), Err(PropError::Value));
    }
}
