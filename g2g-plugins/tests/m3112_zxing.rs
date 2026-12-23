// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "zxing")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::bus::{Bus, BusMessage, PostedFrame};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, G2gError, Interlace, PixelAspect, PropError, PropValue,
    Rate, RawVideoFormat,
};
use g2g_plugins::zxing::Zxing;

// the bars of ISO/IEC 15420 and 16388, which gst's zxing reads
const EAN_13: &str =
    "#.#...##.#.#..###.#.####.####.#...#..#.##..##.#.#.#....#.#....#.#....#.###.#..#....#.##..##.#.#";
const EAN_13_SYMBOL: &str = "4006381333931";
const CODE_39: &str = "#...#.###.###.#.#.#.#...###.###.#.###...#.#.###.#.#.#...###.###.#...#.#.###.###.#.###...#.#.###.#...#.###.###.#";
const CODE_39_SYMBOL: &str = "G2G-2";
// a picture of gst's qroverlay, one row of modules per line
const QR_CODE: &str = "\
#######.##....#...#######\n\
#.....#..##..##.#.#.....#\n\
#.###.#.#...##..#.#.###.#\n\
#.###.#..#..###...#.###.#\n\
#.###.#...#.#.#...#.###.#\n\
#.....#.####..#...#.....#\n\
#######.#.#.#.#.#.#######\n\
.........#....###........\n\
#.#...##......#.#..#..#.#\n\
..###...#.#.##.#.###.#.##\n\
#..#.###...##..#.#..###.#\n\
.##..#...#.##.#.#..#.#...\n\
...#.##.##.##..##.##....#\n\
..#.##.#.#..#..##.##...##\n\
###..##.##..#######..##.#\n\
....#...#.###.#.##.###...\n\
##.####.###.#.#.#####..#.\n\
........###..##.#...#...#\n\
#######.####....#.#.#...#\n\
#.....#...##..###...#..#.\n\
#.###.#..#.##..######..#.\n\
#.###.#..#.##....#..#.##.\n\
#.###.#.##.#..####.###.##\n\
#.....#...#.#..######....\n\
#######.##....#.#.#..#..#";
const QR_CODE_SYMBOL: &str = "https://example.com/a?b=c";

const PIXELS_PER_MODULE: usize = 4;
const QUIET_ZONE_MODULES: usize = 10;
const BAR_HEIGHT_MODULES: usize = 40;
const PTS_NS: u64 = 40_000_000;

#[derive(Clone)]
struct Picture {
    width: usize,
    height: usize,
    luma: Vec<u8>,
}

impl Picture {
    fn of(modules: &str) -> Self {
        let mut rows: Vec<&[u8]> = modules.lines().map(str::as_bytes).collect();
        if let [bars] = rows[..] {
            rows = vec![bars; BAR_HEIGHT_MODULES];
        }
        let width = (rows[0].len() + 2 * QUIET_ZONE_MODULES) * PIXELS_PER_MODULE;
        let height = (rows.len() + 2 * QUIET_ZONE_MODULES) * PIXELS_PER_MODULE;
        let module = |pixel: usize| (pixel / PIXELS_PER_MODULE).wrapping_sub(QUIET_ZONE_MODULES);
        let luma = (0..width * height)
            .map(|index| {
                let row = rows.get(module(index / width));
                match row.and_then(|row| row.get(module(index % width))) {
                    Some(b'#') => 16,
                    _ => 235,
                }
            })
            .collect();
        Self {
            width,
            height,
            luma,
        }
    }

    fn turned(&self) -> Self {
        let luma = (0..self.width)
            .flat_map(|x| (0..self.height).map(move |y| y * self.width + x))
            .map(|index| self.luma[index])
            .collect();
        Self {
            width: self.height,
            height: self.width,
            luma,
        }
    }

    fn inverted(mut self) -> Self {
        self.luma.iter_mut().for_each(|luma| *luma = 251 - *luma);
        self
    }

    fn caps(&self, format: RawVideoFormat) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Fixed(self.width as u32),
            height: Dim::Fixed(self.height as u32),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        }
    }

    fn i420(&self) -> Vec<u8> {
        let mut bytes = self.luma.clone();
        bytes.resize(self.luma.len() * 3 / 2, 128);
        bytes
    }

    fn rgba(&self) -> Vec<u8> {
        let pixel = |luma: &u8| [*luma, *luma, *luma, u8::MAX];
        self.luma.iter().flat_map(pixel).collect()
    }
}

#[derive(Debug, PartialEq)]
struct Posted {
    symbology: String,
    symbol: String,
    frame: Option<PostedFrame>,
}

async fn posted(properties: &[(&str, PropValue)], caps: Caps, bytes: Vec<u8>) -> Option<Posted> {
    let mut element = Zxing::new();
    for (name, value) in properties {
        element.set_property(name, value.clone()).unwrap();
    }
    let (bus, handle) = Bus::new(4);
    element.set_bus(handle);
    element.configure_pipeline(&caps).unwrap();
    let timing = FrameTiming {
        pts_ns: PTS_NS,
        ..FrameTiming::default()
    };
    let frame = Frame::from_system_bytes(bytes, timing, 0);
    let mut out = CollectSink::default();
    element
        .process(PipelinePacket::DataFrame(frame), &mut out)
        .await
        .unwrap();
    assert_eq!(out.packets.len(), 1);
    bus.try_recv().map(|message| match message {
        BusMessage::Barcode {
            pts_ns: PTS_NS,
            symbology,
            symbol,
            frame,
            ..
        } => Posted {
            symbology,
            symbol,
            frame,
        },
        other => panic!("{other:?}"),
    })
}

async fn read(properties: &[(&str, PropValue)], picture: &Picture) -> Option<(String, String)> {
    let caps = picture.caps(RawVideoFormat::I420);
    let posted = posted(properties, caps, picture.i420()).await?;
    Some((posted.symbology, posted.symbol))
}

fn barcode(symbology: &str, symbol: &str) -> Option<(String, String)> {
    Some((symbology.into(), symbol.into()))
}

#[tokio::test]
async fn barcodes_are_posted_under_the_names_gst_posts() {
    for (modules, symbology, symbol) in [
        (EAN_13, "EAN-13", EAN_13_SYMBOL),
        (CODE_39, "Code39", CODE_39_SYMBOL),
        (QR_CODE, "QRCode", QR_CODE_SYMBOL),
    ] {
        let picture = Picture::of(modules);
        assert_eq!(read(&[], &picture).await, barcode(symbology, symbol));
    }
}

#[tokio::test]
async fn a_light_qr_code_on_a_dark_background_is_read() {
    let picture = Picture::of(QR_CODE).inverted();
    assert_eq!(read(&[], &picture).await, barcode("QRCode", QR_CODE_SYMBOL));
}

#[tokio::test]
async fn a_barcode_in_rgba_is_read() {
    let picture = Picture::of(QR_CODE);
    let posted = posted(&[], picture.caps(RawVideoFormat::Rgba8), picture.rgba()).await;
    assert_eq!(posted.unwrap().symbol, QR_CODE_SYMBOL);
}

#[tokio::test]
async fn a_frame_smaller_than_its_caps_fails() {
    let picture = Picture::of(EAN_13);
    for format in [RawVideoFormat::I420, RawVideoFormat::Rgba8] {
        let mut element = Zxing::new();
        let (_bus, handle) = Bus::new(4);
        element.set_bus(handle);
        let huge = Picture {
            width: u32::MAX as usize,
            height: u32::MAX as usize,
            luma: Vec::new(),
        };
        element.configure_pipeline(&huge.caps(format)).unwrap();
        let frame = Frame::from_system_bytes(picture.i420(), FrameTiming::default(), 0);
        let processed = element
            .process(
                PipelinePacket::DataFrame(frame),
                &mut CollectSink::default(),
            )
            .await;
        assert_eq!(processed, Err(G2gError::CapsMismatch));
    }
}

#[tokio::test]
async fn attach_frame_posts_the_picture_with_its_caps() {
    let picture = Picture::of(EAN_13);
    let caps = picture.caps(RawVideoFormat::I420);
    let attach = [("attach-frame", PropValue::Bool(true))];
    let posted = posted(&attach, caps.clone(), picture.i420()).await;
    assert_eq!(
        posted.unwrap().frame,
        Some(PostedFrame {
            caps,
            bytes: picture.i420().into(),
        })
    );
}

#[tokio::test]
async fn bars_on_their_side_need_try_rotate() {
    let picture = Picture::of(EAN_13).turned();
    assert_eq!(read(&[], &picture).await, None);
    for faster in [false, true] {
        let properties = [
            ("try-rotate", PropValue::Bool(true)),
            ("try-faster", PropValue::Bool(faster)),
        ];
        assert_eq!(
            read(&properties, &picture).await,
            barcode("EAN-13", EAN_13_SYMBOL)
        );
    }
}

#[tokio::test]
async fn format_and_message_limit_what_is_posted() {
    let picture = Picture::of(CODE_39);
    let only = |nick: &str| [("format", PropValue::Str(nick.into()))];
    assert_eq!(
        read(&only("code_39"), &picture).await,
        barcode("Code39", CODE_39_SYMBOL)
    );
    assert_eq!(read(&only("qr_code"), &picture).await, None);
    let silent = [("message", PropValue::Bool(false))];
    assert_eq!(read(&silent, &picture).await, None);
    assert_eq!(
        Zxing::new().set_property("format", PropValue::Str("bars".into())),
        Err(PropError::Value)
    );
}
