// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "svg")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, G2gError, Interlace, PixelAspect, PropError, PropValue,
    Rate, RawVideoFormat, VideoCodec,
};
use g2g_plugins::rsvgdec::RsvgDec;
use g2g_plugins::rsvgoverlay::RsvgOverlay;
use g2g_plugins::typefind::{elementary_video_caps, sniff_caps};

const TRANSPARENT: [u8; 4] = [0; 4];
const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const HALF_RED: [u8; 4] = [255, 0, 0, 128];

// one red pixel
const PNG_DATA_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

// 40x20, the left half red at half opacity
const HALF_RED_SVG: &str = r##"<?xml version="1.0"?>
<!DOCTYPE svg [<!ENTITY red "#ff0000">]>
<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">
  <svg width="40" height="20"><rect width="20" height="20" fill="&red;" fill-opacity="0.5"/></svg>
</svg>
"##;

#[derive(Debug, PartialEq)]
struct Picture {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl Picture {
    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let offset = ((y * self.width + x) * 4) as usize;
        self.rgba[offset..offset + 4].try_into().unwrap()
    }
}

fn decoder() -> RsvgDec {
    let mut decoder = RsvgDec::new();
    decoder
        .configure_pipeline(&elementary_video_caps(VideoCodec::Svg))
        .unwrap();
    decoder
}

fn pictures(sink: CollectSink) -> Vec<Picture> {
    let mut size = (0, 0);
    let mut pictures = Vec::new();
    for packet in sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::RawVideo {
                format: RawVideoFormat::Rgba8,
                width: Dim::Fixed(width),
                height: Dim::Fixed(height),
                ..
            }) => size = (width, height),
            PipelinePacket::DataFrame(frame) => pictures.push(Picture {
                width: size.0,
                height: size.1,
                rgba: frame.domain.as_system_slice().unwrap().to_vec(),
            }),
            other => panic!("{other:?}"),
        }
    }
    pictures
}

fn bytes(document: &str) -> PipelinePacket {
    let bytes = document.as_bytes().to_vec();
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
}

async fn decode(document: &str) -> Result<Picture, G2gError> {
    let mut decoder = decoder();
    let mut sink = CollectSink::default();
    decoder.process(bytes(document), &mut sink).await?;
    decoder.process(PipelinePacket::Eos, &mut sink).await?;
    let mut pictures = pictures(sink);
    assert_eq!(pictures.len(), 1);
    Ok(pictures.remove(0))
}

fn with_image(href: &str) -> String {
    format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        width="8" height="8"><image width="8" height="8" xlink:href="{href}"/></svg>"#
    )
}

#[tokio::test]
async fn an_svg_becomes_rgba_with_straight_alpha_at_its_own_size() {
    let picture = decode(HALF_RED_SVG).await.unwrap();
    assert_eq!((picture.width, picture.height), (40, 20));
    assert_eq!(picture.pixel(10, 10), HALF_RED);
    assert_eq!(picture.pixel(30, 10), TRANSPARENT);
}

#[tokio::test]
async fn a_document_can_be_cut_anywhere_or_follow_another() {
    let whole = decode(HALF_RED_SVG).await.unwrap();
    // the second cut is behind the closing tag of the inner svg element
    let inner_end = HALF_RED_SVG.find("</svg>").unwrap() + "</svg>".len();
    for cut in [70, inner_end] {
        let mut decoder = decoder();
        let mut sink = CollectSink::default();
        let (start, end) = HALF_RED_SVG.split_at(cut);
        for part in [start, end, HALF_RED_SVG] {
            decoder.process(bytes(part), &mut sink).await.unwrap();
        }
        decoder
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        let decoded = pictures(sink);
        assert_eq!(decoded.len(), 2, "cut at {cut}");
        assert!(decoded.iter().all(|picture| *picture == whole));
    }

    let padded = format!("{HALF_RED_SVG}<!-- {} -->", "-_".repeat(5000));
    let mut decoder = decoder();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut decoder, padded.as_bytes(), &mut sink).await;
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    assert_eq!(pictures(sink), [whole]);
}

#[tokio::test]
async fn only_pictures_in_the_document_are_drawn() {
    assert_eq!(
        decode(&with_image(PNG_DATA_URL)).await.unwrap().pixel(4, 4),
        RED
    );

    let png = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/still_64x48_pal8.png"
    );
    assert!(std::path::Path::new(png).exists());
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    let url = format!("http://{}/picture.png", server.local_addr().unwrap());
    let svg = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='8' height='8'%3E%3Crect width='8' height='8'/%3E%3C/svg%3E";
    for href in [png.to_owned(), format!("file://{png}"), url, svg.to_owned()] {
        let picture = decode(&with_image(&href)).await.unwrap();
        assert_eq!(picture.pixel(4, 4), TRANSPARENT, "{href}");
    }
    assert_eq!(
        server.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[tokio::test]
async fn a_document_that_needs_too_much_memory_fails() {
    let svg = |side: u32, content: &str| {
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}">{content}</svg>"#
        )
    };
    let nested = |attribute: &str, depth: usize| {
        let open = format!("<g {attribute}><rect width='4000' height='4000'/>");
        format!("{}{}", open.repeat(depth), "</g>".repeat(depth))
    };
    let laughs = r#"<!DOCTYPE svg [<!ENTITY a "ha"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
        <!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;"><!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;">
        <!ENTITY e "&d;&d;&d;&d;&d;&d;&d;&d;&d;&d;">]>
        <svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><text>&e;&e;&e;</text></svg>"#;
    let with_entity = |value: &str, references: usize| {
        let references = "&a;".repeat(references);
        format!(
            r#"<!DOCTYPE svg [<!ENTITY a "{value}">]>{}"#,
            svg(8, &references)
        )
    };
    let pattern = r#"<pattern id="p" patternUnits="userSpaceOnUse" width="90000" height="90000">
        <rect width="9" height="9"/></pattern><rect width="8" height="8" fill="url(#p)"/>"#;
    let filter = r#"<filter id="f" x="-1000%" y="-1000%" width="9000%" height="9000%">
        <feGaussianBlur stdDeviation="2"/></filter>
        <rect width="4000" height="4000" filter="url(#f)"/>"#;
    for document in [
        svg(100_000, ""),
        svg(4000, &nested("opacity='0.5'", 100)),
        svg(8, &nested("", 50_000)),
        svg(8, pattern),
        svg(4000, filter),
        svg(8, &"<g/>".repeat(1_000_001)),
        with_entity(&"ha".repeat(500_000), 100),
        with_entity(&format!("{}{}", "<g>".repeat(300), "</g>".repeat(300)), 1),
        with_entity("<g/>", 1_000_001),
        laughs.to_owned(),
    ] {
        assert_eq!(decode(&document).await, Err(G2gError::CapsMismatch));
    }
    decode(&svg(8, &nested("", 250))).await.unwrap();
    decode(&with_entity("<g/>", 3)).await.unwrap();
    let drawn = decode(&svg(100, &nested("opacity='0.5'", 100))).await;
    assert!((127..=128).contains(&drawn.unwrap().pixel(50, 50)[3]));
}

#[test]
fn an_svg_is_known_by_its_root_element() {
    let svg = Some(elementary_video_caps(VideoCodec::Svg));
    assert_eq!(sniff_caps(HALF_RED_SVG.as_bytes()), svg);
    assert_eq!(sniff_caps(b"<svg width='1' height='1'/>"), svg);
    assert_ne!(sniff_caps(b"<?xml version='1.0'?><tt/>"), svg);
}

const VIDEO_WIDTH: u32 = 100;
const VIDEO_HEIGHT: u32 = 60;

async fn overlaid(properties: &[(&str, PropValue)]) -> Picture {
    let mut overlay = RsvgOverlay::new();
    let red = r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="20"><rect width="100%" height="100%" fill="red"/></svg>"#;
    overlay
        .set_property("data", PropValue::Str(red.into()))
        .unwrap();
    for (name, value) in properties {
        overlay.set_property(name, value.clone()).unwrap();
    }
    overlay
        .configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(VIDEO_WIDTH),
            height: Dim::Fixed(VIDEO_HEIGHT),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        })
        .unwrap();
    let blue = BLUE.repeat((VIDEO_WIDTH * VIDEO_HEIGHT) as usize);
    let frame = Frame::from_system_bytes(blue, FrameTiming::default(), 0);
    let mut sink = CollectSink::default();
    overlay
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    let mut picture = pictures(sink).remove(0);
    (picture.width, picture.height) = (VIDEO_WIDTH, VIDEO_HEIGHT);
    picture
}

#[tokio::test]
async fn an_overlay_is_placed_as_its_properties_say() {
    let int = PropValue::Int;
    let double = PropValue::Double;
    // left, top, right and bottom of the red area
    for (properties, area) in [
        (vec![], [0, 0, 10, 20]),
        (vec![("x", int(30)), ("y", int(-5))], [30, 0, 40, 15]),
        (vec![("width", int(40))], [0, 0, 40, 20]),
        (
            vec![
                ("x-relative", double(0.5)),
                ("y-relative", double(0.25)),
                ("height-relative", double(0.5)),
            ],
            [50, 15, 60, 45],
        ),
        // pixels win over a share
        (
            vec![("x", int(20)), ("x-relative", double(0.5))],
            [20, 0, 30, 20],
        ),
        (
            vec![("x", int(20)), ("fit-to-frame", PropValue::Bool(true))],
            [0, 0, VIDEO_WIDTH, VIDEO_HEIGHT],
        ),
    ] {
        let picture = overlaid(&properties).await;
        let [left, top, right, bottom] = area;
        for y in 0..VIDEO_HEIGHT {
            for x in 0..VIDEO_WIDTH {
                let inside = (left..right).contains(&x) && (top..bottom).contains(&y);
                let expected = if inside { RED } else { BLUE };
                assert_eq!(picture.pixel(x, y), expected, "{properties:?} at {x},{y}");
            }
        }
    }
}

#[test]
fn an_unreadable_svg_is_refused() {
    let mut overlay = RsvgOverlay::new();
    for (name, value) in [("data", "<svg"), ("location", "/no/such/file.svg")] {
        assert_eq!(
            overlay.set_property(name, PropValue::Str(value.into())),
            Err(PropError::Value)
        );
    }
}
