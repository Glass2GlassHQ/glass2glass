// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::CaptionMeta;
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, PropError, PropValue, Rate,
    RawVideoFormat,
};
use g2g_plugins::cea::{parse_cc_data, Cc708Enc, CcTriple};
use g2g_plugins::cea708overlay::Cea708Overlay;
use g2g_plugins::subparse::parse_srt;

// tools/caption-fixtures.py: a CEA-608 pop-on caption, one byte pair per picture
const CC_DATA: &[u8] = include_bytes!("fixtures/bframes_cea608_gst.cc_data");
// the pictures its end of caption and erase commands are on
const SHOWN_AT: usize = 22;
const ERASED_AT: usize = 36;

const WIDTH: usize = 640;
const HEIGHT: usize = 480;
const FRAME_PERIOD_NS: u64 = 40_000_000;
const GREY: u8 = 0x40;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Drawn {
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
}

fn drawn_area(rgba: &[u8]) -> Option<Drawn> {
    let changed = |index: usize| rgba[index * 4..index * 4 + 3] != [GREY; 3];
    let mut area: Option<Drawn> = None;
    for index in (0..WIDTH * HEIGHT).filter(|index| changed(*index)) {
        let (x, y) = (index % WIDTH, index / WIDTH);
        let area = area.get_or_insert(Drawn {
            top: y,
            bottom: y,
            left: x,
            right: x,
        });
        area.bottom = y;
        area.left = area.left.min(x);
        area.right = area.right.max(x);
    }
    area
}

fn overlay(properties: &[(&str, PropValue)]) -> Cea708Overlay {
    let mut overlay = Cea708Overlay::new();
    for (name, value) in properties {
        overlay.set_property(name, value.clone()).unwrap();
    }
    overlay
        .configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(WIDTH as u32),
            height: Dim::Fixed(HEIGHT as u32),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Progressive,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        })
        .unwrap();
    overlay
}

// one grey frame per entry with those captions on it, and the area drawn on each
async fn draw(mut overlay: Cea708Overlay, captions: Vec<Vec<CcTriple>>) -> Vec<Option<Drawn>> {
    let mut sink = CollectSink::default();
    for (index, triples) in captions.into_iter().enumerate() {
        let timing = FrameTiming {
            pts_ns: index as u64 * FRAME_PERIOD_NS,
            ..FrameTiming::default()
        };
        let mut frame = Frame::from_system_bytes(vec![GREY; WIDTH * HEIGHT * 4], timing, 0);
        let mut meta = CaptionMeta::new();
        for triple in triples {
            meta.push(triple.into());
        }
        frame.meta.attach(meta);
        overlay
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
    }
    sink.packets
        .iter()
        .map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => drawn_area(frame.domain.as_system_slice().unwrap()),
            other => panic!("{other:?}"),
        })
        .collect()
}

fn cea608_captions() -> Vec<Vec<CcTriple>> {
    CC_DATA.chunks(3).map(parse_cc_data).collect()
}

fn cea708_captions(service: u8, frames: usize) -> Vec<Vec<CcTriple>> {
    let mut encoder = Cc708Enc::for_service(service);
    encoder.push_cue(&parse_srt("1\n00:00:00,000 --> 00:00:09,000\nTOP\nLINES\n")[0]);
    (0..frames)
        .map(|_| {
            let (cc_type, b0, b1) = encoder.next_triple();
            Vec::from([CcTriple { cc_type, b0, b1 }])
        })
        .collect()
}

#[tokio::test]
async fn a_cea608_caption_is_on_the_bottom_row_until_it_is_erased() {
    let drawn = draw(overlay(&[]), cea608_captions()).await;
    for (index, area) in drawn.iter().enumerate() {
        assert_eq!(
            area.is_some(),
            (SHOWN_AT..ERASED_AT).contains(&index),
            "picture {index}"
        );
    }
    let area = drawn[SHOWN_AT].unwrap();
    // row 15 of 15 in the middle 80 percent of the picture
    let (row_height, safe_bottom) = (HEIGHT * 8 / 10 / 15, HEIGHT * 9 / 10);
    assert!(
        area.top >= safe_bottom - row_height - row_height / 2,
        "{area:?}"
    );
    assert!(area.bottom <= safe_bottom + row_height / 4, "{area:?}");
    assert!(area.left >= WIDTH / 10 - 8, "{area:?}");
}

#[tokio::test]
async fn the_timeout_erases_a_caption_no_data_follows() {
    let timeout = PropValue::Uint(5 * FRAME_PERIOD_NS);
    let drawn = draw(overlay(&[("timeout", timeout)]), cea608_captions()).await;
    // the end of caption command is sent twice
    let last_data = SHOWN_AT + 1;
    assert!(drawn[last_data + 4].is_some());
    assert_eq!(drawn[last_data + 5], None);
}

#[tokio::test]
async fn only_the_selected_service_is_drawn() {
    const FRAMES: usize = 40;
    let shown = |properties: Vec<(&'static str, PropValue)>, service| async move {
        let drawn = draw(overlay(&properties), cea708_captions(service, FRAMES)).await;
        drawn[FRAMES - 1]
    };
    let service = |number| Vec::from([("service", PropValue::Int(number))]);
    assert!(shown(Vec::new(), 1).await.is_some());
    assert_eq!(shown(Vec::new(), 2).await, None);
    assert!(shown(service(2), 2).await.is_some());
    assert!(shown(service(-1), 2).await.is_some());
    assert_eq!(shown(service(0), 1).await, None);
}

#[tokio::test]
async fn cea708_replaces_the_cea608_copy_of_a_caption() {
    let cea608 = cea608_captions();
    let cea708 = cea708_captions(1, cea608.len());
    let alone = draw(overlay(&[]), cea708.clone()).await;
    let both = cea608
        .into_iter()
        .zip(cea708)
        .map(|(cea608, cea708)| [cea608, cea708].concat())
        .collect();
    let together = draw(overlay(&[]), both).await;
    assert!(alone[SHOWN_AT].is_some());
    assert_eq!(alone, together);
}

#[test]
fn channel_and_service_numbers_are_bounded() {
    let mut overlay = Cea708Overlay::new();
    for (name, value) in [("cea608-channel", 5), ("service", 64), ("service", -2)] {
        assert_eq!(
            overlay.set_property(name, PropValue::Int(value)),
            Err(PropError::Value)
        );
    }
    assert_eq!(overlay.get_property("service"), Some(PropValue::Int(1)));
    let names: Vec<&str> = overlay.properties().iter().map(|spec| spec.name).collect();
    assert!(names.contains(&"font-size") && !names.contains(&"location"));
}
