// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "analytics"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, BBox, Caps, Colorimetry, Dim, Interlace,
    ObjectDetection, OrientedDetection, PixelAspect, PropError, PropValue, Rate, RawVideoFormat,
    RelationKind, Tracking,
};
use g2g_plugins::objectdetectionoverlay::ObjectDetectionOverlay;

const WIDTH: usize = 640;
const HEIGHT: usize = 360;
const BLUE: [u8; 4] = [0, 0, 255, 255];
const WHITE: [u8; 4] = [255; 4];
const GREEN: [u8; 4] = [0, 255, 0, 255];

// left, top, width and height in pixels
const PERSON: [usize; 4] = [50, 100, 100, 200];
const CAPTION_HEIGHT: usize = 10;

fn person() -> AnalyticsMeta {
    let [left, top, width, height] = PERSON.map(|pixels| pixels as f32);
    let mut meta = AnalyticsMeta::new();
    meta.set_class_names(["car", "person"]);
    meta.add_detection(ObjectDetection {
        bbox: BBox {
            x: left / WIDTH as f32,
            y: top / HEIGHT as f32,
            w: width / WIDTH as f32,
            h: height / HEIGHT as f32,
        },
        label: 1,
        confidence: 0.92,
    });
    meta
}

fn tracked_person() -> AnalyticsMeta {
    let mut meta = person();
    let track = meta.push(AnalyticsNode::Tracking(Tracking { object_id: 1 }));
    meta.relate(0, track, RelationKind::Tracks);
    meta
}

fn turned_ship() -> AnalyticsMeta {
    let mut meta = AnalyticsMeta::new();
    meta.push(AnalyticsNode::OrientedDetection(OrientedDetection {
        cx: 0.5,
        cy: 0.5,
        w: 100.0 / WIDTH as f32,
        h: 100.0 / HEIGHT as f32,
        angle_radians: core::f32::consts::FRAC_PI_4,
        label: 0,
        confidence: 0.7,
    }));
    meta
}

struct Picture(Vec<u8>);

impl Picture {
    fn pixel(&self, x: usize, y: usize) -> [u8; 4] {
        let offset = (y * WIDTH + x) * 4;
        self.0[offset..offset + 4].try_into().unwrap()
    }

    fn is_blank(&self) -> bool {
        self.0.chunks(4).all(|pixel| pixel == BLUE)
    }

    fn count(&self, color: [u8; 4], [left, top, width, height]: [usize; 4]) -> usize {
        (top..top + height)
            .flat_map(|y| (left..left + width).map(move |x| (x, y)))
            .filter(|(x, y)| self.pixel(*x, *y) == color)
            .count()
    }
}

fn configured(properties: &[(&str, PropValue)]) -> ObjectDetectionOverlay {
    let mut overlay = ObjectDetectionOverlay::new();
    for (name, value) in properties {
        overlay.set_property(name, value.clone()).unwrap();
    }
    overlay
        .configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(WIDTH as u32),
            height: Dim::Fixed(HEIGHT as u32),
            framerate: Rate::Fixed(2 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        })
        .unwrap();
    overlay
}

async fn draw(
    overlay: &mut ObjectDetectionOverlay,
    pts_ms: u64,
    analytics: Option<AnalyticsMeta>,
) -> Picture {
    let timing = FrameTiming {
        pts_ns: pts_ms * 1_000_000,
        ..FrameTiming::default()
    };
    let mut frame = Frame::from_system_bytes(BLUE.repeat(WIDTH * HEIGHT), timing, 0);
    if let Some(analytics) = analytics {
        frame.meta.attach(analytics);
    }
    let mut sink = CollectSink::default();
    overlay
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    match sink.packets.pop() {
        Some(PipelinePacket::DataFrame(frame)) => {
            Picture(frame.domain.as_system_slice().unwrap().to_vec())
        }
        other => panic!("{other:?}"),
    }
}

async fn drawn(
    properties: &[(&str, PropValue)],
    frames: Vec<(u64, Option<AnalyticsMeta>)>,
) -> Vec<Picture> {
    let mut overlay = configured(properties);
    let mut pictures = Vec::new();
    for (pts_ms, analytics) in frames {
        pictures.push(draw(&mut overlay, pts_ms, analytics).await);
    }
    pictures
}

async fn drawn_once(properties: &[(&str, PropValue)], analytics: AnalyticsMeta) -> Picture {
    drawn(properties, vec![(0, Some(analytics))])
        .await
        .remove(0)
}

#[tokio::test]
async fn a_box_is_outlined_with_its_label_above_it() {
    let [left, top, width, height] = PERSON;
    let above = [left, top - CAPTION_HEIGHT, 2 * width, CAPTION_HEIGHT];
    let labels = [("labels-color", PropValue::Uint(0xFF00_FF00))];
    let picture = drawn_once(&labels, person()).await;
    for (x, y) in [
        (left, top + 50),
        (left + width - 1, top + 50),
        (left + 50, top),
        (left + 50, top + height - 1),
    ] {
        assert_eq!(picture.pixel(x, y), WHITE, "{x},{y}");
    }
    assert_eq!(picture.pixel(left + 50, top + 50), BLUE);
    assert!(picture.count(GREEN, above) > 0);
    assert_eq!(picture.count(GREEN, PERSON), 0);

    let unlabelled = [("draw-labels", PropValue::Bool(false))];
    let picture = drawn_once(&unlabelled, person()).await;
    assert_eq!(picture.count(BLUE, above), above[2] * above[3]);
}

#[tokio::test]
async fn a_tracked_object_has_a_color_and_its_id_in_the_box() {
    let [left, top, width, height] = PERSON;
    let inside = [left + 2, top + 2, width - 4, height - 4];
    let outline = |picture: &Picture| picture.pixel(left, top + 50);

    let picture = drawn_once(&[], tracked_person()).await;
    assert_ne!(outline(&picture), WHITE);
    assert!(picture.count(WHITE, inside) > 0);

    let properties = [
        ("tracking-outline-colors", PropValue::Bool(false)),
        ("draw-tracking-labels", PropValue::Bool(false)),
    ];
    let picture = drawn_once(&properties, tracked_person()).await;
    assert_eq!(outline(&picture), WHITE);
    assert_eq!(picture.count(WHITE, inside), 0);
}

#[tokio::test]
async fn a_filled_box_is_blended_as_gst_blends_it() {
    let half_red = [
        ("filled-box", PropValue::Bool(true)),
        ("draw-labels", PropValue::Bool(false)),
        (
            "object-detection-outline-color",
            PropValue::Uint(0x80FF_0000),
        ),
    ];
    let gst_blend = [128, 0, 127, 255];
    let picture = drawn_once(&half_red, person()).await;
    assert_eq!(picture.count(gst_blend, PERSON), PERSON[2] * PERSON[3]);
    assert_eq!(picture.pixel(PERSON[0] - 1, PERSON[1] + 50), BLUE);

    // a square on its tip: the middle and the tips are in it, the corners around it are not
    let picture = drawn_once(&half_red, turned_ship()).await;
    let (x, y) = (WIDTH / 2, HEIGHT / 2);
    assert_eq!(picture.pixel(x, y), gst_blend);
    assert_eq!(picture.pixel(x + 65, y), gst_blend);
    assert_eq!(picture.pixel(x, y - 65), gst_blend);
    assert_eq!(picture.pixel(x + 45, y + 45), BLUE);
}

#[tokio::test]
async fn boxes_stay_until_they_expire_or_the_next_result() {
    let blank =
        |pictures: Vec<Picture>| -> Vec<bool> { pictures.iter().map(Picture::is_blank).collect() };
    let frames = |then: Option<AnalyticsMeta>| {
        vec![
            (0, Some(person())),
            (500, then),
            (1000, None),
            (90_000, None),
        ]
    };
    assert_eq!(
        blank(drawn(&[], frames(None)).await),
        [false, false, true, true]
    );
    let nothing_found = Some(AnalyticsMeta::new());
    assert_eq!(
        blank(drawn(&[], frames(nothing_found)).await),
        [false, true, true, true]
    );
    let never = [("expire-overlay", PropValue::Uint(u64::MAX))];
    assert_eq!(blank(drawn(&never, frames(None)).await), [false; 4]);
}

#[tokio::test]
async fn boxes_are_not_shown_on_earlier_frames() {
    let never = [("expire-overlay", PropValue::Uint(u64::MAX))];
    for properties in [&[][..], &never] {
        let mut overlay = configured(properties);
        assert!(!draw(&mut overlay, 5000, Some(person())).await.is_blank());
        assert!(draw(&mut overlay, 1000, None).await.is_blank());
    }
}

#[tokio::test]
async fn a_flush_drops_the_boxes() {
    let mut overlay = configured(&[]);
    assert!(!draw(&mut overlay, 5000, Some(person())).await.is_blank());
    let mut sink = CollectSink::default();
    overlay
        .process(PipelinePacket::Flush, &mut sink)
        .await
        .unwrap();
    assert!(matches!(sink.packets[..], [PipelinePacket::Flush]));
    assert!(draw(&mut overlay, 5500, None).await.is_blank());
}

#[test]
fn a_color_has_32_bits() {
    assert_eq!(
        ObjectDetectionOverlay::new().set_property("labels-color", PropValue::Uint(1 << 32)),
        Err(PropError::Value)
    );
}
