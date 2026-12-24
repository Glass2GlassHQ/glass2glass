// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "analytics"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/registered_elements.rs"]
mod registered_elements;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, BBox, Keypoint, Mask, ObjectDetection, OrientedDetection, Pose,
    PropValue, RawVideoFormat, RelationKind, Segmentation, Tracking,
};
use g2g_plugins::registry::default_registry;
use registered_elements::raw_video_caps;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const BLACK: [u8; 4] = [0, 0, 0, 255];
const OVERLAYS: [&str; 2] = ["analyticsoverlay", "objectdetectionoverlay"];
// in picture sizes, the last ones saturate a pixel coordinate
const FAR: [f32; 6] = [1e6, -1e6, 1e9, -1e9, 1e20, -1e20];

async fn drawn(name: &str, properties: &[(&str, PropValue)], shapes: AnalyticsMeta) -> Vec<u8> {
    let mut element = default_registry().make_element(name).expect("registered");
    for (property, value) in properties {
        element.set_property(property, value.clone()).unwrap();
    }
    let caps = raw_video_caps(RawVideoFormat::Rgba8, WIDTH, HEIGHT);
    element.configure_pipeline(&caps).unwrap();
    let pixels = BLACK.repeat((WIDTH * HEIGHT) as usize);
    let mut frame = Frame::from_system_bytes(pixels, FrameTiming::default(), 0);
    frame.meta.attach(shapes);
    let mut sink = CollectSink::default();
    element
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    sink.packets
        .iter()
        .find_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice().map(<[u8]>::to_vec),
            _ => None,
        })
        .expect("the frame leaves the overlay")
}

fn detection(bbox: BBox) -> AnalyticsMeta {
    let mut shapes = AnalyticsMeta::new();
    let detection = shapes.add_detection(ObjectDetection {
        bbox,
        label: 1,
        confidence: 0.9,
    });
    let track = shapes.push(AnalyticsNode::Tracking(Tracking { object_id: 7 }));
    shapes.relate(detection, track, RelationKind::Tracks);
    shapes
}

#[tokio::test]
async fn a_limb_to_a_far_keypoint_is_drawn_up_to_the_edge() {
    for (far, reached) in [(1e6, WIDTH - 1), (1e9, WIDTH - 1), (-1e6, 0), (-1e20, 0)] {
        let point = |x: f32| Keypoint {
            x,
            y: 0.5,
            confidence: 0.9,
        };
        let mut shapes = AnalyticsMeta::new();
        shapes.push(AnalyticsNode::Pose(Pose {
            bbox: BBox {
                x: 0.0,
                y: 0.0,
                w: 1.0,
                h: 1.0,
            },
            label: 0,
            confidence: 0.9,
            keypoints: (0..17)
                .map(|index| point(if index % 2 == 0 { far } else { 0.5 }))
                .collect(),
        }));
        let picture = drawn("analyticsoverlay", &[], shapes).await;
        let at = ((HEIGHT / 2 * WIDTH + reached) * 4) as usize;
        assert_ne!(picture[at..at + 4], BLACK, "keypoint at {far:e}");
    }
}

#[tokio::test]
async fn far_boxes_and_turned_boxes_end() {
    let captions = [
        ("show-label", PropValue::Bool(true)),
        ("show-score", PropValue::Bool(true)),
    ];
    for name in OVERLAYS {
        let properties: &[_] = match name {
            "analyticsoverlay" => &captions,
            _ => &[],
        };
        for x in FAR {
            for y in FAR {
                let (w, h) = (1.0, 1.0);
                drawn(name, properties, detection(BBox { x, y, w, h })).await;
                let mut shapes = AnalyticsMeta::new();
                shapes.push(AnalyticsNode::OrientedDetection(OrientedDetection {
                    cx: 0.5,
                    cy: 0.5,
                    w: x.abs(),
                    h: y.abs(),
                    angle_radians: 0.3,
                    label: 1,
                    confidence: 0.9,
                }));
                drawn(name, properties, shapes).await;
            }
        }
    }
}

const AROUND_THE_PICTURE: BBox = BBox {
    x: -1e10,
    y: -1e10,
    w: 2e10,
    h: 2e10,
};

#[tokio::test]
async fn a_filled_box_around_the_picture_covers_it() {
    let filled = [
        ("filled-box", PropValue::Bool(true)),
        ("draw-labels", PropValue::Bool(false)),
    ];
    let picture = drawn(
        "objectdetectionoverlay",
        &filled,
        detection(AROUND_THE_PICTURE),
    )
    .await;
    let (first, rest) = picture.split_at(4);
    assert_ne!(first, BLACK);
    assert!(rest.chunks(4).all(|pixel| pixel == first));
}

#[tokio::test]
async fn a_mask_around_the_picture_covers_it() {
    let mut shapes = AnalyticsMeta::new();
    shapes.push(AnalyticsNode::Segmentation(Segmentation {
        bbox: AROUND_THE_PICTURE,
        label: 1,
        confidence: 0.9,
        mask: Mask::new(16, 16, 16, vec![255; 256]).expect("mask of its size"),
    }));
    let picture = drawn("analyticsoverlay", &[], shapes).await;
    let (first, rest) = picture.split_at(4);
    assert_ne!(first, BLACK);
    assert!(rest.chunks(4).all(|pixel| pixel == first));
}
