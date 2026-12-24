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
    AnalyticsMeta, AnalyticsNode, BBox, Mask, MultiInputElement, ObjectDetection, PropValue,
    RawVideoFormat, Segmentation,
};
use g2g_plugins::compositor::{Compositor, CompositorPad};
use g2g_plugins::registry::default_registry;
use g2g_plugins::textoverlay::TextOverlay;
use registered_elements::raw_video_caps;

const SIDE: u32 = 32;
const WHOLE_PICTURE: BBox = BBox {
    x: 0.0,
    y: 0.0,
    w: 1.0,
    h: 1.0,
};

fn solid(color: [u8; 4]) -> Vec<u8> {
    color.repeat((SIDE * SIDE) as usize)
}

fn frame(pixels: Vec<u8>) -> Frame {
    Frame::from_system_bytes(pixels, FrameTiming::default(), 0)
}

fn first_picture(sink: CollectSink) -> Vec<u8> {
    sink.packets
        .iter()
        .find_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice().map(<[u8]>::to_vec),
            _ => None,
        })
        .expect("a picture")
}

async fn composited(background: [u8; 4], input: [u8; 4], pad_alpha: u8) -> Vec<u8> {
    let pads = vec![CompositorPad::at(0, 0).with_alpha(pad_alpha)];
    let mut compositor = Compositor::new(SIDE, SIDE, pads).with_background(background);
    let caps = raw_video_caps(RawVideoFormat::Rgba8, SIDE, SIDE);
    compositor.configure_pipeline(0, &caps).unwrap();
    let mut sink = CollectSink::default();
    compositor
        .process(0, PipelinePacket::DataFrame(frame(solid(input))), &mut sink)
        .await
        .unwrap();
    first_picture(sink)
}

// the values gst's compositor gives with background=transparent
#[tokio::test]
async fn a_transparent_canvas_keeps_the_colour_of_its_inputs() {
    const CLEAR: [u8; 4] = [0; 4];
    let translucent = solid([200, 100, 40, 128]);
    assert_eq!(
        composited(CLEAR, [200, 100, 40, 128], 255).await,
        translucent
    );
    assert_eq!(
        composited(CLEAR, [200, 100, 40, 255], 128).await,
        translucent
    );
}

async fn drawn_on_a_clear_picture(
    name: &str,
    properties: &[(&str, PropValue)],
    node: AnalyticsNode,
) -> Vec<u8> {
    let mut element = default_registry().make_element(name).expect("registered");
    for (property, value) in properties {
        element.set_property(property, value.clone()).unwrap();
    }
    let caps = raw_video_caps(RawVideoFormat::Rgba8, SIDE, SIDE);
    element.configure_pipeline(&caps).unwrap();
    let mut shapes = AnalyticsMeta::new();
    shapes.push(node);
    let mut picture = frame(solid([0; 4]));
    picture.meta.attach(shapes);
    let mut sink = CollectSink::default();
    element
        .process(PipelinePacket::DataFrame(picture), &mut sink)
        .await
        .unwrap();
    first_picture(sink)
}

#[tokio::test]
async fn a_mask_on_a_clear_picture_keeps_its_colour() {
    let node = |alpha: u64| {
        let mask = AnalyticsNode::Segmentation(Segmentation {
            bbox: WHOLE_PICTURE,
            label: 1,
            confidence: 0.9,
            mask: Mask::new(4, 4, 4, vec![255; 16]).expect("a mask of its size"),
        });
        (mask, [("mask-alpha", PropValue::Uint(alpha))])
    };
    let (mask, opaque) = node(255);
    let opaque = drawn_on_a_clear_picture("analyticsoverlay", &opaque, mask).await;
    let (mask, half) = node(128);
    let half = drawn_on_a_clear_picture("analyticsoverlay", &half, mask).await;
    assert_eq!(half[..3], opaque[..3]);
    assert_eq!((half[3], opaque[3]), (128, 255));
}

#[tokio::test]
async fn a_translucent_filled_box_on_a_clear_picture_keeps_its_colour() {
    let properties = [
        (
            "object-detection-outline-color",
            PropValue::Uint(0x80FF_0000),
        ),
        ("filled-box", PropValue::Bool(true)),
        ("draw-labels", PropValue::Bool(false)),
    ];
    let detection = AnalyticsNode::Detection(ObjectDetection {
        bbox: WHOLE_PICTURE,
        label: 0,
        confidence: 0.9,
    });
    let picture = drawn_on_a_clear_picture("objectdetectionoverlay", &properties, detection).await;
    assert_eq!(picture, solid([255, 0, 0, 128]));
}

#[test]
fn render_onto_leaves_a_premultiplied_canvas() {
    const WIDTH: u32 = 320;
    const HEIGHT: u32 = 180;
    let document = r##"<tt><body><p begin="0s" end="1s"><span
        tts:backgroundColor="#FF000080">text</span></p></body></tt>"##;
    let mut canvas = vec![0; (WIDTH * HEIGHT * 4) as usize];
    let mut overlay = TextOverlay::from_ttml(document);
    overlay.render_onto(&mut canvas, (WIDTH, HEIGHT), 0);
    assert!(canvas.chunks(4).any(|pixel| pixel == [128, 0, 0, 128]));
    // a second track goes over the first one
    overlay.render_onto(&mut canvas, (WIDTH, HEIGHT), 0);
    let stacked = |pixel: &[u8]| pixel[0].abs_diff(192) <= 1 && pixel[3] == pixel[0];
    assert!(canvas.chunks(4).any(stacked));
}
