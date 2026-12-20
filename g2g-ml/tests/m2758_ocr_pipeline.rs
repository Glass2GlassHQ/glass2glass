// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// tools/ocr-fixture.sh, then
// cargo test -p g2g-ml --features ort,analytics --test m2758_ocr_pipeline

#![cfg(all(feature = "ort", feature = "analytics"))]

use std::path::PathBuf;

use g2g_core::frame::Frame;
use g2g_core::memory::{MemoryDomain, SystemSlice};
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, BBox, Caps, Colorimetry, Dim, FrameTiming,
    G2gError, Interlace, ObjectDetection, OutputSink, PipelinePacket, PixelAspect, PropValue,
    PushOutcome, Rate, RawVideoFormat, RelationKind,
};
use g2g_ml::craftdecode::CraftDecoder;
use g2g_ml::ctcdecode::CtcTextDecoder;
use g2g_ml::orttensorinfer::OrtTensorInference;
use g2g_ml::videotensorpreproc::VideoTensorPreproc;

const PICTURE_WIDTH: u32 = 640;
const PICTURE_HEIGHT: u32 = 360;

#[derive(Default)]
struct FrameSink {
    frames: Vec<Frame>,
}

impl OutputSink for FrameSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.frames.push(frame);
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn fixture(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ocr")
        .join(file)
}

fn fixture_path(file: &str) -> PropValue {
    PropValue::Str(fixture(file).to_str().unwrap().to_owned())
}

async fn step(element: &mut impl AsyncElement, frame: Frame) -> Frame {
    let caps = Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(PICTURE_WIDTH),
        height: Dim::Fixed(PICTURE_HEIGHT),
        framerate: Rate::Any,
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    };
    element
        .configure_pipeline(&caps)
        .expect("element configures");
    let mut sink = FrameSink::default();
    element
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .expect("element processes the frame");
    sink.frames.pop().expect("frame forwarded")
}

fn set(element: &mut impl AsyncElement, properties: &[(&str, PropValue)]) {
    for (name, value) in properties {
        element
            .set_property(name, value.clone())
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
}

fn sign_frame(analytics: Option<AnalyticsMeta>) -> Option<Frame> {
    let Ok(pixels) = std::fs::read(fixture("sign.rgba")) else {
        eprintln!("skipping: run tools/ocr-fixture.sh");
        return None;
    };
    let mut frame = Frame {
        domain: MemoryDomain::System(SystemSlice::from_boxed(pixels.into_boxed_slice())),
        timing: FrameTiming::default(),
        sequence: 0,
        meta: Default::default(),
    };
    if let Some(analytics) = analytics {
        frame.meta.attach(analytics);
    }
    Some(frame)
}

// with a region label the detector reads crops of those boxes, otherwise the whole frame
async fn read_text(
    frame: Frame,
    region_label: Option<u32>,
    (detector_width, detector_height): (u32, u32),
) -> AnalyticsMeta {
    let mut detector_input = VideoTensorPreproc::new()
        .with_tensor_size(detector_width, detector_height)
        .with_tensor_name("craft-input");
    if let Some(label) = region_label {
        detector_input = detector_input.with_label(label);
    }
    set(
        &mut detector_input,
        &[
            ("mean", PropValue::Str("0.485,0.456,0.406".into())),
            ("std", PropValue::Str("0.229,0.224,0.225".into())),
        ],
    );
    let mut detector = OrtTensorInference::new()
        .with_input_tensor("craft-input")
        .with_tensor_name("craft");
    set(&mut detector, &[("model", fixture_path("craft.onnx"))]);
    let text_label = region_label.map_or(0, |label| label + 1);
    let mut boxes = CraftDecoder::new()
        .with_tensor_name("craft.0")
        .with_label(text_label);
    let mut crops = VideoTensorPreproc::new()
        .with_tensor_size(320, 48)
        .with_label(text_label)
        .with_keep_aspect()
        .with_tensor_name("crops");
    set(
        &mut crops,
        &[
            ("mean", PropValue::Str("0.5".into())),
            ("std", PropValue::Str("0.5".into())),
        ],
    );
    let mut recogniser = OrtTensorInference::new()
        .with_input_tensor("crops")
        .with_tensor_name("ctc");
    set(&mut recogniser, &[("model", fixture_path("rec.onnx"))]);
    let mut text = CtcTextDecoder::new().with_tensor_name("ctc");
    set(
        &mut text,
        &[
            ("dictionary-file", fixture_path("dict.txt")),
            ("implicit-space", PropValue::Bool(true)),
        ],
    );

    let frame = step(&mut detector_input, frame).await;
    let frame = step(&mut detector, frame).await;
    let frame = step(&mut boxes, frame).await;
    let frame = step(&mut crops, frame).await;
    let frame = step(&mut recogniser, frame).await;
    let frame = step(&mut text, frame).await;
    frame
        .meta
        .get::<AnalyticsMeta>()
        .expect("analytics attached")
        .clone()
}

// each read word with the node index of the box it was read from
fn read_words(analytics: &AnalyticsMeta) -> Vec<(&str, usize)> {
    let mut read: Vec<(&str, usize)> = analytics
        .relations
        .iter()
        .filter(|relation| relation.kind == RelationKind::Contains)
        .filter_map(|relation| match &analytics.nodes[relation.to] {
            AnalyticsNode::RecognizedText(text) => Some((text.text.as_str(), relation.from)),
            _ => None,
        })
        .collect();
    read.sort();
    read
}

#[tokio::test]
async fn craft_and_a_ctc_recogniser_read_every_word_into_its_box() {
    let Some(frame) = sign_frame(None) else {
        return;
    };
    let analytics = read_text(frame, None, (640, 352)).await;
    let read: Vec<(&str, bool)> = read_words(&analytics)
        .into_iter()
        .map(|(text, from)| {
            let turned = matches!(analytics.nodes[from], AnalyticsNode::OrientedDetection(_));
            (text, turned)
        })
        .collect();
    assert_eq!(
        read,
        vec![
            ("12", false),
            ("EXIT", false),
            ("Glass", true),
            ("Platform", false)
        ],
        "each word read once, the turned one from a turned box"
    );
}

#[tokio::test]
async fn craft_reads_only_the_words_inside_a_detected_sign() {
    // gen.py paints the sign at pixels 40..330 x 40..130
    let sign = BBox {
        x: 30.0 / PICTURE_WIDTH as f32,
        y: 30.0 / PICTURE_HEIGHT as f32,
        w: 310.0 / PICTURE_WIDTH as f32,
        h: 110.0 / PICTURE_HEIGHT as f32,
    };
    let mut analytics = AnalyticsMeta::new();
    let sign_node = analytics.add_detection(ObjectDetection {
        bbox: sign,
        label: 0,
        confidence: 0.9,
    });
    let Some(frame) = sign_frame(Some(analytics)) else {
        return;
    };
    let analytics = read_text(frame, Some(0), (320, 128)).await;

    let words = read_words(&analytics);
    assert_eq!(
        words.iter().map(|(text, _)| *text).collect::<Vec<_>>(),
        vec!["12", "EXIT"]
    );
    for (text, text_box) in words {
        let AnalyticsNode::Detection(placed) = analytics.nodes[text_box] else {
            panic!("{text} read from {:?}", analytics.nodes[text_box]);
        };
        assert_eq!(placed.label, 1);
        let inside_sign = placed.bbox.x >= sign.x
            && placed.bbox.y >= sign.y
            && placed.bbox.x + placed.bbox.w <= sign.x + sign.w
            && placed.bbox.y + placed.bbox.h <= sign.y + sign.h;
        assert!(inside_sign, "{text} at {:?}", placed.bbox);
        assert!(
            analytics
                .relations
                .iter()
                .any(|relation| relation.from == sign_node
                    && relation.to == text_box
                    && relation.kind == RelationKind::Contains),
            "{text}'s box belongs to the sign"
        );
    }
}
