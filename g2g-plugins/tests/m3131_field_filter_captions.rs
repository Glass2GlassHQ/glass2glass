// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::{CaptionMeta, CaptionTriple, PlaneLayout, TimecodeMeta};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, PropValue, Rate, RawVideoFormat,
};
use g2g_plugins::deinterlace::Deinterlace;
use g2g_plugins::interlace::Interlacer;
use g2g_plugins::videorate::VideoRate;

const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;

fn raw_caps(fps: u32, interlace: Interlace) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(fps << 16),
        interlace,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

// its caption bytes and its timecode are both its number
fn numbered_picture(index: u8, fps: u32) -> PipelinePacket {
    let time_ns = |index: u8| u64::from(index) * 1_000_000_000 / u64::from(fps);
    let timing = FrameTiming {
        pts_ns: time_ns(index),
        duration_ns: time_ns(1),
        ..FrameTiming::default()
    };
    let pixels = vec![index; (WIDTH * HEIGHT * 3 / 2) as usize];
    let mut frame = Frame::from_system_bytes(pixels, timing, index.into());
    let mut captions = CaptionMeta::new();
    captions.push(CaptionTriple {
        cc_type: 0,
        b0: index,
        b1: index,
    });
    frame.meta.attach(captions);
    frame.meta.attach(TimecodeMeta {
        frames: index.into(),
        ..TimecodeMeta::default()
    });
    PipelinePacket::DataFrame(frame)
}

// the caption numbers and the timecode number of each output, as "captions@timecode"
async fn carried(
    mut element: impl AsyncElement,
    properties: &[(&str, PropValue)],
    (fps, interlace): (u32, Interlace),
    pictures: u8,
) -> String {
    for (name, value) in properties {
        element.set_property(name, value.clone()).unwrap();
    }
    element
        .configure_pipeline(&raw_caps(fps, interlace))
        .unwrap();
    let mut out = CollectSink::default();
    for index in 0..pictures {
        element
            .process(numbered_picture(index, fps), &mut out)
            .await
            .unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    let carried: Vec<String> = out
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let captions: Vec<String> = frame
                    .meta
                    .get::<CaptionMeta>()
                    .iter()
                    .flat_map(|captions| captions.iter())
                    .map(|triple| triple.b0.to_string())
                    .collect();
                let timecode = frame.meta.get::<TimecodeMeta>().expect("a timecode").frames;
                Some(format!("{}@{timecode}", captions.join("+")))
            }
            _ => None,
        })
        .collect();
    carried.join(" ")
}

const FIELD_CODED: (u32, Interlace) = (25, Interlace::Interleaved);

// gst's `deinterlace` also puts the captions on the first field and the timecode on both
#[tokio::test]
async fn deinterlace_sends_the_captions_with_the_first_field() {
    for method in ["yadif", "linear"] {
        let method = ("method", PropValue::Str(method.into()));
        let one_output = carried(
            Deinterlace::new(),
            core::slice::from_ref(&method),
            FIELD_CODED,
            3,
        );
        assert_eq!(one_output.await, "0@0 1@1 2@2");
        let both_fields = [method, ("fields", PropValue::Str("all".into()))];
        let two_outputs = carried(Deinterlace::new(), &both_fields, FIELD_CODED, 3);
        assert_eq!(two_outputs.await, "0@0 @0 1@1 @1 2@2 @2");
    }
}

// dma-buf frames always have the layout of their padded rows
#[tokio::test]
async fn deinterlace_drops_the_plane_layout_of_the_buffer_it_read() {
    for method in ["yadif", "linear"] {
        let mut element = Deinterlace::new();
        element
            .set_property("method", PropValue::Str(method.into()))
            .unwrap();
        let (fps, interlace) = FIELD_CODED;
        element
            .configure_pipeline(&raw_caps(fps, interlace))
            .unwrap();
        let mut out = CollectSink::default();
        for index in 0..3 {
            let PipelinePacket::DataFrame(mut frame) = numbered_picture(index, fps) else {
                unreachable!("a picture is a frame");
            };
            let layout = PlaneLayout::tight(RawVideoFormat::I420, WIDTH, HEIGHT).unwrap();
            frame.meta.attach(layout);
            element
                .process(PipelinePacket::DataFrame(frame), &mut out)
                .await
                .unwrap();
        }
        let frames: Vec<&Frame> = out
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => Some(frame),
                _ => None,
            })
            .collect();
        assert!(!frames.is_empty());
        for frame in frames {
            assert!(frame.meta.get::<CaptionMeta>().is_some());
            assert!(frame.meta.get::<PlaneLayout>().is_none());
        }
    }
}

#[tokio::test]
async fn videorate_sends_the_captions_of_a_repeated_picture_once() {
    let rate = |fps| [("framerate", PropValue::Fraction(fps, 1))];
    let film = (25, Interlace::Progressive);
    let doubled = carried(VideoRate::auto(), &rate(50), film, 3).await;
    assert_eq!(doubled, "0@0 @0 1@1 @1 2@2");
    let unchanged = carried(VideoRate::auto(), &rate(25), film, 3).await;
    assert_eq!(unchanged, "0@0 1@1 2@2");
}

#[tokio::test]
async fn interlace_sends_every_caption_with_the_first_field_of_its_picture() {
    let pattern = |name: &str| [("field-pattern", PropValue::Str(name.into()))];
    let film = (24, Interlace::Progressive);
    // the outputs are woven from the pictures 0/0 1/1 1/2 2/3 3/3
    let telecine = carried(Interlacer::new(), &pattern("2:3"), film, 4).await;
    assert_eq!(telecine, "0@0 1@1 2@1 3@2 @3");
    // two pictures share one output, whose encoder takes the captions of both
    let fast = (50, Interlace::Progressive);
    let halved = carried(Interlacer::new(), &pattern("1:1"), fast, 4).await;
    assert_eq!(halved, "0+1@0 2+3@2");
}
