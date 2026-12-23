// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AsyncElement, Caps, Dim, Interlace, PipelineClock, PixelAspect, PropValue, Rate, RawVideoFormat,
};
use g2g_plugins::fieldanalysis::FieldAnalysis;
use g2g_plugins::registry::default_registry;

const WIDTH: usize = 64;
const HEIGHT: usize = 20;
const BLOCK_WIDTH: usize = 24;

fn video_caps(format: RawVideoFormat, interlace: Interlace) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(WIDTH as u32),
        height: Dim::Fixed(HEIGHT as u32),
        framerate: Rate::Fixed(30 << 16),
        interlace,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn luma_at(top_start: usize, bottom_start: usize, x: usize, y: usize) -> u8 {
    let start = match y % 2 {
        0 => top_start,
        _ => bottom_start,
    };
    match (start..start + BLOCK_WIDTH).contains(&x) {
        true => 200,
        false => 60,
    }
}

// a bright bar at one position in the top field and at another in the bottom field
fn bar(format: RawVideoFormat, top_start: usize, bottom_start: usize) -> Vec<u8> {
    const GREY: u8 = 128;
    let luma =
        (0..HEIGHT).flat_map(|y| (0..WIDTH).map(move |x| luma_at(top_start, bottom_start, x, y)));
    match format {
        RawVideoFormat::Yuyv => luma.flat_map(|luma| [luma, GREY]).collect(),
        RawVideoFormat::Uyvy => luma.flat_map(|luma| [GREY, luma]).collect(),
        _ => luma.chain([GREY; WIDTH * HEIGHT / 2]).collect(),
    }
}

async fn verdicts(
    properties: &[(&str, PropValue)],
    format: RawVideoFormat,
    declared: Interlace,
    bars: &[(usize, usize)],
) -> Vec<Interlace> {
    let mut element = FieldAnalysis::new();
    for (name, value) in properties {
        element.set_property(name, value.clone()).unwrap();
        assert_eq!(element.get_property(name).as_ref(), Some(value));
    }
    element
        .configure_pipeline(&video_caps(format, declared))
        .unwrap();
    let mut out = CollectSink::default();
    for (index, (top_start, bottom_start)) in bars.iter().enumerate() {
        let pixels = bar(format, *top_start, *bottom_start);
        let frame = Frame::from_system_bytes(pixels, FrameTiming::default(), index as u64);
        element
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    let mut current = None;
    out.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::CapsChanged(Caps::RawVideo { interlace, .. }) => {
                current = Some(*interlace);
                None
            }
            PipelinePacket::DataFrame(_) => current,
            _ => None,
        })
        .collect()
}

fn text(value: &str) -> PropValue {
    PropValue::Str(value.into())
}

// gst-launch-1.0 1.28 `fieldanalysis frame-metric=windowed-comb` scores the same frames 2.0, combed
#[tokio::test]
async fn combed_blocks_are_found_where_gstreamer_finds_them() {
    for method in ["32-detect", "isCombed", "5-tap"] {
        for (block_threshold, bottom_start, combed) in [
            (40, 8, false),
            (40, 12, false),
            (40, 16, true),
            (80, 12, false),
            (80, 16, true),
            (200, 16, false),
        ] {
            let properties = [
                ("comb-method", text(method)),
                ("block-threshold", PropValue::Uint(block_threshold)),
            ];
            let found = verdicts(
                &properties,
                RawVideoFormat::I420,
                Interlace::Any,
                &[(8, bottom_start)],
            )
            .await;
            let expected = match combed {
                true => Interlace::Interleaved,
                false => Interlace::Progressive,
            };
            assert_eq!(
                found,
                [expected],
                "{method} threshold {block_threshold} bar at {bottom_start}"
            );
        }
    }
}

#[tokio::test]
async fn the_five_tap_score_is_gstreamers() {
    // the scores gst-launch-1.0 1.28 logs for these frames
    for (bottom_start, gst_score) in [(9, 4.375), (12, 17.5), (16, 35.0)] {
        for (threshold, expected) in [
            (gst_score - 0.0001, Interlace::Interleaved),
            (gst_score + 0.0001, Interlace::Progressive),
        ] {
            let properties = [
                ("frame-metric", text("5-tap")),
                ("frame-threshold", PropValue::Double(threshold)),
            ];
            let found = verdicts(
                &properties,
                RawVideoFormat::I420,
                Interlace::Any,
                &[(8, bottom_start)],
            )
            .await;
            assert_eq!(found, [expected], "bar at {bottom_start}, {threshold}");
        }
    }
}

#[tokio::test]
async fn the_first_combed_frame_makes_the_rest_of_the_stream_interlaced() {
    let bars = [(8, 8), (8, 24), (8, 8), (30, 30)];
    for format in [
        RawVideoFormat::I420,
        RawVideoFormat::Nv12,
        RawVideoFormat::Yuyv,
        RawVideoFormat::Uyvy,
    ] {
        for (declared, expected) in [
            (Interlace::Any, Interlace::Interleaved),
            (Interlace::Progressive, Interlace::Interleaved),
            (
                Interlace::InterleavedBottomFieldFirst,
                Interlace::InterleavedBottomFieldFirst,
            ),
        ] {
            let found = verdicts(&[], format, declared, &bars).await;
            assert_eq!(
                found,
                [Interlace::Progressive, expected, expected, expected],
                "{format:?} declared {declared:?}"
            );
        }
    }
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn deinterlace_auto_acts_on_the_verdict() {
    let folder = std::env::temp_dir();
    let input = folder.join(format!("m3101-{}-in.yuv", std::process::id()));
    let output = folder.join(format!("m3101-{}-out.yuv", std::process::id()));
    let frames: Vec<u8> = [(8, 24), (8, 24), (8, 24)]
        .into_iter()
        .flat_map(|(top, bottom)| bar(RawVideoFormat::I420, top, bottom))
        .collect();
    std::fs::write(&input, &frames).unwrap();
    let slashed = |path: &std::path::Path| path.to_str().unwrap().replace('\\', "/");
    let line = format!(
        "filesrc location={} ! rawvideoparse format=i420 width={WIDTH} height={HEIGHT} \
         framerate=30/1 ! fieldanalysis ! deinterlace mode=auto method=linear ! filesink location={}",
        slashed(&input),
        slashed(&output),
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let written = std::fs::read(&output).unwrap();
    std::fs::remove_file(&input).unwrap();
    std::fs::remove_file(&output).unwrap();
    assert_eq!(written.len(), frames.len());
    let second_row = |pixels: &[u8]| pixels[WIDTH..2 * WIDTH].to_vec();
    assert_ne!(second_row(&frames), frames[..WIDTH]);
    assert_eq!(second_row(&written), frames[..WIDTH]);
}
