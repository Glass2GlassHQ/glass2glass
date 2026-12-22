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
    AsyncElement, Caps, Dim, G2gError, Interlace, MultiInputElement, PipelineClock, PropValue,
    Rate, RawVideoFormat,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::smpte::Smpte;
use g2g_plugins::smptealpha::SmpteAlpha;
use g2g_plugins::wipe::WIPE_TRANSITIONS;

// alpha of gst-launch-1.0 1.28 `smptealpha position=0.5 border=65536` on an opaque 512x384 frame,
// every 64th pixel from (32, 32), for each transition in the order of its number
const GST_WIPES: &[u8] = include_bytes!("fixtures/smpte_wipes_gst.bin");
const WIPE_WIDTH: usize = 512;
const WIPE_HEIGHT: usize = 384;
const GRID_STEP: usize = 64;
const GRID_START: usize = 32;
const GRID_POINTS: usize = (WIPE_WIDTH / GRID_STEP) * (WIPE_HEIGHT / GRID_STEP);
const WIPE_TOLERANCE: u8 = 8;

const WIDTH: usize = 16;
const HEIGHT: usize = 4;
const LUMA_BYTES: usize = WIDTH * HEIGHT;
const FRAME_BYTES: usize = LUMA_BYTES * 3 / 2;
const FRAME_RATE: u32 = 8;
const PERIOD_NS: u64 = 1_000_000_000 / FRAME_RATE as u64;
const WHITE: [u8; 3] = [235, 128, 128];
const BLUE: [u8; 3] = [41, 240, 110];

fn raw_caps(format: RawVideoFormat, width: usize, height: usize) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width as u32),
        height: Dim::Fixed(height as u32),
        framerate: Rate::Fixed(FRAME_RATE << 16),
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

fn data_frames(sink: &CollectSink) -> Vec<&Frame> {
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

async fn wiped_alpha(properties: &[(&str, PropValue)], width: usize, height: usize) -> Vec<u8> {
    let mut element = SmpteAlpha::new();
    for (name, value) in properties {
        element.set_property(name, value.clone()).unwrap();
    }
    element
        .configure_pipeline(&raw_caps(RawVideoFormat::Rgba8, width, height))
        .unwrap();
    let opaque = vec![u8::MAX; width * height * 4];
    let frame = Frame::from_system_bytes(opaque, FrameTiming::default(), 0);
    let mut out = CollectSink::default();
    element
        .process(PipelinePacket::DataFrame(frame), &mut out)
        .await
        .unwrap();
    let pixels = data_frames(&out)[0].domain.as_system_slice().unwrap();
    assert!(pixels.chunks(4).all(|p| p[..3] == [u8::MAX; 3]));
    pixels.chunks(4).map(|p| p[3]).collect()
}

#[tokio::test]
async fn every_wipe_has_gstreamers_shape() {
    assert_eq!(GST_WIPES.len(), WIPE_TRANSITIONS.len() * GRID_POINTS);
    for (transition, expected) in WIPE_TRANSITIONS.iter().zip(GST_WIPES.chunks(GRID_POINTS)) {
        let alpha = wiped_alpha(
            &[
                ("type", PropValue::Str(transition.name.into())),
                ("position", PropValue::Double(0.5)),
                ("border", PropValue::Int(65536)),
            ],
            WIPE_WIDTH,
            WIPE_HEIGHT,
        )
        .await;
        let sampled = (GRID_START..WIPE_HEIGHT).step_by(GRID_STEP).flat_map(|y| {
            let alpha = &alpha;
            (GRID_START..WIPE_WIDTH)
                .step_by(GRID_STEP)
                .map(move |x| alpha[y * WIPE_WIDTH + x])
        });
        for (point, (ours, theirs)) in sampled.zip(expected).enumerate() {
            assert!(
                ours.abs_diff(*theirs) <= WIPE_TOLERANCE,
                "{transition:?} point {point}: {ours}, gst {theirs}"
            );
        }
    }
}

#[tokio::test]
async fn position_border_and_invert_follow_gstreamer() {
    let row = |properties: Vec<(&'static str, PropValue)>| async move {
        wiped_alpha(&properties, WIDTH, 1).await
    };
    assert_eq!(row(vec![]).await, [255; WIDTH]);
    assert_eq!(
        row(vec![("position", PropValue::Double(1.0))]).await,
        [0; WIDTH]
    );
    let bordered = vec![
        ("position", PropValue::Double(0.25)),
        ("border", PropValue::Int(16384)),
    ];
    let mut expected = [255; WIDTH];
    expected[..5].copy_from_slice(&[0, 0, 63, 127, 191]);
    assert_eq!(row(bordered.clone()).await, expected);

    let inverted = [bordered, vec![("invert", PropValue::Bool(true))]].concat();
    let mut expected = [255; WIDTH];
    expected[12..].copy_from_slice(&[191, 127, 63, 0]);
    assert_eq!(row(inverted).await, expected);
}

fn solid([luma, u, v]: [u8; 3], index: u64) -> PipelinePacket {
    let mut pixels = vec![luma; LUMA_BYTES];
    pixels.extend([u; LUMA_BYTES / 4]);
    pixels.extend([v; LUMA_BYTES / 4]);
    let timing = FrameTiming {
        pts_ns: index * PERIOD_NS,
        duration_ns: PERIOD_NS,
        ..Default::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, index))
}

async fn wiped(properties: &[(&str, PropValue)], outgoing: u64, incoming: u64) -> CollectSink {
    let mut element = Smpte::new();
    for (name, value) in properties {
        element.set_property(name, value.clone()).unwrap();
    }
    let caps = raw_caps(RawVideoFormat::I420, WIDTH, HEIGHT);
    let mut out = CollectSink::default();
    for (input, color, frames) in [(0, WHITE, outgoing), (1, BLUE, incoming)] {
        element.configure_pipeline(input, &caps).unwrap();
        for index in 0..frames {
            element
                .process(input, solid(color, index), &mut out)
                .await
                .unwrap();
        }
        element
            .process(input, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
    out
}

// luma and U rows recorded from gst-launch-1.0 1.28 `smpte border=16384`, white into blue at 8 fps
#[tokio::test]
async fn a_bordered_wipe_mixes_like_gstreamer() {
    let out = wiped(&[("border", PropValue::Int(16384))], 9, 9).await;
    let frames = data_frames(&out);
    assert_eq!(frames.len(), 9);
    let recorded: [(usize, [u8; WIDTH], [u8; WIDTH / 2]); 3] = [
        (
            1,
            [
                113, 162, 210, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235, 235,
            ],
            [198, 142, 128, 128, 128, 128, 128, 128],
        ),
        (
            3,
            [
                41, 41, 41, 41, 65, 113, 162, 210, 235, 235, 235, 235, 235, 235, 235, 235,
            ],
            [240, 240, 226, 170, 128, 128, 128, 128],
        ),
        (8, [41; WIDTH], [240; WIDTH / 2]),
    ];
    for (index, luma, chroma) in recorded {
        let pixels = frames[index].domain.as_system_slice().unwrap();
        assert_eq!(pixels.len(), FRAME_BYTES);
        let ours = pixels[..WIDTH]
            .iter()
            .chain(&pixels[LUMA_BYTES..LUMA_BYTES + WIDTH / 2]);
        for (ours, theirs) in ours.zip(luma.iter().chain(&chroma)) {
            assert!(ours.abs_diff(*theirs) <= 1, "frame {index}");
        }
    }
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!(frame.timing.pts_ns, index as u64 * PERIOD_NS);
    }
}

#[tokio::test]
async fn the_incoming_stream_plays_on_over_black_after_the_outgoing_one_ends() {
    let out = wiped(&[], 4, 12).await;
    let frames = data_frames(&out);
    assert_eq!(frames.len(), 12);
    let row = |index: usize| &frames[index].domain.as_system_slice().unwrap()[..WIDTH];
    assert_eq!(row(3), [[41u8; 6].as_slice(), &[235; 10]].concat());
    assert_eq!(row(6), [[41u8; 12].as_slice(), &[16; 4]].concat());
    assert_eq!(row(11), [41; WIDTH]);
}

#[tokio::test]
async fn inputs_of_different_sizes_fail() {
    let mut element = Smpte::new();
    let small = raw_caps(RawVideoFormat::I420, WIDTH, HEIGHT);
    let large = raw_caps(RawVideoFormat::I420, 2 * WIDTH, HEIGHT);
    element.configure_pipeline(0, &small).unwrap();
    element.configure_pipeline(1, &large).unwrap();
    let mut out = CollectSink::default();
    element.process(0, solid(WHITE, 0), &mut out).await.unwrap();
    let mixed = element.process(1, solid(BLUE, 0), &mut out).await;
    assert_eq!(mixed, Err(G2gError::CapsMismatch));
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_links_the_numbered_pads_in_either_order() {
    let path = std::env::temp_dir().join(format!("m3000-{}.yuv", std::process::id()));
    let source = |pattern: &str| {
        format!(
            "videotestsrc num-buffers=2 pattern={pattern} \
             ! video/x-raw,format=I420,width={WIDTH},height={HEIGHT},framerate={FRAME_RATE}/1"
        )
    };
    let line = format!(
        "smpte name=s type=21 duration=250000000 ! filesink location={} {} ! s.sink2 {} ! s.sink1",
        path.to_str().unwrap().replace('\\', "/"),
        source("gradient"),
        source("black"),
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let written = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(written.len(), 2 * FRAME_BYTES);
    let (first, second) = written.split_at(FRAME_BYTES);
    let black = first[0];
    assert_eq!(first[..WIDTH], [black; WIDTH]);
    assert_eq!([second[0], second[WIDTH - 1]], [black; 2]);
    assert_ne!(second[WIDTH / 2], black);
}
