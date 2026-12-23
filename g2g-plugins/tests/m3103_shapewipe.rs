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
    Caps, Dim, G2gError, Interlace, MultiInputElement, PipelineClock, PixelAspect, PropValue, Rate,
    RawVideoFormat,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::shapewipe::ShapeWipe;

const VIDEO: usize = 0;
const MASK: usize = 1;
const WIDTH: usize = 16;
const HEIGHT: usize = 2;
const PIXELS: usize = WIDTH * HEIGHT;
const VIDEO_ALPHA: u8 = 200;

fn raw_caps(format: RawVideoFormat, width: usize) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width as u32),
        height: Dim::Fixed(HEIGHT as u32),
        framerate: Rate::Fixed(1 << 16),
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn frame(pixels: Vec<u8>) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, FrameTiming::default(), 0))
}

// each pixel of the mask is 8 brighter than the one before it
fn ramp() -> Vec<u8> {
    (0..PIXELS).map(|index| 8 * index as u8).collect()
}

fn video(alpha_byte: usize) -> Vec<u8> {
    (0..PIXELS * 4)
        .map(|index| match index % 4 == alpha_byte {
            true => VIDEO_ALPHA,
            false => index as u8,
        })
        .collect()
}

fn alphas(sink: &CollectSink, alpha_byte: usize) -> Vec<Vec<u8>> {
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let pixels = frame.domain.as_system_slice().unwrap();
                for (ours, original) in pixels.chunks(4).zip(video(alpha_byte).chunks(4)) {
                    for byte in (0..4).filter(|&byte| byte != alpha_byte) {
                        assert_eq!(ours[byte], original[byte]);
                    }
                }
                Some(pixels.iter().skip(alpha_byte).step_by(4).copied().collect())
            }
            _ => None,
        })
        .collect()
}

// recorded from gst-launch-1.0 1.28 `shapewipe` over the same picture and mask
#[tokio::test]
async fn position_and_border_match_gstreamer() {
    let hard_edge = [[0; 16], [VIDEO_ALPHA; 16]].concat();
    let mut soft_edge = hard_edge.clone();
    soft_edge[13..21].copy_from_slice(&[25, 50, 75, 100, 125, 150, 175, 200]);
    let mut from_black = [VIDEO_ALPHA; PIXELS];
    from_black[..20].copy_from_slice(&[
        0, 10, 21, 31, 42, 52, 63, 73, 83, 94, 104, 115, 125, 135, 146, 156, 167, 177, 188, 198,
    ]);
    let recorded = [
        (0.5, 0.0, hard_edge),
        (0.5, 0.25, soft_edge),
        (0.3, 0.6, from_black.to_vec()),
        (0.1, 0.3, vec![VIDEO_ALPHA; PIXELS]),
        (0.95, 0.2, vec![0; PIXELS]),
        (0.0, 0.0, vec![VIDEO_ALPHA; PIXELS]),
        (1.0, 0.0, vec![0; PIXELS]),
    ];
    for (format, alpha_byte) in [
        (RawVideoFormat::Rgba8, 3),
        (RawVideoFormat::Bgra8, 3),
        (RawVideoFormat::Argb8, 0),
        (RawVideoFormat::Ayuv, 0),
    ] {
        for (position, border, expected) in &recorded {
            let mut element = ShapeWipe::new();
            for (name, value) in [("position", position), ("border", border)] {
                element
                    .set_property(name, PropValue::Double(*value))
                    .unwrap();
            }
            element
                .configure_pipeline(VIDEO, &raw_caps(format, WIDTH))
                .unwrap();
            element
                .configure_pipeline(MASK, &raw_caps(RawVideoFormat::Gray8, WIDTH))
                .unwrap();
            let mut out = CollectSink::default();
            for (input, pixels) in [(MASK, ramp()), (VIDEO, video(alpha_byte))] {
                element
                    .process(input, frame(pixels), &mut out)
                    .await
                    .unwrap();
            }
            let found = alphas(&out, alpha_byte);
            for (index, (ours, gst)) in found[0].iter().zip(expected).enumerate() {
                assert!(
                    ours.abs_diff(*gst) <= 1,
                    "{format:?} position {position} border {border} pixel {index}: {ours}, gst {gst}"
                );
            }
        }
    }
}

fn half_wiped(mask_width: usize) -> ShapeWipe {
    let mut element = ShapeWipe::new().with_position(0.5);
    element
        .configure_pipeline(VIDEO, &raw_caps(RawVideoFormat::Rgba8, WIDTH))
        .unwrap();
    element
        .configure_pipeline(MASK, &raw_caps(RawVideoFormat::Gray8, mask_width))
        .unwrap();
    element
}

#[tokio::test]
async fn video_waits_for_the_first_mask_and_a_new_mask_replaces_it() {
    let mut element = half_wiped(WIDTH);
    let mut out = CollectSink::default();
    let send = [
        (VIDEO, video(3)),
        (VIDEO, video(3)),
        (MASK, ramp()),
        (MASK, vec![255; PIXELS]),
        (VIDEO, video(3)),
    ];
    for (index, (input, pixels)) in send.into_iter().enumerate() {
        element
            .process(input, frame(pixels), &mut out)
            .await
            .unwrap();
        if index < 2 {
            assert!(out.packets.is_empty());
        }
    }
    let ramped = [[0; 16], [VIDEO_ALPHA; 16]].concat();
    assert_eq!(
        alphas(&out, 3),
        [ramped.clone(), ramped, vec![VIDEO_ALPHA; PIXELS]]
    );
}

#[tokio::test]
async fn a_mask_of_another_size_or_none_at_all_fails() {
    let mut out = CollectSink::default();
    let mut element = half_wiped(2 * WIDTH);
    element
        .process(MASK, frame(vec![0; 2 * PIXELS]), &mut out)
        .await
        .unwrap();
    let wiped = element.process(VIDEO, frame(video(3)), &mut out).await;
    assert_eq!(wiped, Err(G2gError::CapsMismatch));

    let mut element = half_wiped(WIDTH);
    let ended = element.process(MASK, PipelinePacket::Eos, &mut out).await;
    assert_eq!(ended, Err(G2gError::CapsMismatch));
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_links_the_pads_by_name_in_either_order() {
    let folder = std::env::temp_dir();
    let mask_path = folder.join(format!("m3103-{}.gray", std::process::id()));
    std::fs::write(&mask_path, ramp()).unwrap();
    let slashed = |path: &std::path::Path| path.to_str().unwrap().replace('\\', "/");
    let video_branch = format!(
        "videotestsrc num-buffers=2 ! video/x-raw,format=RGBA,width={WIDTH},height={HEIGHT},framerate=1/1 \
         ! s.video_sink"
    );
    let mask_branch = format!(
        "filesrc location={} ! rawvideoparse format=gray8 width={WIDTH} height={HEIGHT} ! s.mask_sink",
        slashed(&mask_path)
    );
    for (first, second) in [(&video_branch, &mask_branch), (&mask_branch, &video_branch)] {
        let output = folder.join(format!("m3103-{}.rgba", std::process::id()));
        let line = format!(
            "{first} {second} shapewipe name=s position=0.5 ! filesink location={}",
            slashed(&output)
        );
        let graph = parse_launch(&default_registry(), &line).unwrap();
        run_graph(graph, &ZeroClock, 4).await.unwrap();
        let written = std::fs::read(&output).unwrap();
        std::fs::remove_file(&output).unwrap();
        let alpha: Vec<u8> = written.iter().skip(3).step_by(4).copied().collect();
        assert_eq!(alpha.len(), 2 * PIXELS);
        for frame in alpha.chunks(PIXELS) {
            let (dark, bright) = frame.split_at(PIXELS / 2);
            assert!(dark.iter().all(|&alpha| alpha == 0), "{line}");
            assert!(bright.iter().all(|&alpha| alpha > 0), "{line}");
        }
    }
    std::fs::remove_file(&mask_path).unwrap();
}
