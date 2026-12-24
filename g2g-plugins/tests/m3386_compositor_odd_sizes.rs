// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/registered_elements.rs"]
mod registered_elements;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{MultiInputElement, RawVideoFormat};
use g2g_plugins::compositor::{Compositor, CompositorPad};
use registered_elements::raw_video_caps;

const WIDTH: usize = 40;
const HEIGHT: usize = 24;
const BLACK: [u8; 4] = [0, 0, 0, 255];
const BRIGHT: u8 = 200;
const FORMATS: [RawVideoFormat; 4] = [
    RawVideoFormat::Nv12,
    RawVideoFormat::I420,
    RawVideoFormat::I422,
    RawVideoFormat::I444,
];

// true for each sample `pad` painted, in plane order
async fn painted(format: RawVideoFormat, pad: CompositorPad, source: (u32, u32)) -> Vec<bool> {
    let mut compositor = Compositor::new(WIDTH as u32, HEIGHT as u32, vec![pad])
        .with_format(format)
        .with_background(BLACK);
    let caps = raw_video_caps(format, source.0, source.1);
    compositor.configure_pipeline(0, &caps).unwrap();
    let bytes = format
        .unpadded_frame_bytes(source.0, source.1)
        .expect("a tight layout");
    let frame = Frame::from_system_bytes(vec![BRIGHT; bytes as usize], FrameTiming::default(), 0);
    let mut sink = CollectSink::default();
    compositor
        .process(0, PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    let picture = sink.packets.iter().find_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
        _ => None,
    });
    picture
        .expect("a picture")
        .iter()
        .map(|&sample| sample == BRIGHT)
        .collect()
}

#[tokio::test]
async fn an_input_scaled_to_an_odd_size_covers_all_of_it() {
    for format in FORMATS {
        for (width, height) in [(33, 17), (1, 1), (7, 8)] {
            for source in [(16, 16), (width, height)] {
                let pad = CompositorPad::at(2, 4).with_size(width, height);
                let painted = painted(format, pad, source).await;
                let (luma, chroma) = painted.split_at(WIDTH * HEIGHT);
                for (at, &is_painted) in luma.iter().enumerate() {
                    let (x, y) = (at % WIDTH, at / WIDTH);
                    let inside = (2..2 + width as usize).contains(&x)
                        && (4..4 + height as usize).contains(&y);
                    assert_eq!(is_painted, inside, "{format:?} {width}x{height} {x},{y}");
                }
                let (hs, vs) = match format {
                    RawVideoFormat::I444 => (1, 1),
                    RawVideoFormat::I422 => (2, 1),
                    _ => (2, 2),
                };
                let samples = width.div_ceil(hs) * height.div_ceil(vs) * 2;
                let count = chroma.iter().filter(|&&painted| painted).count();
                assert_eq!(
                    count, samples as usize,
                    "{format:?} {width}x{height} chroma"
                );
            }
        }
    }
}

#[tokio::test]
async fn an_axis_without_subsampling_keeps_an_odd_position() {
    for (format, first) in [
        (RawVideoFormat::I444, (3, 5)),
        (RawVideoFormat::I422, (2, 5)),
        (RawVideoFormat::I420, (2, 4)),
    ] {
        let painted = painted(format, CompositorPad::at(3, 5), (4, 4)).await;
        let at = painted.iter().position(|&painted| painted).unwrap();
        assert_eq!((at % WIDTH, at / WIDTH), first, "{format:?}");
    }
}
