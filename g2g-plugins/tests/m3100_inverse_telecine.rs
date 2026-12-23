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
    AspectRatio, AsyncElement, Caps, Dim, Interlace, PipelineClock, PixelAspect, Rate,
    RawVideoFormat,
};
use g2g_plugins::combdetect::CombDetect;
use g2g_plugins::ivtc::InverseTelecine;
use g2g_plugins::registry::default_registry;

const WIDTH: usize = 160;
const HEIGHT: usize = 96;
const LUMA_BYTES: usize = WIDTH * HEIGHT;
const VIDEO_RATE: u32 = 30;

fn ntsc_pixel_aspect() -> PixelAspect {
    PixelAspect::Exact(AspectRatio::new(10, 11).unwrap())
}

// a bright block that moves 8 pixels to the right in each film frame
fn film_frame(index: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(LUMA_BYTES * 3 / 2);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let inside = (24..72).contains(&y) && (index * 8..index * 8 + 64).contains(&x);
            pixels.push(match inside {
                true => 220,
                false => (40 + (x + y) / 4) as u8,
            });
        }
    }
    pixels.extend([100 + index as u8; LUMA_BYTES / 4]);
    pixels.extend([200 - index as u8; LUMA_BYTES / 4]);
    pixels
}

fn planes() -> [(usize, usize, usize); 3] {
    let chroma = LUMA_BYTES / 4;
    [
        (0, WIDTH, HEIGHT),
        (LUMA_BYTES, WIDTH / 2, HEIGHT / 2),
        (LUMA_BYTES + chroma, WIDTH / 2, HEIGHT / 2),
    ]
}

fn woven(top: usize, bottom: usize) -> Vec<u8> {
    let (mut pixels, bottom) = (film_frame(top), film_frame(bottom));
    for (offset, width, height) in planes() {
        for row in (1..height).step_by(2) {
            let bytes = offset + row * width..offset + (row + 1) * width;
            pixels[bytes.clone()].copy_from_slice(&bottom[bytes]);
        }
    }
    pixels
}

fn parsed(pairs: &str) -> Vec<(usize, usize)> {
    pairs
        .split(' ')
        .map(|pair| {
            let (top, bottom) = pair.split_once('/').unwrap();
            (top.parse().unwrap(), bottom.parse().unwrap())
        })
        .collect()
}

fn video_caps(interlace: Interlace) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(WIDTH as u32),
        height: Dim::Fixed(HEIGHT as u32),
        framerate: Rate::Fixed(VIDEO_RATE << 16),
        interlace,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: ntsc_pixel_aspect(),
    }
}

async fn filtered<E: AsyncElement>(
    mut element: E,
    interlace: Interlace,
    pairs: &str,
    start_ns: u64,
) -> CollectSink {
    element.configure_pipeline(&video_caps(interlace)).unwrap();
    let mut out = CollectSink::default();
    for (index, (top, bottom)) in parsed(pairs).into_iter().enumerate() {
        let period_ns = 1_000_000_000 / u64::from(VIDEO_RATE);
        let timing = FrameTiming {
            pts_ns: start_ns + index as u64 * period_ns,
            duration_ns: period_ns,
            ..Default::default()
        };
        let frame = Frame::from_system_bytes(woven(top, bottom), timing, index as u64);
        element
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    out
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

fn pixels(frame: &Frame) -> &[u8] {
    frame.domain.as_system_slice().unwrap()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

const TOP_FIRST_TELECINE: &str = "0/0 1/1 1/2 2/3 3/3 4/4 5/5 5/6 6/7 7/7 8/8 9/9";
const BOTTOM_FIRST_TELECINE: &str = "0/0 1/1 2/1 3/2 3/3 4/4 5/5 6/5 7/6 7/7 8/8 9/9";
const INTERLACED_VIDEO: &str = "0/1 2/3 4/5 6/7 8/9 10/11";

#[tokio::test]
async fn both_field_orders_come_back_as_every_film_frame_once() {
    for (interlace, telecine) in [
        (Interlace::Interleaved, TOP_FIRST_TELECINE),
        (
            Interlace::InterleavedBottomFieldFirst,
            BOTTOM_FIRST_TELECINE,
        ),
    ] {
        const START_NS: u64 = 5_000_000_000;
        let out = filtered(InverseTelecine::new(), interlace, telecine, START_NS).await;
        let frames = data_frames(&out);
        assert_eq!(frames.len(), 10, "{interlace:?}");
        for (index, frame) in frames.into_iter().enumerate() {
            assert!(
                pixels(frame) == film_frame(index),
                "{interlace:?} frame {index}"
            );
            assert_eq!(
                frame.timing.pts_ns,
                START_NS + index as u64 * 1_000_000_000 / 24
            );
        }
        let Some(PipelinePacket::CapsChanged(Caps::RawVideo {
            framerate,
            interlace,
            pixel_aspect,
            ..
        })) = out.packets.first()
        else {
            panic!("caps come before the first frame");
        };
        assert_eq!(*framerate, Rate::Fixed(24 << 16));
        assert_eq!(*interlace, Interlace::Progressive);
        assert_eq!(*pixel_aspect, ntsc_pixel_aspect());
    }
}

#[tokio::test]
async fn a_field_without_a_partner_has_its_other_rows_averaged() {
    let out = filtered(
        InverseTelecine::new(),
        Interlace::Interleaved,
        INTERLACED_VIDEO,
        0,
    )
    .await;
    let frames = data_frames(&out);
    let film = film_frame(1);
    let mut expected = film.clone();
    for (offset, width, height) in planes() {
        for row in (0..height).step_by(2) {
            for x in 0..width {
                let sample = |row: usize| u32::from(film[offset + row * width + x]);
                let above = sample(if row == 0 { 1 } else { row - 1 });
                let average = (above + sample(row + 1)).div_ceil(2);
                expected[offset + row * width + x] = average as u8;
            }
        }
    }
    assert!(pixels(frames[0]) == expected);
}

// FNV-1a of each frame of gst-launch-1.0 1.28 `combdetect` over the same input
#[tokio::test]
async fn combdetect_paints_what_gstreamer_paints() {
    let recorded: [(&str, &[u64]); 2] = [
        (
            BOTTOM_FIRST_TELECINE,
            &[
                0x20f9_35b9_2cc0_de3d,
                0x6afd_7b12_02ad_655d,
                0xd6d3_a0e4_695e_e0a8,
                0x71e4_5381_55cc_5b79,
                0x9a4a_78b5_ed14_6cfd,
                0x2da2_7152_9986_551d,
            ],
        ),
        (
            INTERLACED_VIDEO,
            &[
                0x9da6_2fb2_160d_d548,
                0x2ddc_b75b_78b1_5f90,
                0x0f71_6fc1_f504_aeec,
                0xd670_3523_d3b2_8081,
                0xad49_1c37_fcf3_0a20,
                0x119d_988c_6467_8530,
            ],
        ),
    ];
    for (pairs, hashes) in recorded {
        let out = filtered(CombDetect::new(), Interlace::Interleaved, pairs, 0).await;
        let frames = data_frames(&out);
        for (index, (frame, hash)) in frames.iter().zip(hashes).enumerate() {
            assert_eq!(fnv1a(pixels(frame)), *hash, "{pairs} frame {index}");
        }
        assert_eq!(frames.len(), parsed(pairs).len());
        let Some(PipelinePacket::CapsChanged(caps)) = out.packets.first() else {
            panic!("caps come before the first frame");
        };
        assert_eq!(*caps, video_caps(Interlace::Progressive));
    }
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_telecines_and_undoes_it() {
    let written = |stages: &str| {
        let path =
            std::env::temp_dir().join(format!("m3100-{}-{}.yuv", std::process::id(), stages.len()));
        let line = format!(
            "videotestsrc num-buffers=12 pattern=ball \
             ! video/x-raw,format=I420,width=160,height=96,framerate=24/1 \
             ! {stages} filesink location={}",
            path.to_str().unwrap().replace('\\', "/")
        );
        async move {
            let graph = parse_launch(&default_registry(), &line).unwrap();
            run_graph(graph, &ZeroClock, 4).await.unwrap();
            let bytes = std::fs::read(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            bytes
        }
    };
    let film = written("").await;
    let restored = written("interlace ! ivtc !").await;
    assert_eq!(film.len(), 12 * LUMA_BYTES * 3 / 2);
    assert!(film == restored);
}
