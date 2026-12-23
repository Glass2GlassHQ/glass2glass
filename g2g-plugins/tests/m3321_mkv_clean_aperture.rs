// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::{CropMeta, CropRectangle};
use g2g_core::{
    AspectRatio, AudioFormat, Caps, ChannelLayout, Dim, MultiInputElement, PixelAspect, Rate,
    RawVideoFormat,
};
use g2g_plugins::mkvmuxn::MkvMuxN;
use hls_mux_fixture::{frame, CaptureSink};
use launch::{fixture, launch};

const PIXEL_CROP_BOTTOM: [u8; 2] = [0x54, 0xAA];
const PIXEL_CROP_TOP: [u8; 2] = [0x54, 0xBB];
const PIXEL_CROP_LEFT: [u8; 2] = [0x54, 0xCC];
const PIXEL_CROP_RIGHT: [u8; 2] = [0x54, 0xDD];
const DISPLAY_WIDTH: [u8; 2] = [0x54, 0xB0];
const DISPLAY_HEIGHT: [u8; 2] = [0x54, 0xBA];

// the one-byte value of the first element with `id`
fn value(file: &[u8], id: [u8; 2]) -> Option<u8> {
    const ONE_BYTE: u8 = 0x81;
    file.windows(4)
        .find(|window| window[..2] == id && window[2] == ONE_BYTE)
        .map(|window| window[3])
}

fn crop(file: &[u8]) -> [Option<u8>; 4] {
    [
        PIXEL_CROP_TOP,
        PIXEL_CROP_BOTTOM,
        PIXEL_CROP_LEFT,
        PIXEL_CROP_RIGHT,
    ]
    .map(|id| value(file, id))
}

#[tokio::test]
async fn the_clean_aperture_of_a_mov_is_the_pixel_crop() {
    for name in ["h264_clean_aperture.mov", "mpeg4_clean_aperture.mp4"] {
        let source = format!("filesrc location={}", fixture(name));
        let file = launch(&format!("{source} ! parsebin ! matroskamux")).await;
        // what `ffmpeg -c copy` writes for these files
        assert_eq!(
            crop(&file.concat()),
            [Some(5), Some(10), Some(12), Some(7)],
            "{name}"
        );
    }
}

#[tokio::test]
async fn a_raw_track_behind_sound_keeps_its_clean_aperture_and_display_aspect() {
    let mut mux = MkvMuxN::new(2);
    mux.configure_pipeline(
        0,
        &Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(64),
            height: Dim::Fixed(48),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Exact(AspectRatio::new(2, 1).unwrap()),
            interlace: g2g_core::Interlace::Any,
        },
    )
    .unwrap();
    mux.configure_pipeline(
        1,
        &Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 1,
            sample_rate: 48_000,
            channel_layout: ChannelLayout::UNSPECIFIED,
        },
    )
    .unwrap();
    let mut out = CaptureSink::default();
    let sound = frame(vec![0; 960], FrameTiming::default());
    mux.process(1, sound, &mut out).await.unwrap();
    let mut picture = Frame::from_system_bytes(vec![0; 64 * 48 * 3 / 2], FrameTiming::default(), 0);
    picture.meta.attach(CropMeta {
        rectangle: CropRectangle {
            left: 4,
            top: 6,
            width: 40,
            height: 40,
        },
    });
    let picture = PipelinePacket::DataFrame(picture);
    mux.process(0, picture, &mut out).await.unwrap();
    for input in 0..2 {
        let eos = PipelinePacket::Eos;
        mux.process(input, eos, &mut out).await.unwrap();
    }
    let file: Vec<u8> = out
        .frames
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect();
    assert_eq!(crop(&file), [Some(6), Some(2), Some(4), Some(20)]);
    let display = [DISPLAY_WIDTH, DISPLAY_HEIGHT].map(|id| value(&file, id));
    assert_eq!(display, [Some(2), Some(1)]);
}
