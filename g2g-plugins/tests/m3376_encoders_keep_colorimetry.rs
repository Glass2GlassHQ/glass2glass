// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    target_os = "linux",
    feature = "ffmpeg",
    feature = "openh264",
    feature = "vpx"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/encoded_description.rs"]
mod encoded_description;
#[path = "common/launch.rs"]
mod launch;

use encoded_description::{encoded_descriptions, raw_caps, Description};
use g2g_core::{
    AspectRatio, AsyncElement, ColorRange, Colorimetry, MatrixCoefficients, PixelAspect,
    RawVideoFormat, VideoCodec,
};
use g2g_plugins::openh264enc::OpenH264Enc;
use g2g_plugins::vpxenc::VpxEnc;
use launch::{launch, launch_path};

#[tokio::test]
async fn openh264enc_codes_the_caps_colorimetry_and_pixel_aspect() {
    let description = Description {
        colorimetry: Colorimetry::BT709,
        pixel_aspect: PixelAspect::Exact(AspectRatio::new(16, 11).unwrap()),
    };
    let input = raw_caps(
        RawVideoFormat::I420,
        description.colorimetry,
        description.pixel_aspect,
    );
    let mut encoder = OpenH264Enc::new();
    encoder.configure_pipeline(&input).unwrap();
    let encoded = encoded_descriptions(&mut encoder, VideoCodec::H264, &[input]).await;
    assert_eq!(encoded.in_caps, [description]);
    assert_eq!(encoded.in_bitstream, [description]);
}

#[tokio::test]
async fn vp9_codes_the_matrix_and_the_range() {
    let bt601_full = Colorimetry {
        range: ColorRange::Full,
        ..Colorimetry::BT601
    };
    for colorimetry in [Colorimetry::BT709, Colorimetry::BT2020, bt601_full] {
        let input = raw_caps(RawVideoFormat::I420, colorimetry, PixelAspect::Any);
        let mut encoder = VpxEnc::new();
        encoder.configure_pipeline(&input).unwrap();
        let encoded = encoded_descriptions(&mut encoder, VideoCodec::Vp9, &[input]).await;
        assert_eq!(encoded.in_caps[0].colorimetry, colorimetry);
        let coded = encoded.in_bitstream[0].colorimetry;
        assert_eq!(
            (coded.matrix, coded.range),
            (colorimetry.matrix, colorimetry.range)
        );
        assert_ne!(coded.matrix, MatrixCoefficients::Unknown);
    }
}

#[tokio::test]
async fn bt709_red_stays_red_through_an_encoder() {
    const SIDE: usize = 64;
    const FRAMES: usize = 5;
    const BT709_RED: [u8; 3] = [63, 102, 240];
    let [luma, u, v] = BT709_RED;
    let picture = [
        vec![luma; SIDE * SIDE],
        vec![u; SIDE * SIDE / 4],
        vec![v; SIDE * SIDE / 4],
    ]
    .concat();
    let raw = std::env::temp_dir().join(format!("g2g-m3376-red-{}.yuv", std::process::id()));
    std::fs::write(&raw, picture.repeat(FRAMES)).unwrap();
    for encoder in ["openh264enc ! h264parse", "vp8enc", "vp9enc ! vp9parse"] {
        let pictures = launch(&format!(
            "filesrc location={} bytestream-format=raw ! rawvideoparse format=I420 \
             width={SIDE} height={SIDE} framerate=25/1 ! video/x-raw,colorimetry=bt709 \
             ! {encoder} ! ffmpegdec ! videoconvert ! video/x-raw,format=RGBA",
            launch_path(&raw)
        ))
        .await;
        assert_eq!(pictures.len(), FRAMES, "{encoder}");
        for rgba in pictures {
            let [red, green, blue, _] = rgba[..4] else {
                panic!("a picture holds pixels");
            };
            assert!(
                red >= 250 && green <= 5 && blue <= 5,
                "{encoder}: {red} {green} {blue}"
            );
        }
    }
    std::fs::remove_file(&raw).ok();
}
