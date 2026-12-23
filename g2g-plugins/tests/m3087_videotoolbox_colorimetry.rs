// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "macos", feature = "vtdecode", feature = "vtencode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/encoded_description.rs"]
mod encoded_description;
#[path = "common/picture_colorimetry.rs"]
mod picture_colorimetry;
use encoded_description::{encoded_descriptions, raw_caps, Description};
use picture_colorimetry::{assert_decoded_colorimetry, decoded_pictures, Picture};

use g2g_core::runtime::GraphNode;
use g2g_core::{
    AsyncElement, ColorRange, Colorimetry, MatrixCoefficients, PixelAspect, RawVideoFormat,
    VideoCodec,
};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::vtdecode::VtDecode;
use g2g_plugins::vtencode::VtEncode;

const FULL_RANGE_CLIP: &str = "h264_320x240_full_range.h264";
const FULL_RANGE_SIZE: (u32, u32) = (320, 240);
const LIMITED_RANGE_WHITE: u8 = 235;

fn parser() -> GraphNode {
    GraphNode::element(H264Parse::reframing())
}

fn full_range_bt709() -> Colorimetry {
    Colorimetry {
        range: ColorRange::Full,
        ..Colorimetry::BT709
    }
}

#[tokio::test]
async fn decoded_pictures_have_the_colorimetry_of_the_stream() {
    for (clip, expected) in [
        ("h264_640x480_bt709.h264", Colorimetry::BT709),
        ("h264_640x480.h264", Colorimetry::UNKNOWN),
    ] {
        let elements = vec![parser(), GraphNode::element(VtDecode::h264())];
        assert_decoded_colorimetry(clip, (640, 480), elements, expected).await;
    }
}

fn brightest_luma(picture: &Picture) -> u8 {
    let (width, height) = FULL_RANGE_SIZE;
    let luma = &picture.bytes[..(width * height) as usize];
    *luma.iter().max().unwrap()
}

#[tokio::test]
async fn the_range_describes_the_decoded_samples() {
    let decode = vec![parser(), GraphNode::element(VtDecode::h264())];
    for picture in decoded_pictures(FULL_RANGE_CLIP, FULL_RANGE_SIZE, decode).await {
        assert_eq!(picture.colorimetry, Some(full_range_bt709()));
        assert!(brightest_luma(&picture) > LIMITED_RANGE_WHITE + 10);
    }

    let through_pixel_buffers = vec![
        parser(),
        GraphNode::element(VtDecode::h264().with_cv_output()),
        GraphNode::element(VtEncode::h264()),
        GraphNode::element(VtDecode::h264()),
    ];
    for picture in decoded_pictures(FULL_RANGE_CLIP, FULL_RANGE_SIZE, through_pixel_buffers).await {
        assert_eq!(picture.colorimetry, Some(Colorimetry::BT709));
        assert!(brightest_luma(&picture).abs_diff(LIMITED_RANGE_WHITE) < 5);
    }
}

async fn check_encoder(
    mut encoder: VtEncode,
    codec: VideoCodec,
    format: RawVideoFormat,
    described: [(Colorimetry, Colorimetry); 2],
) {
    let inputs = described.map(|(input, _)| raw_caps(format, input, PixelAspect::Any));
    let expected = described.map(|(_, coded)| coded);
    encoder.configure_pipeline(&inputs[0]).unwrap();
    let encoded = encoded_descriptions(&mut encoder, codec, &inputs).await;
    let colorimetries = |descriptions: Vec<Description>| -> Vec<Colorimetry> {
        descriptions.iter().map(|d| d.colorimetry).collect()
    };
    assert_eq!(colorimetries(encoded.in_caps), expected);
    assert_eq!(colorimetries(encoded.in_bitstream), expected);
}

#[tokio::test]
async fn an_encoder_codes_the_caps_colorimetry() {
    let described = [
        (Colorimetry::JPEG, Colorimetry::JPEG),
        (Colorimetry::BT2100_PQ, Colorimetry::BT2100_PQ),
    ];
    for (encoder, codec) in [
        (VtEncode::h264(), VideoCodec::H264),
        (VtEncode::h265(), VideoCodec::H265),
    ] {
        check_encoder(encoder, codec, RawVideoFormat::Nv12, described).await;
    }
}

#[tokio::test]
async fn the_alpha_encoder_codes_the_matrix_it_converts_with() {
    let coded = |input: Colorimetry| Colorimetry {
        range: ColorRange::Limited,
        matrix: MatrixCoefficients::Bt709,
        ..input
    };
    let described = [Colorimetry::SRGB, Colorimetry::UNKNOWN].map(|input| (input, coded(input)));
    let encoder = VtEncode::h265_with_alpha();
    check_encoder(encoder, VideoCodec::H265, RawVideoFormat::Bgra8, described).await;
}
