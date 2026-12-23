// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-encode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/encoded_description.rs"]
mod encoded_description;
use encoded_description::{encoded_descriptions, raw_caps, Description};

use g2g_core::{
    AspectRatio, AsyncElement, Caps, Colorimetry, G2gError, PixelAspect, RawVideoFormat, VideoCodec,
};
use g2g_plugins::mfencode::MfEncode;

// jpeg is full range with an sRGB transfer, and no Media Foundation attribute value means the bt601 transfer
const COLORIMETRIES: [Colorimetry; 2] = [Colorimetry::JPEG, Colorimetry::BT601];

fn wide_pixels() -> PixelAspect {
    PixelAspect::Exact(AspectRatio::new(16, 11).unwrap())
}

fn nv12_caps(colorimetry: Colorimetry) -> Caps {
    raw_caps(RawVideoFormat::Nv12, colorimetry, wide_pixels())
}

async fn check_encoder(mut encoder: MfEncode) {
    let codec = encoder.codec();
    match encoder.configure_pipeline(&nv12_caps(COLORIMETRIES[0])) {
        Ok(_) => {}
        Err(G2gError::Hardware(_)) => {
            eprintln!("skipping: no usable hardware {codec:?} encoder MFT on this host");
            return;
        }
        Err(error) => panic!("unexpected configure error: {error:?}"),
    }
    let inputs = COLORIMETRIES.map(nv12_caps);
    let expected = COLORIMETRIES.map(|colorimetry| Description {
        colorimetry,
        pixel_aspect: wide_pixels(),
    });
    let encoded = encoded_descriptions(&mut encoder, codec, &inputs).await;
    assert_eq!(encoded.in_caps, expected);
    assert_eq!(encoded.in_bitstream, expected);
}

#[tokio::test]
async fn the_software_h264_encoder_codes_the_caps_description() {
    check_encoder(MfEncode::new()).await;
}

#[tokio::test]
async fn a_hardware_h264_encoder_codes_the_caps_description() {
    check_encoder(MfEncode::new().with_hardware()).await;
}

#[tokio::test]
async fn an_h265_encoder_codes_the_caps_description() {
    check_encoder(MfEncode::new().with_codec(VideoCodec::H265)).await;
}
