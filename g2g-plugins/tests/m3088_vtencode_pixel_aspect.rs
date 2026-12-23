// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "macos", feature = "vtencode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/encoded_description.rs"]
mod encoded_description;
use encoded_description::{encoded_descriptions, raw_caps, Description};

use g2g_core::{AspectRatio, AsyncElement, Colorimetry, PixelAspect, RawVideoFormat, VideoCodec};
use g2g_plugins::vtencode::VtEncode;

fn ratio(numerator: u32, denominator: u32) -> PixelAspect {
    PixelAspect::Exact(AspectRatio::new(numerator, denominator).unwrap())
}

#[tokio::test]
async fn an_encoder_codes_the_caps_pixel_aspect() {
    // 16/11 has a code in the VUI table, 64/45 needs the explicit form
    let descriptions = [ratio(16, 11), ratio(64, 45)].map(|pixel_aspect| Description {
        colorimetry: Colorimetry::BT601,
        pixel_aspect,
    });
    for (mut encoder, codec) in [
        (VtEncode::h264(), VideoCodec::H264),
        (VtEncode::h265(), VideoCodec::H265),
    ] {
        let inputs = descriptions.map(|description| {
            raw_caps(
                RawVideoFormat::Nv12,
                description.colorimetry,
                description.pixel_aspect,
            )
        });
        encoder.configure_pipeline(&inputs[0]).unwrap();
        let encoded = encoded_descriptions(&mut encoder, codec, &inputs).await;
        assert_eq!(encoded.in_caps, descriptions, "{codec:?}");
        assert_eq!(encoded.in_bitstream, descriptions, "{codec:?}");
    }
}
