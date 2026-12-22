// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-encode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::{
    AspectRatio, AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, Frame, FrameTiming,
    G2gError, Interlace, PipelinePacket, PixelAspect, Rate, RawVideoFormat, VideoCodec,
};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::mfencode::MfEncode;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const FRAME_DURATION_NS: u64 = 40_000_000;
const FRAMES_PER_COLORIMETRY: u64 = 5;
// jpeg is full range with an sRGB transfer, and no Media Foundation attribute value means the bt601 transfer
const COLORIMETRIES: [Colorimetry; 2] = [Colorimetry::JPEG, Colorimetry::BT601];

fn wide_pixels() -> PixelAspect {
    PixelAspect::Exact(AspectRatio::new(16, 11).unwrap())
}

fn nv12_caps(colorimetry: Colorimetry) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Any,
        colorimetry,
        pixel_aspect: wide_pixels(),
    }
}

fn nv12_frame(index: u64) -> Frame {
    let bytes = (WIDTH * HEIGHT * 3 / 2) as usize;
    Frame::from_system_bytes(
        (0..bytes).map(|i| (i as u64 + index * 8) as u8).collect(),
        FrameTiming {
            pts_ns: index * FRAME_DURATION_NS,
            duration_ns: FRAME_DURATION_NS,
            ..FrameTiming::default()
        },
        index,
    )
}

fn compressed_descriptions(packets: &[PipelinePacket]) -> Vec<(Colorimetry, PixelAspect)> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::CapsChanged(Caps::CompressedVideo {
                colorimetry,
                pixel_aspect,
                ..
            }) => Some((*colorimetry, *pixel_aspect)),
            _ => None,
        })
        .collect()
}

// what the parser reads back from the bitstream alone, the encoder's caps are left out
async fn parsed_descriptions<P: AsyncElement>(
    mut parser: P,
    codec: VideoCodec,
    encoded: Vec<PipelinePacket>,
) -> Vec<(Colorimetry, PixelAspect)> {
    let bitstream_caps = Caps::CompressedVideo {
        codec,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    };
    parser.configure_pipeline(&bitstream_caps).unwrap();
    let mut sink = CollectSink::default();
    for packet in encoded {
        if matches!(packet, PipelinePacket::DataFrame(_)) {
            parser.process(packet, &mut sink).await.unwrap();
        }
    }
    parser
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    compressed_descriptions(&sink.packets)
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
    let mut sink = CollectSink::default();
    let mut index = 0;
    for colorimetry in COLORIMETRIES {
        let caps = PipelinePacket::CapsChanged(nv12_caps(colorimetry));
        encoder.process(caps, &mut sink).await.unwrap();
        for _ in 0..FRAMES_PER_COLORIMETRY {
            let frame = PipelinePacket::DataFrame(nv12_frame(index));
            encoder.process(frame, &mut sink).await.unwrap();
            index += 1;
        }
    }
    encoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    assert_eq!(encoder.encoded_count(), index);

    let expected = COLORIMETRIES.map(|colorimetry| (colorimetry, wide_pixels()));
    assert_eq!(compressed_descriptions(&sink.packets), expected);
    let parsed = match codec {
        VideoCodec::H265 => parsed_descriptions(H265Parse::new(), codec, sink.packets).await,
        _ => parsed_descriptions(H264Parse::new(), codec, sink.packets).await,
    };
    assert_eq!(parsed, expected);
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
