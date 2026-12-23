// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AspectRatio, AsyncElement, Caps, Colorimetry, MatrixCoefficients, PixelAspect, Rate, VideoCodec,
};
use g2g_plugins::av1parse::Av1Parse;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::mpegvideoparse::MpegVideoParse;
use g2g_plugins::typefind::elementary_video_caps;
use g2g_plugins::vp8parse::Vp8Parse;
use g2g_plugins::vp9parse::Vp9Parse;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;
#[path = "common/ivf.rs"]
mod ivf;
use ivf::ivf_frames;

const VP8: &[u8] = include_bytes!("fixtures/vp8_160x120.ivf");
const VP9: &[u8] = include_bytes!("fixtures/vp9_320x240.ivf");
const AV1: &[u8] = include_bytes!("fixtures/av1_321x181.ivf");
const H264: &[u8] = include_bytes!("fixtures/h264_320x180.h264");
const H264_BT709: &[u8] = include_bytes!("fixtures/h264_640x480_bt709.h264");
const MPEG2: &[u8] = include_bytes!("fixtures/mpeg2_64x48_25fps_bframes.m2v");
const CONTAINER_RATE: Rate = Rate::Fixed(24 << 16);

fn container_aspect() -> PixelAspect {
    PixelAspect::Exact(AspectRatio::new(427, 320).expect("aspect"))
}

// what the parser says of a sample behind caps with these container values
async fn refined(
    mut parser: impl AsyncElement,
    codec: VideoCodec,
    container_colorimetry: Colorimetry,
    sample: &[u8],
) -> (Rate, PixelAspect, Colorimetry) {
    let mut caps = elementary_video_caps(codec);
    parser.configure_pipeline(&caps).expect("configure");
    if let Caps::CompressedVideo {
        framerate,
        pixel_aspect,
        colorimetry,
        ..
    } = &mut caps
    {
        *framerate = CONTAINER_RATE;
        *pixel_aspect = container_aspect();
        *colorimetry = container_colorimetry;
    }
    let sample = Frame::from_system_bytes(sample.to_vec(), FrameTiming::default(), 0);
    let mut sink = CollectSink::default();
    for packet in [
        PipelinePacket::CapsChanged(caps),
        PipelinePacket::DataFrame(sample),
        PipelinePacket::Eos,
    ] {
        parser.process(packet, &mut sink).await.expect("parse");
    }
    let announced: Vec<Caps> = sink
        .packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::CapsChanged(caps) => Some(caps),
            _ => None,
        })
        .collect();
    assert_eq!(
        announced.len(),
        2,
        "{codec:?}: container caps, refined caps"
    );
    match &announced[1] {
        Caps::CompressedVideo {
            framerate,
            pixel_aspect,
            colorimetry,
            ..
        } => (framerate.clone(), *pixel_aspect, *colorimetry),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn parsers_keep_the_rate_aspect_and_colour_of_the_container() {
    const HDR: Colorimetry = Colorimetry::BT2100_PQ;
    let kept = (CONTAINER_RATE, container_aspect(), HDR);
    let vp8 = ivf_frames(VP8)[0];
    let vp9 = ivf_frames(VP9)[0];
    let av1 = ivf_frames(AV1)[0];
    assert_eq!(
        refined(Vp8Parse::new(), VideoCodec::Vp8, HDR, vp8).await,
        kept
    );
    assert_eq!(
        refined(Vp9Parse::new(), VideoCodec::Vp9, HDR, vp9).await,
        kept
    );
    assert_eq!(
        refined(Av1Parse::reframing(), VideoCodec::Av1, HDR, av1).await,
        kept
    );
    assert_eq!(
        refined(H264Parse::reframing(), VideoCodec::H264, HDR, H264).await,
        kept
    );
    assert_eq!(
        refined(MpegVideoParse::new(), VideoCodec::Mpeg2, HDR, MPEG2).await,
        kept
    );
}

#[tokio::test]
async fn the_bitstream_fills_the_colour_fields_the_container_leaves_unknown() {
    let (_, _, bitstream_only) = refined(
        H264Parse::reframing(),
        VideoCodec::H264,
        Colorimetry::UNKNOWN,
        H264_BT709,
    )
    .await;
    assert_eq!(bitstream_only, Colorimetry::BT709);
    let matrix_only = Colorimetry {
        matrix: MatrixCoefficients::Bt709,
        ..Colorimetry::UNKNOWN
    };
    let (_, _, filled) = refined(
        H264Parse::reframing(),
        VideoCodec::H264,
        matrix_only,
        H264_BT709,
    )
    .await;
    assert_eq!(filled, Colorimetry::BT709);
}
