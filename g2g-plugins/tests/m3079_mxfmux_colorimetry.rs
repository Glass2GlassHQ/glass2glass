// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;
use mxf_klvs::{header_set, item, Written};

use g2g_core::{
    BitstreamAlignment, Caps, ColorPrimaries, ColorRange, Colorimetry, Dim, Frame, FrameTiming,
    MatrixCoefficients, MultiInputElement, PipelinePacket, PixelAspect, ProResVariant, Rate,
    TransferCharacteristics, VideoCodec,
};
use g2g_plugins::mxfmux::MxfMux;

// of ProRes and of MPEG-2 pictures
const PICTURE_DESCRIPTORS: [u8; 2] = [0x28, 0x51];
const TRANSFER: u16 = 0x3210;
const EQUATIONS: u16 = 0x321a;
const PRIMARIES: u16 = 0x3219;
const BLACK_LEVEL: u16 = 0x3304;
const COLOR_AT: usize = 8 + 14;

fn fixture(name: &str) -> Vec<u8> {
    let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    std::fs::read(format!("{directory}/{name}")).unwrap()
}

async fn descriptor(codec: VideoCodec, picture: Vec<u8>, colorimetry: Colorimetry) -> Vec<u8> {
    let mut mux = MxfMux::new(1);
    let caps = Caps::CompressedVideo {
        codec,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Fixed(25 << 16),
        colorimetry,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    };
    mux.configure_pipeline(0, &caps).unwrap();
    let mut written = Written::default();
    let frame = Frame::from_system_bytes(picture, FrameTiming::default(), 0);
    mux.process(0, PipelinePacket::DataFrame(frame), &mut written)
        .await
        .unwrap();
    mux.process(0, PipelinePacket::Eos, &mut written)
        .await
        .unwrap();
    PICTURE_DESCRIPTORS
        .into_iter()
        .find_map(|kind| header_set(&written.0, kind))
        .unwrap()
}

// a colour label of the SMPTE labels register, from its version, its kind and its value
fn label(version: u8, kind: u8, value: u8) -> [u8; 16] {
    [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, version, 0x04, 0x01, 0x01, 0x01, kind, value, 0,
        0,
    ]
}

fn labels(descriptor: &[u8]) -> [Option<&[u8]>; 3] {
    [TRANSFER, EQUATIONS, PRIMARIES].map(|tag| item(descriptor, tag))
}

#[tokio::test]
async fn the_caps_colorimetry_is_labelled() {
    let picture = || fixture("mxf_mpeg2_pcm.mxf.v.data");
    let of = |colorimetry| descriptor(VideoCodec::Mpeg2, picture(), colorimetry);

    let bt709 = of(Colorimetry::BT709).await;
    let expected = [label(1, 1, 2), label(1, 2, 2), label(6, 3, 3)];
    assert_eq!(labels(&bt709), expected.each_ref().map(|l| Some(&l[..])));
    assert_eq!(item(&bt709, BLACK_LEVEL), Some([0, 0, 0, 16].as_slice()));

    let bt601 = of(Colorimetry::BT601).await;
    let expected = [label(1, 1, 2), label(1, 2, 1), label(6, 3, 1)];
    assert_eq!(labels(&bt601), expected.each_ref().map(|l| Some(&l[..])));

    let hdr10 = of(Colorimetry {
        transfer: TransferCharacteristics::Pq,
        ..Colorimetry::BT2020
    })
    .await;
    let expected = [label(0x0d, 1, 0x0a), label(0x0d, 2, 6), label(0x0d, 3, 4)];
    assert_eq!(labels(&hdr10), expected.each_ref().map(|l| Some(&l[..])));

    let partly = of(Colorimetry {
        range: ColorRange::Unknown,
        matrix: MatrixCoefficients::Unknown,
        transfer: TransferCharacteristics::Hlg,
        primaries: ColorPrimaries::Unknown,
    })
    .await;
    let hlg = label(0x0d, 1, 0x0b);
    assert_eq!(labels(&partly), [Some(&hlg[..]), None, None]);
    assert_eq!(labels(&of(Colorimetry::UNKNOWN).await), [None; 3]);
}

#[tokio::test]
async fn an_mpeg2_sequence_display_extension_fills_in_too() {
    let mut picture = fixture("mxf_mpeg2_pcm.mxf.v.data");
    // component video with BT.470BG primaries, the SMPTE 170M transfer and matrix, 64x48
    let extension = [0, 0, 1, 0xB5, 0x23, 5, 6, 6, 1, 2, 1, 0x80];
    let is_group = |bytes: &[u8]| bytes == [0, 0, 1, 0xB8];
    let at = picture.windows(4).position(is_group).unwrap();
    picture.splice(at..at, extension);
    let of_stream = descriptor(VideoCodec::Mpeg2, picture, Colorimetry::UNKNOWN).await;
    let expected = [label(1, 1, 2), label(1, 2, 1), label(6, 3, 2)];
    assert_eq!(
        labels(&of_stream),
        expected.each_ref().map(|l| Some(&l[..]))
    );
}

#[tokio::test]
async fn a_prores_frame_header_fills_in_for_caps_without_colorimetry() {
    let essence = fixture("mxf_prores.mxf.v.data");
    let size = u32::from_be_bytes(essence[..4].try_into().unwrap()) as usize;
    let mut frame = essence[..size].to_vec();
    // BT.2020 primaries, PQ and the BT.2020 matrix in CICP numbers
    frame[COLOR_AT..COLOR_AT + 3].copy_from_slice(&[9, 16, 9]);
    let codec = VideoCodec::ProRes {
        variant: ProResVariant::Proxy,
    };
    let from_frame = descriptor(codec, frame.clone(), Colorimetry::UNKNOWN).await;
    let expected = [label(0x0d, 1, 0x0a), label(0x0d, 2, 6), label(0x0d, 3, 4)];
    assert_eq!(
        labels(&from_frame),
        expected.each_ref().map(|l| Some(&l[..]))
    );
    let from_caps = descriptor(codec, frame, Colorimetry::BT709).await;
    assert_eq!(item(&from_caps, PRIMARIES), Some(&label(6, 3, 3)[..]));
}
