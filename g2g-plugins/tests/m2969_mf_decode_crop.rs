// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-decode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
mod decode_ref;
mod framemd5_common;

use collect_sink::CollectSink;
use decode_ref::two_plane_to_planar;
use framemd5_common::{ffmpeg_frame_md5s, frame_md5};
use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, Frame, FrameTiming, G2gError,
    PipelinePacket, PixelAspect, Rate, VideoCodec,
};
use g2g_plugins::mfdecode::MfDecode;

fn fixture_path(fixture: &str) -> String {
    format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"))
}

fn open_decoder(codec: VideoCodec, (width, height): (u32, u32)) -> Option<MfDecode> {
    let mut decoder = MfDecode::new().with_codec(codec);
    decoder
        .configure_pipeline(&Caps::CompressedVideo {
            codec,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate: Rate::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        })
        .ok()?;
    Some(decoder)
}

fn only_the_visible_picture_leaves(mut decoder: MfDecode, fixture: &str, picture: (u32, u32)) {
    let stream = std::fs::read(fixture_path(fixture)).expect("fixture");
    let mut sink = CollectSink::default();
    let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(frame), PipelinePacket::Eos] {
        block_on(decoder.process(packet, &mut sink)).expect("decode");
    }
    let mut md5s = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::RawVideo { width, height, .. }) => {
                assert_eq!(
                    (width.clone(), height.clone()),
                    (Dim::Fixed(picture.0), Dim::Fixed(picture.1)),
                    "{fixture}"
                );
            }
            PipelinePacket::DataFrame(frame) => {
                let nv12 = frame.domain.as_system_slice().expect("system frame");
                md5s.push(frame_md5(&two_plane_to_planar(nv12, 8, picture)));
            }
            _ => {}
        }
    }
    let expected = ffmpeg_frame_md5s(&fixture_path(fixture)).md5s;
    assert_eq!(md5s, expected, "{fixture}");
}

#[test]
fn h264_rows_outside_the_crop_are_left_out() {
    const PICTURE: (u32, u32) = (320, 180);
    let decoder = open_decoder(VideoCodec::H264, PICTURE).expect("the H.264 decoder opens");
    only_the_visible_picture_leaves(decoder, "h264_320x180.h264", PICTURE);
}

#[test]
fn a_crop_at_the_left_and_top_is_refused() {
    let mut decoder = open_decoder(VideoCodec::H264, (304, 180)).expect("the H.264 decoder opens");
    let stream = include_bytes!("fixtures/h264_304x180_crop.h264").to_vec();
    let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
    let mut sink = CollectSink::default();
    let decoded = block_on(async {
        decoder
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await?;
        decoder.process(PipelinePacket::Eos, &mut sink).await
    });
    assert_eq!(decoded, Err(G2gError::CapsMismatch));
}

#[test]
fn h265_rows_outside_the_conformance_window_are_left_out() {
    const PICTURE: (u32, u32) = (320, 180);
    let Some(decoder) = open_decoder(VideoCodec::H265, PICTURE) else {
        eprintln!("skipping: the HEVC Video Extensions are not installed");
        return;
    };
    only_the_visible_picture_leaves(decoder, "h265_320x180.hevc", PICTURE);
}
