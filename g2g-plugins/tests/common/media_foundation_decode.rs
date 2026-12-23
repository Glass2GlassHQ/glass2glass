// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // no one test file reads every field here

use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, Frame, PipelinePacket, PixelAspect,
    Rate, VideoCodec,
};
use g2g_plugins::mfdecode::MfDecode;

use crate::collect_sink::CollectSink;
use crate::decode_ref::two_plane_to_planar;
use crate::framemd5_common::frame_md5;

#[derive(Debug)]
pub(crate) struct Decoded {
    pub(crate) pts_ns: Vec<u64>,
    pub(crate) md5s: Vec<String>,
    // how many pictures had left after each access unit
    pub(crate) pictures_out: Vec<usize>,
}

pub(crate) fn decode_h264(
    decoder: &mut MfDecode,
    access_units: Vec<Frame>,
    picture: (u32, u32),
    framerate: Rate,
) -> Decoded {
    let caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(picture.0),
        height: Dim::Fixed(picture.1),
        framerate,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    };
    decoder
        .configure_pipeline(&caps)
        .expect("the Media Foundation decoder opens");
    let mut decoded = Decoded {
        pts_ns: Vec::new(),
        md5s: Vec::new(),
        pictures_out: Vec::new(),
    };
    let mut sink = CollectSink::default();
    let mut process = |packet| {
        block_on(decoder.process(packet, &mut sink)).expect("decode");
        let is_picture = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
        sink.packets.iter().filter(is_picture).count()
    };
    process(PipelinePacket::CapsChanged(caps));
    for unit in access_units {
        decoded
            .pictures_out
            .push(process(PipelinePacket::DataFrame(unit)));
    }
    process(PipelinePacket::Eos);
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::RawVideo { width, height, .. }) => {
                assert_eq!(
                    (width.clone(), height.clone()),
                    (Dim::Fixed(picture.0), Dim::Fixed(picture.1))
                );
            }
            PipelinePacket::DataFrame(frame) => {
                let nv12 = frame.domain.as_system_slice().expect("system frame");
                decoded.pts_ns.push(frame.timing.pts_ns);
                decoded
                    .md5s
                    .push(frame_md5(&two_plane_to_planar(nv12, 8, picture)));
            }
            _ => {}
        }
    }
    decoded
}
