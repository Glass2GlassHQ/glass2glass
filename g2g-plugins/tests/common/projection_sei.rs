// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    Bus, BusMessage, Caps, Dim, G2gError, OutputSink, PushOutcome, Rate, SphericalMapping, Tag,
    VideoCodec,
};
use g2g_plugins::sei::build_sei_nal;

pub(crate) struct Discard;
impl OutputSink for Discard {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        packet_slot.take();
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

pub(crate) fn h265_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H265,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

pub(crate) fn frame(bytes: Vec<u8>) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
}

pub(crate) fn projection_sei(payload_type: usize, payload: &[u8]) -> Vec<u8> {
    build_sei_nal(payload_type, payload, VideoCodec::H265)
}

// the fixture with a projection SEI ahead of the first slice of each of its first `pictures` pictures
pub(crate) fn stream_with_projection_sei(
    payload_type: usize,
    payload: &[u8],
    pictures: usize,
) -> Vec<u8> {
    let stream = std::fs::read(format!(
        "{}/tests/fixtures/h265_320x180.hevc",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let mut out = Vec::new();
    let mut copied = 0;
    let mut marked = 0;
    for at in 0..stream.len().saturating_sub(6) {
        let unit = &stream[at..at + 6];
        let nal_type = (unit[3] >> 1) & 0x3f;
        // H.265 types up to 31 are slices, and the bit after the two header bytes is first_slice_segment_in_pic_flag
        let picture_starts = unit[..3] == [0, 0, 1] && nal_type <= 31 && unit[5] & 0x80 != 0;
        if picture_starts && marked < pictures {
            out.extend_from_slice(&stream[copied..at]);
            out.extend_from_slice(&projection_sei(payload_type, payload));
            copied = at;
            marked += 1;
        }
    }
    out.extend_from_slice(&stream[copied..]);
    assert_eq!(marked, pictures, "the fixture has {pictures} pictures");
    out
}

pub(crate) fn posted_projections(bus: &Bus) -> Vec<SphericalMapping> {
    let mut projections = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Tag { tags, .. } = message {
            for tag in tags.tags() {
                if let Tag::SphericalMapping(mapping) = tag {
                    projections.push(*mapping);
                }
            }
        }
    }
    projections
}
