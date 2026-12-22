// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Bus, BusMessage, Caps, Dim, G2gError, OutputSink, PushOutcome, Rate,
    SphericalMapping, SphericalProjection, Tag, VideoCodec,
};
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::sei::{build_sei_nal, PAYLOAD_EQUIRECTANGULAR_PROJECTION};

// erp_cancel_flag 0, erp_persistence_flag 1, no guard bands, two reserved bits, then the payload_bit_equal_to_one that pads a message to a byte
const PERSISTENT_PROJECTION: [u8; 1] = [0b0100_0100];
// erp_cancel_flag 1, then the padding bit
const CANCEL: [u8; 1] = [0b1100_0000];
const WHOLE_EQUIRECTANGULAR: SphericalMapping =
    SphericalMapping::unrotated(SphericalProjection::WHOLE_EQUIRECTANGULAR);

struct Discard;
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

fn h265_caps() -> Caps {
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

fn frame(bytes: Vec<u8>) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
}

fn projection_sei(payload: &[u8]) -> Vec<u8> {
    build_sei_nal(
        PAYLOAD_EQUIRECTANGULAR_PROJECTION,
        payload,
        VideoCodec::H265,
    )
}

// the fixture with a projection SEI ahead of the first slice of each of its first `pictures` pictures
fn stream_with_projection_sei(pictures: usize) -> Vec<u8> {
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
            out.extend_from_slice(&projection_sei(&PERSISTENT_PROJECTION));
            copied = at;
            marked += 1;
        }
    }
    out.extend_from_slice(&stream[copied..]);
    assert_eq!(marked, pictures, "the fixture has {pictures} pictures");
    out
}

fn posted_projections(bus: &Bus) -> Vec<SphericalMapping> {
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

#[tokio::test]
async fn a_repeated_projection_sei_posts_the_spherical_tag_once() {
    let (bus, handle) = Bus::new(16);
    let mut parse = H265Parse::reframing();
    parse.set_bus(handle);
    parse.configure_pipeline(&h265_caps()).unwrap();
    parse
        .process(frame(stream_with_projection_sei(2)), &mut Discard)
        .await
        .unwrap();
    parse
        .process(PipelinePacket::Eos, &mut Discard)
        .await
        .unwrap();
    assert_eq!(posted_projections(&bus), [WHOLE_EQUIRECTANGULAR]);
}

#[tokio::test]
async fn a_cancelled_projection_posts_again_when_it_returns() {
    let (bus, handle) = Bus::new(16);
    let mut parse = H265Parse::new();
    parse.set_bus(handle);
    parse.configure_pipeline(&h265_caps()).unwrap();
    for payload in [PERSISTENT_PROJECTION, CANCEL, PERSISTENT_PROJECTION] {
        parse
            .process(frame(projection_sei(&payload)), &mut Discard)
            .await
            .unwrap();
    }
    assert_eq!(
        posted_projections(&bus),
        [WHOLE_EQUIRECTANGULAR, WHOLE_EQUIRECTANGULAR]
    );
}
