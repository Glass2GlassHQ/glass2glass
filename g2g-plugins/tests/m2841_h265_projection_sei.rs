// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, Bus, SphericalMapping, SphericalProjection};
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::sei::PAYLOAD_EQUIRECTANGULAR_PROJECTION;

#[path = "common/projection_sei.rs"]
mod projection_sei;
use projection_sei::{
    frame, h265_caps, posted_projections, projection_sei, stream_with_projection_sei, Discard,
};

// erp_cancel_flag 0, erp_persistence_flag 1, no guard bands, two reserved bits, then the payload_bit_equal_to_one that pads a message to a byte
const PERSISTENT_PROJECTION: [u8; 1] = [0b0100_0100];
// erp_cancel_flag 1, then the padding bit
const CANCEL: [u8; 1] = [0b1100_0000];
const WHOLE_EQUIRECTANGULAR: SphericalMapping =
    SphericalMapping::unrotated(SphericalProjection::WHOLE_EQUIRECTANGULAR);

#[tokio::test]
async fn a_repeated_projection_sei_posts_the_spherical_tag_once() {
    let (bus, handle) = Bus::new(16);
    let mut parse = H265Parse::reframing();
    parse.set_bus(handle);
    parse.configure_pipeline(&h265_caps()).unwrap();
    parse
        .process(
            frame(stream_with_projection_sei(
                PAYLOAD_EQUIRECTANGULAR_PROJECTION,
                &PERSISTENT_PROJECTION,
                2,
            )),
            &mut Discard,
        )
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
            .process(
                frame(projection_sei(PAYLOAD_EQUIRECTANGULAR_PROJECTION, &payload)),
                &mut Discard,
            )
            .await
            .unwrap();
    }
    assert_eq!(
        posted_projections(&bus),
        [WHOLE_EQUIRECTANGULAR, WHOLE_EQUIRECTANGULAR]
    );
}
