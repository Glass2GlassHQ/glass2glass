// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2843: the H.265 cubemap projection SEI becomes Tag::SphericalMapping with
// SphericalProjection::OmafCubemap, which mp4mux does not write as an sv3d cbmp.

use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, Bus, SphericalMapping, SphericalProjection};
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::sei::PAYLOAD_CUBEMAP_PROJECTION;

#[path = "common/projection_sei.rs"]
mod projection_sei;
use projection_sei::{frame, h265_caps, posted_projections, stream_with_projection_sei, Discard};

// cmp_cancel_flag 0, cmp_persistence_flag 1, then the payload_bit_equal_to_one that pads a message to a byte
const PERSISTENT_CUBEMAP: [u8; 1] = [0b0110_0000];
const OMAF_CUBEMAP: SphericalMapping =
    SphericalMapping::unrotated(SphericalProjection::OmafCubemap);

#[tokio::test]
async fn a_cubemap_projection_sei_posts_the_omaf_cubemap_tag() {
    let (bus, handle) = Bus::new(16);
    let mut parse = H265Parse::reframing();
    parse.set_bus(handle);
    parse.configure_pipeline(&h265_caps()).unwrap();
    let stream = stream_with_projection_sei(PAYLOAD_CUBEMAP_PROJECTION, &PERSISTENT_CUBEMAP, 2);
    parse.process(frame(stream), &mut Discard).await.unwrap();
    parse
        .process(PipelinePacket::Eos, &mut Discard)
        .await
        .unwrap();
    assert_eq!(posted_projections(&bus), [OMAF_CUBEMAP]);
}

#[cfg(feature = "std")]
#[tokio::test]
async fn mp4mux_writes_no_cubemap_box_for_the_omaf_layout() {
    use g2g_core::runtime::{parse_launch, run_graph};
    use g2g_core::PipelineClock;
    use g2g_plugins::registry::default_registry;

    struct ZeroClock;
    impl PipelineClock for ZeroClock {
        fn now_ns(&self) -> u64 {
            0
        }
    }

    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let out = std::env::temp_dir().join(format!("g2g-m2843-{}.mp4", std::process::id()));
    let line = format!(
        "filesrc location={fixtures}/h264_320x180.h264 ! h264parse ! mp4mux fragmented=false \
         tags=spherical-mapping=omaf-cubemap ! filesink location={}",
        out.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let file = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    let has_box = |kind: &[u8; 4]| file.windows(4).any(|window| window == kind);
    assert!(has_box(b"moov"));
    assert!(!has_box(b"sv3d"));
    assert!(!has_box(b"cbmp"));
}
