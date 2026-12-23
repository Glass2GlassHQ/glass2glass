// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "vulkan-video"
))]

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/vulkan_element.rs"]
mod vulkan_element;

use g2g_core::memory::MemoryDomainKind;
use g2g_core::VideoCodec;
use vulkan_element::{on_a_gpu_that_decodes, Decoded};

// IDR P P P P, IDR P P P P
const STREAM: &[u8] = include_bytes!("fixtures/h265_640x480.h265");
const PICTURE: (u32, u32) = (640, 480);
const DAMAGED_ACCESS_UNIT: usize = 2;
const SECOND_KEYFRAME: usize = 5;
// a TRAIL_R slice that opens a picture and names PPS 1, the stream sends PPS 0 only
const SLICE_NAMING_A_LOST_PPS: &[u8] = &[0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0b1010_0000, 0x80];
// a TRAIL_R slice NAL header with no slice header after it
const TRUNCATED_SLICE: &[u8] = &[0x00, 0x00, 0x00, 0x01, 0x02, 0x01];
const NAL_TYPE_PPS: u8 = 34;

fn decode(domain: MemoryDomainKind, access_units: Vec<Vec<u8>>) -> Decoded {
    vulkan_element::decode(VideoCodec::H265, PICTURE, domain, access_units).expect("decode")
}

#[test]
fn damage_in_the_first_slice_drops_pictures_to_the_next_keyframe_and_asks_for_one() {
    on_a_gpu_that_decodes(VideoCodec::H265, || {
        let access_units = annexb::access_units_h265(STREAM);
        let clean = decode(MemoryDomainKind::System, access_units.clone());
        let clean_pictures = clean.system_pictures();
        assert_eq!(clean_pictures.len(), access_units.len());
        let expected = [
            &clean_pictures[..DAMAGED_ACCESS_UNIT],
            &clean_pictures[SECOND_KEYFRAME..],
        ]
        .concat();
        for damage in [SLICE_NAMING_A_LOST_PPS, TRUNCATED_SLICE] {
            let mut damaged_units = access_units.clone();
            damaged_units[DAMAGED_ACCESS_UNIT] = damage.to_vec();
            let damaged = decode(MemoryDomainKind::System, damaged_units.clone());
            assert!(
                damaged.system_pictures() == expected,
                "the pictures around the gap match a clean decode"
            );
            assert_eq!(damaged.keyframe_requests, [DAMAGED_ACCESS_UNIT]);

            let textures = decode(MemoryDomainKind::WgpuTexture, damaged_units);
            assert_eq!(textures.pts(), damaged.pts());
            assert_eq!(textures.keyframe_requests, [DAMAGED_ACCESS_UNIT]);
        }
    });
}

#[test]
fn every_slice_up_to_the_next_keyframe_may_name_the_lost_pps() {
    // past the count of failures in a row that ends decoding
    const LOST_PPS_UNITS: usize = 30;
    on_a_gpu_that_decodes(VideoCodec::H265, || {
        let mut access_units = annexb::access_units_h265(STREAM);
        let damage = std::iter::repeat_n(SLICE_NAMING_A_LOST_PPS.to_vec(), LOST_PPS_UNITS);
        access_units.splice(DAMAGED_ACCESS_UNIT..SECOND_KEYFRAME, damage);
        let pictures = decode(MemoryDomainKind::System, access_units);
        assert_eq!(pictures.frames().len(), DAMAGED_ACCESS_UNIT + 5);
        assert_eq!(pictures.keyframe_requests, [DAMAGED_ACCESS_UNIT]);
    });
}

#[test]
fn a_join_on_pictures_that_repeat_only_the_pps_waits_for_a_keyframe() {
    // past the count of failures in a row that ends decoding
    const JOINED_UNITS: usize = 30;
    on_a_gpu_that_decodes(VideoCodec::H265, || {
        let access_units = annexb::access_units_h265(STREAM);
        let pps = annexb::nal_payloads(STREAM)
            .into_iter()
            .find(|nal| (nal[0] >> 1) & 0x3F == NAL_TYPE_PPS)
            .expect("the fixture has a PPS");
        let joined = [&[0x00, 0x00, 0x00, 0x01], &pps[..], &access_units[1]].concat();
        let mut stream = vec![joined; JOINED_UNITS];
        stream.extend_from_slice(&access_units[SECOND_KEYFRAME..]);
        let pictures = decode(MemoryDomainKind::System, stream);
        assert_eq!(
            pictures.frames().len(),
            access_units.len() - SECOND_KEYFRAME
        );
    });
}
