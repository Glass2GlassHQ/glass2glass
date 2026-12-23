// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M2266: `vulkanvideodec` decodes on through a damaged access unit. It drops
//! the pictures up to the next keyframe, asks upstream for one, and resumes.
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

// IDR P P P P, IDR P P P P
const STREAM: &[u8] = include_bytes!("fixtures/h264_640x480.h264");
const PICTURE: (u32, u32) = (640, 480);
const DAMAGED_ACCESS_UNIT: usize = 2;
const SECOND_KEYFRAME: usize = 5;
// a P slice NAL header with no slice header after it
const TRUNCATED_SLICE: &[u8] = &[0x00, 0x00, 0x00, 0x01, 0x41];

fn decode(access_units: Vec<Vec<u8>>) -> vulkan_element::Decoded {
    vulkan_element::decode(
        VideoCodec::H264,
        PICTURE,
        MemoryDomainKind::System,
        access_units,
    )
    .expect("decode")
}

#[test]
fn a_damaged_access_unit_drops_pictures_to_the_next_keyframe_and_asks_for_one() {
    vulkan_element::on_a_gpu_that_decodes(VideoCodec::H264, || {
        let access_units = annexb::access_units(STREAM);
        let clean = decode(access_units.clone());
        let clean_pictures = clean.system_pictures();
        assert_eq!(clean_pictures.len(), access_units.len());
        assert!(clean.keyframe_requests.is_empty());

        let mut damaged_units = access_units;
        damaged_units[DAMAGED_ACCESS_UNIT] = TRUNCATED_SLICE.to_vec();
        let damaged = decode(damaged_units);

        let expected = [
            &clean_pictures[..DAMAGED_ACCESS_UNIT],
            &clean_pictures[SECOND_KEYFRAME..],
        ]
        .concat();
        assert!(
            damaged.system_pictures() == expected,
            "the pictures around the gap match a clean decode"
        );
        assert_eq!(damaged.keyframe_requests, [DAMAGED_ACCESS_UNIT]);
    });
}
