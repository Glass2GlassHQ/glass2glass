// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "vulkan-video"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
mod framemd5_common;
#[path = "common/monochrome.rs"]
mod monochrome;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;
#[path = "common/vulkan_element.rs"]
mod vulkan_element;

use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::block_on;
use g2g_core::{G2gError, VideoCodec};
use g2g_plugins::vulkanvideo::{
    extract_av1_sequence_header, open_av1_decode_device, to_std_av1_seq_header, VulkanVideoError,
};

// tools/av1-profile-fixtures.sh
const HIGH_444: &[u8] = include_bytes!("fixtures/av1_320x192_high_444.obu");
const PROFESSIONAL_12_BIT: &[u8] = include_bytes!("fixtures/av1_320x192_professional_12bit.obu");
// an RTX 3090 decodes it to flat gray in a 4:2:0 session
const MONOCHROME: &[u8] = include_bytes!("fixtures/av1_320x192_monochrome.obu");
const PICTURE: (u32, u32) = (320, 192);

#[test]
fn a_profile_the_gpu_does_not_decode_is_refused_before_a_session() {
    vulkan_element::on_a_gpu_that_decodes(VideoCodec::Av1, || {
        let device = block_on(open_av1_decode_device()).expect("open the decode device");
        for stream in [HIGH_444, PROFESSIONAL_12_BIT] {
            let sequence = extract_av1_sequence_header(stream).expect("sequence header");
            let session =
                device.create_av1_session(&to_std_av1_seq_header(&sequence), PICTURE.0, PICTURE.1);
            assert!(
                matches!(session, Err(VulkanVideoError::StreamRefused(_))),
                "profile {}: {session:?}",
                sequence.seq_profile
            );
        }
    });
}

#[test]
fn vulkanvideodec_ends_on_a_profile_the_gpu_does_not_decode() {
    vulkan_element::on_a_gpu_that_decodes(VideoCodec::Av1, || {
        for stream in [HIGH_444, PROFESSIONAL_12_BIT] {
            let decoded = vulkan_element::decode(
                VideoCodec::Av1,
                PICTURE,
                MemoryDomainKind::System,
                vec![stream.to_vec()],
            );
            assert_eq!(decoded.map(|_| ()), Err(G2gError::CapsMismatch));
        }
    });
}

#[test]
fn monochrome_is_refused_or_decoded_right() {
    vulkan_element::on_a_gpu_that_decodes(VideoCodec::Av1, || {
        let unit = vec![MONOCHROME.to_vec()];
        match vulkan_element::decode(VideoCodec::Av1, PICTURE, MemoryDomainKind::System, unit) {
            Ok(decoded) => monochrome::assert_monochrome_pictures(
                &decoded.system_pictures(),
                "av1_320x192_monochrome.obu",
            ),
            Err(error) => assert_eq!(error, G2gError::CapsMismatch),
        }
    });
}
