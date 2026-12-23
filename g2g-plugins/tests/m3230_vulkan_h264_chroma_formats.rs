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
mod framemd5_common;
#[path = "common/monochrome.rs"]
mod monochrome;
#[path = "common/vulkan_element.rs"]
mod vulkan_element;

use g2g_core::memory::MemoryDomainKind;
use g2g_core::{G2gError, VideoCodec};
use vulkan_element::{decode, on_a_gpu_that_decodes};

// tools/h264-chroma-fixtures.sh
const HIGH_444: &[u8] = include_bytes!("fixtures/h264_128x96_high_444.h264");
const MONOCHROME: &[u8] = include_bytes!("fixtures/h264_128x96_monochrome.h264");
const HIGH_10: &[u8] = include_bytes!("fixtures/h264_high10_320x240.h264");

#[test]
fn h264_other_than_8_bit_420_is_refused() {
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        for (stream, picture) in [(HIGH_444, (128, 96)), (HIGH_10, (320, 240))] {
            for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
                let units = annexb::access_units(stream);
                let decoded = decode(VideoCodec::H264, picture, domain, units);
                assert_eq!(decoded.map(|_| ()), Err(G2gError::CapsMismatch));
            }
        }
    });
}

#[test]
fn monochrome_h264_decodes_without_color() {
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        let units = annexb::access_units(MONOCHROME);
        let decoded = decode(VideoCodec::H264, (128, 96), MemoryDomainKind::System, units);
        monochrome::assert_monochrome_pictures(
            &decoded.expect("decode").system_pictures(),
            "h264_128x96_monochrome.h264",
        );
    });
}
