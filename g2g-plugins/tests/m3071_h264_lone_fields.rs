// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(
    all(target_os = "windows", feature = "d3d12-decode"),
    all(
        any(target_os = "linux", target_os = "windows"),
        feature = "vulkan-video"
    )
))]

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
mod decode_ref;
#[path = "common/decoded_texture.rs"]
mod decoded_texture;
mod framemd5_common;
#[path = "common/h264_gpu_decoders.rs"]
mod h264_gpu_decoders;
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
#[path = "common/hardware_decode.rs"]
mod hardware_decode;

use g2g_core::memory::MemoryDomainKind;
use g2g_core::AsyncElement;
use h264_gpu_decoders::{decode, ffmpeg_md5s, md5s, StampedUnit};

const PICTURE: (u32, u32) = (96, 64);
const FIELD_PERIOD_NS: u64 = 20_000_000;
// written by tools/h264-field-pictures-fixture.py: one field pair, then five fields of one parity
const FIXTURES: [(&str, &[u8]); 2] = [
    (
        "h264_96x64_lone_top_fields.h264",
        include_bytes!("fixtures/h264_96x64_lone_top_fields.h264"),
    ),
    (
        "h264_96x64_lone_bottom_fields.h264",
        include_bytes!("fixtures/h264_96x64_lone_bottom_fields.h264"),
    ),
];
// in coded order
const FIELD_TIMES: [u64; 7] = [0, 1, 2, 4, 8, 6, 10];
// ffmpeg shows no lone field before the third one in a row
const SHOWN_FIELD_TIMES: [u64; 4] = [0, 6, 8, 10];

fn lone_fields_are_shown_with_doubled_lines<E: AsyncElement>(new_decoder: fn() -> E) {
    for (fixture, stream) in FIXTURES {
        let units: Vec<StampedUnit> = annexb::access_units(stream)
            .into_iter()
            .zip(FIELD_TIMES)
            .map(|(bytes, time)| StampedUnit {
                bytes,
                pts_ns: time * FIELD_PERIOD_NS,
            })
            .collect();
        assert_eq!(units.len(), FIELD_TIMES.len());
        for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
            let pictures = decode(&mut new_decoder(), &units, PICTURE, domain);
            assert_eq!(
                md5s(&pictures),
                ffmpeg_md5s(fixture),
                "{fixture} {domain:?}"
            );
            let shown_at: Vec<u64> = pictures.iter().map(|picture| picture.pts_ns).collect();
            let expected = SHOWN_FIELD_TIMES.map(|time| time * FIELD_PERIOD_NS);
            assert_eq!(shown_at, expected, "{fixture} {domain:?}");
        }
    }
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[test]
fn d3d12_shows_lone_fields() {
    use g2g_plugins::d3d12videodec::D3D12H264Dec;
    h264_gpu_decoders::on_a_d3d12_gpu(|| {
        lone_fields_are_shown_with_doubled_lines(D3D12H264Dec::new);
    });
}

#[cfg(feature = "vulkan-video")]
#[test]
fn vulkan_shows_lone_fields() {
    use g2g_plugins::vulkanvideo::VulkanVideoDec;
    h264_gpu_decoders::on_a_vulkan_gpu(|| {
        if h264_gpu_decoders::vulkan_decodes_fields() {
            lone_fields_are_shown_with_doubled_lines(VulkanVideoDec::new);
        }
    });
}
