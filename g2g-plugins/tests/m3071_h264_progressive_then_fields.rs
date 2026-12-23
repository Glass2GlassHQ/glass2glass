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
mod decode_ref;
#[path = "common/decoded_texture.rs"]
mod decoded_texture;
#[path = "common/field_pictures.rs"]
mod field_pictures;
mod framemd5_common;
#[path = "common/h264_gpu_decoders.rs"]
mod h264_gpu_decoders;
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
#[path = "common/hardware_decode.rs"]
mod hardware_decode;

use field_pictures::{field_units, first_field_times, FIELD_PERIOD_NS, PICTURE};
use g2g_core::memory::MemoryDomainKind;
use g2g_plugins::vulkanvideo::VulkanVideoDec;
use h264_gpu_decoders::{decode, ffmpeg_md5s, md5s, StampedUnit};

// written by tools/h264-progressive-fixture.sh, the size and reference count of the field fixture
const PROGRESSIVE: &str = "h264_96x64_progressive.h264";
const PROGRESSIVE_STREAM: &[u8] = include_bytes!("fixtures/h264_96x64_progressive.h264");

#[test]
fn a_progressive_stream_can_go_on_with_field_pictures() {
    let frames = annexb::access_units(PROGRESSIVE_STREAM);
    let frame_times: Vec<u64> = (0..frames.len() as u64)
        .map(|index| 2 * index * FIELD_PERIOD_NS)
        .collect();
    let fields_start = 2 * frames.len() as u64 * FIELD_PERIOD_NS;
    let fields = field_units()
        .into_iter()
        .map(|(bytes, pts_ns)| (bytes, fields_start + pts_ns));
    let units: Vec<StampedUnit> = frames
        .into_iter()
        .zip(frame_times.clone())
        .chain(fields)
        .map(|(bytes, pts_ns)| StampedUnit { bytes, pts_ns })
        .collect();
    let expected_md5s = [
        ffmpeg_md5s(PROGRESSIVE),
        ffmpeg_md5s(field_pictures::FIXTURE),
    ]
    .concat();
    let field_frame_times = first_field_times()
        .into_iter()
        .map(|pts_ns| fields_start + pts_ns);
    let expected_times: Vec<u64> = frame_times.into_iter().chain(field_frame_times).collect();
    h264_gpu_decoders::on_a_vulkan_gpu(|| {
        if !h264_gpu_decoders::vulkan_decodes_fields() {
            return;
        }
        for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
            let pictures = decode(&mut VulkanVideoDec::new(), &units, PICTURE, domain);
            assert_eq!(md5s(&pictures), expected_md5s, "{domain:?}");
            let shown_at: Vec<u64> = pictures.iter().map(|picture| picture.pts_ns).collect();
            assert_eq!(shown_at, expected_times, "{domain:?}");
        }
    });
}
