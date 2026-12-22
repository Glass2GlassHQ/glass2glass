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

// x264 with lists in the PPS: 4x4 and 8x8 weights, and two chroma lists left out
const FIXTURE: &str = "h264_320x192_scaling_lists.h264";
const STREAM: &[u8] = include_bytes!("fixtures/h264_320x192_scaling_lists.h264");
const PICTURE: (u32, u32) = (320, 192);

fn pictures_match_ffmpeg<E: AsyncElement>(mut decoder: E) {
    let access_units: Vec<StampedUnit> = annexb::access_units(STREAM)
        .into_iter()
        .map(|bytes| StampedUnit { bytes, pts_ns: 0 })
        .collect();
    let pictures = decode(
        &mut decoder,
        &access_units,
        PICTURE,
        MemoryDomainKind::System,
    );
    assert_eq!(md5s(&pictures), ffmpeg_md5s(FIXTURE));
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[test]
fn d3d12_decodes_custom_scaling_lists() {
    h264_gpu_decoders::on_a_d3d12_gpu(|| {
        pictures_match_ffmpeg(g2g_plugins::d3d12videodec::D3D12H264Dec::new());
    });
}

#[cfg(feature = "vulkan-video")]
#[test]
fn vulkan_decodes_custom_scaling_lists() {
    h264_gpu_decoders::on_a_vulkan_gpu(|| {
        pictures_match_ffmpeg(g2g_plugins::vulkanvideo::VulkanVideoDec::new());
    });
}
