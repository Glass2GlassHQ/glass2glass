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
#[path = "common/field_pictures.rs"]
mod field_pictures;
mod framemd5_common;
#[path = "common/h264_gpu_decoders.rs"]
mod h264_gpu_decoders;
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
#[path = "common/hardware_decode.rs"]
mod hardware_decode;

use field_pictures::{field_units, first_field_times, FIXTURE, FRAMES, PICTURE, STREAM};
use g2g_core::memory::MemoryDomainKind;
use g2g_core::AsyncElement;
use h264_gpu_decoders::{decode, ffmpeg_md5s, md5s, StampedUnit};

fn stamped_field_units() -> Vec<StampedUnit> {
    field_units()
        .into_iter()
        .map(|(bytes, pts_ns)| StampedUnit { bytes, pts_ns })
        .collect()
}

fn fields_decode_into_whole_frames<E: AsyncElement>(new_decoder: fn() -> E) {
    let expected = ffmpeg_md5s(FIXTURE);
    assert_eq!(expected.len(), FRAMES);
    for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
        let pictures = decode(&mut new_decoder(), &stamped_field_units(), PICTURE, domain);
        assert_eq!(md5s(&pictures), expected, "{domain:?}");
        let shown_at: Vec<u64> = pictures.iter().map(|picture| picture.pts_ns).collect();
        assert_eq!(shown_at, first_field_times(), "{domain:?}");
    }
}

fn both_fields_in_one_buffer_decode_the_same<E: AsyncElement>(mut decoder: E) {
    let whole_stream = [StampedUnit {
        bytes: STREAM.to_vec(),
        pts_ns: 0,
    }];
    let pictures = decode(
        &mut decoder,
        &whole_stream,
        PICTURE,
        MemoryDomainKind::System,
    );
    assert_eq!(md5s(&pictures), ffmpeg_md5s(FIXTURE));
}

fn a_field_without_its_other_field_is_not_shown<E: AsyncElement>(mut decoder: E) {
    let mut units = stamped_field_units();
    units.pop();
    let pictures = decode(&mut decoder, &units, PICTURE, MemoryDomainKind::System);
    assert_eq!(md5s(&pictures), ffmpeg_md5s(FIXTURE)[..FRAMES - 1]);
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
mod d3d12 {
    use super::*;
    use g2g_plugins::d3d12videodec::D3D12H264Dec;
    use h264_gpu_decoders::on_a_d3d12_gpu;

    #[test]
    fn d3d12_decodes_fields_into_whole_frames() {
        on_a_d3d12_gpu(|| fields_decode_into_whole_frames(D3D12H264Dec::new));
    }

    #[test]
    fn d3d12_decodes_both_fields_in_one_buffer() {
        on_a_d3d12_gpu(|| both_fields_in_one_buffer_decode_the_same(D3D12H264Dec::new()));
    }

    #[test]
    fn d3d12_does_not_show_a_field_without_its_other_field() {
        on_a_d3d12_gpu(|| a_field_without_its_other_field_is_not_shown(D3D12H264Dec::new()));
    }
}

#[cfg(feature = "vulkan-video")]
mod vulkan {
    use super::*;
    use g2g_core::runtime::block_on;
    use g2g_plugins::vulkanvideo::{
        extract_h264_parameter_sets, open_h264_decode_device, VulkanVideoDec,
    };
    use h264_gpu_decoders::{on_a_vulkan_gpu, vulkan_decodes_fields};

    #[test]
    fn vulkan_decodes_fields_into_whole_frames() {
        on_a_vulkan_gpu(|| {
            if vulkan_decodes_fields() {
                fields_decode_into_whole_frames(VulkanVideoDec::new);
            }
        });
    }

    #[test]
    fn vulkan_decodes_both_fields_in_one_buffer() {
        on_a_vulkan_gpu(|| {
            if vulkan_decodes_fields() {
                both_fields_in_one_buffer_decode_the_same(VulkanVideoDec::new());
            }
        });
    }

    #[test]
    fn vulkan_does_not_show_a_field_without_its_other_field() {
        on_a_vulkan_gpu(|| {
            if vulkan_decodes_fields() {
                a_field_without_its_other_field_is_not_shown(VulkanVideoDec::new());
            }
        });
    }

    #[test]
    fn a_seek_counts_two_fields_as_one_frame() {
        const TARGET: usize = 5;
        on_a_vulkan_gpu(|| {
            if !vulkan_decodes_fields() {
                return;
            }
            let device = block_on(open_h264_decode_device()).expect("open the decode device");
            let sets = extract_h264_parameter_sets(STREAM).expect("parameter sets");
            let session = device
                .create_h264_session(&sets, PICTURE.0, PICTURE.1)
                .expect("session");
            let mut decoder = device
                .create_h264_dpb_decoder_gpu(&session, &sets)
                .expect("decoder");
            let index = decoder.index_pictures(STREAM).expect("index");
            assert_eq!(index.len(), FRAMES);
            let every_frame = decoder
                .decode_all_to_textures(STREAM)
                .expect("decode the whole stream");
            assert_eq!(every_frame.len(), FRAMES);
            decoder.reset();
            // coded and shown at the same index
            let sought = decoder
                .decode_range_to_texture(STREAM, 0, TARGET)
                .expect("decode up to the target");
            assert!(
                device.read_rgba_texture(&sought) == device.read_rgba_texture(&every_frame[TARGET])
            );
        });
    }
}
