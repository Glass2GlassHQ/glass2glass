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

// written by tools/h264-field-pictures-fixture.py: field pairs with B fields and long-term fields, and one frame picture
const FIXTURE: &str = "h264_96x64_field_pictures.h264";
const STREAM: &[u8] = include_bytes!("fixtures/h264_96x64_field_pictures.h264");
const PICTURE: (u32, u32) = (96, 64);
const FIELD_PERIOD_NS: u64 = 20_000_000;
const FRAMES: usize = 8;
// the display index of each frame in coded order, and the coded index of the one frame picture
const DISPLAY_ORDER: [u64; FRAMES] = [0, 3, 1, 2, 4, 5, 6, 7];
const FRAME_PICTURE: usize = 4;

fn field_units() -> Vec<StampedUnit> {
    let field_times = DISPLAY_ORDER.iter().enumerate().flat_map(|(coded, shown)| {
        let first_field = 2 * shown * FIELD_PERIOD_NS;
        let second_field = (coded != FRAME_PICTURE).then_some(first_field + FIELD_PERIOD_NS);
        core::iter::once(first_field).chain(second_field)
    });
    let units: Vec<StampedUnit> = annexb::access_units(STREAM)
        .into_iter()
        .zip(field_times)
        .map(|(bytes, pts_ns)| StampedUnit { bytes, pts_ns })
        .collect();
    assert_eq!(units.len(), 2 * FRAMES - 1);
    units
}

fn fields_decode_into_whole_frames<E: AsyncElement>(new_decoder: fn() -> E) {
    let expected = ffmpeg_md5s(FIXTURE);
    assert_eq!(expected.len(), FRAMES);
    for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
        let pictures = decode(&mut new_decoder(), &field_units(), PICTURE, domain);
        assert_eq!(md5s(&pictures), expected, "{domain:?}");
        let shown_at: Vec<u64> = pictures.iter().map(|picture| picture.pts_ns).collect();
        let first_fields: Vec<u64> = (0..FRAMES as u64)
            .map(|shown| 2 * shown * FIELD_PERIOD_NS)
            .collect();
        assert_eq!(shown_at, first_fields, "{domain:?}");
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
    let mut units = field_units();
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
    use h264_gpu_decoders::on_a_vulkan_gpu;

    // false on a driver that decodes H.264 frames only, and the test is skipped
    fn decodes_fields() -> bool {
        let device = block_on(open_h264_decode_device()).expect("open the decode device");
        let decodes_fields = device.caps().h264_interleaved_fields;
        if !decodes_fields {
            eprintln!("skipping: the Vulkan driver decodes no H.264 field pictures");
        }
        decodes_fields
    }

    #[test]
    fn vulkan_decodes_fields_into_whole_frames() {
        on_a_vulkan_gpu(|| {
            if decodes_fields() {
                fields_decode_into_whole_frames(VulkanVideoDec::new);
            }
        });
    }

    #[test]
    fn vulkan_decodes_both_fields_in_one_buffer() {
        on_a_vulkan_gpu(|| {
            if decodes_fields() {
                both_fields_in_one_buffer_decode_the_same(VulkanVideoDec::new());
            }
        });
    }

    #[test]
    fn vulkan_does_not_show_a_field_without_its_other_field() {
        on_a_vulkan_gpu(|| {
            if decodes_fields() {
                a_field_without_its_other_field_is_not_shown(VulkanVideoDec::new());
            }
        });
    }

    #[test]
    fn a_seek_counts_two_fields_as_one_frame() {
        const TARGET: usize = 5;
        on_a_vulkan_gpu(|| {
            if !decodes_fields() {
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
