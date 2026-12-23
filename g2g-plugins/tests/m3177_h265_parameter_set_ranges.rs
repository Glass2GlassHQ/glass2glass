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
use g2g_core::{G2gError, VideoCodec};
use g2g_plugins::vulkanvideo::extract_h265_parameter_sets;

const STREAM: &[u8] = include_bytes!("fixtures/h265_640x480.h265");
const PICTURE: (u32, u32) = (640, 480);
const NAL_TYPE_SPS: u8 = 33;
const NAL_TYPE_PPS: u8 = 34;
// the SPS of the stream with log2_min_luma_coding_block_size_minus3 44, which ffmpeg refuses too
const SPS_WITH_HUGE_CODING_BLOCKS: &[u8] = &[
    0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03,
    0x00, 0x5a, 0xa0, 0x05, 0x02, 0x01, 0xe1, 0x65, 0x92, 0x81, 0x69, 0x24, 0xca, 0xf0, 0x16, 0x80,
    0x80, 0x00, 0x00, 0x03, 0x00, 0x80, 0x00, 0x00, 0x05, 0x04,
];
// the PPS of the stream with 20 tile columns on a picture 10 coding tree blocks wide
const PPS_WITH_TOO_MANY_TILE_COLUMNS: &[u8] = &[0x44, 0x01, 0xc1, 0x72, 0xb4, 0xc2, 0x9e, 0x24];

const OUT_OF_RANGE: [(u8, &[u8]); 2] = [
    (NAL_TYPE_SPS, SPS_WITH_HUGE_CODING_BLOCKS),
    (NAL_TYPE_PPS, PPS_WITH_TOO_MANY_TILE_COLUMNS),
];

fn with_parameter_set(access_unit: &[u8], nal_type: u8, replacement: &[u8]) -> Vec<u8> {
    annexb::nal_payloads(access_unit)
        .into_iter()
        .flat_map(|nal| {
            let replaced = (nal[0] >> 1) & 0x3F == nal_type;
            let nal = if replaced { replacement } else { &nal[..] };
            [&[0x00, 0x00, 0x00, 0x01], nal].concat()
        })
        .collect()
}

#[test]
fn no_session_is_created_from_sets_out_of_range() {
    let keyframe = &annexb::access_units_h265(STREAM)[0];
    assert!(extract_h265_parameter_sets(keyframe).is_some());
    for (nal_type, replacement) in OUT_OF_RANGE {
        let damaged = with_parameter_set(keyframe, nal_type, replacement);
        assert!(
            extract_h265_parameter_sets(&damaged).is_none(),
            "NAL type {nal_type}"
        );
    }
}

fn decode(access_units: Vec<Vec<u8>>) -> Result<vulkan_element::Decoded, G2gError> {
    vulkan_element::decode(
        VideoCodec::H265,
        PICTURE,
        MemoryDomainKind::System,
        access_units,
    )
}

#[test]
fn vulkanvideodec_refuses_sets_out_of_range() {
    vulkan_element::on_a_gpu_that_decodes(VideoCodec::H265, || {
        let access_units = annexb::access_units_h265(STREAM);
        for (nal_type, replacement) in OUT_OF_RANGE {
            let damaged = with_parameter_set(&access_units[0], nal_type, replacement);
            let opening = decode(vec![damaged.clone()]);
            assert_eq!(opening.map(|_| ()), Err(G2gError::CapsMismatch));
            let mid_stream = decode(vec![access_units[0].clone(), damaged]);
            assert_eq!(mid_stream.map(|_| ()), Err(G2gError::CapsMismatch));
        }
        let clean = decode(access_units.clone()).expect("decode");
        assert_eq!(clean.frames().len(), access_units.len());
    });
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[test]
fn d3d12h265dec_refuses_sets_out_of_range() {
    use g2g_core::runtime::block_on;
    use g2g_core::AsyncElement;
    use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12H265Dec};
    use vulkan_element::{access_unit, compressed_caps};

    vulkan_element::on_a_gpu_that_decodes(VideoCodec::H265, || {
        if let Err(error) = &D3D12DecodeSupport::get().h265 {
            eprintln!("skipping: {error:?}");
            return;
        }
        let keyframe = &annexb::access_units_h265(STREAM)[0];
        for (nal_type, replacement) in OUT_OF_RANGE {
            let mut decoder = D3D12H265Dec::new();
            decoder
                .configure_pipeline(&compressed_caps(VideoCodec::H265, PICTURE))
                .expect("configure opens the decode device");
            let damaged = with_parameter_set(keyframe, nal_type, replacement);
            let decoded = block_on(decoder.process(
                access_unit(damaged, 0),
                &mut collect_sink::CollectSink::default(),
            ));
            assert_eq!(decoded, Err(G2gError::CapsMismatch));
        }
    });
}
