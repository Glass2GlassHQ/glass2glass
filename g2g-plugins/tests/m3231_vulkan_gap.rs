// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "vulkan-video",
    feature = "wgpu-sink"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;
#[path = "common/vulkan_element.rs"]
mod vulkan_element;

use g2g_core::frame::PipelinePacket;
use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::block_on;
use g2g_core::VideoCodec;
use parsed_access_units::parsed_access_units;
use vulkan_element::{configured_decoder, decode_packets, on_a_gpu_that_decodes};

#[test]
fn a_gap_leaves_behind_the_pictures_ahead_of_it() {
    let codec = VideoCodec::H264;
    on_a_gpu_that_decodes(codec, || {
        let bytes = include_bytes!("fixtures/h264_320x240_opengop.h264");
        let units = block_on(parsed_access_units(codec, bytes));
        let end_ns = units.iter().map(|unit| unit.timing.pts_ns).max();
        let gap = PipelinePacket::Gap {
            pts_ns: end_ns.expect("access units"),
            duration_ns: 1_000_000_000,
        };
        for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
            let mut decoder = configured_decoder(codec, (320, 240), domain);
            let input = units
                .iter()
                .map(|unit| PipelinePacket::DataFrame(unit.share()))
                .chain([gap.share()]);
            let decoded = decode_packets(&mut decoder, input).expect("decode");
            assert_eq!(decoded.frames().len(), units.len(), "{domain:?}");
            let after_the_gap = decoded
                .packets
                .iter()
                .skip_while(|packet| !matches!(packet, PipelinePacket::Gap { .. }))
                .map(|packet| matches!(packet, PipelinePacket::DataFrame(_)));
            assert_eq!(
                after_the_gap.collect::<Vec<_>>(),
                [false, false],
                "{domain:?}"
            );
        }
    });
}
