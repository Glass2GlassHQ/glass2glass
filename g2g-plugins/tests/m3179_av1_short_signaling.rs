// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "vulkan-video"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;
#[path = "common/vulkan_element.rs"]
mod vulkan_element;

use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::block_on;
use g2g_core::VideoCodec;

// tools/av1-short-signaling-fixture.py: the frames of `LISTED`, 13 of them with
// frame_refs_short_signaling, and ffmpeg decodes both streams to the same pictures
const SHORT_SIGNALING: &[u8] = include_bytes!("fixtures/av1_320x180_short_signaling.obu");
const LISTED: &[u8] = include_bytes!("fixtures/av1_320x180_decoder_model.obu");
const PICTURE: (u32, u32) = (320, 180);

fn temporal_units(stream: &[u8]) -> Vec<Vec<u8>> {
    block_on(parsed_access_units::parsed_access_unit_bytes(
        VideoCodec::Av1,
        stream,
    ))
}

#[test]
fn vulkanvideodec_derives_the_references_a_frame_leaves_out() {
    vulkan_element::on_a_gpu_that_decodes(VideoCodec::Av1, || {
        let decode = |stream| {
            vulkan_element::decode(
                VideoCodec::Av1,
                PICTURE,
                MemoryDomainKind::System,
                temporal_units(stream),
            )
            .expect("decode")
        };
        let (derived, listed) = (decode(SHORT_SIGNALING), decode(LISTED));
        assert!(!listed.frames().is_empty());
        assert!(derived.keyframe_requests.is_empty());
        assert!(derived.system_pictures() == listed.system_pictures());
    });
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[test]
fn d3d12av1dec_derives_the_references_a_frame_leaves_out() {
    use g2g_core::AsyncElement;
    use g2g_plugins::d3d12videodec::{D3D12Av1Dec, D3D12DecodeSupport};
    use vulkan_element::{access_unit, compressed_caps, frames};

    vulkan_element::on_a_gpu_that_decodes(VideoCodec::Av1, || {
        if let Err(error) = &D3D12DecodeSupport::get().av1 {
            eprintln!("skipping: {error:?}");
            return;
        }
        let decode = |stream| {
            let mut decoder = D3D12Av1Dec::new();
            decoder
                .configure_pipeline(&compressed_caps(VideoCodec::Av1, PICTURE))
                .expect("configure opens the decode device");
            let mut sink = collect_sink::CollectSink::default();
            for (index, unit) in temporal_units(stream).into_iter().enumerate() {
                block_on(decoder.process(access_unit(unit, index), &mut sink)).expect("decode");
            }
            let pictures: Vec<Vec<u8>> = frames(&sink.packets)
                .iter()
                .map(|frame| {
                    frame
                        .domain
                        .as_system_slice()
                        .expect("system frame")
                        .to_vec()
                })
                .collect();
            pictures
        };
        let listed = decode(LISTED);
        assert!(!listed.is_empty());
        assert!(decode(SHORT_SIGNALING) == listed);
    });
}
