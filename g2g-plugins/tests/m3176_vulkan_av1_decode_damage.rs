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
use g2g_core::{PipelinePacket, VideoCodec};
use vulkan_element::{access_unit, configured_decoder, decode_packets, on_a_gpu_that_decodes};

// KEY INTER INTER INTER INTER, twice, then KEY
const STREAM: &[u8] = include_bytes!("fixtures/av1_640x480_tiles2x2.obu");
const PICTURE: (u32, u32) = (640, 480);
const PICTURES_PER_KEYFRAME: usize = 5;
// tools/av1-error-resilient-fixture.sh: KEY INTER INTER, and no frame names a primary reference
const ERROR_RESILIENT: &[u8] = include_bytes!("fixtures/av1_320x192_error_resilient.obu");
const ERROR_RESILIENT_PICTURE: (u32, u32) = (320, 192);

fn temporal_units(stream: &[u8]) -> Vec<Vec<u8>> {
    block_on(parsed_access_units::parsed_access_unit_bytes(
        VideoCodec::Av1,
        stream,
    ))
}

#[test]
fn a_seek_whose_keyframe_is_lost_resumes_at_the_next_one() {
    on_a_gpu_that_decodes(VideoCodec::Av1, || {
        let units = temporal_units(STREAM);
        for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
            let decoder = || configured_decoder(VideoCodec::Av1, PICTURE, domain);
            let packets = |units: &[Vec<u8>], first: usize| -> Vec<PipelinePacket> {
                (first..)
                    .zip(units)
                    .map(|(index, unit)| access_unit(unit.clone(), index))
                    .collect()
            };
            let clean = decode_packets(&mut decoder(), packets(&units, 0)).expect("decode");
            assert_eq!(clean.frames().len(), units.len());

            let mut stream = packets(&units[..PICTURES_PER_KEYFRAME], 0);
            stream.push(PipelinePacket::Flush);
            let lost_keyframe = PICTURES_PER_KEYFRAME;
            stream.extend(packets(&units[lost_keyframe + 1..], lost_keyframe + 1));
            let resumed = decode_packets(&mut decoder(), stream).expect("decode past the gap");

            let clean_pts = clean.pts();
            assert_eq!(
                resumed.pts(),
                [
                    &clean_pts[..PICTURES_PER_KEYFRAME],
                    &clean_pts[lost_keyframe + PICTURES_PER_KEYFRAME..],
                ]
                .concat()
            );
            // the packet after the flush
            assert_eq!(resumed.keyframe_requests, [PICTURES_PER_KEYFRAME + 1]);
            if domain == MemoryDomainKind::System {
                assert!(
                    resumed.system_pictures()[PICTURES_PER_KEYFRAME..]
                        == clean.system_pictures()[lost_keyframe + PICTURES_PER_KEYFRAME..],
                    "the pictures past the gap match a clean decode"
                );
            }
        }
    });
}

#[test]
fn no_inter_frame_is_decoded_from_references_a_seek_dropped() {
    on_a_gpu_that_decodes(VideoCodec::Av1, || {
        let units = temporal_units(ERROR_RESILIENT);
        let mut decoder = configured_decoder(
            VideoCodec::Av1,
            ERROR_RESILIENT_PICTURE,
            MemoryDomainKind::System,
        );
        let stream = [
            access_unit(units[0].clone(), 0),
            PipelinePacket::Flush,
            access_unit(units[1].clone(), 1),
        ];
        let decoded = decode_packets(&mut decoder, stream).expect("decode past the gap");
        assert_eq!(decoded.frames().len(), 1, "only the keyframe");
    });
}
