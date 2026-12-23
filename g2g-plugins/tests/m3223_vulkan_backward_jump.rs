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
#[path = "common/recovery_point.rs"]
mod recovery_point;
#[path = "common/timed_pictures.rs"]
mod timed_pictures;
#[path = "common/vulkan_element.rs"]
mod vulkan_element;

use g2g_core::frame::{Frame, PipelinePacket};
use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::block_on;
use g2g_core::{MemoryDomain, VideoCodec};
use g2g_plugins::gpu::{read_rgba_texture, texture_of};
use parsed_access_units::parsed_access_units;
use recovery_point::{RecoveryPointStream, INTRA_REFRESH, OPEN_GOP};
use timed_pictures::{times, Picture};
use vulkan_element::{configured_decoder, decode_packets, on_a_gpu_that_decodes};

struct Stream {
    codec: VideoCodec,
    picture: (u32, u32),
    units: Vec<Frame>,
}

impl Stream {
    fn new(codec: VideoCodec, picture: (u32, u32), bytes: &[u8]) -> Self {
        let units = block_on(parsed_access_units(codec, bytes));
        Self {
            codec,
            picture,
            units,
        }
    }

    fn decode(&self, domain: MemoryDomainKind, passes: &[&[Frame]]) -> Vec<Picture> {
        let mut decoder = configured_decoder(self.codec, self.picture, domain);
        let units = passes.iter().copied().flatten();
        let packets = units.map(|unit| PipelinePacket::DataFrame(unit.share()));
        let decoded = decode_packets(&mut decoder, packets).expect("decode");
        assert_eq!(
            decoded.keyframe_requests, [0usize; 0],
            "a unit failed to decode"
        );
        let context = decoder.gpu_context().expect("configured decoder");
        let pixels = |frame: &Frame| match &frame.domain {
            MemoryDomain::WgpuTexture(owned) => {
                read_rgba_texture(&context, texture_of(owned).expect("wgpu texture"))
            }
            system => system.as_system_slice().expect("system").to_vec(),
        };
        decoded
            .frames()
            .into_iter()
            .map(|frame| Picture {
                pts_ns: frame.timing.pts_ns,
                pixels: pixels(frame),
            })
            .collect()
    }

    fn assert_a_jump_back_mixes_no_pictures(&self, jump_from: usize, jump_to: usize) {
        let (before_jump, replayed) = (&self.units[..jump_from], &self.units[jump_to..]);
        for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
            let mut expected = self.decode(domain, &[before_jump]);
            expected.extend(self.decode(domain, &[replayed]));
            let pictures = self.decode(domain, &[before_jump, replayed]);
            let case = format!("{:?} {domain:?}, unit {jump_from} to {jump_to}", self.codec);
            assert_eq!(times(&pictures), times(&expected), "{case}");
            assert!(
                pictures == expected,
                "{case}: a timestamp is on another picture"
            );
        }
    }

    fn assert_pictures_recover(&self, fixture: &RecoveryPointStream, jump_from: usize) {
        for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
            fixture.assert_pictures_recover(&self.units, jump_from, |passes| {
                self.decode(domain, passes)
            });
        }
    }
}

#[test]
fn a_jump_back_to_a_cra_picture_mixes_no_pictures() {
    const CRA_UNIT: usize = 10;
    on_a_gpu_that_decodes(VideoCodec::H265, || {
        let stream = include_bytes!("fixtures/h265_640x480_opengop.hevc");
        let stream = Stream::new(VideoCodec::H265, (640, 480), stream);
        for jump_from in [CRA_UNIT + 2, CRA_UNIT + 3, stream.units.len()] {
            stream.assert_a_jump_back_mixes_no_pictures(jump_from, CRA_UNIT);
        }
    });
}

#[test]
fn a_jump_back_to_an_idr_or_key_frame_mixes_no_pictures() {
    let streams: [(VideoCodec, (u32, u32), &[u8]); 3] = [
        (
            VideoCodec::H264,
            (640, 480),
            include_bytes!("fixtures/h264_640x480_bframes.h264"),
        ),
        (
            VideoCodec::H265,
            (640, 480),
            include_bytes!("fixtures/h265_640x480_bframes.h265"),
        ),
        (
            VideoCodec::Av1,
            (640, 480),
            include_bytes!("fixtures/av1_640x480_showexisting.obu"),
        ),
    ];
    for (codec, picture, bytes) in streams {
        on_a_gpu_that_decodes(codec, || {
            let stream = Stream::new(codec, picture, bytes);
            for jump_from in [2, stream.units.len()] {
                stream.assert_a_jump_back_mixes_no_pictures(jump_from, 0);
            }
        });
    }
}

#[test]
fn a_jump_back_to_a_recovery_point_mixes_no_pictures() {
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        let stream = Stream::new(VideoCodec::H264, (320, 240), OPEN_GOP.stream);
        for jump_from in [OPEN_GOP.recovery_point_unit + 2, stream.units.len()] {
            stream.assert_pictures_recover(&OPEN_GOP, jump_from);
        }
    });
}

#[test]
fn intra_refresh_repairs_the_pictures_after_a_jump_back() {
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        let stream = Stream::new(VideoCodec::H264, (320, 240), INTRA_REFRESH.stream);
        stream.assert_pictures_recover(&INTRA_REFRESH, stream.units.len());
    });
}
