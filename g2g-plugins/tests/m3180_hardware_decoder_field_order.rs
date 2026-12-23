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
#[cfg(feature = "nvdec")]
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;
#[path = "common/vulkan_element.rs"]
mod vulkan_element;

use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::block_on;
use g2g_core::{AsyncElement, Caps, Interlace, PipelinePacket, VideoCodec};
use g2g_plugins::vulkanvideo::{
    extract_h265_parameter_sets, open_h265_decode_device, VulkanVideoPlayer,
};
use vulkan_element::{access_unit, configured_decoder, on_a_gpu_that_decodes};

const FIELD_PICTURES: &[u8] = include_bytes!("fixtures/h264_96x64_field_pictures.h264");
const FIELD_PICTURE: (u32, u32) = (96, 64);
// ffprobe's interlaced_frame and top_field_first of each picture in display order, with the
// last field order kept through the progressive one
const FIELD_ORDERS: [Interlace; 8] = [
    Interlace::Interleaved,
    Interlace::Interleaved,
    Interlace::Interleaved,
    Interlace::Interleaved,
    Interlace::Interleaved,
    Interlace::InterleavedBottomFieldFirst,
    Interlace::Interleaved,
    Interlace::Interleaved,
];
// tools/h264-mbaff-fixture.sh
const MBAFF: &[u8] = include_bytes!("fixtures/h264_96x64_mbaff_bottom_first.h264");
const PROGRESSIVE: &[u8] = include_bytes!("fixtures/h264_640x480.h264");
const PROGRESSIVE_PICTURE: (u32, u32) = (640, 480);
const TEN_BIT: &[u8] = include_bytes!("fixtures/h265_640x480_main10.hevc");

#[cfg(feature = "nvdec")]
const AV1: &[u8] = include_bytes!("fixtures/av1_640x480.obu");

// the interlacing the caps ahead of each picture have
fn field_orders<E: AsyncElement>(mut decoder: E, units: Vec<Vec<u8>>) -> Vec<Interlace> {
    let mut sink = collect_sink::CollectSink::default();
    for (index, unit) in units.into_iter().enumerate() {
        block_on(decoder.process(access_unit(unit, index), &mut sink)).expect("decode");
    }
    block_on(decoder.process(PipelinePacket::Eos, &mut sink)).expect("eos");
    let mut current = None;
    let mut orders = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::RawVideo { interlace, .. }) => {
                current = Some(*interlace);
            }
            PipelinePacket::DataFrame(_) => orders.push(current.expect("caps before a picture")),
            _ => {}
        }
    }
    orders
}

fn assert_field_orders<E: AsyncElement>(decoder: impl Fn((u32, u32)) -> E) {
    assert_eq!(
        field_orders(decoder(FIELD_PICTURE), annexb::access_units(FIELD_PICTURES)),
        FIELD_ORDERS
    );
    let bottom_first = field_orders(decoder(FIELD_PICTURE), annexb::access_units(MBAFF));
    assert_eq!(bottom_first, [Interlace::InterleavedBottomFieldFirst; 4]);
    assert_progressive(
        decoder(PROGRESSIVE_PICTURE),
        annexb::access_units(PROGRESSIVE),
    );
}

fn assert_progressive<E: AsyncElement>(decoder: E, units: Vec<Vec<u8>>) {
    let progressive = field_orders(decoder, units);
    assert!(!progressive.is_empty());
    assert!(progressive.iter().all(|&order| order == Interlace::Any));
}

#[test]
fn vulkanvideodec_puts_the_field_order_in_its_caps() {
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
            assert_field_orders(|picture| configured_decoder(VideoCodec::H264, picture, domain));
        }
    });
}

#[cfg(any(
    feature = "nvdec",
    all(
        target_os = "windows",
        any(feature = "d3d12-decode", feature = "mf-decode")
    )
))]
fn configured<E: AsyncElement>(mut decoder: E, codec: VideoCodec, picture: (u32, u32)) -> E {
    decoder
        .configure_pipeline(&vulkan_element::compressed_caps(codec, picture))
        .expect("configure opens the decode device");
    decoder
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[test]
fn d3d12h264dec_puts_the_field_order_in_its_caps() {
    use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12H264Dec};
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        if let Err(error) = &D3D12DecodeSupport::get().h264 {
            eprintln!("skipping: {error:?}");
            return;
        }
        assert_field_orders(|picture| configured(D3D12H264Dec::new(), VideoCodec::H264, picture));
    });
}

#[cfg(all(target_os = "windows", feature = "mf-decode"))]
#[test]
fn mfh264dec_puts_the_field_order_in_its_caps() {
    use g2g_plugins::mfdecode::MfDecode;
    assert_field_orders(|picture| configured(MfDecode::new(), VideoCodec::H264, picture));
}

#[cfg(feature = "nvdec")]
#[test]
fn nvdec_puts_the_field_order_in_its_caps() {
    use g2g_plugins::nvdec::NvDec;
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        let caps = vulkan_element::compressed_caps(VideoCodec::H264, FIELD_PICTURE);
        if let Err(error) = NvDec::new().configure_pipeline(&caps) {
            eprintln!("skipping: {error:?}");
            return;
        }
        assert_field_orders(|picture| configured(NvDec::new(), VideoCodec::H264, picture));
        assert_progressive(
            configured(NvDec::new(), VideoCodec::H265, PROGRESSIVE_PICTURE),
            annexb::access_units_h265(TEN_BIT),
        );
        assert_progressive(
            configured(NvDec::new(), VideoCodec::Av1, PROGRESSIVE_PICTURE),
            block_on(parsed_access_units::parsed_access_unit_bytes(
                VideoCodec::Av1,
                AV1,
            )),
        );
    });
}

#[test]
fn a_ten_bit_player_counts_the_bytes_of_its_textures() {
    on_a_gpu_that_decodes(VideoCodec::H265, || {
        let device = block_on(open_h265_decode_device()).expect("open the decode device");
        let sps = extract_h265_parameter_sets(TEN_BIT)
            .expect("parameter sets")
            .sps;
        assert_eq!(sps.bit_depth_luma_minus8, 2);
        let mut player =
            VulkanVideoPlayer::new(device, TEN_BIT.to_vec(), 30).expect("build player");
        let texture = player.frame_at_index(0).expect("decode the first picture");
        let texel_bytes = texture
            .format()
            .block_copy_size(None)
            .expect("one plane of color");
        let texture_bytes = texture.width() * texture.height() * texel_bytes;
        assert_eq!(player.cache_bytes(), texture_bytes as usize);
    });
}

#[test]
fn deinterlace_auto_weaves_system_frames_and_passes_textures_through() {
    use g2g_plugins::deinterlace::{Deinterlace, DeinterlaceMode};
    on_a_gpu_that_decodes(VideoCodec::H264, || {
        for (domain, expected) in [
            (MemoryDomainKind::System, Interlace::Progressive),
            (MemoryDomainKind::WgpuTexture, Interlace::Interleaved),
        ] {
            let mut decoder = configured_decoder(VideoCodec::H264, FIELD_PICTURE, domain);
            let mut decoded = collect_sink::CollectSink::default();
            for (index, unit) in annexb::access_units(FIELD_PICTURES).into_iter().enumerate() {
                block_on(decoder.process(access_unit(unit, index), &mut decoded)).expect("decode");
            }
            block_on(decoder.process(PipelinePacket::Eos, &mut decoded)).expect("eos");

            let mut deinterlace = Deinterlace::new().with_mode(DeinterlaceMode::Auto);
            let mut sink = collect_sink::CollectSink::default();
            for packet in decoded.packets {
                // the runner configures an element with new input caps and keeps their packet
                if let PipelinePacket::CapsChanged(caps) = &packet {
                    deinterlace.configure_pipeline(caps).expect("raw caps");
                    continue;
                }
                block_on(deinterlace.process(packet, &mut sink)).expect("deinterlace");
            }
            assert_eq!(
                vulkan_element::frames(&sink.packets).len(),
                FIELD_ORDERS.len()
            );
            let first_caps = sink.packets.iter().find_map(|packet| match packet {
                PipelinePacket::CapsChanged(Caps::RawVideo { interlace, .. }) => Some(*interlace),
                _ => None,
            });
            assert_eq!(first_caps, Some(expected), "{domain:?}");
        }
    });
}
