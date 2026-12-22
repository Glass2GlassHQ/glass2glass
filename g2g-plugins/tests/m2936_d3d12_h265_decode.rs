// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "d3d12-decode"))]

#[path = "common/annexb.rs"]
mod annexb;
mod decode_ref;
#[path = "common/decoded_texture.rs"]
mod decoded_texture;
#[path = "common/hardware_decode.rs"]
mod hardware_decode;

use decoded_texture::{decoded_texture, read_texture};
use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::block_on;
use g2g_core::{AsyncElement, PipelinePacket, VideoCodec};
use g2g_plugins::d3d12videodec::{D3D12Backend, D3D12DecodeSupport, D3D12H265Dec, D3D12VideoError};
use g2g_plugins::hardwaredec::H265;
use hardware_decode::{
    assert_system_output_matches_reference, compressed_caps, decode, system_frame, system_frames,
    Collect, Fixture, EIGHT_BIT, TEN_BIT,
};

const BFRAMES: Fixture = Fixture {
    name: "h265_640x480_bframes.h265",
    stream: include_bytes!("fixtures/h265_640x480_bframes.h265"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};
// RASL leading pictures reference the GOP before their CRA
const OPEN_GOP: Fixture = Fixture {
    name: "h265_640x480_opengop.hevc",
    stream: include_bytes!("fixtures/h265_640x480_opengop.hevc"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};
const BOTTOM_PADDED: Fixture = Fixture {
    name: "h265_320x180.hevc",
    stream: include_bytes!("fixtures/h265_320x180.hevc"),
    picture: (320, 180),
    bit_depth: EIGHT_BIT,
};
// three slices, wavefront rows, scaling lists, weighted bi-prediction and B-frames
const SLICES: Fixture = Fixture {
    name: "h265_320x180_slices.hevc",
    stream: include_bytes!("fixtures/h265_320x180_slices.hevc"),
    picture: (320, 180),
    bit_depth: EIGHT_BIT,
};
const TILES: Fixture = Fixture {
    name: "h265_320x192_tiles_2x2.hevc",
    stream: include_bytes!("fixtures/h265_320x192_tiles_2x2.hevc"),
    picture: (320, 192),
    bit_depth: EIGHT_BIT,
};
// long-term references from the SPS table and from the slice headers
const LONG_TERM: Fixture = Fixture {
    name: "LTRPSPS_A_Qualcomm_1.bit",
    stream: include_bytes!("fixtures/LTRPSPS_A_Qualcomm_1.bit"),
    picture: (416, 240),
    bit_depth: EIGHT_BIT,
};
const MAIN10: Fixture = Fixture {
    name: "h265_640x480_main10.hevc",
    stream: include_bytes!("fixtures/h265_640x480_main10.hevc"),
    picture: (640, 480),
    bit_depth: TEN_BIT,
};
const MAIN10_CROPPED: Fixture = Fixture {
    name: "h265_304x180_main10_crop.hevc",
    stream: include_bytes!("fixtures/h265_304x180_main10_crop.hevc"),
    picture: (304, 180),
    bit_depth: TEN_BIT,
};
const FIXTURES: [Fixture; 8] = [
    BFRAMES,
    OPEN_GOP,
    BOTTOM_PADDED,
    SLICES,
    TILES,
    LONG_TERM,
    MAIN10,
    MAIN10_CROPPED,
];

// libtest runs these in parallel and concurrent device creation crashes some drivers
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn on_a_d3d12_gpu(test: impl FnOnce()) {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match &D3D12DecodeSupport::get().h265 {
        Ok(()) => test(),
        Err(D3D12VideoError::NoD3D12Adapter) => {
            eprintln!("skipping: no D3D12 adapter with NV12 textures");
        }
        Err(D3D12VideoError::DecodeUnsupported(missing)) => {
            eprintln!("skipping: the adapter has no {missing}");
        }
        Err(error) => panic!("probe D3D12 H.265 decode: {error:?}"),
    }
}

#[test]
fn system_output_is_bit_exact_in_display_order() {
    on_a_d3d12_gpu(|| {
        for fixture in &FIXTURES {
            assert_system_output_matches_reference::<D3D12Backend<H265>>(fixture);
        }
    });
}

#[test]
fn a_seek_to_a_cra_drops_its_leading_pictures_and_resumes_bit_exact() {
    on_a_d3d12_gpu(|| {
        const RASL_N: u8 = 8;
        const RASL_R: u8 = 9;
        const CRA: u8 = 21;
        let nal_type = |access_unit: &[u8]| {
            annexb::nal_payloads(access_unit)
                .into_iter()
                .map(|nal| (nal[0] >> 1) & 0x3f)
                .find(|&unit_type| unit_type < 32)
        };
        let access_units = annexb::access_units_h265(OPEN_GOP.stream);
        let cra = access_units
            .iter()
            .position(|unit| nal_type(unit) == Some(CRA))
            .expect("the fixture has a CRA");
        let skipped = access_units[cra + 1..]
            .iter()
            .take_while(|unit| nal_type(unit) != Some(CRA))
            .filter(|unit| matches!(nal_type(unit), Some(RASL_N | RASL_R)))
            .count();
        assert!(skipped > 0, "the CRA has leading pictures");
        let clean = system_frames::<D3D12Backend<H265>>(&OPEN_GOP);

        let (mut decoder, mut collect, decoded) =
            decode::<D3D12Backend<H265>>(&OPEN_GOP, MemoryDomainKind::System);
        decoded.expect("decode stream");
        block_on(decoder.process(PipelinePacket::Flush, &mut collect)).expect("flush");
        let mut resumed = Collect::default();
        for access_unit in &access_units[cra..] {
            block_on(decoder.process(
                PipelinePacket::DataFrame(system_frame(access_unit)),
                &mut resumed,
            ))
            .expect("decode after the seek");
        }
        block_on(decoder.process(PipelinePacket::Eos, &mut resumed)).expect("eos");
        let resumed = resumed.into_frames();
        assert_eq!(resumed.len(), access_units.len() - cra - skipped);
        for (index, (frame, expected)) in resumed
            .iter()
            .zip(&clean[clean.len() - resumed.len()..])
            .enumerate()
        {
            let bytes = frame.domain.as_system_slice().expect("system frame");
            assert!(bytes == expected, "frame {index} after the seek differs");
        }
    });
}

#[test]
fn a_ten_bit_picture_reaches_wgpu_in_its_decode_texture() {
    on_a_d3d12_gpu(|| {
        let expected = system_frames::<D3D12Backend<H265>>(&MAIN10);
        let (_decoder, collect, decoded) =
            decode::<D3D12Backend<H265>>(&MAIN10, MemoryDomainKind::WgpuTexture);
        decoded.expect("decode stream");
        let frames = collect.into_frames();
        assert_eq!(frames.len(), expected.len());
        for (index, (frame, expected)) in frames.iter().zip(&expected).enumerate() {
            let texture = decoded_texture(frame);
            assert_eq!(texture.texture().format(), wgpu::TextureFormat::P010);
            assert!(
                &read_texture(texture, MAIN10.picture) == expected,
                "frame {index}: the texture differs from the system output"
            );
        }
    });
}

#[cfg(feature = "wgpu-sink")]
#[test]
fn wgpusink_renders_the_decoded_textures_on_the_decode_device() {
    on_a_d3d12_gpu(|| {
        for fixture in [BOTTOM_PADDED, MAIN10_CROPPED] {
            decoded_texture::render_matches_upload::<H265>(&fixture);
        }
    });
}

#[test]
fn a_flush_resumes_bit_exact_from_the_next_keyframe() {
    on_a_d3d12_gpu(|| {
        let clean = system_frames::<D3D12Backend<H265>>(&BFRAMES);
        let (mut decoder, mut collect, decoded) =
            decode::<D3D12Backend<H265>>(&BFRAMES, MemoryDomainKind::System);
        decoded.expect("decode stream");
        block_on(decoder.process(PipelinePacket::Flush, &mut collect)).expect("flush");
        let mut resumed = Collect::default();
        block_on(decoder.process(
            PipelinePacket::DataFrame(system_frame(BFRAMES.stream)),
            &mut resumed,
        ))
        .expect("decode after the flush");
        block_on(decoder.process(PipelinePacket::Eos, &mut resumed)).expect("eos");
        assert!(resumed.into_system_bytes() == clean);
    });
}

#[test]
fn decodebin_offers_it_for_h265_on_a_d3d12_gpu() {
    on_a_d3d12_gpu(|| {
        assert!(D3D12H265Dec::accepts_input(&compressed_caps(
            VideoCodec::H265,
            BFRAMES.picture
        )));
        assert!(!D3D12H265Dec::accepts_input(&compressed_caps(
            VideoCodec::H264,
            BFRAMES.picture
        )));
    });
}
