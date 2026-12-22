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
use g2g_core::{Caps, Dim, RawVideoFormat};
use g2g_plugins::d3d12videodec::{D3D12Backend, D3D12Codec, D3D12DecodeSupport, D3D12VideoError};
use g2g_plugins::hardwaredec::{Av1, H264, H265};
use hardware_decode::{
    decode_stream, system_frames, Fixture, BFRAMES, BOTTOM_PADDED, CROPPED_TOP_LEFT, EIGHT_BIT,
    TEN_BIT,
};

const H265_BFRAMES: Fixture = Fixture {
    name: "h265_640x480_bframes.h265",
    stream: include_bytes!("fixtures/h265_640x480_bframes.h265"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};
const H265_MAIN10: Fixture = Fixture {
    name: "h265_304x180_main10_crop.hevc",
    stream: include_bytes!("fixtures/h265_304x180_main10_crop.hevc"),
    picture: (304, 180),
    bit_depth: TEN_BIT,
};
const AV1_SHOW_EXISTING: Fixture = Fixture {
    name: "av1_640x480_showexisting.obu",
    stream: include_bytes!("fixtures/av1_640x480_showexisting.obu"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};
const AV1_TEN_BIT: Fixture = Fixture {
    name: "av1_321x181_10bit.obu",
    stream: include_bytes!("fixtures/av1_321x181_10bit.obu"),
    picture: (321, 181),
    bit_depth: TEN_BIT,
};

// libtest runs these in parallel and concurrent device creation crashes some drivers
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// each part starts on a keyframe, so it decodes as it does alone
fn every_part_decodes_as_it_does_alone<C: D3D12Codec>(parts: &[Fixture]) {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match C::support(D3D12DecodeSupport::get()) {
        Ok(()) => {}
        Err(D3D12VideoError::NoD3D12Adapter | D3D12VideoError::DecodeUnsupported(_)) => {
            eprintln!("skipping: no D3D12 GPU decodes this codec");
            return;
        }
        Err(error) => panic!("probe D3D12 decode: {error:?}"),
    }
    let expected: Vec<Vec<Vec<u8>>> = parts.iter().map(system_frames::<D3D12Backend<C>>).collect();
    let joined: Vec<u8> = parts.iter().flat_map(|part| part.stream).copied().collect();
    let expected_caps: Vec<(RawVideoFormat, (u32, u32))> = parts
        .iter()
        .map(|part| {
            let format = if part.bit_depth > EIGHT_BIT {
                RawVideoFormat::P010
            } else {
                RawVideoFormat::Nv12
            };
            (format, part.picture)
        })
        .collect();
    for domain in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
        let (_decoder, collect, decoded) =
            decode_stream::<D3D12Backend<C>>(&joined, parts[0].picture, domain);
        decoded.expect("decode the joined stream");
        let caps: Vec<(RawVideoFormat, (u32, u32))> = collect
            .caps_changes()
            .into_iter()
            .map(|caps| match caps {
                Caps::RawVideo {
                    format,
                    width: Dim::Fixed(width),
                    height: Dim::Fixed(height),
                    ..
                } => (*format, (*width, *height)),
                other => panic!("unexpected caps {other:?}"),
            })
            .collect();
        assert_eq!(caps, expected_caps, "{domain:?}");
        let frames = collect.into_frames();
        let expected: Vec<(&Fixture, &Vec<u8>)> = parts
            .iter()
            .zip(&expected)
            .flat_map(|(part, frames)| frames.iter().map(move |frame| (part, frame)))
            .collect();
        assert_eq!(frames.len(), expected.len(), "{domain:?}");
        for (index, (frame, (part, expected))) in frames.iter().zip(expected).enumerate() {
            let bytes = if domain == MemoryDomainKind::System {
                frame
                    .domain
                    .as_system_slice()
                    .expect("system frame")
                    .to_vec()
            } else {
                read_texture(decoded_texture(frame), part.picture)
            };
            assert!(
                &bytes == expected,
                "{domain:?} frame {index}, of {}, differs",
                part.name
            );
        }
    }
}

#[test]
fn an_h264_stream_changes_size_and_back() {
    every_part_decodes_as_it_does_alone::<H264>(&[
        BFRAMES,
        CROPPED_TOP_LEFT,
        BOTTOM_PADDED,
        BFRAMES,
    ]);
}

#[test]
fn an_h265_stream_changes_size_and_bit_depth_and_back() {
    every_part_decodes_as_it_does_alone::<H265>(&[H265_BFRAMES, H265_MAIN10, H265_BFRAMES]);
}

#[test]
fn an_av1_stream_changes_size_and_bit_depth_and_back() {
    every_part_decodes_as_it_does_alone::<Av1>(&[
        AV1_SHOW_EXISTING,
        AV1_TEN_BIT,
        AV1_SHOW_EXISTING,
    ]);
}
