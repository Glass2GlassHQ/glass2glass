// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "windows", feature = "d3d12-decode"),
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/decode_passes.rs"]
mod decode_passes;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;
#[path = "common/timed_pictures.rs"]
mod timed_pictures;

use decode_passes::decode;
use g2g_core::{AsyncElement, VideoCodec};
use parsed_access_units::parsed_access_units;
use timed_pictures::times;

const B_FRAME_H264: &[u8] = include_bytes!("fixtures/h264_64x48_bframes.h264");

async fn assert_a_jump_back_mixes_no_pictures<D: AsyncElement>(
    decoder: fn() -> D,
    codec: VideoCodec,
    stream: &[u8],
) {
    let units = parsed_access_units(codec, stream).await;
    let whole = decode(decoder(), codec, &[&units]).await;
    assert_eq!(whole.len(), units.len());
    for units_before_jump in 1..=units.len() {
        let before_jump = &units[..units_before_jump];
        let first_pass = decode(decoder(), codec, &[before_jump]).await;
        let pictures = decode(decoder(), codec, &[before_jump, &units]).await;
        assert_eq!(
            times(&pictures),
            [times(&first_pass), times(&whole)].concat(),
            "{codec:?}: {units_before_jump} units before the jump"
        );
        let (before, replayed) = pictures.split_at(first_pass.len());
        assert!(
            before == first_pass && replayed == whole,
            "{codec:?}: a timestamp is on another picture, {units_before_jump} units before the jump"
        );
    }
}

#[cfg(all(target_os = "linux", feature = "openh264"))]
#[tokio::test]
async fn openh264dec_keeps_the_passes_apart() {
    let decoder = g2g_plugins::openh264dec::OpenH264Dec::new;
    assert_a_jump_back_mixes_no_pictures(decoder, VideoCodec::H264, B_FRAME_H264).await;
}

// concurrent device creation crashes some drivers
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
static GPU_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[tokio::test]
async fn d3d12_decoders_keep_the_passes_apart() {
    use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12H264Dec, D3D12H265Dec};
    const B_FRAME_H265: &[u8] = include_bytes!("fixtures/h265_640x480_bframes.h265");
    let _gpu = GPU_LOCK.lock().await;
    let support = D3D12DecodeSupport::get();
    match &support.h264 {
        Ok(()) => {
            let decoder = D3D12H264Dec::new;
            assert_a_jump_back_mixes_no_pictures(decoder, VideoCodec::H264, B_FRAME_H264).await;
        }
        Err(error) => eprintln!("skipping: no D3D12 H.264 decode device ({error:?})"),
    }
    match &support.h265 {
        Ok(()) => {
            let decoder = D3D12H265Dec::new;
            assert_a_jump_back_mixes_no_pictures(decoder, VideoCodec::H265, B_FRAME_H265).await;
        }
        Err(error) => eprintln!("skipping: no D3D12 H.265 decode device ({error:?})"),
    }
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[tokio::test]
async fn d3d12h265dec_keeps_a_jump_back_to_an_open_gop_apart() {
    use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12H265Dec};
    // a CRA picture, whose picture order count continues the one before it
    const CRA_UNIT: usize = 10;
    let _gpu = GPU_LOCK.lock().await;
    if let Err(error) = &D3D12DecodeSupport::get().h265 {
        eprintln!("skipping: no D3D12 H.265 decode device ({error:?})");
        return;
    }
    let stream = include_bytes!("fixtures/h265_640x480_opengop.hevc");
    let units = parsed_access_units(VideoCodec::H265, stream).await;
    let replayed = &units[CRA_UNIT..];
    let mut expected = decode(D3D12H265Dec::new(), VideoCodec::H265, &[&units]).await;
    expected.extend(decode(D3D12H265Dec::new(), VideoCodec::H265, &[replayed]).await);
    let pictures = decode(D3D12H265Dec::new(), VideoCodec::H265, &[&units, replayed]).await;
    assert_eq!(times(&pictures), times(&expected));
    assert!(pictures == expected, "a timestamp is on another picture");
}
