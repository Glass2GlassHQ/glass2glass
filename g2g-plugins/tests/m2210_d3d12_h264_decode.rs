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

#[cfg(feature = "wgpu-sink")]
use decoded_texture::render_matches_upload;
use decoded_texture::{decoded_texture, read_texture};
use g2g_core::memory::MemoryDomainKind;
use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12H264Dec, D3D12VideoError};
use g2g_plugins::gpu::{texture_holds_picture, texture_layout};
use g2g_plugins::hardwaredec::H264;
use hardware_decode::{
    decode, h264_caps, system_frames, Fixture, BFRAMES, BOTTOM_PADDED, CROPPED_TOP_LEFT,
};

type D3D12Backend = g2g_plugins::d3d12videodec::D3D12Backend<H264>;

// libtest runs these in parallel and concurrent device creation crashes some drivers
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn skip_reason() -> Option<String> {
    match &D3D12DecodeSupport::get().h264 {
        Ok(()) => None,
        Err(D3D12VideoError::NoD3D12Adapter) => Some("no D3D12 adapter with NV12 textures".into()),
        Err(D3D12VideoError::DecodeUnsupported(missing)) => {
            Some(format!("the adapter has no {missing}"))
        }
        Err(error) => panic!("probe D3D12 H.264 decode: {error:?}"),
    }
}

fn on_a_d3d12_gpu(test: fn()) {
    let _gpu = gpu_lock();
    if let Some(reason) = skip_reason() {
        eprintln!("skipping: {reason}");
        return;
    }
    test();
}

#[test]
fn system_output_is_bit_exact_in_display_order() {
    on_a_d3d12_gpu(hardware_decode::system_output_is_bit_exact_in_display_order::<D3D12Backend>);
}

#[test]
fn latency_counts_the_pictures_the_reorder_holds() {
    on_a_d3d12_gpu(hardware_decode::latency_counts_the_pictures_the_reorder_holds::<D3D12Backend>);
}

#[test]
fn a_flush_resumes_bit_exact_from_the_next_keyframe() {
    on_a_d3d12_gpu(
        hardware_decode::a_flush_resumes_bit_exact_from_the_next_keyframe::<D3D12Backend>,
    );
}

#[test]
fn high_bit_depth_stream_is_refused() {
    on_a_d3d12_gpu(hardware_decode::high_bit_depth_stream_is_refused::<D3D12Backend>);
}

#[test]
fn a_damaged_access_unit_drops_pictures_to_the_next_keyframe_and_asks_for_one() {
    on_a_d3d12_gpu(
        hardware_decode::a_damaged_access_unit_drops_pictures_to_the_next_keyframe_and_asks_for_one::<
            D3D12Backend,
        >,
    );
}

#[test]
fn a_flush_resumes_bit_exact_from_a_recovery_point_i_picture() {
    on_a_d3d12_gpu(
        hardware_decode::a_flush_resumes_bit_exact_from_a_recovery_point_i_picture::<D3D12Backend>,
    );
}

fn texture_sizes_matching_system_output(fixture: &Fixture) -> Vec<(u32, u32)> {
    let expected = system_frames::<D3D12Backend>(fixture);
    let (_decoder, collect, decoded) =
        decode::<D3D12Backend>(fixture, MemoryDomainKind::WgpuTexture);
    decoded.expect("decode stream");
    let frames = collect.into_frames();
    assert_eq!(frames.len(), expected.len());
    let (width, height) = fixture.picture;
    let mut sizes = Vec::new();
    for (index, (frame, expected)) in frames.iter().zip(&expected).enumerate() {
        let keep = decoded_texture(frame);
        let texture = keep.texture();
        let layout = texture_layout(texture).expect("an NV12 layout");
        assert!(texture_holds_picture(texture, layout, width, height));
        let bytes = read_texture(keep, fixture.picture);
        assert!(
            &bytes == expected,
            "{} frame {index}: texture differs from the system output",
            fixture.name
        );
        sizes.push((texture.width(), texture.height()));
    }
    sizes
}

#[test]
fn texture_output_shares_the_padded_texture_without_a_copy() {
    let _gpu = gpu_lock();
    if let Some(reason) = skip_reason() {
        eprintln!("skipping: {reason}");
        return;
    }
    let (_, height) = BOTTOM_PADDED.picture;
    for (index, (_, texture_height)) in texture_sizes_matching_system_output(&BOTTOM_PADDED)
        .into_iter()
        .enumerate()
    {
        assert!(
            texture_height > height,
            "frame {index}: the texture is the padded decode target"
        );
    }
}

#[test]
fn texture_output_copies_a_picture_cropped_from_the_top_left() {
    let _gpu = gpu_lock();
    if let Some(reason) = skip_reason() {
        eprintln!("skipping: {reason}");
        return;
    }
    let (width, height) = CROPPED_TOP_LEFT.picture;
    for size in texture_sizes_matching_system_output(&CROPPED_TOP_LEFT) {
        assert_eq!(
            size,
            (width.next_multiple_of(2), height.next_multiple_of(2))
        );
    }
}

#[cfg(feature = "wgpu-sink")]
#[test]
fn wgpusink_renders_the_decoded_textures_on_the_decode_device() {
    let _gpu = gpu_lock();
    if let Some(reason) = skip_reason() {
        eprintln!("skipping: {reason}");
        return;
    }
    for fixture in [BOTTOM_PADDED, CROPPED_TOP_LEFT] {
        render_matches_upload::<H264>(&fixture);
    }
}

#[test]
fn decodebin_offers_it_for_h264_on_a_d3d12_gpu() {
    let _gpu = gpu_lock();
    if let Some(reason) = skip_reason() {
        eprintln!("skipping: {reason}");
        return;
    }
    assert!(D3D12H264Dec::accepts_input(&h264_caps(BFRAMES.picture)));
}

#[test]
fn decode_order_timestamps_leave_in_rising_order() {
    on_a_d3d12_gpu(hardware_decode::decode_order_timestamps_leave_in_rising_order::<D3D12Backend>);
}
