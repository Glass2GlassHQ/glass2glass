// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // no one test file uses every helper here

use g2g_core::frame::Frame;
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
use g2g_core::memory::MemoryDomainKind;
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
use g2g_core::runtime::block_on;
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
use g2g_core::{AsyncElement, PipelinePacket};
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
use g2g_plugins::d3d12videodec::{D3D12Backend, D3D12Codec};
use g2g_plugins::gpu::{read_texture_plane, whole_texture, WgpuNv12Texture};
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
use g2g_plugins::wgpusink::WgpuSink;

#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
use crate::hardware_decode::{decode, Collect, Fixture, EIGHT_BIT};

pub(crate) fn decoded_texture(frame: &Frame) -> &WgpuNv12Texture {
    let g2g_core::MemoryDomain::WgpuTexture(owned) = &frame.domain else {
        panic!("expected a WgpuTexture frame, got {:?}", frame.domain);
    };
    owned
        .keep_alive()
        .as_any()
        .downcast_ref()
        .expect("the keep-alive is a WgpuNv12Texture")
}

// tight NV12 or P010 of the picture at the texture's top left
pub(crate) fn read_texture(decoded: &WgpuNv12Texture, (width, height): (u32, u32)) -> Vec<u8> {
    let bytes_per_sample = if decoded.texture().format() == wgpu::TextureFormat::P010 {
        2
    } else {
        1
    };
    let read = |aspect, region, bytes_per_texel| {
        read_texture_plane(
            decoded.device(),
            decoded.queue(),
            decoded.texture(),
            aspect,
            region,
            bytes_per_texel,
        )
        .expect("read plane")
    };
    let mut bytes = read(
        wgpu::TextureAspect::Plane0,
        whole_texture(width, height),
        bytes_per_sample,
    );
    bytes.extend(read(
        wgpu::TextureAspect::Plane1,
        whole_texture(width.div_ceil(2), height.div_ceil(2)),
        2 * bytes_per_sample,
    ));
    bytes
}

// the render target quantizes the shader's float result differently per NV12 layout
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
const MAX_CHANNEL_DELTA: i32 = 1;
// wgpusink divides a P010 plane's samples by 65535 and an uploaded P010 frame's words by 65280
#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
const MAX_TEN_BIT_CHANNEL_DELTA: i32 = 3;

#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
fn render(sink: &mut WgpuSink, frame: Frame) -> Vec<u8> {
    block_on(sink.process(PipelinePacket::DataFrame(frame), &mut Collect::default()))
        .expect("present");
    sink.read_target().expect("read offscreen target")
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode", feature = "wgpu-sink"))]
pub(crate) fn render_matches_upload<C: D3D12Codec>(fixture: &Fixture) {
    let (_, system, decoded) = decode::<D3D12Backend<C>>(fixture, MemoryDomainKind::System);
    decoded.expect("decode to system memory");
    let (decoder, textures, decoded) =
        decode::<D3D12Backend<C>>(fixture, MemoryDomainKind::WgpuTexture);
    decoded.expect("decode to textures");
    let context = decoder.gpu_context().expect("device open").clone();
    let (width, height) = fixture.picture;
    let caps = textures.caps_changes()[0].clone();
    let mut sink = WgpuSink::offscreen(context, width, height);
    sink.configure_pipeline(&caps)
        .expect("the sink takes the decoder's caps");
    let system_frames = system.into_frames();
    let texture_frames = textures.into_frames();
    assert_eq!(system_frames.len(), texture_frames.len());
    let allowed_delta = if fixture.bit_depth > EIGHT_BIT {
        MAX_TEN_BIT_CHANNEL_DELTA
    } else {
        MAX_CHANNEL_DELTA
    };
    for (index, (system_frame, texture_frame)) in
        system_frames.into_iter().zip(texture_frames).enumerate()
    {
        let uploaded = render(&mut sink, system_frame);
        let shared = render(&mut sink, texture_frame);
        let delta = uploaded
            .iter()
            .zip(&shared)
            .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
            .max()
            .expect("a rendered picture");
        assert!(
            delta <= allowed_delta,
            "{} frame {index}: the texture render differs from the upload render by {delta}",
            fixture.name
        );
    }
}
