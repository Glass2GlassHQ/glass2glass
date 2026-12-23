// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "wgpu-sink")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::sync::{Arc, Mutex};

use g2g_core::memory::{MemoryDomain, OwnedWgpuTexture, SystemSlice};
use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Frame, FrameTiming, Interlace, PipelinePacket,
    PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::gpu::{compliant_adapter, primary_instance, GpuContext, WgpuNv12Texture};
use g2g_plugins::wgpusink::WgpuSink;

use collect_sink::CollectSink;

const WIDTH: u32 = 32;
const HEIGHT: u32 = 28;
// both written by tools/p010-rgba-fixture.sh, the second is ffmpeg's conversion of the first
const P010: &[u8] = include_bytes!("fixtures/p010_32x28.raw");
const FFMPEG_RGBA: &[u8] = include_bytes!("fixtures/p010_32x28_rgba.raw");
// the render target and ffmpeg each round to 8 bits
const MAX_CHANNEL_DELTA: u8 = 1;
const P010_FEATURES: wgpu::Features =
    wgpu::Features::TEXTURE_FORMAT_P010.union(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);

// concurrent wgpu instance creation crashes some drivers
static GPU_LOCK: Mutex<()> = Mutex::new(());

async fn p010_context() -> Option<GpuContext> {
    let instance = primary_instance();
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    let adapter = compliant_adapter(&instance, &options).await?;
    if !adapter.features().contains(P010_FEATURES) {
        return None;
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: P010_FEATURES,
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .expect("open a device on the adapter");
    Some(GpuContext::from_wgpu(instance, adapter, device, queue))
}

fn p010_texture(context: &GpuContext) -> MemoryDomain {
    let texture = context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m3072"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::P010,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let bytes_per_row = 2 * WIDTH;
    let (luma, chroma) = P010.split_at((bytes_per_row * HEIGHT) as usize);
    for (aspect, bytes, width, height) in [
        (wgpu::TextureAspect::Plane0, luma, WIDTH, HEIGHT),
        (wgpu::TextureAspect::Plane1, chroma, WIDTH / 2, HEIGHT / 2),
    ] {
        context.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }
    let (device, queue) = (context.device.clone(), context.queue.clone());
    MemoryDomain::WgpuTexture(OwnedWgpuTexture::new(
        WIDTH,
        HEIGHT,
        Arc::new(WgpuNv12Texture::new(device, queue, texture)),
    ))
}

#[test]
fn a_p010_texture_and_an_uploaded_p010_frame_render_as_ffmpeg_converts_them() {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(context) = block_on(p010_context()) else {
        eprintln!("skipping: no wgpu adapter has P010 textures");
        return;
    };
    let mut sink = WgpuSink::offscreen(context.clone(), WIDTH, HEIGHT);
    sink.configure_pipeline(&Caps::RawVideo {
        format: RawVideoFormat::P010,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: Colorimetry::BT709,
        pixel_aspect: PixelAspect::Any,
    })
    .expect("the sink takes P010");
    let uploaded = MemoryDomain::System(SystemSlice::from_boxed(P010.into()));
    for (source, domain) in [("texture", p010_texture(&context)), ("upload", uploaded)] {
        let frame = Frame::new(domain, FrameTiming::default(), 0);
        block_on(sink.process(
            PipelinePacket::DataFrame(frame),
            &mut CollectSink::default(),
        ))
        .expect("render");
        let rendered = sink.read_target().expect("read the offscreen target");
        assert_eq!(rendered.len(), FFMPEG_RGBA.len());
        let largest_delta = rendered
            .iter()
            .zip(FFMPEG_RGBA)
            .map(|(rendered, converted)| rendered.abs_diff(*converted))
            .max()
            .expect("a rendered picture");
        assert!(
            largest_delta <= MAX_CHANNEL_DELTA,
            "{source}: {largest_delta} of 255 from ffmpeg"
        );
    }
}
