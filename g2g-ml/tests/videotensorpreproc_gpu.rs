// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! `videotensorpreproc` crops an RGBA picture in a wgpu texture or in HIP memory
//! on the GPU to the values its CPU path cuts from the same picture, and
//! `orttensorinfer` runs on that tensor where it lies. Each test skips without
//! its GPU.
//!
//! ```sh
//! cargo test -p g2g-ml --features analytics,wgpu --test videotensorpreproc_gpu
//! cargo test -p g2g-ml --features analytics,ort-cuda-wgpu --test videotensorpreproc_gpu
//! cargo test -p g2g-ml --features analytics,ort-hip,cuda --test videotensorpreproc_gpu
//! ```

#![cfg(all(feature = "analytics", any(feature = "wgpu", feature = "hip")))]

use g2g_core::element::PushOutcome;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::memory::MemoryDomain;
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, BBox, Caps, Colorimetry, Dim, G2gError, Interlace,
    ObjectDetection, OrientedDetection, OutputSink, PixelAspect, PropValue, Rate, RawVideoFormat,
    TensorMemory, TensorMeta,
};
use g2g_ml::videotensorpreproc::VideoTensorPreproc;

const PICTURE_WIDTH: u32 = 16;
const PICTURE_HEIGHT: u32 = 8;
const TENSOR_WIDTH: u32 = 8;
const TENSOR_HEIGHT: u32 = 4;
const CROPPED_LABEL: u32 = 0;
const ROWS: usize = 2;
// the GPU interpolates normalized texels, the CPU interpolates bytes and then normalizes
const SAMPLING_TOLERANCE: f32 = 1e-5;

#[derive(Default)]
struct FrameSink {
    frames: Vec<Frame>,
}

impl OutputSink for FrameSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.frames.push(frame);
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn rgba_pixels() -> Vec<u8> {
    let mut bytes = Vec::new();
    for y in 0..PICTURE_HEIGHT {
        for x in 0..PICTURE_WIDTH {
            bytes.extend_from_slice(&[(x * 15) as u8, (y * 30) as u8, ((x * y) % 256) as u8, 255]);
        }
    }
    bytes
}

fn analytics() -> AnalyticsMeta {
    let mut analytics = AnalyticsMeta::new();
    analytics.push(AnalyticsNode::OrientedDetection(OrientedDetection {
        cx: 0.4,
        cy: 0.5,
        w: 0.5,
        h: 0.4,
        angle_radians: 0.3,
        label: CROPPED_LABEL,
        confidence: 0.9,
    }));
    analytics.push(AnalyticsNode::Detection(ObjectDetection {
        bbox: BBox {
            x: 0.1,
            y: 0.1,
            w: 0.8,
            h: 0.3,
        },
        label: CROPPED_LABEL + 1,
        confidence: 0.9,
    }));
    analytics.push(AnalyticsNode::Detection(ObjectDetection {
        bbox: BBox {
            x: 0.6,
            y: 0.2,
            w: 0.3,
            h: 0.7,
        },
        label: CROPPED_LABEL,
        confidence: 0.9,
    }));
    analytics
}

fn caps() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(PICTURE_WIDTH),
        height: Dim::Fixed(PICTURE_HEIGHT),
        framerate: Rate::Any,
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn frame(domain: MemoryDomain) -> Frame {
    let mut frame = Frame {
        domain,
        timing: FrameTiming::default(),
        sequence: 0,
        meta: Default::default(),
    };
    frame.meta.attach(analytics());
    frame
}

fn preprocessor() -> VideoTensorPreproc {
    let mut preproc = VideoTensorPreproc::new()
        .with_tensor_size(TENSOR_WIDTH, TENSOR_HEIGHT)
        .with_label(CROPPED_LABEL)
        .with_keep_aspect()
        .with_tensor_name("crops");
    preproc
        .set_property("mean", PropValue::Str("0.4,0.5,0.6".into()))
        .unwrap();
    preproc
        .set_property("std", PropValue::Str("0.2,0.25,0.5".into()))
        .unwrap();
    preproc.configure_pipeline(&caps()).unwrap();
    preproc
}

async fn run(element: &mut impl AsyncElement, frame: Frame) -> Frame {
    let mut sink = FrameSink::default();
    element
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    sink.frames.pop().expect("frame forwarded")
}

fn tensor_memory<'f>(frame: &'f Frame, name: &str) -> (&'f TensorMemory, Vec<usize>) {
    let tensor = frame
        .meta
        .get::<TensorMeta>()
        .and_then(|tensors| tensors.get(name))
        .expect("tensor attached");
    (&tensor.data, tensor.row_nodes.clone())
}

fn values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn system_values(memory: &TensorMemory) -> Vec<f32> {
    let TensorMemory::System(bytes) = memory else {
        panic!("expected a tensor in system memory");
    };
    values(bytes)
}

fn assert_close(gpu: &[f32], cpu: &[f32]) {
    assert_eq!(gpu.len(), cpu.len());
    for (index, (gpu, cpu)) in gpu.iter().zip(cpu).enumerate() {
        assert!(
            (gpu - cpu).abs() <= SAMPLING_TOLERANCE,
            "value {index}: gpu {gpu}, cpu {cpu}"
        );
    }
}

async fn cpu_crops() -> Frame {
    let domain = MemoryDomain::System(g2g_core::memory::SystemSlice::from_boxed(
        rgba_pixels().into_boxed_slice(),
    ));
    run(&mut preprocessor(), frame(domain)).await
}

#[cfg(feature = "ort")]
mod onnx {
    include!("util/onnx_fixture.rs");
}

// a batch of one makes orttensorinfer run each crop at its own offset in the buffer
#[cfg(feature = "ort")]
fn inference(provider: &str) -> g2g_ml::orttensorinfer::OrtTensorInference {
    use g2g_core::{TensorDType, TensorLayout, TensorShape};
    let model = std::env::temp_dir().join("g2g_videotensorpreproc_gpu.onnx");
    std::fs::write(
        &model,
        onnx::identity_model(&[1, 3, u64::from(TENSOR_HEIGHT), u64::from(TENSOR_WIDTH)]),
    )
    .expect("write model");
    let mut element = g2g_ml::orttensorinfer::OrtTensorInference::new()
        .with_input_tensor("crops")
        .with_tensor_name("out");
    element
        .set_property("execution-provider", PropValue::Str(provider.into()))
        .expect("provider");
    element
        .set_property("model", PropValue::Str(model.to_str().unwrap().into()))
        .expect("load model");
    element
        .configure_pipeline(&Caps::Tensor {
            dtype: TensorDType::F32,
            shape: TensorShape::new([1]),
            layout: TensorLayout::Nchw,
        })
        .expect("configure orttensorinfer");
    element
}

#[cfg(feature = "ort")]
async fn inference_matches_the_cpu(gpu_crops: Frame, provider: &str) {
    let cpu = run(&mut inference("cpu"), cpu_crops().await).await;
    let gpu = run(&mut inference(provider), gpu_crops).await;
    let cpu_values = system_values(tensor_memory(&cpu, "out").0);
    let gpu_values = system_values(tensor_memory(&gpu, "out").0);
    let per_row = cpu_values.len() / ROWS;
    assert_eq!(
        cpu_values.len(),
        ROWS * 3 * (TENSOR_WIDTH * TENSOR_HEIGHT) as usize
    );
    assert_ne!(gpu_values[..per_row], gpu_values[per_row..]);
    assert_close(&gpu_values, &cpu_values);
}

fn assert_cpu_rows(gpu: &Frame, cpu: &Frame) -> Vec<f32> {
    let (cpu_memory, cpu_rows) = tensor_memory(cpu, "crops");
    assert_eq!(cpu_rows, vec![0, 2]);
    assert_eq!(tensor_memory(gpu, "crops").1, cpu_rows);
    let cpu_values = system_values(cpu_memory);
    let per_row = cpu_values.len() / ROWS;
    assert_ne!(cpu_values[..per_row], cpu_values[per_row..]);
    cpu_values
}

#[cfg(feature = "wgpu")]
mod wgpu_crops {
    use super::*;
    use std::sync::Arc;

    use g2g_core::memory::OwnedWgpuTexture;
    use g2g_ml::wgpupreprocess::WgpuBufferOwner;
    use g2g_plugins::gpu::WgpuTextureKeepAlive;

    async fn wgpu_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let adapter = g2g_plugins::gpu::new_wgpu_instance(
            wgpu::InstanceDescriptor::new_without_display_handle(),
        )
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .ok()
    }

    fn texture_domain(device: &wgpu::Device, queue: &wgpu::Queue) -> MemoryDomain {
        let size = wgpu::Extent3d {
            width: PICTURE_WIDTH,
            height: PICTURE_HEIGHT,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rgba-picture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            &rgba_pixels(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(PICTURE_WIDTH * 4),
                rows_per_image: Some(PICTURE_HEIGHT),
            },
            size,
        );
        MemoryDomain::WgpuTexture(OwnedWgpuTexture::new(
            PICTURE_WIDTH,
            PICTURE_HEIGHT,
            Arc::new(WgpuTextureKeepAlive::new(
                device.clone(),
                queue.clone(),
                texture,
            )),
        ))
    }

    #[tokio::test]
    async fn gpu_crops_match_the_cpu_crops() {
        let Some((device, queue)) = wgpu_device().await else {
            eprintln!("skipping: no wgpu adapter on this host");
            return;
        };
        let cpu = cpu_crops().await;
        let mut preproc = preprocessor();
        let gpu = run(&mut preproc, frame(texture_domain(&device, &queue))).await;
        // the second frame reuses the pooled tensor buffer of the first
        let gpu = run(&mut preproc, gpu).await;

        assert!(matches!(gpu.domain, MemoryDomain::WgpuTexture(_)));
        let cpu_values = assert_cpu_rows(&gpu, &cpu);
        let TensorMemory::WgpuBuffer(buffer) = tensor_memory(&gpu, "crops").0 else {
            panic!("a texture crops into a wgpu buffer");
        };
        let owner = buffer
            .keep_alive()
            .as_any()
            .downcast_ref::<WgpuBufferOwner>()
            .expect("a pooled tensor buffer");
        let read_back = owner.read_back().unwrap();
        assert_close(&values(&read_back[..buffer.len]), &cpu_values);
    }

    #[cfg(any(
        all(target_os = "linux", feature = "ort-cuda-wgpu"),
        all(target_os = "linux", feature = "ort-hip-wgpu")
    ))]
    async fn wgpu_tensor_matches_the_cpu(provider: &str, gpu_vendor: u32) {
        let Some((device, queue)) = wgpu_device().await else {
            eprintln!("skipping: no wgpu adapter on this host");
            return;
        };
        if device.adapter_info().vendor != gpu_vendor {
            eprintln!("skipping: the wgpu adapter is not a {gpu_vendor:#06x} GPU");
            return;
        }
        let gpu_crops = run(&mut preprocessor(), frame(texture_domain(&device, &queue))).await;
        assert!(matches!(
            tensor_memory(&gpu_crops, "crops").0,
            TensorMemory::WgpuBuffer(_)
        ));
        inference_matches_the_cpu(gpu_crops, provider).await;
    }

    #[cfg(all(target_os = "linux", feature = "ort-cuda-wgpu"))]
    #[tokio::test]
    async fn cuda_reads_the_crops_on_the_gpu() {
        wgpu_tensor_matches_the_cpu("cuda", 0x10de).await;
    }

    #[cfg(all(target_os = "linux", feature = "ort-hip-wgpu"))]
    #[tokio::test]
    async fn migraphx_reads_the_crops_on_the_gpu() {
        wgpu_tensor_matches_the_cpu("migraphx", 0x1002).await;
    }
}

#[cfg(feature = "hip")]
mod hip_crops {
    use super::*;
    use std::sync::Arc;

    use g2g_core::memory::GpuVendor;
    use g2g_plugins::hip::{HipDevice, HipEvent, HipMemory, HipStream};

    fn hip_picture(vendor: GpuVendor) -> Option<(Arc<HipDevice>, MemoryDomain)> {
        let device = match HipDevice::open(vendor, 0) {
            Ok(device) => device,
            Err(error) => {
                eprintln!("skipping: no {vendor:?} HIP device 0: {error:?}");
                return None;
            }
        };
        let pixels = rgba_pixels();
        let stream = HipStream::new(&device).unwrap();
        let memory = HipMemory::allocate(&device, pixels.len()).unwrap();
        stream.upload_blocking(&memory, &pixels).unwrap();
        let ready = HipEvent::new(&device).unwrap();
        stream.record(&ready).unwrap();
        let buffer = memory.into_buffer(ready, pixels.len()).unwrap();
        Some((device, MemoryDomain::Hip(buffer)))
    }

    async fn hip_crops_match_the_cpu_crops(vendor: GpuVendor) {
        let Some((device, picture)) = hip_picture(vendor) else {
            return;
        };
        let cpu = cpu_crops().await;
        let mut preproc = preprocessor();
        let gpu = run(&mut preproc, frame(picture)).await;
        // the second frame reuses the pooled tensor memory of the first
        let gpu = run(&mut preproc, gpu).await;

        assert!(matches!(gpu.domain, MemoryDomain::Hip(_)));
        let cpu_values = assert_cpu_rows(&gpu, &cpu);
        let TensorMemory::Hip(buffer) = tensor_memory(&gpu, "crops").0 else {
            panic!("HIP memory crops into HIP memory");
        };
        let mut read_back = vec![0u8; buffer.len];
        HipStream::new(&device)
            .unwrap()
            .download_blocking(buffer, &mut read_back)
            .unwrap();
        assert_close(&values(&read_back), &cpu_values);
    }

    #[tokio::test]
    async fn nvidia_crops_match_the_cpu_crops() {
        hip_crops_match_the_cpu_crops(GpuVendor::Nvidia).await;
    }

    #[tokio::test]
    async fn amd_crops_match_the_cpu_crops() {
        hip_crops_match_the_cpu_crops(GpuVendor::Amd).await;
    }

    #[cfg(feature = "ort-hip")]
    async fn hip_tensor_matches_the_cpu(vendor: GpuVendor, provider: &str) {
        let Some((_device, picture)) = hip_picture(vendor) else {
            return;
        };
        let gpu_crops = run(&mut preprocessor(), frame(picture)).await;
        assert!(matches!(
            tensor_memory(&gpu_crops, "crops").0,
            TensorMemory::Hip(_)
        ));
        inference_matches_the_cpu(gpu_crops, provider).await;
    }

    #[cfg(all(feature = "ort-hip", feature = "cuda"))]
    #[tokio::test]
    async fn cuda_reads_the_hip_crops() {
        hip_tensor_matches_the_cpu(GpuVendor::Nvidia, "cuda").await;
    }

    #[cfg(all(feature = "ort-hip", feature = "migraphx"))]
    #[tokio::test]
    async fn migraphx_reads_the_hip_crops() {
        hip_tensor_matches_the_cpu(GpuVendor::Amd, "migraphx").await;
    }
}
