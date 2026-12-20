// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::Arc;

use g2g_core::{G2gError, OwnedWgpuBuffer};

use super::{ChannelNormalization, CropRow};
use crate::tensor_bytes::{F32_BYTES, RGB_CHANNELS};
use crate::wgpu_transfer::ReadbackStaging;
use crate::wgpupreprocess::TensorPool;

const WORKGROUP: u32 = 8;

const CROP_SHADER: &str = r#"
struct Params {
    tensor_width: u32,
    tensor_height: u32,
    rows: u32,
    picture_width: u32,
    picture_height: u32,
    padding_0: u32,
    padding_1: u32,
    padding_2: u32,
    mean: vec4<f32>,
    standard_deviation: vec4<f32>,
};

struct Region {
    centre: vec2<f32>,
    size: vec2<f32>,
    turn_sin_cos: vec2<f32>,
    content_width: u32,
    padding: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> regions: array<Region>;
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> tensor: array<f32>;

fn texel(column: u32, line: u32) -> vec3<f32> {
    return textureLoad(picture, vec2<u32>(column, line), 0).rgb;
}

// pixel centres sit at half-integer positions, as in the CPU sampler
fn bilinear(point: vec2<f32>) -> vec3<f32> {
    let last = vec2<u32>(params.picture_width - 1u, params.picture_height - 1u);
    let position = clamp(point - vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(last));
    let top_left = vec2<u32>(floor(position));
    let bottom_right = min(top_left + vec2<u32>(1u), last);
    let fraction = position - floor(position);
    let upper = mix(texel(top_left.x, top_left.y), texel(bottom_right.x, top_left.y), fraction.x);
    let lower = mix(texel(top_left.x, bottom_right.y), texel(bottom_right.x, bottom_right.y), fraction.x);
    return mix(upper, lower, fraction.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.tensor_width || id.y >= params.tensor_height || id.z >= params.rows) {
        return;
    }
    let region = regions[id.z];
    let plane = params.tensor_width * params.tensor_height;
    let first = id.z * 3u * plane + id.y * params.tensor_width + id.x;
    var normalized = vec3<f32>(0.0);
    if (id.x < region.content_width) {
        let u = (f32(id.x) + 0.5) / f32(region.content_width);
        let v = (f32(id.y) + 0.5) / f32(params.tensor_height);
        let local = (vec2<f32>(u, v) - vec2<f32>(0.5)) * region.size;
        let turn = region.turn_sin_cos;
        let point = region.centre
            + vec2<f32>(local.x * turn.y - local.y * turn.x, local.x * turn.x + local.y * turn.y);
        normalized = (bilinear(point) - params.mean.xyz) / params.standard_deviation.xyz;
    }
    tensor[first] = normalized.x;
    tensor[first + plane] = normalized.y;
    tensor[first + 2u * plane] = normalized.z;
}
"#;

// both structs follow WGSL's uniform and storage layout rules
const PARAMS_BYTES: usize = 64;
const REGION_BYTES: usize = 32;

fn params_bytes(
    (tensor_width, tensor_height): (usize, usize),
    rows: usize,
    (picture_width, picture_height): (u32, u32),
    normalization: &ChannelNormalization,
) -> [u8; PARAMS_BYTES] {
    let mut bytes = [0u8; PARAMS_BYTES];
    let words = [
        tensor_width as u32,
        tensor_height as u32,
        rows as u32,
        picture_width,
        picture_height,
    ];
    for (slot, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *slot = word.to_le_bytes();
    }
    let channels = normalization
        .mean
        .iter()
        .chain([&0.0])
        .chain(&normalization.standard_deviation)
        .chain([&1.0]);
    for (slot, value) in bytes[32..].as_chunks_mut::<4>().0.iter_mut().zip(channels) {
        *slot = value.to_le_bytes();
    }
    bytes
}

fn region_bytes(rows: &[CropRow]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows.len() * REGION_BYTES);
    for row in rows {
        let region = &row.region;
        let (sin, cos) = region.angle_sin_cos();
        for value in [
            region.centre_x,
            region.centre_y,
            region.width,
            region.height,
            sin,
            cos,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&(row.content_width as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
    }
    bytes
}

#[derive(Debug)]
pub(super) struct WgpuCrop {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    regions: wgpu::Buffer,
    pool: TensorPool,
    staging: Arc<ReadbackStaging>,
}

impl WgpuCrop {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("videotensorpreproc-crop"),
            source: wgpu::ShaderSource::Wgsl(CROP_SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("videotensorpreproc-crop"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("videotensorpreproc-params"),
            size: PARAMS_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        WgpuCrop {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            params,
            regions: region_buffer(device, 1),
            pool: TensorPool::default(),
            staging: Arc::default(),
        }
    }

    pub(super) fn crop(
        &mut self,
        picture: &wgpu::Texture,
        rows: &[CropRow],
        tensor_size: (usize, usize),
        normalization: &ChannelNormalization,
    ) -> Result<OwnedWgpuBuffer, G2gError> {
        let (tensor_width, tensor_height) = tensor_size;
        if rows.len() > self.device.limits().max_compute_workgroups_per_dimension as usize {
            return Err(G2gError::CapsMismatch);
        }
        let tensor_bytes = rows.len() * RGB_CHANNELS * tensor_width * tensor_height * F32_BYTES;
        let tensor = self
            .pool
            .acquire(&self.device, &self.queue, &self.staging, tensor_bytes)?;
        let regions = region_bytes(rows);
        if self.regions.size() < regions.len() as u64 {
            self.regions = region_buffer(&self.device, rows.len());
        }
        self.queue.write_buffer(&self.regions, 0, &regions);
        self.queue.write_buffer(
            &self.params,
            0,
            &params_bytes(
                tensor_size,
                rows.len(),
                (picture.width(), picture.height()),
                normalization,
            ),
        );
        let view = picture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("videotensorpreproc-crop"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.regions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tensor.buffer().as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                (tensor_width as u32).div_ceil(WORKGROUP),
                (tensor_height as u32).div_ceil(WORKGROUP),
                rows.len() as u32,
            );
        }
        self.queue.submit([encoder.finish()]);
        Ok(OwnedWgpuBuffer::new(tensor_bytes, tensor))
    }
}

fn region_buffer(device: &wgpu::Device, rows: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("videotensorpreproc-regions"),
        size: (rows * REGION_BYTES) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
