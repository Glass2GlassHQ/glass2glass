// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::String;

use wgpu::util::DeviceExt;

use crate::display_aspect::ViewportRectangle;
use crate::gpu::GpuContext;
use crate::videoscale::LanczosTable;
use crate::wgpusink::{dither_noise, fullscreen_pipeline, BlitCompositing, FullscreenPass};

// lanczos lobes overshoot 0..1, so the picture between two passes needs a float texture
pub(crate) const UNSCALED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

fn fragment_lanczos_columns() -> String {
    format!(
        r#"{LANCZOS_SUM}
fn picture_value(index: i32, at: vec2<i32>) -> vec4<f32> {{
    return clamp(textureLoad(picture, vec2<i32>(index, at.y), 0), vec4<f32>(0.0), vec4<f32>(1.0));
}}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {{
    let size = vec2<i32>(textureDimensions(picture));
    let length = i32(table_value(0));
    let at = vec2<i32>(in.uv * vec2<f32>(f32(length), f32(size.y)));
    return lanczos_sum(at.x, size.x - 1, at);
}}
"#
    )
}

fn fragment_lanczos_rows(dither_step: f32) -> String {
    format!(
        r#"{LANCZOS_SUM}
fn picture_value(index: i32, at: vec2<i32>) -> vec4<f32> {{
    return textureLoad(picture, vec2<i32>(at.x, index), 0);
}}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {{
    let size = vec2<i32>(textureDimensions(picture));
    let length = i32(table_value(0));
    let at = vec2<i32>(in.uv * vec2<f32>(f32(size.x), f32(length)));
    let shown = clamp(lanczos_sum(at.y, size.y - 1, at), vec4<f32>(0.0), vec4<f32>(1.0));
    let pixel = in.pos.xy;
{dither_noise}    return vec4<f32>(shown.rgb + (noise - 0.5) * {dither_step:?}, shown.a);
}}
"#,
        dither_noise = dither_noise(),
    )
}

// the table layout is `LanczosTable`'s
const LANCZOS_SUM: &str = r#"
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var table: texture_2d<f32>;

fn table_value(index: i32) -> f32 {
    let row_length = i32(textureDimensions(table).x);
    return textureLoad(table, vec2<i32>(index % row_length, index / row_length), 0).r;
}

fn lanczos_sum(scaled: i32, last: i32, at: vec2<i32>) -> vec4<f32> {
    let taps = i32(table_value(1));
    let entry = 2 + scaled * (taps + 1);
    let first = i32(table_value(entry));
    var sum = vec4<f32>(0.0);
    for (var tap = 0; tap < taps; tap++) {
        sum += table_value(entry + 1 + tap) * picture_value(clamp(first + tap, 0, last), at);
    }
    return sum;
}
"#;

#[derive(Debug)]
pub(crate) struct LanczosPasses {
    columns: wgpu::RenderPipeline,
    rows: wgpu::RenderPipeline,
    sized: Option<SizedPasses>,
}

#[derive(Debug)]
struct SizedPasses {
    source_size: (u32, u32),
    scaled_size: (u32, u32),
    unscaled: wgpu::TextureView,
    // scaled across, at the source's height
    scaled_columns: wgpu::TextureView,
    columns_bind_group: wgpu::BindGroup,
    rows_bind_group: wgpu::BindGroup,
}

fn float_picture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("lanczos-picture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: UNSCALED_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn table_texture(context: &GpuContext, table: &LanczosTable) -> wgpu::TextureView {
    let bytes: alloc::vec::Vec<u8> = table
        .texels
        .iter()
        .flat_map(|texel| texel.to_le_bytes())
        .collect();
    let texture = context.device.create_texture_with_data(
        &context.queue,
        &wgpu::TextureDescriptor {
            label: Some("lanczos-table"),
            size: wgpu::Extent3d {
                width: table.width,
                height: table.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &bytes,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn pass_bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    picture: &wgpu::TextureView,
    table: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lanczos"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(picture),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(table),
            },
        ],
    })
}

impl LanczosPasses {
    pub(crate) fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        dither_step: f32,
    ) -> Self {
        Self {
            columns: fullscreen_pipeline(
                device,
                None,
                &fragment_lanczos_columns(),
                UNSCALED_FORMAT.into(),
            ),
            rows: fullscreen_pipeline(
                device,
                None,
                &fragment_lanczos_rows(dither_step),
                target_format.into(),
            ),
            sized: None,
        }
    }

    // returns the texture the unscaled picture goes into ahead of `encode`
    pub(crate) fn resize(
        &mut self,
        context: &GpuContext,
        source_size: (u32, u32),
        scaled_size: (u32, u32),
    ) -> wgpu::TextureView {
        let current = self
            .sized
            .take()
            .filter(|sized| (sized.source_size, sized.scaled_size) == (source_size, scaled_size));
        let sized = current.unwrap_or_else(|| {
            let device = &context.device;
            let unscaled = float_picture(device, source_size.0, source_size.1);
            let scaled_columns = float_picture(device, scaled_size.0, source_size.1);
            let across = table_texture(context, &LanczosTable::new(source_size.0, scaled_size.0));
            let down = table_texture(context, &LanczosTable::new(source_size.1, scaled_size.1));
            SizedPasses {
                source_size,
                scaled_size,
                columns_bind_group: pass_bind_group(device, &self.columns, &unscaled, &across),
                rows_bind_group: pass_bind_group(device, &self.rows, &scaled_columns, &down),
                unscaled,
                scaled_columns,
            }
        });
        self.sized.insert(sized).unscaled.clone()
    }

    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        viewport: ViewportRectangle,
    ) {
        let sized = self.sized.as_ref().expect("resize ran for this frame");
        let load = BlitCompositing::ReplaceTarget.load();
        FullscreenPass {
            pipeline: &self.columns,
            bind_group: &sized.columns_bind_group,
            view: &sized.scaled_columns,
            viewport: ViewportRectangle::whole(sized.scaled_size.0, sized.source_size.1),
            load,
        }
        .encode(encoder);
        FullscreenPass {
            pipeline: &self.rows,
            bind_group: &sized.rows_bind_group,
            view,
            viewport,
            load,
        }
        .encode(encoder);
    }
}
