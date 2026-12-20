// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Inline GPU tensor preprocessing via wgpu compute (design/ml.md).
//!
//! `WgpuPreprocess` is the hardware-first preprocessing pillar: an
//! `AsyncElement` that takes an NV12 or packed-YUYV video frame and emits a
//! normalized f32 NCHW RGB tensor (`Caps::RawVideo -> Caps::Tensor{F32,
//! [1,3,H,W],Nchw}`), doing the YUV -> RGB conversion and the `value / 255`
//! normalization in a wgpu compute shader rather than on the CPU. The matrix and
//! range come from the input caps' colorimetry, reaching the shader as uniforms,
//! and an untagged stream resolves to BT.601 limited. It produces the
//! same tensor contract `OrtInference` builds on the CPU, so it composes with the
//! existing tensor graph (`-> TensorBatcher -> inference -> TensorPostprocess`).
//! YUYV is what a UVC webcam captures, so a camera reaches the tensor with no
//! `videoconvert` in front.
//!
//! Both ends of the compute can now stay on the GPU:
//! - **Output ([`with_gpu_output`](WgpuPreprocess::with_gpu_output)):** the
//!   f32 tensor is left in a `wgpu::Buffer` (`MemoryDomain::WgpuBuffer`) instead
//!   of read back to `MemoryDomain::System`, so `WgpuInference` binds it on-device.
//! - **Input (surface-import):** when the NV12 frame arrives already on the
//!   GPU as a `MemoryDomain::WgpuTexture` (see [`WgpuNv12Texture`]), the element
//!   samples it straight into the compute pass on the producer's own device, with
//!   no CPU upload. Either NV12 texture layout works: the R8Uint plane holding
//!   the standard NV12 byte layout that the bridges allocate, or the two-plane
//!   `TextureFormat::NV12` a Vulkan Video decoder hands out, sampled
//!   through its luma and chroma views. The default `MemoryDomain::System` path
//!   (upload NV12 bytes to a storage buffer) is unchanged.
//! - **Input (dma-buf import, `dmabuf-wgpu` feature, Linux):** a
//!   `MemoryDomain::DmaBuf` frame from a capture / decode path is imported
//!   with Vulkan external memory into a buffer aliasing the same pixels and bound
//!   into the compute pass. The frame's row stride and plane offset reach the
//!   shader in the dims uniform, so a padded capture buffer needs no repack. A
//!   webcam's capture buffer is CPU-backed, which only an integrated GPU can bind,
//!   so `with_import_adapter` picks the GPU
//!   the import opens on. Windows D3D11 surface import is the remaining
//!   input path.
//!
//! With both ends GPU-resident, `capture / decode -> WgpuPreprocess ->
//! WgpuInference` runs with the pixels never touching the CPU.
//! [`nv12_to_gpu_texture`] builds a GPU-texture frame from system bytes for the
//! surface-import path when no GPU producer is in the graph. RGBA input (normalize
//! only, no colour convert) is a small follow-up.

use core::future::Future;
use core::pin::Pin;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, Colorimetry, ConfigureOutcome, Dim, G2gError,
    HardwareError, MemoryDomain, OutputSink, OwnedWgpuBuffer, OwnedWgpuTexture, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, TensorDType, TensorLayout,
    TensorShape, WgpuBufferKeepAlive,
};
// The GPU-resident NV12 frame owner lives with the interop code that produces it
// (the CUDA and dma-buf bridges); re-exported so this module's consumers keep
// naming it here.
use crate::wgpu_transfer::{write_padded, ReadbackStaging};
pub use g2g_plugins::gpu::WgpuNv12Texture;
use g2g_plugins::gpu::{
    nv12_plane_views, packed_nv12_extent, texture_holds_picture, texture_layout, WgpuTextureLayout,
};
use std::sync::Arc;
// The one place the YUV <-> RGB coefficients are derived, shared with the CPU
// converters and shaders in g2g-plugins so no two stages disagree.
use g2g_plugins::yuvmatrix::{YuvToRgbWeights, SAMPLE_SPAN};

/// 8x8 invocations per workgroup; the dispatch covers ceil(W/8) x ceil(H/8).
const WORKGROUP: u32 = 8;

/// The chroma code carrying no colour, in the f32 units these mirrors work in.
const CHROMA_NEUTRAL: f32 = g2g_plugins::yuvmatrix::CHROMA_NEUTRAL as f32;

/// The entry point every surface-import shader shares: this invocation's pixel
/// `(x, y)` plus the frame's `w` / `h` from the uniform, with the out-of-frame
/// invocations of an edge workgroup returning before they read anything.
macro_rules! tex_main_entry {
    () => {
        r#"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let w = dims.width;
    let h = dims.height;
    if (x >= w || y >= h) { return; }
"#
    };
}

/// The tail every shader shares: `r`, `g`, `b` written into pixel `(x, y)` of
/// the tightly-packed NCHW tensor's three planes.
macro_rules! write_rgb_tensor {
    () => {
        r#"
    let area = w * h;
    let li = y * w + x;
    out[li] = clamp(r, 0.0, 1.0);
    out[area + li] = clamp(g, 0.0, 1.0);
    out[2u * area + li] = clamp(b, 0.0, 1.0);
}
"#
    };
}

/// The uniform every pipeline binds: the frame geometry, where the input pixels
/// sit in their buffer (see [`InputLayout`]), and the six YUV -> RGB weights the
/// stream's caps colorimetry resolves to. The texture pipelines read only the
/// geometry and the weights.
macro_rules! dims_struct {
    () => {
        r#"
struct Dims {
    width: u32,
    height: u32,
    stride: u32,
    base: u32,
    chroma_stride: u32,
    chroma_base: u32,
    luma_gain: f32,
    luma_floor: f32,
    red_from_cr: f32,
    green_from_cb: f32,
    green_from_cr: f32,
    blue_from_cb: f32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
"#
    };
}

/// The colour step every YUV shader shares, in normalized (0..1) sample units:
/// `yv` is the raw luma byte and `cb` / `cr` the raw chroma bytes already
/// centred on zero. Only the weights differ per stream, and they arrive in the
/// uniform, so one text serves every colorimetry.
macro_rules! yuv_to_rgb {
    () => {
        r#"
    let luma = dims.luma_gain * (yv / 255.0 - dims.luma_floor);
    let cbn = cb / 255.0;
    let crn = cr / 255.0;
    let r = luma + dims.red_from_cr * crn;
    let g = luma + dims.green_from_cb * cbn + dims.green_from_cr * crn;
    let b = luma + dims.blue_from_cb * cbn;
"#
    };
}

/// YUV bytes -> normalized planar RGB, in a compute pass, with the matrix and
/// range from the stream's caps colorimetry (an untagged stream gets BT.601
/// limited). The frame bytes arrive as a packed `array<u32>`; `out` is the f32
/// NCHW tensor (R plane, then G, then B), each value in `[0, 1]`.
///
/// `$sample` is the only part that differs per pixel format: it reads `yv`, `cb`,
/// `cr` for pixel `(x, y)`, whose row starts at byte `row`. Everything else, the
/// bindings and the colour math, is shared, hence a macro rather than a const:
/// `concat!` splices the sample step in at compile time.
///
/// `dims.stride` / `dims.base` locate the first plane inside the input buffer: a
/// system-memory frame is tightly packed from byte 0 (`stride` = the format's tight
/// row bytes, `base == 0`), an imported dma-buf can have a padded row stride and a
/// nonzero plane offset. The output tensor is always tightly packed.
macro_rules! yuv_shader {
    ($sample:expr) => {
        concat!(
            buffer_main_entry!(),
            $sample,
            yuv_to_rgb!(),
            write_rgb_tensor!()
        )
    };
}

/// The bindings and entry point every storage-buffer shader shares, up to `row`,
/// the byte where pixel `(x, y)`'s row starts.
macro_rules! buffer_main_entry {
    () => {
        concat!(
            dims_struct!(),
            r#"
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

fn load_byte(i: u32) -> f32 {
    let word = pixels[i / 4u];
    let shift = (i % 4u) * 8u;
    return f32((word >> shift) & 0xFFu);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let w = dims.width;
    let h = dims.height;
    let stride = dims.stride;
    if (x >= w || y >= h) { return; }
    let row = dims.base + y * stride;
"#
        )
    };
}

/// NV12 input: `h` luma rows, then `ceil(h/2)` rows of interleaved Cb,Cr pairs
/// starting at `dims.chroma_base`, one pair per 2x2 block. The chroma row has its
/// own stride because in the tight layout it is one byte wider than an odd luma row.
const SHADER: &str = yuv_shader!(
    r#"
    let yv = load_byte(row + x);
    let uv_index = dims.chroma_base + (y / 2u) * dims.chroma_stride + (x / 2u) * 2u;
    let cb = load_byte(uv_index) - 128.0;
    let cr = load_byte(uv_index + 1u) - 128.0;
"#
);

/// Packed YUYV (4:2:2) input, what a UVC webcam captures: four bytes
/// `Y0 Cb Y1 Cr` per pixel pair, one row after another, so a pixel's chroma is
/// its pair's and only the luma byte differs between the pair's two pixels.
const YUYV_SHADER: &str = yuv_shader!(
    r#"
    let pair = row + (x / 2u) * 4u;
    let yv = load_byte(pair + (x % 2u) * 2u);
    let cb = load_byte(pair + 1u) - 128.0;
    let cr = load_byte(pair + 3u) - 128.0;
"#
);

/// Packed RGBA input, four bytes per pixel, already RGB so no colour math.
const RGBA_SHADER: &str = concat!(
    buffer_main_entry!(),
    r#"
    let pixel = row + x * 4u;
    let r = load_byte(pixel) / 255.0;
    let g = load_byte(pixel + 1u) / 255.0;
    let b = load_byte(pixel + 2u) / 255.0;
"#,
    write_rgb_tensor!()
);

/// Surface-import variant of `SHADER`: the NV12 frame arrives as an
/// R8Uint texture of `gpu::packed_nv12_extent` (Y plane in rows `[0, h)`,
/// interleaved Cb,Cr in the `ceil(h/2)` rows after it, every row as wide as a
/// chroma row, so an odd width leaves a spare byte after each luma row).
/// `textureLoad` reads the exact integer byte (no sampler, no filtering), so the
/// math and the output are identical to the storage-buffer path. `out` is the
/// same f32 NCHW tensor.
const TEX_SHADER: &str = concat!(
    dims_struct!(),
    r#"
@group(0) @binding(1) var nv12: texture_2d<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
"#,
    tex_main_entry!(),
    r#"
    let yv = f32(textureLoad(nv12, vec2<i32>(i32(x), i32(y)), 0).r);
    // UV is half-resolution, packed in the rows after the Y plane: the Cb,Cr
    // pair for this pixel sits at column (x/2)*2 of row h + y/2.
    let cx = i32((x / 2u) * 2u);
    let cy = i32(h + y / 2u);
    let cb = f32(textureLoad(nv12, vec2<i32>(cx, cy), 0).r) - 128.0;
    let cr = f32(textureLoad(nv12, vec2<i32>(cx + 1, cy), 0).r) - 128.0;
"#,
    yuv_to_rgb!(),
    write_rgb_tensor!()
);

/// Surface-import variant of `TEX_SHADER` for the two-plane
/// `TextureFormat::NV12` / `TextureFormat::P010` texture a Vulkan Video decoder
/// hands out: the luma and chroma planes arrive as the two views
/// `gpu::nv12_plane_views` builds, the chroma one at half size with Cb in `r`
/// and Cr in `g`, so this pixel's
/// chroma is its texel `(x/2, y/2)`. `textureLoad` fetches that exact texel with
/// no filtering, and the plane views are normalized, so scaling back by 255
/// feeds the shared colour step the same sample values the packed stage reads.
const TEX_SHADER_NV12_PLANES: &str = concat!(
    dims_struct!(),
    r#"
@group(0) @binding(1) var luma_plane: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var chroma_plane: texture_2d<f32>;
"#,
    tex_main_entry!(),
    r#"
    let yv = textureLoad(luma_plane, vec2<i32>(i32(x), i32(y)), 0).r * 255.0;
    let chroma = textureLoad(chroma_plane, vec2<i32>(i32(x / 2u), i32(y / 2u)), 0);
    let cb = chroma.r * 255.0 - 128.0;
    let cr = chroma.g * 255.0 - 128.0;
"#,
    yuv_to_rgb!(),
    write_rgb_tensor!()
);

/// Surface-import variant for an already-RGB frame: the input is an
/// `Rgba8Unorm` texture whose YCbCr->RGB conversion already happened upstream
/// (the Android `MediaCodecDec` GPU path samples the decoded `AHardwareBuffer`
/// through an immutable ycbcr sampler). `textureLoad` returns normalized f32
/// already, so this just writes R,G,B into the NCHW tensor, no colour math.
const TEX_SHADER_RGBA: &str = concat!(
    dims_struct!(),
    r#"
@group(0) @binding(1) var img: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
"#,
    tex_main_entry!(),
    r#"
    let c = textureLoad(img, vec2<i32>(i32(x), i32(y)), 0);
    let r = c.r;
    let g = c.g;
    let b = c.b;
"#,
    write_rgb_tensor!()
);

/// One pixel's YUV -> RGB, the host mirror of the shaders' colour math (`cb` /
/// `cr` already centred on 0, all three still in 8-bit sample units). Returns
/// normalized R, G, B.
fn yuv_rgb(weights: &YuvToRgbWeights, yv: f32, cb: f32, cr: f32) -> [f32; 3] {
    let luma = weights.luma_gain * (yv / SAMPLE_SPAN - weights.luma_floor);
    let (cb, cr) = (cb / SAMPLE_SPAN, cr / SAMPLE_SPAN);
    [
        (luma + weights.red_from_cr * cr).clamp(0.0, 1.0),
        (luma + weights.green_from_cb * cb + weights.green_from_cr * cr).clamp(0.0, 1.0),
        (luma + weights.blue_from_cb * cb).clamp(0.0, 1.0),
    ]
}

/// Write one pixel's RGB into the NCHW tensor's three planes.
fn write_pixel(out: &mut [f32], area: usize, index: usize, rgb: [f32; 3]) {
    out[index] = rgb[0];
    out[area + index] = rgb[1];
    out[2 * area + index] = rgb[2];
}

/// The host reference matching `SHADER` for a stream whose caps name a
/// colorimetry: the same matrix and range the shader gets in its uniform, so
/// the two cannot disagree. Returns the f32 NCHW RGB tensor for one
/// tightly-packed NV12 frame.
pub fn nv12_to_rgb_tensor_tagged(
    nv12: &[u8],
    width: usize,
    height: usize,
    colorimetry: Colorimetry,
) -> Vec<f32> {
    let weights = YuvToRgbWeights::new(colorimetry);
    let area = width * height;
    let uv_base = area;
    let uv_stride = width.div_ceil(2) * 2;
    let byte = |i: usize| nv12[i] as f32;
    let mut out = vec![0f32; 3 * area];
    for y in 0..height {
        for x in 0..width {
            let li = y * width + x;
            let uvi = uv_base + (y / 2) * uv_stride + (x / 2) * 2;
            let rgb = yuv_rgb(
                &weights,
                byte(li),
                byte(uvi) - CHROMA_NEUTRAL,
                byte(uvi + 1) - CHROMA_NEUTRAL,
            );
            write_pixel(&mut out, area, li, rgb);
        }
    }
    out
}

/// [`nv12_to_rgb_tensor_tagged`] for an untagged stream, which resolves to
/// BT.601 limited range. Kept public so the tests and a CPU-fallback caller can
/// compare against the GPU output.
pub fn nv12_to_rgb_tensor(nv12: &[u8], width: usize, height: usize) -> Vec<f32> {
    nv12_to_rgb_tensor_tagged(nv12, width, height, Colorimetry::UNKNOWN)
}

/// The host reference matching `YUYV_SHADER`, the packed-4:2:2 counterpart of
/// [`nv12_to_rgb_tensor_tagged`]: one tightly-packed YUYV frame (`Y0 Cb Y1 Cr`
/// per pixel pair, `2 * width` bytes per row) to the same f32 NCHW RGB tensor.
pub fn yuyv_to_rgb_tensor_tagged(
    yuyv: &[u8],
    width: usize,
    height: usize,
    colorimetry: Colorimetry,
) -> Vec<f32> {
    let weights = YuvToRgbWeights::new(colorimetry);
    let area = width * height;
    let byte = |i: usize| yuyv[i] as f32;
    let mut out = vec![0f32; 3 * area];
    for y in 0..height {
        for x in 0..width {
            let li = y * width + x;
            let pair = y * width * 2 + (x / 2) * 4;
            let rgb = yuv_rgb(
                &weights,
                byte(pair + (x % 2) * 2),
                byte(pair + 1) - CHROMA_NEUTRAL,
                byte(pair + 3) - CHROMA_NEUTRAL,
            );
            write_pixel(&mut out, area, li, rgb);
        }
    }
    out
}

/// [`yuyv_to_rgb_tensor_tagged`] for an untagged stream (BT.601 limited).
pub fn yuyv_to_rgb_tensor(yuyv: &[u8], width: usize, height: usize) -> Vec<f32> {
    yuyv_to_rgb_tensor_tagged(yuyv, width, height, Colorimetry::UNKNOWN)
}

/// The raw formats the element reads, in preference order: NV12 and packed YUYV
/// through a compute shader, plus already-converted RGBA where a GPU decoder hands
/// it over as a texture.
fn input_formats() -> &'static [RawVideoFormat] {
    #[cfg(all(target_os = "android", feature = "mediacodec-wgpu"))]
    return &[
        RawVideoFormat::Rgba8,
        RawVideoFormat::Nv12,
        RawVideoFormat::Yuyv,
    ];
    #[cfg(not(all(target_os = "android", feature = "mediacodec-wgpu")))]
    return &[
        RawVideoFormat::Nv12,
        RawVideoFormat::Yuyv,
        RawVideoFormat::Rgba8,
    ];
}

/// `format` at any geometry: what the element advertises and intersects upstream
/// caps against.
fn any_geometry(format: RawVideoFormat) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

/// Whether the compute pass can read `format` at this geometry: NV12 at any size
/// (the last chroma column and row of an odd size cover a single luma column or
/// row), packed 4:2:2 only at an even width. A dma-buf frame also needs a row
/// stride that holds its widest row, see `dmabuf_stride_holds_every_row`.
fn geometry_ok(format: RawVideoFormat, width: u32) -> bool {
    match format {
        RawVideoFormat::Nv12 => true,
        RawVideoFormat::Yuyv => width.is_multiple_of(2),
        RawVideoFormat::Rgba8 => true,
        _ => false,
    }
}

// an odd-width NV12 chroma row is one byte wider than its luma row
#[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
fn dmabuf_stride_holds_every_row(format: RawVideoFormat, width: u32, stride: u32) -> bool {
    format.row_stride(width).is_some_and(|row| stride >= row)
}

/// The storage-buffer compute shader that reads `format`'s bytes. `None` for a
/// format with no such path (RGBA input arrives as a texture, never as bytes).
fn shader_for(format: RawVideoFormat) -> Option<&'static str> {
    match format {
        RawVideoFormat::Nv12 => Some(SHADER),
        RawVideoFormat::Yuyv => Some(YUYV_SHADER),
        RawVideoFormat::Rgba8 => Some(RGBA_SHADER),
        _ => None,
    }
}

// Byte positions of the input planes in their buffer, YUYV leaves the chroma pair zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InputLayout {
    stride: u32,
    base: u32,
    chroma_stride: u32,
    chroma_base: u32,
}

impl InputLayout {
    // The texture shaders address texels, so they read none of these.
    const TEXTURE: InputLayout = InputLayout {
        stride: 0,
        base: 0,
        chroma_stride: 0,
        chroma_base: 0,
    };

    // g2g-core's unpadded system-memory layout, planes back to back from byte 0.
    fn tight(format: RawVideoFormat, width: u32, height: u32) -> Result<Self, G2gError> {
        let stride = format
            .plane_stride(0, width)
            .ok_or(G2gError::CapsMismatch)?;
        if format.plane_count() == 1 {
            return Ok(InputLayout {
                stride,
                base: 0,
                chroma_stride: 0,
                chroma_base: 0,
            });
        }
        let chroma_base = format
            .plane_offset(1, width, height)
            .and_then(|offset| u32::try_from(offset).ok())
            .ok_or(G2gError::CapsMismatch)?;
        Ok(InputLayout {
            stride,
            base: 0,
            chroma_stride: format
                .plane_stride(1, width)
                .ok_or(G2gError::CapsMismatch)?,
            chroma_base,
        })
    }

    // A dma-buf has one stride for every row, the chroma rows follow the luma rows.
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    fn uniform(stride: u32, base: u32, height: u32) -> Result<Self, G2gError> {
        let chroma_base = stride
            .checked_mul(height)
            .and_then(|luma| luma.checked_add(base))
            .ok_or(G2gError::CapsMismatch)?;
        Ok(InputLayout {
            stride,
            base,
            chroma_stride: stride,
            chroma_base,
        })
    }
}

/// GPU resources sized to a fixed `W x H` and pixel format, built lazily on the
/// first frame.
#[derive(Debug)]
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    dims_buf: wgpu::Buffer,
    input_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging: Arc<ReadbackStaging>,
    pool: TensorPool,
    layout: InputLayout,
    input_len: usize,
    out_bytes: usize,
}

/// GPU resources for an import path: the pipeline and the output buffers, with no
/// input buffer of their own, because the input arrives with the frame and is
/// bound per dispatch. Built lazily on the first such frame, on the device that
/// frame's memory lives on (a texture or imported buffer is bindable only on its
/// own device), so the bind group is rebuilt per dispatch.
///
/// Serves the GPU-texture surface-import and the dma-buf import.
#[derive(Debug)]
struct ImportGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    dims_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging: Arc<ReadbackStaging>,
    pool: TensorPool,
    out_bytes: usize,
}

#[derive(Debug, Default)]
pub(crate) struct TensorPool {
    slots: std::sync::Mutex<Vec<Arc<WgpuBufferOwner>>>,
}

impl TensorPool {
    pub(crate) fn acquire(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        staging: &Arc<ReadbackStaging>,
        len: usize,
    ) -> Result<Arc<WgpuBufferOwner>, G2gError> {
        let mut slots = self.slots.lock().expect("tensor pool lock poisoned");
        let unheld = |slot: &Arc<WgpuBufferOwner>| Arc::strong_count(slot) == 1;
        if let Some(fits) = slots
            .iter()
            .find(|slot| unheld(slot) && slot.buffer().size() >= len as u64)
        {
            return Ok(fits.clone());
        }
        let slot = Arc::new(new_tensor_slot(device, queue, len)?.with_staging(staging.clone()));
        match slots.iter().position(unheld) {
            Some(too_small) => slots[too_small] = slot.clone(),
            None => slots.push(slot.clone()),
        }
        Ok(slot)
    }
}

fn new_tensor_slot(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    len: usize,
) -> Result<WgpuBufferOwner, G2gError> {
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    if g2g_plugins::wgpudmabuf::opaque_fd_export_supported(device) {
        let (buffer, fd) = g2g_plugins::wgpudmabuf::create_opaque_fd_export(device, len as u64)?;
        return Ok(
            WgpuBufferOwner::new(device.clone(), queue.clone(), buffer, len)
                .with_export_fd(Arc::new(fd)),
        );
    }
    #[cfg(all(windows, feature = "ort-winml-wgpu"))]
    if g2g_plugins::wgpud3d12::d3d12_backend(device) {
        let (buffer, handle) = g2g_plugins::wgpud3d12::create_shared_buffer(device, len as u64)?;
        let mut owner = WgpuBufferOwner::new(device.clone(), queue.clone(), buffer, len);
        owner.shared_handle = Some(Arc::new(handle));
        return Ok(owner);
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("preprocess-tensor"),
        size: len as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    Ok(WgpuBufferOwner::new(
        device.clone(),
        queue.clone(),
        buffer,
        len,
    ))
}

enum TensorTarget {
    Downstream(Arc<WgpuBufferOwner>),
    ReadBack,
}

impl TensorTarget {
    fn pick(ig: &ImportGpu, gpu_output: bool) -> Result<Self, G2gError> {
        if !gpu_output {
            return Ok(Self::ReadBack);
        }
        ig.pool
            .acquire(&ig.device, &ig.queue, &ig.staging, ig.out_bytes)
            .map(Self::Downstream)
    }

    fn buffer<'a>(&'a self, ig: &'a ImportGpu) -> &'a wgpu::Buffer {
        match self {
            Self::Downstream(tensor) => tensor.buffer(),
            Self::ReadBack => &ig.out_buf,
        }
    }
}

/// # Example
///
/// ```no_run
/// use g2g_ml::wgpupreprocess::WgpuPreprocess;
///
/// let preprocess = WgpuPreprocess::new().with_gpu_output();
/// ```
#[derive(Debug)]
pub struct WgpuPreprocess {
    width: u32,
    height: u32,
    /// Input pixel format from the negotiated caps: which compute shader runs and
    /// how many bytes a frame is.
    format: RawVideoFormat,
    /// Colorimetry from the negotiated caps: the matrix and range the shader
    /// converts with. An untagged stream resolves to BT.601 limited.
    colorimetry: Colorimetry,
    configured: bool,
    gpu: Option<Gpu>,
    /// Surface-import resources, built on the first GPU-texture frame from that
    /// frame's device. Separate from `gpu` because the texture path binds
    /// a sampled texture, not a storage buffer, and adopts the producer's device.
    tex_gpu: Option<ImportGpu>,
    /// Two-plane NV12 surface-import resources, built on the first such
    /// GPU-texture frame. Separate pipeline from `tex_gpu` because the planes are
    /// two normalized `texture_2d<f32>` bindings, not one packed uint plane.
    tex_planes_gpu: Option<ImportGpu>,
    /// RGBA surface-import resources, built on the first RGBA GPU-texture
    /// frame. Separate pipeline from `tex_gpu` (samples `texture_2d<f32>`, no
    /// YCbCr math); the input is already-converted RGBA from `MediaCodecDec`.
    tex_rgba_gpu: Option<ImportGpu>,
    /// dma-buf import resources, built on the first dma-buf frame. Separate
    /// from `gpu` because the import needs a device carrying the Vulkan
    /// external-memory extensions, which the element's own device does not have.
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    dmabuf_gpu: Option<ImportGpu>,
    /// The dma-buf import itself, holding the producer-sync state it keeps across
    /// frames.
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    dmabuf_importer: g2g_plugins::dmabufwgpu::DmaBufImporter,
    /// Which GPU the dma-buf import opens on: a webcam's CPU-backed
    /// capture buffer binds only on an integrated one.
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    import_adapter: g2g_plugins::dmabufwgpu::ImportAdapter,
    last_caps: Option<Caps>,
    emitted: u64,
    /// When set, emit the tensor as a GPU-resident `MemoryDomain::WgpuBuffer`
    /// (no GPU->CPU read-back) instead of `MemoryDomain::System`. Lets a
    /// downstream GPU consumer read the tensor on-device.
    gpu_output: bool,
    #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
    upload_device: g2g_plugins::hipdeviceid::HipDeviceChoice,
}

impl Default for WgpuPreprocess {
    fn default() -> Self {
        Self::new()
    }
}

impl WgpuPreprocess {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            format: RawVideoFormat::Nv12,
            colorimetry: Colorimetry::UNKNOWN,
            configured: false,
            gpu: None,
            tex_gpu: None,
            tex_planes_gpu: None,
            tex_rgba_gpu: None,
            #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
            dmabuf_gpu: None,
            #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
            dmabuf_importer: g2g_plugins::dmabufwgpu::DmaBufImporter::new(),
            #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
            import_adapter: g2g_plugins::dmabufwgpu::ImportAdapter::default(),
            last_caps: None,
            emitted: 0,
            gpu_output: false,
            #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
            upload_device: Default::default(),
        }
    }

    /// Emit the tensor GPU-resident (`MemoryDomain::WgpuBuffer`) rather than
    /// reading it back to system memory: the compute output stays in a
    /// `wgpu::Buffer`, so a downstream GPU consumer reads it with no
    /// GPU->CPU copy. A CPU consumer recovers the bytes via the buffer owner's
    /// `read_back`. Default off (the system-memory variant).
    pub fn with_gpu_output(mut self) -> Self {
        self.gpu_output = true;
        self
    }

    /// Import dma-buf frames on a chosen GPU instead of the most capable one:
    /// a capture buffer from a USB webcam is CPU-backed, which a discrete
    /// GPU refuses to bind and an integrated one accepts. Same knob as the
    /// `import-adapter` property; the default is unchanged, which is what a
    /// GPU-exported dma-buf needs.
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    pub fn with_import_adapter(mut self, adapter: g2g_plugins::dmabufwgpu::ImportAdapter) -> Self {
        self.import_adapter = adapter;
        self
    }

    /// Count of tensor `DataFrame`s pushed downstream. Useful in tests.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn tensor_caps(&self) -> Caps {
        Caps::Tensor {
            dtype: TensorDType::F32,
            shape: TensorShape::new([1, 3, self.height, self.width]),
            layout: TensorLayout::Nchw,
        }
    }

    // every pipeline and buffer below is sized to the configured geometry and format
    fn drop_sized_gpu_resources(&mut self) {
        self.gpu = None;
        self.tex_gpu = None;
        self.tex_planes_gpu = None;
        self.tex_rgba_gpu = None;
        #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
        {
            self.dmabuf_gpu = None;
        }
    }

    async fn ensure_gpu(&mut self) -> Result<(), G2gError> {
        if self.gpu.is_some() {
            return Ok(());
        }
        #[cfg(not(all(windows, feature = "ort-winml-wgpu")))]
        let instance = g2g_plugins::gpu::new_wgpu_instance(
            wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        #[cfg(all(windows, feature = "ort-winml-wgpu"))]
        let instance = {
            // wgpu picks Vulkan on Windows by default, and onnx runtime imports only D3D12 buffers
            let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
            descriptor.backends = wgpu::Backends::DX12;
            g2g_plugins::gpu::new_wgpu_instance(descriptor)
        };
        #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
        let adapter = if self.upload_device.is_set() {
            adapter_of(&instance, &self.upload_device).await?
        } else {
            high_performance_adapter(&instance).await?
        };
        #[cfg(not(all(any(target_os = "linux", windows), feature = "hip")))]
        let adapter = high_performance_adapter(&instance).await?;
        self.gpu = Some(
            build_gpu(
                &adapter,
                self.width,
                self.height,
                self.format,
                self.colorimetry,
            )
            .await?,
        );
        Ok(())
    }

    /// Upload the frame, run the compute pass, and read the f32 tensor
    /// back as little-endian bytes (the `OrtInference` output byte format).
    /// Blocks the calling task on `poll(Wait)`; offloading the GPU round-trip
    /// to a blocking pool is a follow-up.
    fn dispatch(&self, pixels: &[u8]) -> Result<Box<[u8]>, G2gError> {
        let gpu = self.gpu.as_ref().ok_or(G2gError::NotConfigured)?;
        if pixels.len() < gpu.input_len {
            return Err(G2gError::CapsMismatch);
        }
        write_padded(&gpu.queue, &gpu.input_buf, &pixels[..gpu.input_len]);
        // A mid-stream caps change can move the colorimetry after the pipeline
        // was built, and rewriting 48 bytes costs less than tracking whether it
        // did.
        gpu.queue.write_buffer(
            &gpu.dims_buf,
            0,
            &dims_bytes(self.width, self.height, gpu.layout, self.colorimetry),
        );

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nv12->rgb"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &gpu.bind_group, &[]);
            let gx = self.width.div_ceil(WORKGROUP);
            let gy = self.height.div_ceil(WORKGROUP);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        let bytes = gpu.staging.read_back(
            &gpu.device,
            &gpu.queue,
            encoder,
            &gpu.out_buf,
            gpu.out_bytes as u64,
        )?;
        Ok(bytes.into_boxed_slice())
    }

    /// GPU-output variant of [`dispatch`](Self::dispatch): run the same
    /// compute straight into a pooled `wgpu::Buffer` and hand it downstream, with
    /// no map / poll / read-back. A pooled buffer is reused only once no frame
    /// holds it, so the next frame's compute does not clobber a buffer still in
    /// flight downstream. It is exportable to CUDA / HIP when the device can
    /// export its memory.
    fn dispatch_gpu(&self, pixels: &[u8]) -> Result<OwnedWgpuBuffer, G2gError> {
        let gpu = self.gpu.as_ref().ok_or(G2gError::NotConfigured)?;
        if pixels.len() < gpu.input_len {
            return Err(G2gError::CapsMismatch);
        }
        write_padded(&gpu.queue, &gpu.input_buf, &pixels[..gpu.input_len]);
        // A mid-stream caps change can move the colorimetry after the pipeline
        // was built, and rewriting 48 bytes costs less than tracking whether it
        // did.
        gpu.queue.write_buffer(
            &gpu.dims_buf,
            0,
            &dims_bytes(self.width, self.height, gpu.layout, self.colorimetry),
        );

        let tensor = gpu
            .pool
            .acquire(&gpu.device, &gpu.queue, &gpu.staging, gpu.out_bytes)?;
        let layout = gpu.pipeline.get_bind_group_layout(0);
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv-rgb-tensor-binding"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu.dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu.input_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tensor.buffer().as_entire_binding(),
                },
            ],
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nv12->rgb"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let gx = self.width.div_ceil(WORKGROUP);
            let gy = self.height.div_ceil(WORKGROUP);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        gpu.queue.submit([encoder.finish()]);
        Ok(OwnedWgpuBuffer::new(gpu.out_bytes, tensor))
    }

    /// Build the surface-import pipeline and output buffers on `device`.
    /// Idempotent: built once, on the first GPU-texture frame, because the
    /// device is only known once such a frame arrives.
    fn ensure_tex_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.tex_gpu.is_some() {
            return;
        }
        self.tex_gpu = Some(build_import_gpu(
            device,
            queue,
            self.width,
            self.height,
            self.colorimetry,
            TEX_SHADER,
            "nv12-tex-rgb-normalize",
        ));
    }

    /// [`ensure_tex_gpu`](Self::ensure_tex_gpu) for the two-plane NV12 pipeline.
    fn ensure_tex_planes_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.tex_planes_gpu.is_some() {
            return;
        }
        self.tex_planes_gpu = Some(build_import_gpu(
            device,
            queue,
            self.width,
            self.height,
            self.colorimetry,
            TEX_SHADER_NV12_PLANES,
            "nv12-planes-tex-rgb-normalize",
        ));
    }

    /// Route a GPU-resident NV12 frame to the pipeline for the layout its
    /// texture is in: one packed R8Uint plane from the NV12 bridges, or
    /// the decoder's two-plane `TextureFormat::NV12`. Both produce the same
    /// tensor. Any other format under a `WgpuNv12Texture` is a producer bug, not
    /// something to guess at. Both shaders read only the negotiated picture, so
    /// an odd size reads the picture region of a texture padded past it.
    fn dispatch_nv12_texture(&mut self, owner: &WgpuNv12Texture) -> Result<MemoryDomain, G2gError> {
        let texture = owner.texture();
        let layout = texture_layout(texture).ok_or(G2gError::UnsupportedDomain)?;
        if layout == WgpuTextureLayout::Rgba {
            return Err(G2gError::UnsupportedDomain);
        }
        if !texture_holds_picture(texture, layout, self.width, self.height) {
            return Err(G2gError::CapsMismatch);
        }
        if layout == WgpuTextureLayout::PackedNv12 {
            self.ensure_tex_gpu(owner.device(), owner.queue());
            return self.dispatch_tex(owner);
        }
        self.ensure_tex_planes_gpu(owner.device(), owner.queue());
        self.dispatch_tex_planes(owner)
    }

    /// Surface-import dispatch: sample the incoming NV12 texture straight
    /// into the compute pass on its own device, no CPU upload. Returns the tensor
    /// domain, GPU-resident (`WgpuBuffer`) when `gpu_output` is set or read back
    /// to `System` otherwise, mirroring [`dispatch`] / [`dispatch_gpu`]. The bind
    /// group is rebuilt per frame because the input texture changes per frame.
    fn dispatch_tex(&self, owner: &WgpuNv12Texture) -> Result<MemoryDomain, G2gError> {
        let tg = self.tex_gpu.as_ref().ok_or(G2gError::NotConfigured)?;
        let texture = owner.texture();
        // The texture is tightly packed from byte 0; only the colorimetry can
        // move under this pipeline, so rewrite the uniform per frame.
        tg.queue.write_buffer(
            &tg.dims_buf,
            0,
            &dims_bytes(
                self.width,
                self.height,
                InputLayout::TEXTURE,
                self.colorimetry,
            ),
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let target = TensorTarget::pick(tg, self.gpu_output)?;
        let layout = tg.pipeline.get_bind_group_layout(0);
        let bind_group = tg.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nv12-tex-binding"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tg.dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target.buffer(tg).as_entire_binding(),
                },
            ],
        });

        let mut encoder = tg
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nv12-tex->rgb"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&tg.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let gx = self.width.div_ceil(WORKGROUP);
            let gy = self.height.div_ceil(WORKGROUP);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        finish_import(tg, encoder, target)
    }

    /// Two-plane surface-import dispatch: bind the decoder's
    /// `TextureFormat::NV12` picture through its luma and chroma views and run
    /// the same colour math [`dispatch_tex`](Self::dispatch_tex) does, so the
    /// tensor matches the packed path byte for byte up to the plane views'
    /// normalization.
    fn dispatch_tex_planes(&self, owner: &WgpuNv12Texture) -> Result<MemoryDomain, G2gError> {
        let tg = self
            .tex_planes_gpu
            .as_ref()
            .ok_or(G2gError::NotConfigured)?;
        let texture = owner.texture();
        // The planes are addressed by texel, so only the colorimetry can move
        // under this pipeline: rewrite the uniform per frame.
        tg.queue.write_buffer(
            &tg.dims_buf,
            0,
            &dims_bytes(
                self.width,
                self.height,
                InputLayout::TEXTURE,
                self.colorimetry,
            ),
        );
        let [luma, chroma] = nv12_plane_views(texture);
        let target = TensorTarget::pick(tg, self.gpu_output)?;
        let layout = tg.pipeline.get_bind_group_layout(0);
        let bind_group = tg.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nv12-planes-tex-binding"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tg.dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&luma),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target.buffer(tg).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&chroma),
                },
            ],
        });

        let mut encoder = tg
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nv12-planes-tex->rgb"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&tg.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let gx = self.width.div_ceil(WORKGROUP);
            let gy = self.height.div_ceil(WORKGROUP);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        finish_import(tg, encoder, target)
    }

    /// Try to consume the GPU texture as an already-RGB texture: `wgpucolorconvert`'s
    /// output, or the Android decode path's `WgpuRgbaTexture`. Returns `Ok(None)`
    /// if the keep-alive is neither (so the caller falls through to
    /// `UnsupportedDomain`).
    fn try_dispatch_rgba(
        &mut self,
        any: &dyn core::any::Any,
    ) -> Result<Option<MemoryDomain>, G2gError> {
        if let Some(owner) = any.downcast_ref::<g2g_plugins::gpu::WgpuTextureKeepAlive>() {
            if texture_layout(owner.texture()) != Some(WgpuTextureLayout::Rgba) {
                return Err(G2gError::UnsupportedDomain);
            }
            self.ensure_tex_rgba_gpu(owner.device(), owner.queue());
            return self.dispatch_tex_rgba(owner.texture()).map(Some);
        }
        #[cfg(all(target_os = "android", feature = "mediacodec-wgpu"))]
        if let Some(owner) = any.downcast_ref::<g2g_plugins::mediacodec_wgpu::WgpuRgbaTexture>() {
            self.ensure_tex_rgba_gpu(owner.device(), owner.queue());
            return self.dispatch_tex_rgba(owner.texture()).map(Some);
        }
        Ok(None)
    }

    fn ensure_tex_rgba_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.tex_rgba_gpu.is_some() {
            return;
        }
        self.tex_rgba_gpu = Some(build_import_gpu(
            device,
            queue,
            self.width,
            self.height,
            self.colorimetry,
            TEX_SHADER_RGBA,
            "rgba-tex-tensor",
        ));
    }

    /// RGBA surface-import dispatch: sample the already-converted RGBA
    /// texture straight into the tensor on its own device, no colour math, no CPU
    /// upload. Mirrors [`dispatch_tex`] but binds an `Rgba8Unorm` `texture_2d<f32>`
    /// sized `width x height` (not the NV12 `x 3/2`).
    fn dispatch_tex_rgba(&self, texture: &wgpu::Texture) -> Result<MemoryDomain, G2gError> {
        let tg = self.tex_rgba_gpu.as_ref().ok_or(G2gError::NotConfigured)?;
        if texture.width() != self.width || texture.height() != self.height {
            return Err(G2gError::CapsMismatch);
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let target = TensorTarget::pick(tg, self.gpu_output)?;
        let layout = tg.pipeline.get_bind_group_layout(0);
        let bind_group = tg.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rgba-tex-binding"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tg.dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target.buffer(tg).as_entire_binding(),
                },
            ],
        });

        let mut encoder = tg
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rgba-tex->tensor"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&tg.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let gx = self.width.div_ceil(WORKGROUP);
            let gy = self.height.div_ceil(WORKGROUP);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        finish_import(tg, encoder, target)
    }

    /// dma-buf import dispatch: import the frame's dma-buf as a Vulkan
    /// buffer aliasing the same memory and bind it straight into the compute
    /// pass, no CPU upload. The frame's row stride and plane offset go to the
    /// shader in the dims uniform, so a padded capture buffer needs no repack.
    /// Returns `UnsupportedDomain` when the driver cannot bind the fd (a CPU-backed
    /// dma-buf on a discrete GPU: see `with_import_adapter`).
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    async fn dispatch_dmabuf(
        &mut self,
        dmabuf: &g2g_core::memory::OwnedDmaBuf,
    ) -> Result<MemoryDomain, G2gError> {
        use g2g_plugins::dmabufwgpu::create_import_device_on;

        let shader = shader_for(self.format).ok_or(G2gError::CapsMismatch)?;
        if !dmabuf_stride_holds_every_row(self.format, self.width, dmabuf.stride) {
            return Err(G2gError::CapsMismatch);
        }
        let plane_bytes = self
            .format
            .frame_bytes(u64::from(dmabuf.stride), u64::from(self.height))
            .ok_or(G2gError::CapsMismatch)?;
        // The shader reads the plane as `array<u32>`, so the binding must be a
        // whole number of words. dma-buf memory is page granular, so rounding up
        // stays inside the allocation. The stride and offset come from the
        // producer, so fold them with checked ops.
        let size = u64::from(dmabuf.offset)
            .checked_add(plane_bytes)
            .and_then(|s| s.checked_next_multiple_of(4))
            .ok_or(G2gError::CapsMismatch)?;
        if size == 0 {
            return Err(G2gError::CapsMismatch);
        }
        if self.dmabuf_gpu.is_none() {
            let (device, queue) = create_import_device_on(self.import_adapter).await?;
            self.dmabuf_gpu = Some(build_import_gpu(
                &device,
                &queue,
                self.width,
                self.height,
                self.colorimetry,
                shader,
                "dmabuf-rgb-normalize",
            ));
        }
        let device = self
            .dmabuf_gpu
            .as_ref()
            .ok_or(G2gError::NotConfigured)?
            .device
            .clone();
        let input = self.dmabuf_importer.import(&device, dmabuf, size).await?;
        self.run_dmabuf_pass(&input, dmabuf.stride, dmabuf.offset)
    }

    /// Run the compute pass over an imported dma-buf buffer. Split from
    /// [`dispatch_dmabuf`](Self::dispatch_dmabuf) so the import (which needs
    /// `&mut self` for the cached producer semaphore) is done before the resources
    /// are borrowed.
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    fn run_dmabuf_pass(
        &self,
        input: &wgpu::Buffer,
        stride: u32,
        base: u32,
    ) -> Result<MemoryDomain, G2gError> {
        let ig = self.dmabuf_gpu.as_ref().ok_or(G2gError::NotConfigured)?;
        ig.queue.write_buffer(
            &ig.dims_buf,
            0,
            &dims_bytes(
                self.width,
                self.height,
                InputLayout::uniform(stride, base, self.height)?,
                self.colorimetry,
            ),
        );
        let target = TensorTarget::pick(ig, self.gpu_output)?;
        let layout = ig.pipeline.get_bind_group_layout(0);
        let bind_group = ig.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dmabuf-binding"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ig.dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target.buffer(ig).as_entire_binding(),
                },
            ],
        });

        let mut encoder = ig
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dmabuf->rgb"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ig.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let gx = self.width.div_ceil(WORKGROUP);
            let gy = self.height.div_ceil(WORKGROUP);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        finish_import(ig, encoder, target)
    }
}

/// Finish an import dispatch: submit `encoder` and return the tensor, either
/// GPU-resident in the pooled buffer `target` holds or read back to system
/// memory. Shared by every import path, whose only difference is how the input
/// was bound.
fn finish_import(
    ig: &ImportGpu,
    encoder: wgpu::CommandEncoder,
    target: TensorTarget,
) -> Result<MemoryDomain, G2gError> {
    if let TensorTarget::Downstream(tensor) = target {
        ig.queue.submit([encoder.finish()]);
        return Ok(MemoryDomain::WgpuBuffer(OwnedWgpuBuffer::new(
            ig.out_bytes,
            tensor,
        )));
    }
    let bytes = ig.staging.read_back(
        &ig.device,
        &ig.queue,
        encoder,
        &ig.out_buf,
        ig.out_bytes as u64,
    )?;
    Ok(MemoryDomain::System(SystemSlice::from_boxed(
        bytes.into_boxed_slice(),
    )))
}

/// Owns a GPU-resident linear tensor buffer: the `wgpu::Buffer` holding an f32
/// tensor, plus the device / queue that produced it (needed to read it back or
/// to keep submitting work on the same device). Boxed as the
/// [`WgpuBufferKeepAlive`] of a [`MemoryDomain::WgpuBuffer`]; a downstream GPU
/// consumer downcasts to bind the buffer directly, or calls
/// [`read_back`](Self::read_back) for the CPU bytes.
///
/// First produced by [`WgpuPreprocess`] in GPU-output mode (the f32 NCHW
/// RGB tensor); it is also the owner `WgpuInference` emits for its GPU-resident
/// logits, so the same downcast recovers either producer's buffer. A consumer
/// that adopts [`device`](Self::device) / [`queue`](Self::queue) keeps the
/// tensor on the same device, so its work serializes after the producer's on the
/// shared queue with no CPU round-trip.
#[derive(Debug)]
pub struct WgpuBufferOwner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffer: wgpu::Buffer,
    len: usize,
    staging: Arc<ReadbackStaging>,
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    export_fd: Option<Arc<std::os::fd::OwnedFd>>,
    #[cfg(all(windows, feature = "ort-winml-wgpu"))]
    shared_handle: Option<Arc<std::os::windows::io::OwnedHandle>>,
}

impl WgpuBufferOwner {
    /// Wrap a GPU buffer with the device / queue that produced it, for handing
    /// downstream as a [`MemoryDomain::WgpuBuffer`]. `len` is the valid f32
    /// payload length in bytes.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, buffer: wgpu::Buffer, len: usize) -> Self {
        Self {
            device,
            queue,
            buffer,
            len,
            staging: Arc::default(),
            #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
            export_fd: None,
            #[cfg(all(windows, feature = "ort-winml-wgpu"))]
            shared_handle: None,
        }
    }

    // reuses the producing element's staging buffer for `read_back`
    pub(crate) fn with_staging(mut self, staging: Arc<ReadbackStaging>) -> Self {
        self.staging = staging;
        self
    }

    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    fn with_export_fd(mut self, fd: Arc<std::os::fd::OwnedFd>) -> Self {
        self.export_fd = Some(fd);
        self
    }

    #[cfg(all(
        target_os = "linux",
        any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
    ))]
    pub(crate) fn export_fd(&self) -> Option<&Arc<std::os::fd::OwnedFd>> {
        self.export_fd.as_ref()
    }

    #[cfg(all(windows, feature = "ort-winml-wgpu"))]
    pub(crate) fn shared_handle(&self) -> Option<&Arc<std::os::windows::io::OwnedHandle>> {
        self.shared_handle.as_ref()
    }

    /// The backing GPU buffer, for a downstream GPU consumer to bind directly.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// The device that produced the buffer, so a downstream GPU consumer can
    /// adopt it and bind the buffer (a `wgpu::Buffer` is bindable only on its
    /// own device) rather than reading back to the CPU.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue paired with [`device`](Self::device). Submitting the consumer's
    /// work here orders it after the producer's already-submitted work, so the
    /// buffer is ready without an explicit fence or read-back.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Copy the tensor back to the CPU (the deferred read-back a CPU consumer
    /// pays, instead of the element paying it for every frame): copy into a
    /// `MAP_READ` staging buffer, map, and return the little-endian f32 bytes.
    pub fn read_back(&self) -> Result<Vec<u8>, G2gError> {
        let encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        self.staging.read_back(
            &self.device,
            &self.queue,
            encoder,
            &self.buffer,
            self.len as u64,
        )
    }
}

impl WgpuBufferKeepAlive for WgpuBufferOwner {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl AsyncElement for WgpuPreprocess {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        input_formats()
            .iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(*format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    /// Native `DerivedOutput`: a readable format at fixed geometry in, the matching
    /// `[1, 3, H, W]` f32 tensor out. Other input yields an empty set, so the
    /// solver rejects it at negotiation time.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::RawVideo {
                format,
                width: Dim::Fixed(w),
                height: Dim::Fixed(h),
                ..
            } if geometry_ok(*format, *w) => CapsSet::one(Caps::Tensor {
                dtype: TensorDType::F32,
                shape: TensorShape::new([1, 3, *h, *w]),
                layout: TensorLayout::Nchw,
            }),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            colorimetry,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !geometry_ok(*format, *w) {
            return Err(G2gError::CapsMismatch);
        }
        if (self.width, self.height, self.format) != (*w, *h, *format) {
            self.drop_sized_gpu_resources();
        }
        self.width = *w;
        self.height = *h;
        self.format = *format;
        self.colorimetry = *colorimetry;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
    fn gpu_device(&self) -> Option<g2g_core::memory::GpuDevice> {
        self.upload_device.declared()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        WGPU_PREPROCESS_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "gpu-output" => {
                self.gpu_output = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
            "device-id" | "vendor" => {
                self.upload_device
                    .set_property(name, &value)
                    .ok_or(PropError::Unknown)??;
                self.gpu = None;
                Ok(())
            }
            #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
            "import-adapter" => {
                let text = value.as_str().ok_or(PropError::Type)?;
                self.import_adapter = g2g_plugins::dmabufwgpu::ImportAdapter::from_name(text)
                    .ok_or(PropError::Value)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "gpu-output" => Some(PropValue::Bool(self.gpu_output)),
            #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
            "device-id" | "vendor" => self.upload_device.get_property(name),
            #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
            "import-adapter" => Some(PropValue::Str(self.import_adapter.name().into())),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let domain = match &frame.domain {
                        // System input: upload the NV12 bytes to a storage buffer
                        // and run the compute on the element's own device.
                        MemoryDomain::System(slice) => {
                            self.ensure_gpu().await?;
                            // GPU-output mode keeps the tensor on the device
                            // (M215); otherwise read it back to system memory.
                            if self.gpu_output {
                                MemoryDomain::WgpuBuffer(self.dispatch_gpu(slice.as_slice())?)
                            } else {
                                MemoryDomain::System(SystemSlice::from_boxed(
                                    self.dispatch(slice.as_slice())?,
                                ))
                            }
                        }
                        // Surface-import (M217): the NV12 frame is already a GPU
                        // texture. Adopt its device and sample it directly, no
                        // CPU upload. A foreign keep-alive we cannot bind.
                        MemoryDomain::WgpuTexture(owned) => {
                            let any = owned.keep_alive().as_any();
                            if let Some(owner) = any.downcast_ref::<WgpuNv12Texture>() {
                                self.dispatch_nv12_texture(owner)?
                            } else if let Some(domain) = self.try_dispatch_rgba(any)? {
                                // M304: already-RGB texture from the Android decode path.
                                domain
                            } else {
                                return Err(G2gError::UnsupportedDomain);
                            }
                        }
                        // dma-buf import (M990): the NV12 frame is a dma-buf from a
                        // capture / decode path. Import it into a Vulkan buffer that
                        // aliases the same memory and bind that, no CPU upload.
                        #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
                        MemoryDomain::DmaBuf(dmabuf) => self.dispatch_dmabuf(dmabuf).await?,
                        _ => return Err(G2gError::UnsupportedDomain),
                    };
                    let new_caps = self.tensor_caps();
                    if self.last_caps.as_ref() != Some(&new_caps) {
                        out.push(PipelinePacket::CapsChanged(new_caps.clone()))
                            .await?;
                        self.last_caps = Some(new_caps);
                    }
                    let tensor = Frame {
                        domain,
                        // preprocessing is per-frame: the tensor inherits the
                        // source timing so glass-to-glass latency stays traceable.
                        timing: frame.timing,
                        sequence: self.emitted,
                        meta: Default::default(),
                    };
                    self.emitted += 1;
                    out.push(PipelinePacket::DataFrame(tensor)).await?;
                }
                PipelinePacket::CapsChanged(c) => {
                    // The runner calls `configure_pipeline` with the new input
                    // first, so `c` is this element's solved output tensor caps.
                    out.push(PipelinePacket::CapsChanged(c.clone())).await?;
                    self.last_caps = Some(c);
                }
                PipelinePacket::Flush => {
                    out.push(PipelinePacket::Flush).await?;
                }
                // Segment is a timing marker: forward unchanged.
                PipelinePacket::Segment(seg) => {
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                // stateless per-frame conversion: nothing to drain.
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

/// Whether the tensor stays GPU-resident, so a `gst-launch` line can pick the
/// keep-on-GPU path without the builder.
const GPU_OUTPUT_PROP: PropertySpec = PropertySpec::new(
    "gpu-output",
    PropKind::Bool,
    "emit the tensor as a GPU buffer instead of reading it back to system memory",
);

#[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
const DEVICE_ID_PROP: PropertySpec = PropertySpec::new(
    "device-id",
    PropKind::Int,
    "HIP or CUDA ordinal of the GPU system-memory frames are uploaded to, \
     -1 with vendor unknown for the high-performance GPU",
)
.with_default("-1")
.with_range("-1", "2147483647");

#[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
const VENDOR_PROP: PropertySpec = PropertySpec::new(
    "vendor",
    PropKind::Str,
    "vendor of the GPU system-memory frames are uploaded to, unknown tries AMD then NVIDIA",
)
.with_default("unknown")
.with_enum_values("unknown | amd | nvidia");

static WGPU_PREPROCESS_PROPS: &[PropertySpec] = &[
    GPU_OUTPUT_PROP,
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    g2g_plugins::dmabufwgpu::IMPORT_ADAPTER_PROP,
    #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
    DEVICE_ID_PROP,
    #[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
    VENDOR_PROP,
];

/// Every readable raw format at any geometry in; no source template, because the
/// output tensor's shape follows the negotiated input geometry.
#[cfg(feature = "launch")]
impl g2g_core::PadTemplates for WgpuPreprocess {
    fn pad_templates() -> Vec<g2g_core::PadTemplate> {
        let formats = input_formats().iter().copied().map(any_geometry).collect();
        Vec::from([g2g_core::PadTemplate::sink(CapsSet::from_alternatives(
            formats,
        ))])
    }
}

/// Whether a wgpu adapter is available on this host. Tests skip gracefully
/// when no GPU is present, like the other hardware-gated elements.
pub async fn gpu_available() -> bool {
    g2g_plugins::gpu::new_wgpu_instance(wgpu::InstanceDescriptor::new_without_display_handle())
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .is_ok()
}

/// Map any wgpu request/poll error to a structured hardware failure.
fn gpu_err<E>(_e: E) -> G2gError {
    G2gError::Hardware(HardwareError::Other)
}

async fn high_performance_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, G2gError> {
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .map_err(gpu_err)
}

#[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
async fn adapter_of(
    instance: &wgpu::Instance,
    device: &g2g_plugins::hipdeviceid::HipDeviceChoice,
) -> Result<wgpu::Adapter, G2gError> {
    let bus_id = device.open()?.pci_bus_id()?;
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    adapters
        .into_iter()
        .find(|adapter| {
            adapter
                .get_info()
                .device_pci_bus_id
                .eq_ignore_ascii_case(&bus_id)
        })
        .ok_or_else(|| {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category("WgpuPreprocess"),
                "no wgpu adapter is at PCI {bus_id}, the bus id of {device:?}"
            );
            G2gError::Hardware(HardwareError::Wgpu)
        })
}

async fn build_gpu(
    adapter: &wgpu::Adapter,
    width: u32,
    height: u32,
    format: RawVideoFormat,
    colorimetry: Colorimetry,
) -> Result<Gpu, G2gError> {
    let source = shader_for(format).ok_or(G2gError::CapsMismatch)?;
    let input_layout = InputLayout::tight(format, width, height)?;
    let input_len = format
        .unpadded_frame_bytes(width, height)
        .ok_or(G2gError::CapsMismatch)? as usize;

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default())
        .await
        .map_err(gpu_err)?;

    let area = width as usize * height as usize;
    // The shader reads the frame as `array<u32>`, so the buffer is a whole
    // number of words.
    let input_padded = input_len.div_ceil(4) * 4;
    let out_bytes = 3 * area * 4;

    let input_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pixels-in"),
        size: input_padded as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgb-tensor-out"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let dims_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dims"),
        size: DIMS_BYTES as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &dims_buf,
        0,
        &dims_bytes(width, height, input_layout, colorimetry),
    );

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("yuv-rgb-normalize"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("yuv-rgb-normalize"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let layout = pipeline.get_bind_group_layout(0);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("yuv-rgb-binding"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: dims_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    Ok(Gpu {
        device,
        queue,
        pipeline,
        bind_group,
        dims_buf,
        input_buf,
        out_buf,
        staging: Arc::default(),
        pool: TensorPool::default(),
        layout: input_layout,
        input_len,
        out_bytes,
    })
}

/// Size of the `Dims` uniform: six `u32` plus the six `f32` weights, already
/// the 16-byte multiple WGSL gives a uniform struct.
const DIMS_BYTES: usize = 48;

const DIMS_WEIGHTS_OFFSET: usize = 24;

/// The `Dims` uniform every pipeline binds, laid out as the WGSL struct
/// `dims_struct!` declares: the frame geometry, where the input pixels sit in
/// their buffer, then the YUV -> RGB weights `colorimetry` resolves to. The
/// texture pipelines read only the geometry and the weights.
fn dims_bytes(
    width: u32,
    height: u32,
    layout: InputLayout,
    colorimetry: Colorimetry,
) -> [u8; DIMS_BYTES] {
    let weights = YuvToRgbWeights::new(colorimetry);
    let mut dims = [0u8; DIMS_BYTES];
    let geometry = [
        width,
        height,
        layout.stride,
        layout.base,
        layout.chroma_stride,
        layout.chroma_base,
    ];
    for (slot, value) in dims.as_chunks_mut::<4>().0.iter_mut().zip(geometry) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    let floats = [
        weights.luma_gain,
        weights.luma_floor,
        weights.red_from_cr,
        weights.green_from_cb,
        weights.green_from_cr,
        weights.blue_from_cb,
    ];
    for (slot, value) in dims[DIMS_WEIGHTS_OFFSET..]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(floats)
    {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    dims
}

/// Build the import resources on an already-existing device: the one the incoming
/// frame's GPU memory lives on (a texture) or the one that can import its fd (a
/// dma-buf). Unlike [`build_gpu`] it requests no adapter / device, and allocates
/// no input buffer, because the input arrives with the frame. `shader` picks what
/// that input is: `TEX_SHADER` for an NV12 texture, the imported dma-buf
/// buffer's format shader (see [`shader_for`]), `TEX_SHADER_RGBA` for an
/// already-RGB texture.
#[allow(clippy::too_many_arguments)]
fn build_import_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    colorimetry: Colorimetry,
    shader: &str,
    label: &str,
) -> ImportGpu {
    let area = width as usize * height as usize;
    let out_bytes = 3 * area * 4;

    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgb-tensor-out"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let dims_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dims"),
        size: DIMS_BYTES as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // A dma-buf frame rewrites this per dispatch with its own stride / offset.
    queue.write_buffer(
        &dims_buf,
        0,
        &dims_bytes(width, height, InputLayout::TEXTURE, colorimetry),
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    ImportGpu {
        device: device.clone(),
        queue: queue.clone(),
        pipeline,
        dims_buf,
        out_buf,
        staging: Arc::default(),
        pool: TensorPool::default(),
        out_bytes,
    }
}

/// Stand-in for a GPU NV12 decoder until one lands: upload tight NV12
/// system bytes to a GPU R8Uint texture of `gpu::packed_nv12_extent` on a fresh
/// wgpu device, and return it as the `MemoryDomain::WgpuTexture` domain
/// [`WgpuPreprocess`] surface-imports. A real GPU decoder
/// (`DmaBuf`/`D3D11Texture`/CUDA import) produces this domain directly; this
/// exists so the surface-import path is exercisable end-to-end.
pub async fn nv12_to_gpu_texture(
    nv12: &[u8],
    width: u32,
    height: u32,
) -> Result<MemoryDomain, G2gError> {
    let format = RawVideoFormat::Nv12;
    let frame_bytes = format
        .unpadded_frame_bytes(width, height)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or(G2gError::CapsMismatch)?;
    if nv12.len() < frame_bytes {
        return Err(G2gError::CapsMismatch);
    }
    let (texture_width, texture_height) = packed_nv12_extent(width, height);
    let chroma_plane = (
        format.plane_offset(1, width, height),
        format.plane_stride(1, width),
        format.plane_rows(1, height),
    );
    let (Some(chroma_offset), Some(chroma_stride), Some(chroma_rows)) = chroma_plane else {
        return Err(G2gError::CapsMismatch);
    };

    let instance =
        g2g_plugins::gpu::new_wgpu_instance(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .map_err(gpu_err)?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default())
        .await
        .map_err(gpu_err)?;

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nv12-surface"),
        size: wgpu::Extent3d {
            width: texture_width,
            height: texture_height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    // The luma rows are one byte narrower than the texture at an odd width, so
    // each plane is its own region. write_texture has no 256-byte bytes_per_row
    // constraint (it stages internally), so the unaligned widths are fine.
    for (bytes, origin_row, region_width, rows) in [
        (nv12, 0, width, height),
        (
            &nv12[chroma_offset as usize..],
            height,
            chroma_stride,
            chroma_rows,
        ),
    ] {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: origin_row,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(region_width),
                rows_per_image: Some(rows),
            },
            wgpu::Extent3d {
                width: region_width,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
    }

    let owner = WgpuNv12Texture::new(device, queue, texture);
    Ok(MemoryDomain::WgpuTexture(OwnedWgpuTexture::new(
        width,
        height,
        std::sync::Arc::new(owner),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_grayscale_is_linear_luma() {
        // neutral chroma (128,128) -> R=G=B = (Y-16)*1.164383/255
        let nv12 = [16u8, 235, 126, 100, 128, 128];
        let t = nv12_to_rgb_tensor(&nv12, 2, 2);
        // R, G, B planes are identical for grayscale.
        assert!((t[0] - 0.0).abs() < 1e-4, "Y=16 -> 0");
        assert!((t[1] - 1.0).abs() < 1e-4, "Y=235 -> 1");
        for plane in 0..3 {
            for px in 0..4 {
                assert!(
                    (t[plane * 4 + px] - t[px]).abs() < 1e-6,
                    "grayscale planes equal"
                );
            }
        }
    }

    #[test]
    fn yuyv_reference_grayscale_is_linear_luma() {
        // one pixel pair with neutral chroma: Y0=16 -> 0, Y1=235 -> 1, R=G=B.
        let yuyv = [16u8, 128, 235, 128];
        let t = yuyv_to_rgb_tensor(&yuyv, 2, 1);
        assert!((t[0] - 0.0).abs() < 1e-4, "Y=16 -> 0");
        assert!((t[1] - 1.0).abs() < 1e-4, "Y=235 -> 1");
        for plane in 0..3 {
            for px in 0..2 {
                assert!(
                    (t[plane * 2 + px] - t[px]).abs() < 1e-6,
                    "grayscale planes equal"
                );
            }
        }
        // The same picture as NV12 gives the same tensor, so the two references
        // agree on the colour math and only differ in where the bytes sit.
        let nv12 = [16u8, 235, 128, 128];
        assert_eq!(t, nv12_to_rgb_tensor(&nv12, 2, 1));
    }

    #[test]
    fn intercept_narrows_the_readable_formats_and_rejects_others() {
        let e = WgpuPreprocess::new();
        let raw = |format| Caps::RawVideo {
            format,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert_eq!(
            e.intercept_caps(&raw(RawVideoFormat::Nv12)),
            Ok(raw(RawVideoFormat::Nv12))
        );
        assert_eq!(
            e.intercept_caps(&raw(RawVideoFormat::Yuyv)),
            Ok(raw(RawVideoFormat::Yuyv))
        );
        assert_eq!(
            e.intercept_caps(&raw(RawVideoFormat::Rgba8)),
            Ok(raw(RawVideoFormat::Rgba8))
        );
        assert_eq!(
            e.intercept_caps(&raw(RawVideoFormat::I420)),
            Err(G2gError::CapsMismatch)
        );
    }

    #[test]
    fn configure_takes_yuyv_at_odd_height_but_not_odd_width() {
        let yuyv = |w, h| Caps::RawVideo {
            format: RawVideoFormat::Yuyv,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut e = WgpuPreprocess::new();
        // 4:2:2 subsamples horizontally only, so an odd row count is fine.
        assert!(e.configure_pipeline(&yuyv(640, 481)).is_ok());
        assert_eq!(e.format, RawVideoFormat::Yuyv);
        assert_eq!(
            WgpuPreprocess::new()
                .configure_pipeline(&yuyv(641, 480))
                .err(),
            Some(G2gError::CapsMismatch),
            "an odd width has no complete pixel pair"
        );
    }

    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    #[test]
    fn an_odd_nv12_dmabuf_stride_has_to_hold_the_chroma_row() {
        let format = RawVideoFormat::Nv12;
        let (width, height) = (7, 5);
        let luma_row = format.plane_stride(0, width).unwrap();
        let chroma_row = format.plane_stride(1, width).unwrap();
        assert!(!dmabuf_stride_holds_every_row(format, width, luma_row));
        assert!(dmabuf_stride_holds_every_row(format, width, chroma_row));
        let layout = InputLayout::uniform(chroma_row, 0, height).unwrap();
        assert_eq!(layout.chroma_stride, chroma_row);
        assert_eq!(layout.chroma_base, chroma_row * height);
    }

    /// The import-adapter knob is settable by name, defaults to the choice a
    /// GPU-exported dma-buf needs, and refuses an unknown value.
    #[cfg(all(target_os = "linux", feature = "dmabuf-wgpu"))]
    #[test]
    fn import_adapter_property_round_trips() {
        let mut e = WgpuPreprocess::new();
        assert!(WGPU_PREPROCESS_PROPS
            .iter()
            .any(|p| p.name == "import-adapter"));
        assert_eq!(
            e.get_property("import-adapter"),
            Some(PropValue::Str("high-performance".into()))
        );
        e.set_property("import-adapter", PropValue::Str("integrated".into()))
            .expect("integrated is a valid choice");
        assert_eq!(
            e.import_adapter,
            g2g_plugins::dmabufwgpu::ImportAdapter::Integrated
        );
        assert_eq!(
            e.set_property("import-adapter", PropValue::Str("magic".into())),
            Err(PropError::Value)
        );
    }

    /// The matrix comes from the caps, not a constant. A BT.709 stream
    /// and a BT.601 one decode the same bytes to different colours, and the
    /// BT.709 result is the one BT.709's own weights predict.
    #[test]
    fn the_matrix_follows_the_caps_colorimetry() {
        // A strongly red pixel pair: neutral chroma would convert identically
        // under every matrix, so the chroma has to be off-centre to see this.
        let nv12 = [180u8, 180, 180, 180, 90, 200];
        let untagged = nv12_to_rgb_tensor(&nv12, 2, 2);
        let bt709 = nv12_to_rgb_tensor_tagged(&nv12, 2, 2, Colorimetry::BT709);
        assert_ne!(
            untagged, bt709,
            "BT.601 and BT.709 weight chroma differently"
        );

        let weights = YuvToRgbWeights::new(Colorimetry::BT709);
        let expected = yuv_rgb(
            &weights,
            f32::from(nv12[0]),
            f32::from(nv12[4]) - CHROMA_NEUTRAL,
            f32::from(nv12[5]) - CHROMA_NEUTRAL,
        );
        let area = 4;
        assert_eq!([bt709[0], bt709[area], bt709[2 * area]], expected);
    }

    /// An untagged stream converts exactly as an explicitly BT.601 one, which
    /// is what keeps every existing GPU-vs-host comparison valid.
    #[test]
    fn an_untagged_stream_reads_as_bt601() {
        let nv12 = [16u8, 235, 126, 100, 90, 200];
        assert_eq!(
            nv12_to_rgb_tensor(&nv12, 2, 2),
            nv12_to_rgb_tensor_tagged(&nv12, 2, 2, Colorimetry::BT601)
        );
    }

    /// The uniform the shaders read has to lay the weights out where the WGSL
    /// struct declares them: six `u32` of geometry, then the six floats.
    #[test]
    fn the_dims_uniform_carries_the_caps_weights() {
        let layout = InputLayout::tight(RawVideoFormat::Nv12, 641, 481).unwrap();
        let bytes = dims_bytes(641, 481, layout, Colorimetry::BT709);
        let word_at = |offset: usize| {
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
        };
        let float_at = |offset: usize| {
            f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
        };
        let weights = YuvToRgbWeights::new(Colorimetry::BT709);
        assert_eq!(word_at(0), 641, "width first");
        assert_eq!(word_at(8), 641, "an odd luma row is the width");
        assert_eq!(word_at(16), 642, "the chroma row holds the last pair");
        assert_eq!(word_at(20), 641 * 481, "chroma follows the luma plane");
        assert_eq!(float_at(24), weights.luma_gain);
        assert_eq!(float_at(28), weights.luma_floor);
        assert_eq!(float_at(32), weights.red_from_cr);
        assert_eq!(float_at(44), weights.blue_from_cb);
        // BT.601's uniform differs, so the shader really sees the caps.
        assert_ne!(bytes, dims_bytes(641, 481, layout, Colorimetry::BT601));
    }

    /// The colorimetry reaches the element from the negotiated caps.
    #[test]
    fn configure_takes_the_colorimetry_from_the_caps() {
        let mut e = WgpuPreprocess::new();
        e.configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(64),
            height: Dim::Fixed(48),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: Colorimetry::BT709,
            pixel_aspect: g2g_core::PixelAspect::Any,
        })
        .expect("a tagged NV12 stream configures");
        assert_eq!(e.colorimetry, Colorimetry::BT709);
    }

    #[test]
    fn configure_takes_odd_nv12_geometry() {
        let mut e = WgpuPreprocess::new();
        let odd = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(3),
            height: Dim::Fixed(5),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        e.configure_pipeline(&odd)
            .expect("the storage-buffer path reads an odd NV12 size");
        assert!(e.configured);
    }

    // A 3x3 frame in the tight layout: 9 luma bytes, then two chroma rows of two
    // Cb,Cr pairs each, so the chroma row is 4 bytes against a 3-byte luma row.
    #[test]
    fn reference_reads_the_tight_chroma_row_at_an_odd_width() {
        let (width, height) = (3usize, 3usize);
        let luma = [100u8; 9];
        let chroma = [60u8, 200, 70, 190, 80, 180, 90, 170];
        let nv12: Vec<u8> = luma.iter().chain(&chroma).copied().collect();
        let tensor = nv12_to_rgb_tensor(&nv12, width, height);
        let weights = YuvToRgbWeights::new(Colorimetry::UNKNOWN);
        let area = width * height;
        let pixel = |index: usize| {
            [
                tensor[index],
                tensor[area + index],
                tensor[2 * area + index],
            ]
        };
        let expected = |pair: usize| {
            yuv_rgb(
                &weights,
                f32::from(luma[0]),
                f32::from(chroma[2 * pair]) - CHROMA_NEUTRAL,
                f32::from(chroma[2 * pair + 1]) - CHROMA_NEUTRAL,
            )
        };
        assert_eq!(pixel(2), expected(1), "last column of the first row");
        assert_eq!(pixel(6), expected(2), "first column of the last row");
        assert_eq!(pixel(8), expected(3), "last column of the last row");
    }
}
