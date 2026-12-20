// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::Arc;

use g2g_core::{G2gError, OwnedHipBuffer};
use g2g_plugins::hip::{
    HipDevice, HipEvent, HipKernel, HipKernelModule, HipMemoryPool, HipStream, KernelArgument,
};

use super::{ChannelNormalization, CropRow, Picture};
use crate::tensor_bytes::{F32_BYTES, RGB_CHANNELS};

const BLOCK_SIZE: u32 = 16;

// the same sampling as the CPU path's `sample_region` and `sample_bilinear`
const CROP_KERNEL: &str = r#"
__device__ float channel_at(const unsigned char* picture, unsigned int offset, unsigned int stride,
                            unsigned int bytes_per_pixel, unsigned int column, unsigned int line,
                            unsigned int channel) {
    return (float)picture[offset + line * stride + column * bytes_per_pixel + channel];
}

extern "C" __global__ void crop_region(
    const unsigned char* picture, float* tensor,
    unsigned int picture_width, unsigned int picture_height,
    unsigned int offset, unsigned int stride, unsigned int bytes_per_pixel,
    unsigned int row, unsigned int tensor_width, unsigned int tensor_height,
    float centre_x, float centre_y, float region_width, float region_height,
    float turn_sin, float turn_cos, unsigned int content_width,
    float mean_red, float mean_green, float mean_blue,
    float deviation_red, float deviation_green, float deviation_blue) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= tensor_width || y >= tensor_height) {
        return;
    }
    unsigned int plane = tensor_width * tensor_height;
    float* first = tensor + (size_t)row * 3u * plane + y * tensor_width + x;
    if (x >= content_width) {
        first[0] = 0.0f;
        first[plane] = 0.0f;
        first[2u * plane] = 0.0f;
        return;
    }
    float u = ((float)x + 0.5f) / (float)content_width;
    float v = ((float)y + 0.5f) / (float)tensor_height;
    float local_x = (u - 0.5f) * region_width;
    float local_y = (v - 0.5f) * region_height;
    float source_x = centre_x + local_x * turn_cos - local_y * turn_sin;
    float source_y = centre_y + local_x * turn_sin + local_y * turn_cos;
    float max_x = (float)(picture_width - 1u);
    float max_y = (float)(picture_height - 1u);
    float px = fminf(fmaxf(source_x - 0.5f, 0.0f), max_x);
    float py = fminf(fmaxf(source_y - 0.5f, 0.0f), max_y);
    unsigned int left = (unsigned int)floorf(px);
    unsigned int top = (unsigned int)floorf(py);
    unsigned int right = min(left + 1u, picture_width - 1u);
    unsigned int bottom = min(top + 1u, picture_height - 1u);
    float fraction_x = px - (float)left;
    float fraction_y = py - (float)top;
    float means[3] = {mean_red, mean_green, mean_blue};
    float deviations[3] = {deviation_red, deviation_green, deviation_blue};
    for (unsigned int channel = 0; channel < 3u; channel++) {
        float upper = channel_at(picture, offset, stride, bytes_per_pixel, left, top, channel) * (1.0f - fraction_x)
            + channel_at(picture, offset, stride, bytes_per_pixel, right, top, channel) * fraction_x;
        float lower = channel_at(picture, offset, stride, bytes_per_pixel, left, bottom, channel) * (1.0f - fraction_x)
            + channel_at(picture, offset, stride, bytes_per_pixel, right, bottom, channel) * fraction_x;
        float value = (upper * (1.0f - fraction_y) + lower * fraction_y) / 255.0f;
        first[channel * plane] = (value - means[channel]) / deviations[channel];
    }
}
"#;

#[derive(Debug)]
pub(super) struct HipCrop {
    device: Arc<HipDevice>,
    stream: HipStream,
    kernel: HipKernel,
    pool: HipMemoryPool,
}

impl HipCrop {
    fn open(picture: &OwnedHipBuffer) -> Result<Self, G2gError> {
        let device = HipDevice::open(picture.vendor, picture.device_ordinal)?;
        let module = HipKernelModule::compile(&device, CROP_KERNEL, &[])?;
        Ok(HipCrop {
            stream: HipStream::new(&device)?,
            kernel: module.kernel("crop_region")?,
            pool: HipMemoryPool::new(&device, 0),
            device,
        })
    }

    // opens on the picture's device, and again when a frame arrives on another one
    pub(super) fn on_device_of<'a>(
        cached: &'a mut Option<HipCrop>,
        picture: &OwnedHipBuffer,
    ) -> Result<&'a mut HipCrop, G2gError> {
        let crop = match cached.take() {
            Some(crop)
                if (crop.device.vendor(), crop.device.ordinal())
                    == (picture.vendor, picture.device_ordinal) =>
            {
                crop
            }
            _ => HipCrop::open(picture)?,
        };
        Ok(cached.insert(crop))
    }

    pub(super) fn crop(
        &mut self,
        picture_buffer: &OwnedHipBuffer,
        picture: Picture,
        rows: &[CropRow],
        (tensor_width, tensor_height): (usize, usize),
        normalization: &ChannelNormalization,
    ) -> Result<OwnedHipBuffer, G2gError> {
        let row_bytes = picture.width * picture.bytes_per_pixel;
        let (offset, stride) = match picture_buffer
            .plane_layout()
            .and_then(|layout| layout.plane(0))
        {
            Some(plane) => (plane.offset, plane.stride),
            None => (0, row_bytes),
        };
        let picture_end = stride
            .checked_mul(picture.height - 1)
            .and_then(|rows_before_last| rows_before_last.checked_add(offset))
            .and_then(|last_row| last_row.checked_add(row_bytes));
        let fits = stride >= row_bytes && picture_end.is_some_and(|end| end <= picture_buffer.len);
        if !fits {
            return Err(G2gError::CapsMismatch);
        }
        let row_tensor_bytes = RGB_CHANNELS * tensor_width * tensor_height * F32_BYTES;
        let tensor_bytes = rows.len() * row_tensor_bytes;
        if self.pool.size() < tensor_bytes {
            let capacity = rows.len().next_power_of_two() * row_tensor_bytes;
            self.pool = HipMemoryPool::new(&self.device, capacity);
        }
        let mut tensor = self.pool.acquire()?;
        let narrow = |value: usize| u32::try_from(value).map_err(|_| G2gError::CapsMismatch);
        let grid = [
            narrow(tensor_width)?.div_ceil(BLOCK_SIZE),
            narrow(tensor_height)?.div_ceil(BLOCK_SIZE),
            1,
        ];
        for (
            row,
            CropRow {
                region,
                content_width,
            },
        ) in rows.iter().enumerate()
        {
            let (turn_sin, turn_cos) = region.angle_sin_cos();
            let [mean_red, mean_green, mean_blue] = normalization.mean;
            let [deviation_red, deviation_green, deviation_blue] = normalization.standard_deviation;
            self.stream.launch(
                &self.kernel,
                grid,
                [BLOCK_SIZE, BLOCK_SIZE, 1],
                &[
                    KernelArgument::Read(picture_buffer),
                    KernelArgument::Write(&mut tensor),
                    KernelArgument::U32(narrow(picture.width)?),
                    KernelArgument::U32(narrow(picture.height)?),
                    KernelArgument::U32(narrow(offset)?),
                    KernelArgument::U32(narrow(stride)?),
                    KernelArgument::U32(narrow(picture.bytes_per_pixel)?),
                    KernelArgument::U32(narrow(row)?),
                    KernelArgument::U32(narrow(tensor_width)?),
                    KernelArgument::U32(narrow(tensor_height)?),
                    KernelArgument::F32(region.centre_x),
                    KernelArgument::F32(region.centre_y),
                    KernelArgument::F32(region.width),
                    KernelArgument::F32(region.height),
                    KernelArgument::F32(turn_sin),
                    KernelArgument::F32(turn_cos),
                    KernelArgument::U32(narrow(*content_width)?),
                    KernelArgument::F32(mean_red),
                    KernelArgument::F32(mean_green),
                    KernelArgument::F32(mean_blue),
                    KernelArgument::F32(deviation_red),
                    KernelArgument::F32(deviation_green),
                    KernelArgument::F32(deviation_blue),
                ],
            )?;
        }
        let ready = HipEvent::new(&self.device)?;
        self.stream.record(&ready)?;
        tensor.into_buffer(ready, tensor_bytes)
    }
}
