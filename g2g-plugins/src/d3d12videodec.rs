// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::mem::{size_of_val, ManuallyDrop};

use windows::core::{Interface, GUID};
use windows::Win32::Foundation::{CloseHandle, HANDLE, LUID};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11VideoDevice, D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_VIDEO_DECODER_DESC,
};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource, D3D12_BOX, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_VIDEO_DECODE_READ, D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE,
    D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_TYPE, DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709, DXGI_FORMAT,
    DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_FORMAT_UNKNOWN, DXGI_RATIONAL, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
use windows::Win32::Media::MediaFoundation::{
    ID3D12VideoDecodeCommandList, ID3D12VideoDecoder, ID3D12VideoDecoderHeap, ID3D12VideoDevice,
    D3D12_BITSTREAM_ENCRYPTION_TYPE_NONE, D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT,
    D3D12_FEATURE_VIDEO_DECODE_SUPPORT, D3D12_VIDEO_DECODER_DESC, D3D12_VIDEO_DECODER_HEAP_DESC,
    D3D12_VIDEO_DECODE_ARGUMENT_TYPE_INVERSE_QUANTIZATION_MATRIX,
    D3D12_VIDEO_DECODE_ARGUMENT_TYPE_PICTURE_PARAMETERS,
    D3D12_VIDEO_DECODE_ARGUMENT_TYPE_SLICE_CONTROL, D3D12_VIDEO_DECODE_COMPRESSED_BITSTREAM,
    D3D12_VIDEO_DECODE_CONFIGURATION,
    D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_HEIGHT_ALIGNMENT_MULTIPLE_32_REQUIRED,
    D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_REFERENCE_ONLY_ALLOCATIONS_REQUIRED,
    D3D12_VIDEO_DECODE_CONVERSION_ARGUMENTS, D3D12_VIDEO_DECODE_FRAME_ARGUMENT,
    D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS, D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS,
    D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0, D3D12_VIDEO_DECODE_PROFILE_H264,
    D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN, D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10,
    D3D12_VIDEO_DECODE_REFERENCE_FRAMES, D3D12_VIDEO_DECODE_SUPPORT_FLAG_SUPPORTED,
    D3D12_VIDEO_DECODE_TIER_2, D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_FIELD_BASED,
    D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_NONE,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

use crate::annexb::START_CODE_PREFIX;
use crate::av1dpb::{
    Av1Op, Av1Picture, Av1PictureSlots, Av1References, MALFORMED_AV1_FRAME_HEADER,
};
use crate::av1frameheader::{
    av1_tile_layout, Av1FrameHeader, Av1SequenceHeader, AV1_NUM_REF_FRAMES,
};
use crate::d3d11device::create_device;
use crate::displayorder::double_field_rows;
pub use crate::displayorder::{FieldParity, PictureMeta};
use crate::dxva::{
    h264_picture_parameters, h264_scaling_matrices, DxvaH264Picture, DxvaSliceShort, DxvaStruct,
};
use crate::dxvaav1::{av1_picture_parameters, av1_tiles};
use crate::dxvah265::{h265_picture_parameters, h265_scaling_matrices, DXVA_H265_REFERENCE_FRAMES};
use crate::gpu::{GpuContext, WgpuNv12Texture};
use crate::h264dpb::{
    chroma_rectangle, h264_dpb_slots, h264_visible_picture, H264DpbState, H264Picture,
    H264PictureSlots,
};
use crate::h264parse::H264Sps;
use crate::h265dpb::{h265_visible_picture, H265PictureSlots, H265References, H265_DPB_FULL};
use crate::h265parametersets::{H265ParameterSets, H265Picture, H265Sps};
use crate::hardwaredec::{Av1, HardwareCodec, HardwareDec, HardwareDecoder, H264, H265};
use crate::streamrefused::StreamRefused;
use crate::texturepool::take_from_pool;
use alloc::boxed::Box;
use g2g_core::g2g_error;
use g2g_core::log::Target;
use g2g_core::memory::{DomainSet, MemoryDomainKind, OwnedWgpuTexture, SystemSlice};
use g2g_core::meta::CropRectangle;
use g2g_core::runtime::block_on;
use g2g_core::{ElementMetadata, G2gError, MemoryDomain};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum D3D12VideoError {
    NoD3D12Adapter,
    DecodeUnsupported(&'static str),
    StreamRefused(&'static str),
    CallFailed(i32),
    DeviceLost,
}

impl From<windows::core::Error> for D3D12VideoError {
    fn from(error: windows::core::Error) -> Self {
        D3D12VideoError::CallFailed(error.code().0)
    }
}

impl From<StreamRefused> for D3D12VideoError {
    fn from(refused: StreamRefused) -> Self {
        D3D12VideoError::StreamRefused(refused.0)
    }
}

// windows events are kernel handles that stay open until closed
#[derive(Debug)]
struct FenceEvent(HANDLE);

// SAFETY: a windows event handle is a process-wide kernel object, valid on any thread.
unsafe impl Send for FenceEvent {}

impl Drop for FenceEvent {
    fn drop(&mut self) {
        // SAFETY: the handle came from `CreateEventW` and is closed once, here.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

pub struct D3D12DecodeDevice {
    device: ID3D12Device,
    video_device: ID3D12VideoDevice,
    d3d11_video_device: ID3D11VideoDevice,
    wgpu_queue: ID3D12CommandQueue,
    decode_queue: ID3D12CommandQueue,
    decode_allocators: Vec<ID3D12CommandAllocator>,
    command_list: ID3D12VideoDecodeCommandList,
    decode_fence: ID3D12Fence,
    decode_fence_value: u64,
    copy_queue: ID3D12CommandQueue,
    copy_allocator: ID3D12CommandAllocator,
    copy_list: ID3D12GraphicsCommandList,
    completion_fence: ID3D12Fence,
    completion_fence_value: u64,
    wgpu_fence: ID3D12Fence,
    wgpu_fence_value: u64,
    fence_event: FenceEvent,
    // wgpu-hal unloads d3d12.dll when its last device drops
    gpu: GpuContext,
}

impl core::fmt::Debug for D3D12DecodeDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("D3D12DecodeDevice")
            .field("adapter", &self.gpu.adapter.get_info().name)
            .finish_non_exhaustive()
    }
}

const DECODES_IN_FLIGHT: usize = 4;

// wgpu gates views of a P010 texture's planes behind the second one
const TEN_BIT_TEXTURE_FEATURES: wgpu::Features =
    wgpu::Features::TEXTURE_FORMAT_P010.union(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);

pub async fn open_d3d12_decode_device() -> Result<D3D12DecodeDevice, D3D12VideoError> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::DX12;
    let instance = crate::gpu::new_wgpu_instance(descriptor);
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .map_err(|_| D3D12VideoError::NoD3D12Adapter)?;
    if !adapter
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_NV12)
    {
        return Err(D3D12VideoError::NoD3D12Adapter);
    }
    let required_features =
        wgpu::Features::TEXTURE_FORMAT_NV12 | (adapter.features() & TEN_BIT_TEXTURE_FEATURES);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("g2g-d3d12-decode"),
            required_features,
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .map_err(|_| D3D12VideoError::NoD3D12Adapter)?;
    // SAFETY: the handles are cloned out (an AddRef each) and the guard dropped
    // before any wgpu call, and nothing here destroys them.
    let (raw_device, wgpu_queue) = unsafe {
        let hal = device
            .as_hal::<wgpu_hal::api::Dx12>()
            .ok_or(D3D12VideoError::NoD3D12Adapter)?;
        (hal.raw_device().clone(), hal.raw_queue().clone())
    };
    // WARP, the software adapter of a machine without a GPU, has no video interface
    let video_device: ID3D12VideoDevice = raw_device
        .cast()
        .map_err(|_| D3D12VideoError::DecodeUnsupported("D3D12 video interface"))?;
    // SAFETY: the call only reads the adapter LUID of an open device.
    let d3d11_video_device = open_d3d11_video_device(unsafe { raw_device.GetAdapterLuid() })?;
    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE,
        ..Default::default()
    };
    let copy_queue_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_COPY,
        ..Default::default()
    };
    // SAFETY: each call gets valid descriptors and returns a new object.
    unsafe {
        let decode_allocators = (0..DECODES_IN_FLIGHT)
            .map(|_| raw_device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE))
            .collect::<Result<Vec<ID3D12CommandAllocator>, _>>()?;
        let command_list: ID3D12VideoDecodeCommandList = raw_device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE,
            &decode_allocators[0],
            None,
        )?;
        command_list.Close()?;
        let copy_allocator: ID3D12CommandAllocator =
            raw_device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
        let copy_list: ID3D12GraphicsCommandList =
            raw_device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &copy_allocator, None)?;
        copy_list.Close()?;
        Ok(D3D12DecodeDevice {
            gpu: GpuContext::from_wgpu(instance, adapter, device, queue),
            decode_queue: raw_device.CreateCommandQueue(&queue_desc)?,
            decode_allocators,
            command_list,
            decode_fence: raw_device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            decode_fence_value: 0,
            copy_queue: raw_device.CreateCommandQueue(&copy_queue_desc)?,
            copy_allocator,
            copy_list,
            completion_fence: raw_device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            completion_fence_value: 0,
            wgpu_fence: raw_device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            wgpu_fence_value: 0,
            fence_event: FenceEvent(CreateEventW(None, false, false, None)?),
            device: raw_device,
            video_device,
            d3d11_video_device,
            wgpu_queue,
        })
    }
}

// the rate D3D12 checks support at, since the stream's own rate is not known yet
const SUPPORT_QUERY_FRAME_RATE: DXGI_RATIONAL = DXGI_RATIONAL {
    Numerator: 30,
    Denominator: 1,
};

fn decode_configuration(shape: &D3D12SessionShape) -> D3D12_VIDEO_DECODE_CONFIGURATION {
    D3D12_VIDEO_DECODE_CONFIGURATION {
        DecodeProfile: shape.profile,
        BitstreamEncryption: D3D12_BITSTREAM_ENCRYPTION_TYPE_NONE,
        InterlaceType: if shape.interlaced {
            D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_FIELD_BASED
        } else {
            D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_NONE
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureFormat {
    EightBit,
    TenBit,
}

impl PictureFormat {
    fn dxgi(self) -> DXGI_FORMAT {
        match self {
            PictureFormat::EightBit => DXGI_FORMAT_NV12,
            PictureFormat::TenBit => DXGI_FORMAT_P010,
        }
    }

    fn wgpu(self) -> wgpu::TextureFormat {
        match self {
            PictureFormat::EightBit => wgpu::TextureFormat::NV12,
            PictureFormat::TenBit => wgpu::TextureFormat::P010,
        }
    }

    fn bytes_per_sample(self) -> u32 {
        match self {
            PictureFormat::EightBit => 1,
            PictureFormat::TenBit => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3D12SessionShape {
    pub(crate) profile: GUID,
    pub(crate) format: PictureFormat,
    pub(crate) interlaced: bool,
    pub(crate) coded_extent: (u32, u32),
    pub(crate) dpb_slots: usize,
}

fn open_d3d11_video_device(adapter: LUID) -> windows::core::Result<ID3D11VideoDevice> {
    // SAFETY: the calls take no pointers of ours, and `adapter` is the LUID of an open D3D12 device.
    let adapter: IDXGIAdapter1 = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
        factory.EnumAdapterByLuid(adapter)?
    };
    create_device(&adapter, D3D11_CREATE_DEVICE_VIDEO_SUPPORT)?.cast()
}

fn driver_decodes_size(
    d3d11_video_device: &ID3D11VideoDevice,
    profile: GUID,
    format: PictureFormat,
    (width, height): (u32, u32),
) -> windows::core::Result<bool> {
    // nvidia's D3D12 CheckFeatureSupport accepts every size, and decoding one out of range loses the device
    let desc = D3D11_VIDEO_DECODER_DESC {
        Guid: profile,
        SampleWidth: width,
        SampleHeight: height,
        OutputFormat: format.dxgi(),
    };
    // SAFETY: the descriptor outlives the call.
    let configurations = unsafe { d3d11_video_device.GetVideoDecoderConfigCount(&desc)? };
    Ok(configurations > 0)
}

// gstreamer's d3d12 decoders round the coded size up to this in both directions
const CODED_EXTENT_ALIGNMENT: u32 = 16;

// D3D12 video decode reads the first slice from a 128-byte-aligned buffer offset
const BITSTREAM_ALIGNMENT: usize = 128;

impl D3D12DecodeDevice {
    pub fn gpu_context(&self) -> &GpuContext {
        &self.gpu
    }

    fn texture_extent(&self, shape: &D3D12SessionShape) -> Result<(u32, u32), D3D12VideoError> {
        let wgpu_features = self.gpu.device.features();
        if shape.format == PictureFormat::TenBit
            && !wgpu_features.contains(TEN_BIT_TEXTURE_FEATURES)
        {
            return Err(D3D12VideoError::DecodeUnsupported("P010 textures in wgpu"));
        }
        if !driver_decodes_size(
            &self.d3d11_video_device,
            shape.profile,
            shape.format,
            shape.coded_extent,
        )? {
            return Err(D3D12VideoError::DecodeUnsupported(
                "video decode for this codec at this size",
            ));
        }
        let (width, height) = shape.coded_extent;
        let refused = D3D12VideoError::StreamRefused("the coded picture size overflows");
        let align = |size: u32| size.checked_next_multiple_of(CODED_EXTENT_ALIGNMENT);
        let (Some(width), Some(height)) = (align(width), align(height)) else {
            return Err(refused);
        };
        let mut support = D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT {
            NodeIndex: 0,
            Configuration: decode_configuration(shape),
            Width: width,
            Height: height,
            DecodeFormat: shape.format.dxgi(),
            FrameRate: SUPPORT_QUERY_FRAME_RATE,
            ..Default::default()
        };
        // SAFETY: the pointer and size describe `support`, which outlives the call.
        unsafe {
            self.video_device.CheckFeatureSupport(
                D3D12_FEATURE_VIDEO_DECODE_SUPPORT,
                (&mut support as *mut D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT).cast(),
                size_of_val(&support) as u32,
            )?;
        }
        if !support
            .SupportFlags
            .contains(D3D12_VIDEO_DECODE_SUPPORT_FLAG_SUPPORTED)
        {
            return Err(D3D12VideoError::DecodeUnsupported(
                "D3D12 video decode for this codec, bit depth and size",
            ));
        }
        // tier 1 keeps every reference in one texture array, which the per-picture texture pool cannot use
        if support.DecodeTier.0 < D3D12_VIDEO_DECODE_TIER_2.0 {
            return Err(D3D12VideoError::DecodeUnsupported(
                "decode tier 2 (references in separate textures)",
            ));
        }
        if support
            .ConfigurationFlags
            .contains(D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_REFERENCE_ONLY_ALLOCATIONS_REQUIRED)
        {
            return Err(D3D12VideoError::DecodeUnsupported(
                "decoding without reference-only allocations",
            ));
        }
        let height = if support
            .ConfigurationFlags
            .contains(D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_HEIGHT_ALIGNMENT_MULTIPLE_32_REQUIRED)
        {
            height.next_multiple_of(32)
        } else {
            height
        };
        Ok((width, height))
    }

    fn create_texture(
        &self,
        format: PictureFormat,
        (width, height): (u32, u32),
    ) -> Result<DecodeTexture, D3D12VideoError> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format.dxgi(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        Ok(DecodeTexture {
            resource: self.create_resource(
                D3D12_HEAP_TYPE_DEFAULT,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
            )?,
            format,
            extent: (width, height),
            _wgpu_device: self.gpu.device.clone(),
        })
    }

    fn create_upload_buffer(&self, size: usize) -> Result<ID3D12Resource, D3D12VideoError> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        // d3d12 upload heap resources start and stay in GENERIC_READ
        self.create_resource(
            D3D12_HEAP_TYPE_UPLOAD,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
    }

    fn create_resource(
        &self,
        heap_type: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE,
        desc: &D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
    ) -> Result<ID3D12Resource, D3D12VideoError> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: the descriptors outlive the call, which writes `resource`.
        unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                None,
                &mut resource,
            )?;
        }
        resource.ok_or(D3D12VideoError::CallFailed(0))
    }

    // orders the next work on `queue` after every wgpu submission so far, which covers the reads of recycled textures
    fn wait_for_wgpu(&mut self, queue: &ID3D12CommandQueue) -> Result<(), D3D12VideoError> {
        self.wgpu_fence_value += 1;
        // SAFETY: both queues and the fence belong to `self.device`.
        unsafe {
            self.wgpu_queue
                .Signal(&self.wgpu_fence, self.wgpu_fence_value)?;
            queue.Wait(&self.wgpu_fence, self.wgpu_fence_value)?;
        }
        Ok(())
    }

    fn wait_for_fence(&self, fence: &ID3D12Fence, value: u64) -> Result<(), D3D12VideoError> {
        // SAFETY: the fence belongs to `self.device`, and the event outlives the wait.
        unsafe {
            if fence.GetCompletedValue() < value {
                fence.SetEventOnCompletion(value, self.fence_event.0)?;
                WaitForSingleObject(self.fence_event.0, INFINITE);
            }
        }
        Ok(())
    }

    fn execute_and_wait(
        &mut self,
        queue: &ID3D12CommandQueue,
        list: ID3D12CommandList,
    ) -> Result<(), D3D12VideoError> {
        self.completion_fence_value += 1;
        // SAFETY: the list was closed by the caller.
        unsafe {
            queue.ExecuteCommandLists(&[Some(list)]);
            queue.Signal(&self.completion_fence, self.completion_fence_value)?;
        }
        self.wait_for_fence(&self.completion_fence, self.completion_fence_value)
    }

    fn free_decode_slot(&self) -> Result<usize, D3D12VideoError> {
        let next = self.decode_fence_value + 1;
        let in_flight = DECODES_IN_FLIGHT as u64;
        // D3D12 resets a command allocator only after the GPU finished the lists recorded from it
        if next > in_flight {
            self.wait_for_fence(&self.decode_fence, next - in_flight)?;
        }
        Ok((next % in_flight) as usize)
    }

    fn execute_decode(&mut self, list: ID3D12CommandList) -> Result<(), D3D12VideoError> {
        self.decode_fence_value += 1;
        // SAFETY: the list was closed by the caller, and both queues and the fence belong to `self.device`.
        unsafe {
            self.decode_queue.ExecuteCommandLists(&[Some(list)]);
            self.decode_queue
                .Signal(&self.decode_fence, self.decode_fence_value)?;
            // wgpu work submitted from here on reads the picture only after its decode
            self.wgpu_queue
                .Wait(&self.decode_fence, self.decode_fence_value)?;
        }
        Ok(())
    }

    fn wait_for_decodes(&self) -> Result<(), D3D12VideoError> {
        self.wait_for_fence(&self.decode_fence, self.decode_fence_value)
    }

    fn copy_picture(
        &mut self,
        source: &ID3D12Resource,
        destination: &ID3D12Resource,
        picture: CropRectangle,
        lone_field: Option<FieldParity>,
    ) -> Result<(), D3D12VideoError> {
        let queue = self.copy_queue.clone();
        self.wait_for_wgpu(&queue)?;
        // SAFETY: the fence belongs to `self.device`.
        unsafe { queue.Wait(&self.decode_fence, self.decode_fence_value)? };
        // SAFETY: the allocator's previous list finished (`execute_and_wait`), the copy
        // locations borrow resources that outlive the recording, and copy queues
        // promote textures in COMMON to the copy states and decay them back after.
        unsafe {
            self.copy_allocator.Reset()?;
            self.copy_list.Reset(&self.copy_allocator, None)?;
            for (plane, region) in [(0, picture), (1, chroma_rectangle(picture))] {
                for rows in copied_rows(region, lone_field) {
                    let bounds = D3D12_BOX {
                        left: region.left,
                        top: rows.source,
                        front: 0,
                        right: region.left + region.width,
                        bottom: rows.source + rows.count,
                        back: 1,
                    };
                    self.copy_list.CopyTextureRegion(
                        &plane_location(destination, plane),
                        0,
                        rows.destination,
                        0,
                        &plane_location(source, plane),
                        Some(&bounds),
                    );
                }
            }
            self.copy_list.Close()?;
        }
        let list: ID3D12CommandList = self.copy_list.cast()?;
        self.execute_and_wait(&queue, list)
    }
}

// borrows `resource` without a reference count, so the location must not outlive it
fn plane_location(resource: &ID3D12Resource, plane: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a COM pointer copied without AddRef, never released, see the function comment.
        pResource: unsafe { core::mem::transmute_copy(resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: plane,
        },
    }
}

// borrows `resource` into a barrier without a reference count, so the barrier must not outlive it
fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a COM pointer copied without AddRef, never released, see the function comment.
                pResource: unsafe { core::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

struct CopiedRows {
    source: u32,
    destination: u32,
    count: u32,
}

// H.264 crops field-coded pictures in steps of two chroma rows, so a region starts at a top field row
fn copied_rows(region: CropRectangle, lone_field: Option<FieldParity>) -> Vec<CopiedRows> {
    let Some(field) = lone_field else {
        return Vec::from([CopiedRows {
            source: region.top,
            destination: 0,
            count: region.height,
        }]);
    };
    (0..region.height)
        .map(|row| CopiedRows {
            source: region.top + row / 2 * 2 + field.first_row() as u32,
            destination: row,
            count: 1,
        })
        .collect()
}

#[derive(Debug)]
pub struct DecodeTexture {
    resource: ID3D12Resource,
    format: PictureFormat,
    extent: (u32, u32),
    // wgpu-hal unloads d3d12.dll when its last device drops
    _wgpu_device: wgpu::Device,
}

#[derive(Debug)]
pub struct D3D12Picture {
    texture: Arc<DecodeTexture>,
    visible: CropRectangle,
    lone_field: Option<FieldParity>,
}

#[derive(Debug)]
pub struct D3D12Decode {
    pub(crate) target: usize,
    // `target` has the first field of the same frame
    pub(crate) adds_second_field: bool,
    pub(crate) coded_extent: (u32, u32),
    pub(crate) visible: CropRectangle,
    pub(crate) picture_parameters: Vec<u8>,
    pub(crate) scaling_matrices: Option<Vec<u8>>,
    pub(crate) slice_controls: Vec<u8>,
    pub(crate) bitstream: Vec<u8>,
    // the driver adds film grain to what is shown and not to what later pictures reference
    pub(crate) shown_differs_from_reference: bool,
}

fn dxva_bytes<T: DxvaStruct>(structs: &[T]) -> Vec<u8> {
    // SAFETY: a `DxvaStruct` has no padding, so every byte of the slice is initialized.
    unsafe { core::slice::from_raw_parts(structs.as_ptr().cast::<u8>(), size_of_val(structs)) }
        .to_vec()
}

struct AnnexBSlices {
    bitstream: Vec<u8>,
    slice_controls: Vec<u8>,
}

fn annex_b_slices(slices: &[&[u8]]) -> AnnexBSlices {
    let mut bitstream = Vec::new();
    let mut slice_controls = Vec::with_capacity(slices.len());
    for slice in slices {
        let location = bitstream.len();
        bitstream.extend_from_slice(&START_CODE_PREFIX);
        bitstream.extend_from_slice(slice);
        slice_controls.push(DxvaSliceShort {
            bitstream_data_location: location as u32,
            slice_bytes_in_buffer: (bitstream.len() - location) as u32,
            bad_slice_chopping: 0,
        });
    }
    AnnexBSlices {
        bitstream,
        slice_controls: dxva_bytes(&slice_controls),
    }
}

#[derive(Debug)]
pub enum D3D12Work<S> {
    Skip,
    ShowExisting {
        slot: usize,
        visible: CropRectangle,
        meta: PictureMeta,
    },
    Decode {
        decode: D3D12Decode,
        slots: S,
    },
}

pub trait D3D12Codec: HardwareCodec + core::fmt::Debug {
    const LOG_CATEGORY: &'static str;
    const PROFILE: GUID;
    // the block size the codec rounds a picture up to
    const CODED_SIZE_ALIGNMENT: u32;
    type References: Send;
    type Slots;

    fn metadata() -> ElementMetadata;
    fn support(support: &D3D12DecodeSupport) -> &Result<(), D3D12VideoError>;
    fn session_shape(parameters: &Self::Parameters) -> Result<D3D12SessionShape, StreamRefused>;
    fn references(parameters: &Self::Parameters, shape: &D3D12SessionShape) -> Self::References;
    fn reset(references: &mut Self::References);
    fn begin_picture(
        references: &mut Self::References,
        picture: &Self::Picture<'_>,
    ) -> Result<D3D12Work<Self::Slots>, StreamRefused>;
    // `None` for a picture that is not shown, or not until its second field
    fn end_picture(
        references: &mut Self::References,
        picture: &Self::Picture<'_>,
        slots: Self::Slots,
    ) -> Result<Option<PictureMeta>, StreamRefused>;
    fn held_slots(references: &Self::References) -> Vec<usize>;
}

#[derive(Debug)]
pub struct H264DecoderReferences(H264DpbState);

#[derive(Debug)]
pub struct H264DecoderSlots(H264PictureSlots);

impl D3D12Codec for H264 {
    const LOG_CATEGORY: &'static str = "D3D12H264Dec";
    const PROFILE: GUID = D3D12_VIDEO_DECODE_PROFILE_H264;
    const CODED_SIZE_ALIGNMENT: u32 = 16;
    type References = H264DecoderReferences;
    type Slots = H264DecoderSlots;

    fn metadata() -> ElementMetadata {
        ElementMetadata::new(
            "Direct3D12 H.264 decoder",
            "Codec/Decoder/Video/Hardware",
            "Decodes H.264 on the GPU with the D3D12 video decode API",
            crate::AARON_BOXER,
        )
    }

    fn support(support: &D3D12DecodeSupport) -> &Result<(), D3D12VideoError> {
        &support.h264
    }

    fn session_shape(sps: &H264Sps) -> Result<D3D12SessionShape, StreamRefused> {
        // D3D12_VIDEO_DECODE_PROFILE_H264 decodes 8-bit 4:2:0 only
        if sps.chroma_format_idc != 1 || sps.bit_depth_luma_minus8 != 0 {
            return Err(StreamRefused("H.264 other than 8-bit 4:2:0"));
        }
        Ok(D3D12SessionShape {
            profile: D3D12_VIDEO_DECODE_PROFILE_H264,
            format: PictureFormat::EightBit,
            interlaced: sps.fields_per_frame() == 2,
            coded_extent: sps.coded_extent(),
            dpb_slots: h264_dpb_slots(sps),
        })
    }

    fn references(sps: &H264Sps, shape: &D3D12SessionShape) -> H264DecoderReferences {
        let max_num_ref_frames = usize::from(sps.max_num_ref_frames);
        H264DecoderReferences(H264DpbState::new(shape.dpb_slots, max_num_ref_frames))
    }

    fn reset(references: &mut H264DecoderReferences) {
        references.0.reset();
    }

    fn begin_picture(
        references: &mut H264DecoderReferences,
        picture: &H264Picture<'_>,
    ) -> Result<D3D12Work<H264DecoderSlots>, StreamRefused> {
        let visible = h264_visible_picture(&picture.sps)?;
        let slots = references.0.begin_picture(picture)?;
        let parameters = h264_picture_parameters(&DxvaH264Picture {
            sps: &picture.sps,
            pps: &picture.pps,
            header: &picture.header,
            order: &slots.order,
            target_slot: slots.target,
            references: &slots.references,
        });
        let slices = annex_b_slices(&picture.slices);
        Ok(D3D12Work::Decode {
            decode: D3D12Decode {
                target: slots.target,
                adds_second_field: slots.first_field.is_some(),
                coded_extent: picture.sps.coded_extent(),
                visible,
                picture_parameters: dxva_bytes(&[parameters]),
                scaling_matrices: Some(dxva_bytes(&[h264_scaling_matrices(
                    &picture.sps,
                    &picture.pps,
                )])),
                slice_controls: slices.slice_controls,
                bitstream: slices.bitstream,
                shown_differs_from_reference: false,
            },
            slots: H264DecoderSlots(slots),
        })
    }

    fn end_picture(
        references: &mut H264DecoderReferences,
        picture: &H264Picture<'_>,
        slots: H264DecoderSlots,
    ) -> Result<Option<PictureMeta>, StreamRefused> {
        references.0.end_picture(picture, &slots.0)
    }

    fn held_slots(references: &H264DecoderReferences) -> Vec<usize> {
        references.0.held_slots()
    }
}

#[derive(Debug)]
pub struct H265DecoderReferences(H265References);

#[derive(Debug)]
pub struct H265DecoderSlots(H265PictureSlots);

fn h265_coded_extent(sps: &H265Sps) -> (u32, u32) {
    (
        sps.pic_width_in_luma_samples,
        sps.pic_height_in_luma_samples,
    )
}

impl D3D12Codec for H265 {
    const LOG_CATEGORY: &'static str = "D3D12H265Dec";
    const PROFILE: GUID = D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN;
    const CODED_SIZE_ALIGNMENT: u32 = 8;
    type References = H265DecoderReferences;
    type Slots = H265DecoderSlots;

    fn metadata() -> ElementMetadata {
        ElementMetadata::new(
            "Direct3D12 H.265 decoder",
            "Codec/Decoder/Video/Hardware",
            "Decodes H.265 on the GPU with the D3D12 video decode API",
            crate::AARON_BOXER,
        )
    }

    fn support(support: &D3D12DecodeSupport) -> &Result<(), D3D12VideoError> {
        &support.h265
    }

    fn session_shape(sets: &H265ParameterSets) -> Result<D3D12SessionShape, StreamRefused> {
        let sps = &sets.sps;
        let (profile, format) = if sps.bit_depth_luma_minus8 == 0 {
            (
                D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN,
                PictureFormat::EightBit,
            )
        } else {
            (
                D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10,
                PictureFormat::TenBit,
            )
        };
        Ok(D3D12SessionShape {
            profile,
            format,
            interlaced: false,
            coded_extent: h265_coded_extent(sps),
            // one more than the SPS asks for, up to the current picture and the references dxva.h lists
            dpb_slots: (sps.max_dec_pic_buffering() + 1).min(DXVA_H265_REFERENCE_FRAMES + 1),
        })
    }

    fn references(_sets: &H265ParameterSets, shape: &D3D12SessionShape) -> H265DecoderReferences {
        H265DecoderReferences(H265References::new(shape.dpb_slots))
    }

    fn reset(references: &mut H265DecoderReferences) {
        references.0.reset();
    }

    fn begin_picture(
        references: &mut H265DecoderReferences,
        picture: &H265Picture<'_>,
    ) -> Result<D3D12Work<H265DecoderSlots>, StreamRefused> {
        if references.0.skips(picture) {
            return Ok(D3D12Work::Skip);
        }
        let visible = h265_visible_picture(&picture.sets.sps)?;
        let slots = references.0.begin_picture(picture).ok_or(H265_DPB_FULL)?;
        let slices = annex_b_slices(&picture.slices);
        Ok(D3D12Work::Decode {
            decode: D3D12Decode {
                target: slots.target,
                adds_second_field: false,
                coded_extent: h265_coded_extent(&picture.sets.sps),
                visible,
                picture_parameters: dxva_bytes(&[h265_picture_parameters(picture, &slots)]),
                scaling_matrices: h265_scaling_matrices(picture)
                    .map(|matrices| dxva_bytes(&[matrices])),
                slice_controls: slices.slice_controls,
                bitstream: slices.bitstream,
                shown_differs_from_reference: false,
            },
            slots: H265DecoderSlots(slots),
        })
    }

    fn end_picture(
        references: &mut H265DecoderReferences,
        picture: &H265Picture<'_>,
        slots: H265DecoderSlots,
    ) -> Result<Option<PictureMeta>, StreamRefused> {
        Ok(Some(references.0.end_picture(picture, &slots.0)))
    }

    fn held_slots(references: &H265DecoderReferences) -> Vec<usize> {
        let held = references.0.active();
        held.iter().map(|(slot, _)| *slot).collect()
    }
}

#[derive(Debug)]
pub struct Av1DecoderReferences(Av1References);

#[derive(Debug)]
pub struct Av1DecoderSlots {
    header: Av1FrameHeader,
    slots: Av1PictureSlots,
}

fn av1_visible_picture((width, height): (u32, u32)) -> CropRectangle {
    CropRectangle {
        left: 0,
        top: 0,
        width,
        height,
    }
}

// pictures of an AV1 stream leave in the order they are shown, so none waits for another
const AV1_SHOWN_PICTURE: PictureMeta = PictureMeta {
    is_keyframe: false,
    is_random_access: false,
    frame_num: 0,
    poc: 0,
    pic_output_flag: true,
    is_reference: true,
    discards_prior_pictures: false,
    dpb: None,
    is_field_pair: false,
    interlace: g2g_core::Interlace::Any,
    lone_field: None,
};

// past every level of the AV1 specification, and ffmpeg's dxva limit
const AV1_MAX_TILES: usize = 256;

impl D3D12Codec for Av1 {
    const LOG_CATEGORY: &'static str = "D3D12Av1Dec";
    const PROFILE: GUID = D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0;
    const CODED_SIZE_ALIGNMENT: u32 = 1;
    type References = Av1DecoderReferences;
    type Slots = Av1DecoderSlots;

    fn metadata() -> ElementMetadata {
        ElementMetadata::new(
            "Direct3D12 AV1 decoder",
            "Codec/Decoder/Video/Hardware",
            "Decodes AV1 on the GPU with the D3D12 video decode API",
            crate::AARON_BOXER,
        )
    }

    fn support(support: &D3D12DecodeSupport) -> &Result<(), D3D12VideoError> {
        &support.av1
    }

    fn session_shape(seq: &Av1SequenceHeader) -> Result<D3D12SessionShape, StreamRefused> {
        if seq.seq_profile != 0 {
            return Err(StreamRefused("AV1 profiles other than Main"));
        }
        if seq.color.mono_chrome {
            return Err(StreamRefused("monochrome AV1"));
        }
        Ok(D3D12SessionShape {
            profile: D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0,
            format: if seq.color.bit_depth == 8 {
                PictureFormat::EightBit
            } else {
                PictureFormat::TenBit
            },
            interlaced: false,
            coded_extent: (
                seq.max_frame_width_minus_1 + 1,
                seq.max_frame_height_minus_1 + 1,
            ),
            // the reference frames and the picture being decoded
            dpb_slots: AV1_NUM_REF_FRAMES + 1,
        })
    }

    fn references(_seq: &Av1SequenceHeader, shape: &D3D12SessionShape) -> Av1DecoderReferences {
        Av1DecoderReferences(Av1References::new(shape.dpb_slots))
    }

    fn reset(references: &mut Av1DecoderReferences) {
        references.0.reset();
    }

    fn begin_picture(
        references: &mut Av1DecoderReferences,
        picture: &Av1Picture<'_>,
    ) -> Result<D3D12Work<Av1DecoderSlots>, StreamRefused> {
        let references = &mut references.0;
        let seq = &picture.sequence;
        let frame = match &picture.op {
            Av1Op::ShowExisting { payload, output } => {
                let slot = references.show_existing_slot(payload, seq)?;
                if !output {
                    return Ok(D3D12Work::Skip);
                }
                return Ok(D3D12Work::ShowExisting {
                    slot,
                    visible: av1_visible_picture(references.state(slot).coded_extent()),
                    meta: AV1_SHOWN_PICTURE,
                });
            }
            Av1Op::Decode { frame, .. } => frame,
        };
        let header = references.parse_frame_header(frame, seq)?;
        let larger_than_sequence = header.upscaled_width > seq.max_frame_width_minus_1 + 1
            || header.frame_height > seq.max_frame_height_minus_1 + 1;
        if larger_than_sequence {
            return Err(StreamRefused(
                "AV1 frames larger than their sequence header allows",
            ));
        }
        let slots = references.begin_frame(&header)?;
        let (units, tile_groups) = frame
            .bitstream_layout(header.header_byte_len)
            .ok_or(MALFORMED_AV1_FRAME_HEADER)?;
        let (offsets, sizes) =
            av1_tile_layout(&tile_groups, &header.tile).ok_or(MALFORMED_AV1_FRAME_HEADER)?;
        if offsets.len() > AV1_MAX_TILES {
            return Err(StreamRefused("AV1 frames of more than 256 tiles"));
        }
        let parameters = av1_picture_parameters(&header, seq, references, &slots);
        Ok(D3D12Work::Decode {
            decode: D3D12Decode {
                target: slots.target,
                adds_second_field: false,
                coded_extent: (header.frame_width, header.frame_height),
                visible: av1_visible_picture(slots.state.coded_extent()),
                picture_parameters: dxva_bytes(&[parameters]),
                scaling_matrices: None,
                slice_controls: dxva_bytes(&av1_tiles(&offsets, &sizes, &header.tile)),
                bitstream: units.concat(),
                shown_differs_from_reference: header.film_grain.apply_grain,
            },
            slots: Av1DecoderSlots { header, slots },
        })
    }

    fn end_picture(
        references: &mut Av1DecoderReferences,
        picture: &Av1Picture<'_>,
        slots: Av1DecoderSlots,
    ) -> Result<Option<PictureMeta>, StreamRefused> {
        references.0.end_frame(&slots.header, &slots.slots);
        let shown = matches!(picture.op, Av1Op::Decode { output: true, .. });
        Ok(shown.then_some(AV1_SHOWN_PICTURE))
    }

    fn held_slots(references: &Av1DecoderReferences) -> Vec<usize> {
        references.0.frame_slots().into_iter().flatten().collect()
    }
}

// the coded size of a 1080p picture
const SUPPORT_PROBE_CODED_EXTENT: (u32, u32) = (1920, 1088);

#[derive(Debug, Clone)]
pub struct D3D12DecodeSupport {
    d3d11_video_device: Option<ID3D11VideoDevice>,
    pub h264: Result<(), D3D12VideoError>,
    pub h265: Result<(), D3D12VideoError>,
    pub av1: Result<(), D3D12VideoError>,
}

impl D3D12DecodeSupport {
    pub fn get() -> &'static Self {
        static SUPPORT: std::sync::OnceLock<D3D12DecodeSupport> = std::sync::OnceLock::new();
        SUPPORT.get_or_init(Self::probe)
    }

    fn probe() -> Self {
        let device = block_on(open_d3d12_decode_device());
        let decodes = |configurations: &[(GUID, PictureFormat)]| {
            let device = device.as_ref().map_err(Clone::clone)?;
            for &(profile, format) in configurations {
                device.texture_extent(&D3D12SessionShape {
                    profile,
                    format,
                    interlaced: false,
                    coded_extent: SUPPORT_PROBE_CODED_EXTENT,
                    dpb_slots: 1,
                })?;
            }
            Ok(())
        };
        Self {
            d3d11_video_device: device
                .as_ref()
                .ok()
                .map(|device| device.d3d11_video_device.clone()),
            h264: decodes(&[(D3D12_VIDEO_DECODE_PROFILE_H264, PictureFormat::EightBit)]),
            h265: decodes(&[
                (
                    D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN,
                    PictureFormat::EightBit,
                ),
                (
                    D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10,
                    PictureFormat::TenBit,
                ),
            ]),
            av1: decodes(&[
                (
                    D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0,
                    PictureFormat::EightBit,
                ),
                (
                    D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0,
                    PictureFormat::TenBit,
                ),
            ]),
        }
    }
}

#[derive(Debug, Clone)]
struct SlotTextures {
    reference: Arc<DecodeTexture>,
    // the same texture unless the driver adds film grain
    shown: Arc<DecodeTexture>,
}

struct D3D12Session<C: D3D12Codec> {
    shape: D3D12SessionShape,
    decoder: ID3D12VideoDecoder,
    heap: ID3D12VideoDecoderHeap,
    texture_extent: (u32, u32),
    references: C::References,
    slot_textures: Vec<Option<SlotTextures>>,
    pool: Vec<Arc<DecodeTexture>>,
}

impl<C: D3D12Codec> D3D12Session<C> {
    fn new(
        device: &D3D12DecodeDevice,
        parameters: &C::Parameters,
        shape: D3D12SessionShape,
    ) -> Result<Self, D3D12VideoError> {
        let texture_extent = device.texture_extent(&shape)?;
        let decoder_desc = D3D12_VIDEO_DECODER_DESC {
            NodeMask: 0,
            Configuration: decode_configuration(&shape),
        };
        let heap_desc = D3D12_VIDEO_DECODER_HEAP_DESC {
            NodeMask: 0,
            Configuration: decode_configuration(&shape),
            DecodeWidth: texture_extent.0,
            DecodeHeight: texture_extent.1,
            Format: shape.format.dxgi(),
            FrameRate: SUPPORT_QUERY_FRAME_RATE,
            BitRate: 0,
            MaxDecodePictureBufferCount: shape.dpb_slots as u32,
        };
        // SAFETY: the descriptors outlive the calls.
        let (decoder, heap) = unsafe {
            let decoder: ID3D12VideoDecoder =
                device.video_device.CreateVideoDecoder(&decoder_desc)?;
            let heap: ID3D12VideoDecoderHeap =
                device.video_device.CreateVideoDecoderHeap(&heap_desc)?;
            (decoder, heap)
        };
        Ok(Self {
            references: C::references(parameters, &shape),
            slot_textures: alloc::vec![None; shape.dpb_slots],
            pool: Vec::new(),
            shape,
            decoder,
            heap,
            texture_extent,
        })
    }

    fn release_unreferenced_textures(&mut self) {
        let held = C::held_slots(&self.references);
        for (slot, texture) in self.slot_textures.iter_mut().enumerate() {
            if !held.contains(&slot) {
                *texture = None;
            }
        }
    }
}

// gstreamer's d3d12 decoders name this one on both sides of a decode without a conversion
const UNCONVERTED_COLOR_SPACE: DXGI_COLOR_SPACE_TYPE = DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709;

const SESSION_STARTED: &str = "HardwareDec decodes only once a session has started";

pub struct D3D12Backend<C: D3D12Codec> {
    session: Option<D3D12Session<C>>,
    cropped_pool: Vec<Arc<DecodeTexture>>,
    bitstreams: Vec<Option<(ID3D12Resource, usize)>>,
    // wgpu-hal unloads d3d12.dll when its last device drops
    device: D3D12DecodeDevice,
}

impl<C: D3D12Codec> Drop for D3D12Backend<C> {
    fn drop(&mut self) {
        // D3D12 requires every resource a queued decode reads or writes to outlive it
        if let Err(error) = self.device.wait_for_decodes() {
            g2g_error!(
                Target::category(C::LOG_CATEGORY),
                "waiting for the last decodes failed: {error:?}"
            );
        }
    }
}

impl<C: D3D12Codec> core::fmt::Debug for D3D12Backend<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("D3D12Backend")
            .field("device", &self.device)
            .field("shape", &self.session.as_ref().map(|session| session.shape))
            .finish_non_exhaustive()
    }
}

impl<C: D3D12Codec> D3D12Backend<C> {
    fn gpu_context(&self) -> &GpuContext {
        self.device.gpu_context()
    }

    fn wgpu_texture(&self, texture: &DecodeTexture) -> wgpu::Texture {
        let (width, height) = texture.extent;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let format = texture.format.wgpu();
        // SAFETY: the resource is a texture of `format` and `size` on this device, decoded
        // and back in COMMON state, which `UNINITIALIZED` maps to on D3D12.
        unsafe {
            let hal_texture = wgpu_hal::dx12::Device::texture_from_raw(
                texture.resource.clone(),
                format,
                wgpu::TextureDimension::D2,
                size,
                1,
                1,
            );
            self.gpu_context()
                .device
                .create_texture_from_hal::<wgpu_hal::api::Dx12>(
                    hal_texture,
                    &wgpu::TextureDescriptor {
                        label: Some("d3d12-decode-two-plane"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    },
                    wgpu::TextureUses::UNINITIALIZED,
                )
        }
    }

    // tight NV12 or P010, luma rows then interleaved chroma rows
    fn read_picture(&self, picture: &D3D12Picture) -> Result<Vec<u8>, D3D12VideoError> {
        let wgpu_texture = self.wgpu_texture(&picture.texture);
        let gpu = self.gpu_context();
        let plane = |aspect, region, bytes_per_texel| {
            crate::gpu::read_texture_plane(
                &gpu.device,
                &gpu.queue,
                &wgpu_texture,
                aspect,
                region,
                bytes_per_texel,
            )
            .map_err(|_| D3D12VideoError::DeviceLost)
        };
        let bytes_per_sample = picture.texture.format.bytes_per_sample();
        let mut bytes = plane(
            wgpu::TextureAspect::Plane0,
            picture.visible,
            bytes_per_sample,
        )?;
        let luma_bytes = bytes.len();
        bytes.extend(plane(
            wgpu::TextureAspect::Plane1,
            chroma_rectangle(picture.visible),
            2 * bytes_per_sample,
        )?);
        if let Some(field) = picture.lone_field {
            let row_bytes = (picture.visible.width * bytes_per_sample) as usize;
            let (luma, chroma) = bytes.split_at_mut(luma_bytes);
            double_field_rows(luma, row_bytes, field);
            double_field_rows(chroma, row_bytes.next_multiple_of(2), field);
        }
        Ok(bytes)
    }

    fn picture_texture(
        &mut self,
        picture: D3D12Picture,
    ) -> Result<WgpuNv12Texture, D3D12VideoError> {
        let gpu = self.gpu_context().clone();
        let D3D12Picture {
            texture,
            visible,
            lone_field,
        } = picture;
        if (visible.left, visible.top) == (0, 0) && lone_field.is_none() {
            let wgpu_texture = self.wgpu_texture(&texture);
            return Ok(WgpuNv12Texture::with_recycle(
                gpu.device,
                gpu.queue,
                wgpu_texture,
                Box::new(texture),
            ));
        }
        // wgpu two-plane textures must have an even size
        let cropped_extent = (
            visible.width.next_multiple_of(2),
            visible.height.next_multiple_of(2),
        );
        let same_kind = |pooled: &DecodeTexture| {
            (pooled.format, pooled.extent) == (texture.format, cropped_extent)
        };
        // a new stream size leaves cropped textures of the old one in the pool
        self.cropped_pool.retain(|pooled| same_kind(pooled));
        let cropped = take_from_pool(&mut self.cropped_pool, || {
            self.device.create_texture(texture.format, cropped_extent)
        })?;
        self.device
            .copy_picture(&texture.resource, &cropped.resource, visible, lone_field)?;
        let wgpu_texture = self.wgpu_texture(&cropped);
        Ok(WgpuNv12Texture::with_recycle(
            gpu.device,
            gpu.queue,
            wgpu_texture,
            Box::new(cropped),
        ))
    }

    fn upload_bitstream(
        &mut self,
        slot: usize,
        bitstream: &[u8],
    ) -> Result<ID3D12Resource, D3D12VideoError> {
        let padded_length = bitstream.len().next_multiple_of(BITSTREAM_ALIGNMENT);
        let fits = self.bitstreams[slot]
            .as_ref()
            .is_some_and(|(_, capacity)| *capacity >= padded_length);
        if !fits {
            let buffer = self.device.create_upload_buffer(padded_length)?;
            self.bitstreams[slot] = Some((buffer, padded_length));
        }
        let (buffer, _) = self.bitstreams[slot]
            .as_ref()
            .expect("bitstream buffer allocated above");
        let mut mapped: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: the upload buffer holds at least `padded_length` bytes, the decode that
        // last read it finished (`free_decode_slot`), and the mapping is released here.
        unsafe {
            buffer.Map(0, None, Some(&mut mapped))?;
            let bytes = mapped.cast::<u8>();
            core::ptr::copy_nonoverlapping(bitstream.as_ptr(), bytes, bitstream.len());
            core::ptr::write_bytes(
                bytes.add(bitstream.len()),
                0,
                padded_length - bitstream.len(),
            );
            buffer.Unmap(0, None);
        }
        Ok(buffer.clone())
    }

    fn submit(
        &mut self,
        decode: &D3D12Decode,
        target: &SlotTextures,
    ) -> Result<(), D3D12VideoError> {
        let output = &target.shown.resource;
        let reference = &target.reference.resource;
        let slot = self.device.free_decode_slot()?;
        let bitstream = self.upload_bitstream(slot, &decode.bitstream)?;
        let session = self.session.as_ref().expect(SESSION_STARTED);
        // slots without a picture, such as frames a frame_num gap inferred, point at the picture's own texture
        let mut reference_textures: Vec<Option<ID3D12Resource>> = session
            .slot_textures
            .iter()
            .map(|textures| {
                Some(textures.as_ref().map_or_else(
                    || reference.clone(),
                    |textures| textures.reference.resource.clone(),
                ))
            })
            .collect();
        let mut reference_subresources = alloc::vec![0u32; reference_textures.len()];
        let mut distinct_references: Vec<&ID3D12Resource> = Vec::new();
        for textures in session.slot_textures.iter().flatten() {
            let resource = &textures.reference.resource;
            if resource != reference && !distinct_references.contains(&resource) {
                distinct_references.push(resource);
            }
        }

        let arguments = [
            (
                D3D12_VIDEO_DECODE_ARGUMENT_TYPE_PICTURE_PARAMETERS,
                Some(&decode.picture_parameters),
            ),
            (
                D3D12_VIDEO_DECODE_ARGUMENT_TYPE_INVERSE_QUANTIZATION_MATRIX,
                decode.scaling_matrices.as_ref(),
            ),
            (
                D3D12_VIDEO_DECODE_ARGUMENT_TYPE_SLICE_CONTROL,
                Some(&decode.slice_controls),
            ),
        ];
        let mut frame_arguments: [D3D12_VIDEO_DECODE_FRAME_ARGUMENT; 10] = Default::default();
        let mut argument_count = 0;
        for (argument_type, bytes) in arguments {
            let Some(bytes) = bytes else { continue };
            frame_arguments[argument_count] = D3D12_VIDEO_DECODE_FRAME_ARGUMENT {
                Type: argument_type,
                Size: bytes.len() as u32,
                pData: bytes.as_ptr().cast_mut().cast(),
            };
            argument_count += 1;
        }
        let input = D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS {
            NumFrameArguments: argument_count as u32,
            FrameArguments: frame_arguments,
            ReferenceFrames: D3D12_VIDEO_DECODE_REFERENCE_FRAMES {
                NumTexture2Ds: reference_textures.len() as u32,
                ppTexture2Ds: reference_textures.as_mut_ptr(),
                pSubresources: reference_subresources.as_mut_ptr(),
                ppHeaps: core::ptr::null_mut(),
            },
            CompressedBitstream: D3D12_VIDEO_DECODE_COMPRESSED_BITSTREAM {
                pBuffer: ManuallyDrop::new(Some(bitstream)),
                Offset: 0,
                Size: decode.bitstream.len() as u64,
            },
            pHeap: ManuallyDrop::new(Some(session.heap.clone())),
        };
        let output_arguments = D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS {
            pOutputTexture2D: ManuallyDrop::new(Some(output.clone())),
            OutputSubresource: 0,
            ConversionArguments: if output == reference {
                D3D12_VIDEO_DECODE_CONVERSION_ARGUMENTS::default()
            } else {
                D3D12_VIDEO_DECODE_CONVERSION_ARGUMENTS {
                    Enable: true.into(),
                    pReferenceTexture2D: ManuallyDrop::new(Some(reference.clone())),
                    ReferenceSubresource: 0,
                    OutputColorSpace: UNCONVERTED_COLOR_SPACE,
                    DecodeColorSpace: UNCONVERTED_COLOR_SPACE,
                }
            },
        };

        let mut before = alloc::vec![transition(
            output,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE
        )];
        if reference != output {
            before.push(transition(
                reference,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE,
            ));
        }
        before.extend(distinct_references.iter().map(|reference| {
            transition(
                reference,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_VIDEO_DECODE_READ,
            )
        }));
        let after: Vec<D3D12_RESOURCE_BARRIER> = before
            .iter()
            .map(|barrier| {
                // SAFETY: every barrier built above is a transition.
                let transition_barrier = unsafe { &barrier.Anonymous.Transition };
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            // SAFETY: the same borrowed pointer as the barrier it reverses.
                            pResource: unsafe {
                                core::mem::transmute_copy(&transition_barrier.pResource)
                            },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: transition_barrier.StateAfter,
                            StateAfter: transition_barrier.StateBefore,
                        }),
                    },
                }
            })
            .collect();

        let decode_queue = self.device.decode_queue.clone();
        self.device.wait_for_wgpu(&decode_queue)?;
        let allocator = &self.device.decode_allocators[slot];
        // SAFETY: the allocator's previous list finished (`free_decode_slot`), and every
        // pointer in the arguments outlives the recording. The resources outlive the
        // decode: the pool, the bitstream ring and the DPB hold them, and dropping the
        // decoder waits for its decodes.
        let recorded = unsafe {
            allocator.Reset()?;
            self.device.command_list.Reset(allocator)?;
            self.device.command_list.ResourceBarrier(&before);
            self.device
                .command_list
                .DecodeFrame(&session.decoder, &output_arguments, &input);
            self.device.command_list.ResourceBarrier(&after);
            self.device.command_list.Close()
        };
        let result = recorded.map_err(D3D12VideoError::from).and_then(|()| {
            let list: ID3D12CommandList = self.device.command_list.cast()?;
            self.device.execute_decode(list)
        });
        // release the AddRefs the argument structs took
        drop(ManuallyDrop::into_inner(input.CompressedBitstream.pBuffer));
        drop(ManuallyDrop::into_inner(input.pHeap));
        drop(ManuallyDrop::into_inner(output_arguments.pOutputTexture2D));
        drop(ManuallyDrop::into_inner(
            output_arguments.ConversionArguments.pReferenceTexture2D,
        ));
        drop(reference_textures);
        result
    }
}

fn decode_refused<C: D3D12Codec>(error: D3D12VideoError) -> G2gError {
    let target = Target::category(C::LOG_CATEGORY);
    match error {
        D3D12VideoError::StreamRefused(reason) => {
            g2g_error!(target, "cannot decode this stream: {reason}")
        }
        D3D12VideoError::DecodeUnsupported(missing) => {
            g2g_error!(target, "the GPU has no {missing}")
        }
        D3D12VideoError::NoD3D12Adapter => g2g_error!(
            target,
            "no D3D12 GPU with NV12 textures was found, which this decoder needs"
        ),
        other => g2g_error!(target, "the GPU refused to decode this stream: {other:?}"),
    }
    G2gError::CapsMismatch
}

impl<C: D3D12Codec> HardwareDecoder for D3D12Backend<C> {
    type Codec = C;
    type Picture = D3D12Picture;
    type Error = D3D12VideoError;
    const LOG_CATEGORY: &'static str = C::LOG_CATEGORY;
    const OUTPUT_DOMAINS: DomainSet =
        DomainSet::only(MemoryDomainKind::WgpuTexture).with(MemoryDomainKind::System);

    fn metadata() -> ElementMetadata {
        C::metadata()
    }

    fn is_supported(picture: Option<(u32, u32)>) -> bool {
        let support = D3D12DecodeSupport::get();
        let (Ok(()), Some(d3d11_video_device)) =
            (C::support(support), support.d3d11_video_device.as_ref())
        else {
            return false;
        };
        let align = |size: u32| size.checked_next_multiple_of(C::CODED_SIZE_ALIGNMENT);
        picture.is_none_or(|(width, height)| {
            let coded_extent = align(width).zip(align(height));
            coded_extent.is_some_and(|extent| {
                driver_decodes_size(
                    d3d11_video_device,
                    C::PROFILE,
                    PictureFormat::EightBit,
                    extent,
                )
                .unwrap_or_else(|error| {
                    g2g_error!(
                        Target::category(C::LOG_CATEGORY),
                        "the driver's picture size query failed: {error}"
                    );
                    false
                })
            })
        })
    }

    fn open() -> Result<Self, D3D12VideoError> {
        let device = block_on(open_d3d12_decode_device())?;
        crate::gpu::publish_producer_context(device.gpu_context().clone());
        Ok(Self {
            session: None,
            cropped_pool: Vec::new(),
            bitstreams: alloc::vec![None; DECODES_IN_FLIGHT],
            device,
        })
    }

    fn needs_new_session(&self, parameters: &C::Parameters) -> Result<bool, D3D12VideoError> {
        let shape = C::session_shape(parameters)?;
        Ok(self.session.as_ref().map(|session| session.shape) != Some(shape))
    }

    fn start_session(
        &mut self,
        parameters: &C::Parameters,
        _reorder_depth: usize,
    ) -> Result<(), D3D12VideoError> {
        // D3D12 requires the heap and textures of the session before to outlive its decodes
        self.device.wait_for_decodes()?;
        self.session = None;
        let shape = C::session_shape(parameters)?;
        self.session = Some(D3D12Session::new(&self.device, parameters, shape)?);
        Ok(())
    }

    fn poll_free_picture(&self, _cx: &mut core::task::Context<'_>) -> core::task::Poll<()> {
        // the texture pool grows on demand
        core::task::Poll::Ready(())
    }

    fn decode_picture(
        &mut self,
        picture: &C::Picture<'_>,
    ) -> Result<Option<(PictureMeta, D3D12Picture)>, D3D12VideoError> {
        let session = self.session.as_mut().expect(SESSION_STARTED);
        let (decode, slots) = match C::begin_picture(&mut session.references, picture)? {
            D3D12Work::Skip => return Ok(None),
            D3D12Work::ShowExisting {
                slot,
                visible,
                meta,
            } => {
                let texture = session.slot_textures[slot]
                    .as_ref()
                    .expect("a DPB slot with a picture has its texture")
                    .shown
                    .clone();
                session.release_unreferenced_textures();
                let lone_field = meta.lone_field;
                return Ok(Some((
                    meta,
                    D3D12Picture {
                        texture,
                        visible,
                        lone_field,
                    },
                )));
            }
            D3D12Work::Decode { decode, slots } => (decode, slots),
        };
        if decode.coded_extent != session.shape.coded_extent {
            // an AV1 frame can be too small for the GPU in a sequence that is not
            self.device.texture_extent(&D3D12SessionShape {
                coded_extent: decode.coded_extent,
                ..session.shape
            })?;
        }
        let first_field_textures = decode
            .adds_second_field
            .then(|| session.slot_textures[decode.target].clone())
            .flatten();
        let mut take_texture = || {
            take_from_pool(&mut session.pool, || {
                self.device
                    .create_texture(session.shape.format, session.texture_extent)
            })
        };
        let textures = match first_field_textures {
            Some(textures) => textures,
            None => {
                let reference = take_texture()?;
                let shown = if decode.shown_differs_from_reference {
                    take_texture()?
                } else {
                    reference.clone()
                };
                SlotTextures { reference, shown }
            }
        };
        session.slot_textures[decode.target] = Some(textures.clone());
        self.submit(&decode, &textures)?;
        let session = self.session.as_mut().expect(SESSION_STARTED);
        let meta = C::end_picture(&mut session.references, picture, slots)?;
        session.release_unreferenced_textures();
        Ok(meta.map(|meta| {
            (
                meta,
                D3D12Picture {
                    texture: textures.shown,
                    visible: decode.visible,
                    lone_field: meta.lone_field,
                },
            )
        }))
    }

    fn reset(&mut self) {
        if let Some(session) = self.session.as_mut() {
            C::reset(&mut session.references);
            session.slot_textures.fill(None);
        }
    }

    fn picture_extent(&self, picture: &D3D12Picture) -> (u32, u32) {
        (picture.visible.width, picture.visible.height)
    }

    fn output(
        &mut self,
        picture: D3D12Picture,
        domain: MemoryDomainKind,
    ) -> Result<MemoryDomain, D3D12VideoError> {
        if domain == MemoryDomainKind::WgpuTexture {
            let (width, height) = self.picture_extent(&picture);
            // the pool reuses a texture only once this frame drops its reference
            let keep = self.picture_texture(picture)?;
            return Ok(MemoryDomain::WgpuTexture(OwnedWgpuTexture::new(
                width,
                height,
                Arc::new(keep),
            )));
        }
        let bytes = self.read_picture(&picture)?;
        Ok(MemoryDomain::System(SystemSlice::from_boxed(
            bytes.into_boxed_slice(),
        )))
    }

    fn stream_refusal(error: &D3D12VideoError) -> Option<StreamRefused> {
        match error {
            D3D12VideoError::StreamRefused(reason) => Some(StreamRefused(reason)),
            _ => None,
        }
    }

    fn refused(error: D3D12VideoError) -> G2gError {
        decode_refused::<C>(error)
    }
}

pub type D3D12H264Dec = HardwareDec<D3D12Backend<H264>>;
pub type D3D12H265Dec = HardwareDec<D3D12Backend<H265>>;
pub type D3D12Av1Dec = HardwareDec<D3D12Backend<Av1>>;

impl<C: D3D12Codec> HardwareDec<D3D12Backend<C>> {
    pub fn gpu_context(&self) -> Option<&GpuContext> {
        self.decoder().map(D3D12Backend::gpu_context)
    }
}
