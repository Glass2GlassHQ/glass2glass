// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::os::windows::io::{FromRawHandle, OwnedHandle};

use g2g_core::log::Target;
use g2g_core::{g2g_error, G2gError, HardwareError};
use windows::core::PCWSTR;
use windows::Win32::Foundation::GENERIC_ALL;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Resource, D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

pub fn d3d12_backend(device: &wgpu::Device) -> bool {
    // SAFETY: the guard is only checked for presence and dropped at once
    unsafe { device.as_hal::<wgpu_hal::api::Dx12>() }.is_some()
}

pub fn adapter_luid(device: &wgpu::Device) -> Result<u64, G2gError> {
    // SAFETY: the guard is dropped at the end of the statement and nothing here destroys the device
    let luid = unsafe {
        device
            .as_hal::<wgpu_hal::api::Dx12>()
            .ok_or(G2gError::UnsupportedDomain)?
            .raw_device()
            .GetAdapterLuid()
    };
    // onnx runtime's device metadata reports the LUID as this one number
    Ok((u64::from(luid.HighPart as u32) << 32) | u64::from(luid.LowPart))
}

fn d3d12_error(call: &str, error: windows::core::Error) -> G2gError {
    g2g_error!(Target::category("wgpud3d12"), "{call} failed: {error}");
    G2gError::Hardware(HardwareError::Other)
}

pub fn create_shared_buffer(
    device: &wgpu::Device,
    size: u64,
) -> Result<(wgpu::Buffer, OwnedHandle), G2gError> {
    // SAFETY: the device is cloned out (an AddRef) and the guard dropped before any wgpu call
    let raw_device = unsafe { device.as_hal::<wgpu_hal::api::Dx12>() }
        .ok_or(G2gError::UnsupportedDomain)?
        .raw_device()
        .clone();
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: the descriptors outlive the call, which writes `resource`
    unsafe {
        raw_device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_SHARED,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut resource,
        )
    }
    .map_err(|error| d3d12_error("CreateCommittedResource", error))?;
    let resource = resource.ok_or(G2gError::Hardware(HardwareError::Other))?;
    // SAFETY: `resource` is a live shared-heap resource on `raw_device`
    let handle =
        unsafe { raw_device.CreateSharedHandle(&resource, None, GENERIC_ALL.0, PCWSTR::null()) }
            .map_err(|error| d3d12_error("CreateSharedHandle", error))?;
    // SAFETY: CreateSharedHandle returns a new NT handle that nothing else closes
    let handle = unsafe { OwnedHandle::from_raw_handle(handle.0) };
    // SAFETY: `resource` is a `size`-byte buffer on this device in COMMON state, with the
    // unordered access a wgpu storage buffer needs
    let buffer = unsafe {
        let hal_buffer = wgpu_hal::dx12::Device::buffer_from_raw(resource, size);
        device.create_buffer_from_hal::<wgpu_hal::api::Dx12>(
            hal_buffer,
            &wgpu::BufferDescriptor {
                label: Some("d3d12-shared"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )
    };
    Ok((buffer, handle))
}
