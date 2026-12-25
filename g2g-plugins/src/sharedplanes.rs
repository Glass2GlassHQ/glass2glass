// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::Mutex;

use ash::vk;
use g2g_core::memory::{OwnedVulkanTexture, VulkanKeepAlive};
use g2g_core::{G2gError, RawVideoFormat};

use crate::gpu::{
    find_memory_type, import_vk_image_as_wgpu_texture, read_texture_plane, whole_texture,
};
use crate::vulkanvideo::VulkanVideoError;

const MEMORY_HANDLE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
const SEMAPHORE_HANDLE: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuIdentity {
    pub(crate) device_uuid: [u8; vk::UUID_SIZE],
    pub(crate) driver_uuid: [u8; vk::UUID_SIZE],
}

impl GpuIdentity {
    /// # Safety
    /// `physical_device` must belong to the live `instance`.
    pub(crate) unsafe fn of(instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> Self {
        let mut identity = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut identity);
        // SAFETY: forwarded from the caller.
        unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
        Self {
            device_uuid: identity.device_uuid,
            driver_uuid: identity.driver_uuid,
        }
    }
}

// what a pool allocates from, borrowed from the converter that owns the pool
#[derive(Clone, Copy)]
pub(crate) struct SharingDevice<'a> {
    pub(crate) instance: &'a ash::Instance,
    pub(crate) device: &'a ash::Device,
    pub(crate) wgpu_device: &'a wgpu::Device,
    pub(crate) wgpu_queue: &'a wgpu::Queue,
    pub(crate) memory_properties: &'a vk::PhysicalDeviceMemoryProperties,
}

#[derive(Debug)]
pub(crate) struct SharedPlane {
    image: vk::Image,
    pub(crate) memory: OwnedFd,
    pub(crate) memory_size: u64,
    // frees the image and its memory once the last read of it is done
    texture: wgpu::Texture,
}

impl SharedPlane {
    pub(crate) fn size(&self) -> (u32, u32) {
        (self.texture.width(), self.texture.height())
    }

    pub(crate) fn is_16_bit(&self) -> bool {
        matches!(
            self.texture.format(),
            wgpu::TextureFormat::R16Unorm | wgpu::TextureFormat::Rg16Unorm
        )
    }
}

#[derive(Debug)]
struct ReadySemaphore {
    semaphore: vk::Semaphore,
    fd: OwnedFd,
}

/// One decoded 4:2:0 picture as a luma and a chroma image another graphics API
/// on the same GPU can import. The keep-alive of its `VulkanTexture` frame.
pub struct SharedPlanes {
    device: ash::Device,
    wgpu_device: wgpu::Device,
    wgpu_queue: wgpu::Queue,
    pub(crate) planes: [SharedPlane; 2],
    ready: ReadySemaphore,
    // binary semaphores cannot be signalled again before a wait
    ready_waited: AtomicBool,
    images_alive: Arc<()>,
    ready_alive: Arc<()>,
}

impl core::fmt::Debug for SharedPlanes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedPlanes")
            .field("planes", &self.planes)
            .finish_non_exhaustive()
    }
}

impl VulkanKeepAlive for SharedPlanes {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl Drop for SharedPlanes {
    fn drop(&mut self) {
        // SAFETY: the semaphore was created on `device`, which `wgpu_device` keeps alive,
        // and the copy that signals it was waited on before the frame was handed out.
        unsafe { self.device.destroy_semaphore(self.ready.semaphore, None) };
    }
}

impl SharedPlanes {
    pub(crate) fn size(&self) -> (u32, u32) {
        self.planes[0].size()
    }

    pub(crate) fn format(&self) -> RawVideoFormat {
        if self.planes[0].is_16_bit() {
            RawVideoFormat::P010
        } else {
            RawVideoFormat::Nv12
        }
    }

    pub(crate) fn into_frame_memory(self: Arc<Self>) -> OwnedVulkanTexture {
        let (width, height) = self.size();
        let luma = if self.planes[0].is_16_bit() {
            vk::Format::R16_UNORM
        } else {
            vk::Format::R8_UNORM
        };
        OwnedVulkanTexture::new(
            vk::Handle::as_raw(self.planes[0].image),
            luma.as_raw(),
            width,
            height,
            self,
        )
    }

    pub(crate) fn images(&self) -> [vk::Image; 2] {
        self.planes.each_ref().map(|plane| plane.image)
    }

    pub(crate) fn ready_semaphore(&self) -> vk::Semaphore {
        self.ready.semaphore
    }

    pub(crate) fn ready_fd(&self) -> BorrowedFd<'_> {
        use std::os::fd::AsFd;
        self.ready.fd.as_fd()
    }

    // true for the one caller that has to wait on the semaphore
    pub(crate) fn take_ready_wait(&self) -> bool {
        !self.ready_waited.swap(true, Ordering::AcqRel)
    }

    // dead once these images, or this semaphore, are gone
    pub(crate) fn images_token(&self) -> Weak<()> {
        Arc::downgrade(&self.images_alive)
    }

    pub(crate) fn ready_token(&self) -> Weak<()> {
        Arc::downgrade(&self.ready_alive)
    }

    /// The picture as tightly packed NV12, or P010 for a 10-bit one.
    pub fn read_back(&self) -> Result<Vec<u8>, G2gError> {
        let mut bytes = Vec::new();
        for plane in &self.planes {
            let (width, height) = plane.size();
            let texel_bytes = plane
                .texture
                .format()
                .block_copy_size(None)
                .expect("the plane formats have one size");
            bytes.extend(read_texture_plane(
                &self.wgpu_device,
                &self.wgpu_queue,
                &plane.texture,
                wgpu::TextureAspect::All,
                whole_texture(width, height),
                texel_bytes,
            )?);
        }
        Ok(bytes)
    }
}

fn failed(error: vk::Result) -> VulkanVideoError {
    VulkanVideoError::QueryFailed(error)
}

/// # Safety
/// `on.device` must be a live device with `VK_KHR_external_semaphore_fd` enabled.
unsafe fn exportable_semaphore(on: SharingDevice<'_>) -> Result<ReadySemaphore, VulkanVideoError> {
    let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SEMAPHORE_HANDLE);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
    // SAFETY: the caller guarantees the device and its extension, and the returned fd is new.
    unsafe {
        let semaphore = on.device.create_semaphore(&info, None).map_err(failed)?;
        let exporter = ash::khr::external_semaphore_fd::Device::new(on.instance, on.device);
        let exported = exporter.get_semaphore_fd(
            &vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE_HANDLE),
        );
        match exported {
            Ok(fd) => Ok(ReadySemaphore {
                semaphore,
                fd: OwnedFd::from_raw_fd(fd),
            }),
            Err(error) => {
                on.device.destroy_semaphore(semaphore, None);
                Err(failed(error))
            }
        }
    }
}

/// # Safety
/// `on.device` must be the live Vulkan device of `on.wgpu_device`, with
/// `VK_KHR_external_memory_fd` enabled.
unsafe fn exportable_plane(
    on: SharingDevice<'_>,
    (format, wgpu_format): (vk::Format, wgpu::TextureFormat),
    (width, height): (u32, u32),
) -> Result<SharedPlane, VulkanVideoError> {
    let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(MEMORY_HANDLE);
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut external);
    // SAFETY: the caller guarantees the device. Every failure frees what was made, and on
    // success the wgpu texture takes over the image and its memory.
    unsafe {
        let image = on.device.create_image(&info, None).map_err(failed)?;
        let requirements = on.device.get_image_memory_requirements(image);
        let Some(memory_type) = find_memory_type(
            on.memory_properties,
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) else {
            on.device.destroy_image(image, None);
            return Err(VulkanVideoError::ExtensionUnsupported);
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(MEMORY_HANDLE);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut export)
            .push_next(&mut dedicated);
        let memory = match on.device.allocate_memory(&allocation, None) {
            Ok(memory) => memory,
            Err(error) => {
                on.device.destroy_image(image, None);
                return Err(failed(error));
            }
        };
        let exporter = ash::khr::external_memory_fd::Device::new(on.instance, on.device);
        let exported = on
            .device
            .bind_image_memory(image, memory, 0)
            .and_then(|()| {
                exporter.get_memory_fd(
                    &vk::MemoryGetFdInfoKHR::default()
                        .memory(memory)
                        .handle_type(MEMORY_HANDLE),
                )
            });
        let fd = match exported {
            Ok(fd) => OwnedFd::from_raw_fd(fd),
            Err(error) => {
                on.device.destroy_image(image, None);
                on.device.free_memory(memory, None);
                return Err(failed(error));
            }
        };
        let texture = import_vk_image_as_wgpu_texture(
            on.wgpu_device,
            image,
            memory,
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            wgpu_format,
            wgpu::TextureUses::COPY_SRC,
            wgpu::TextureUsages::COPY_SRC,
            "shared-plane",
        )
        .ok_or(VulkanVideoError::NoVulkanAdapter)?;
        Ok(SharedPlane {
            image,
            memory: fd,
            memory_size: requirements.size,
            texture,
        })
    }
}

/// The shared pictures of one decode session. A picture is written again once
/// every frame that shows it is dropped.
#[derive(Debug, Default)]
pub(crate) struct SharedPlanePool(Mutex<Vec<Arc<SharedPlanes>>>);

impl SharedPlanePool {
    /// # Safety
    /// `on` must name one live device with `VK_KHR_external_memory_fd` and
    /// `VK_KHR_external_semaphore_fd` enabled, the same for every call.
    pub(crate) unsafe fn take(
        &self,
        on: SharingDevice<'_>,
        is_16_bit: bool,
        size: (u32, u32),
    ) -> Result<Arc<SharedPlanes>, VulkanVideoError> {
        let mut pool = self.0.lock().expect("shared plane pool lock");
        // av1 frames can change size within a session
        pool.retain(|picture| picture.size() == size || Arc::strong_count(picture) > 1);
        let free = pool.iter_mut().find_map(|picture| {
            let unshared = picture.size() == size && Arc::get_mut(picture).is_some();
            unshared.then_some(picture)
        });
        // SAFETY: forwarded from the caller. The replaced semaphore's only submission is done.
        unsafe {
            if let Some(picture) = free {
                let reused = Arc::get_mut(picture).expect("found unshared above");
                if !*reused.ready_waited.get_mut() {
                    let replaced = core::mem::replace(&mut reused.ready, exportable_semaphore(on)?);
                    on.device.destroy_semaphore(replaced.semaphore, None);
                    reused.ready_alive = Arc::default();
                }
                *reused.ready_waited.get_mut() = false;
                return Ok(picture.clone());
            }
            let [luma, chroma] = if is_16_bit {
                [
                    (vk::Format::R16_UNORM, wgpu::TextureFormat::R16Unorm),
                    (vk::Format::R16G16_UNORM, wgpu::TextureFormat::Rg16Unorm),
                ]
            } else {
                [
                    (vk::Format::R8_UNORM, wgpu::TextureFormat::R8Unorm),
                    (vk::Format::R8G8_UNORM, wgpu::TextureFormat::Rg8Unorm),
                ]
            };
            let (width, height) = size;
            let chroma_size = (width.div_ceil(2), height.div_ceil(2));
            let picture = Arc::new(SharedPlanes {
                device: on.device.clone(),
                wgpu_device: on.wgpu_device.clone(),
                wgpu_queue: on.wgpu_queue.clone(),
                planes: [
                    exportable_plane(on, luma, size)?,
                    exportable_plane(on, chroma, chroma_size)?,
                ],
                ready: exportable_semaphore(on)?,
                ready_waited: AtomicBool::new(false),
                images_alive: Arc::default(),
                ready_alive: Arc::default(),
            });
            pool.push(picture.clone());
            Ok(picture)
        }
    }
}

// importing an fd into OpenGL hands it over, so each import gets a duplicate
pub(crate) fn duplicate(fd: BorrowedFd<'_>) -> Result<OwnedFd, G2gError> {
    fd.try_clone_to_owned().map_err(|error| {
        g2g_core::g2g_error!(
            g2g_core::log::Target::category("sharedplanes"),
            "cannot duplicate fd {}: {error}",
            fd.as_raw_fd()
        );
        G2gError::Hardware(g2g_core::HardwareError::Other)
    })
}
