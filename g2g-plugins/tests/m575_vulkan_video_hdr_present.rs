// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M575: HDR present - the device-side plumbing, on real hardware.
//!
//! The on-screen HDR present (`WgpuSink` on a PQ surface) is display + compositor
//! dependent and is validated live via `examples/vulkan_video_hdr_on_screen.rs`;
//! the colour-space selection and `VkHdrMetadataEXT` construction have unit
//! tests. What is checkable headlessly here is that the decode device opens with
//! the present-side extensions (`VK_KHR_swapchain`, and `VK_EXT_hdr_metadata` when
//! available), so a surface on it presents the decode output with no copy.
//!
//! Runs on the RTX 3060 (which supports both); skips with no Vulkan adapter.
#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "vulkan-video"
))]

use g2g_core::runtime::block_on;
use g2g_plugins::vulkanvideo::{open_h265_decode_device, VulkanVideoError};

#[test]
fn decode_device_opens_present_capable() {
    let device = match block_on(open_h265_decode_device()) {
        Ok(d) => d,
        Err(VulkanVideoError::NoVulkanAdapter)
        | Err(VulkanVideoError::ExtensionUnsupported)
        | Err(VulkanVideoError::NoDecodeQueue) => {
            eprintln!("skip m575: no Vulkan H.265 decode adapter");
            return;
        }
        Err(e) => panic!("open h265 device: {e:?}"),
    };
    // Any GPU that drives a display supports VK_KHR_swapchain; the 3060 does.
    assert!(
        device.present_capable(),
        "decode device did not enable VK_KHR_swapchain, so no surface can present on it"
    );
    eprintln!(
        "m575: decode device present-capable; VK_EXT_hdr_metadata = {}",
        device.hdr_metadata_supported()
    );
}
