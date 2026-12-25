// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind, OwnedVulkanTexture, SystemSlice};
use g2g_core::{
    g2g_error, AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError,
    MemoryDomain, OutputSink, PipelinePacket,
};

use crate::vulkanvideo::VulkanImageOwner;

#[derive(Debug, Default)]
pub struct VulkanDownload {
    configured: bool,
}

impl VulkanDownload {
    pub fn new() -> Self {
        Self::default()
    }
}

pub fn read_vulkan_texture(texture: &OwnedVulkanTexture) -> Result<Vec<u8>, G2gError> {
    let owner = texture.keep_alive();
    let any = owner.as_any();
    #[cfg(all(target_os = "linux", feature = "gl-render"))]
    if let Some(planes) = any.downcast_ref::<crate::sharedplanes::SharedPlanes>() {
        return planes.read_back();
    }
    if let Some(image) = any.downcast_ref::<VulkanImageOwner>() {
        return image.read_back((texture.width, texture.height));
    }
    g2g_error!(
        Target::category(short_type_name::<VulkanDownload>()),
        "cannot read back a VulkanTexture frame owned by {owner:?}: the owner type is not one this element knows"
    );
    Err(G2gError::UnsupportedDomain)
}

impl AsyncElement for VulkanDownload {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Vulkan download",
            "Filter/Converter/Video/GPU",
            "Reads a Vulkan image back to system memory",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::VulkanTexture)
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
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
                PipelinePacket::DataFrame(mut frame) => {
                    if let MemoryDomain::VulkanTexture(texture) = &frame.domain {
                        let bytes = read_vulkan_texture(texture)?.into_boxed_slice();
                        frame.domain = MemoryDomain::System(SystemSlice::from_boxed(bytes));
                    }
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                // the runner forwards end-of-stream after `process` returns
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}
