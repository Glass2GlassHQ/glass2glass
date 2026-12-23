// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use ash::vk;

use crate::gpu::YCBCR_PUSH_CONSTANT_SIZE;

// samples a combined image sampler with a `VkSamplerYcbcrConversion`, so the YUV math happens in the sampler
pub(crate) const YCBCR_COMP_SPV: &[u8] = include_bytes!("shaders/mediacodec_ycbcr.comp.spv");

pub(crate) struct YcbcrPipeline {
    pub(crate) sampler: vk::Sampler,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) shader: vk::ShaderModule,
    pub(crate) pipeline: vk::Pipeline,
}

impl YcbcrPipeline {
    // SAFETY (caller): `conversion` was created on `device` and outlives the pipeline, whose handles
    // the caller destroys. `spirv` has the bindings and push constants of `mediacodec_ycbcr.comp`.
    pub(crate) unsafe fn new(
        device: &ash::Device,
        conversion: vk::SamplerYcbcrConversion,
        spirv: &[u8],
    ) -> Result<Self, vk::Result> {
        // SAFETY: every create info names handles made on `device` above it.
        unsafe {
            let mut sampler_conversion =
                vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
            let sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .unnormalized_coordinates(false)
                .push_next(&mut sampler_conversion);
            let sampler = device.create_sampler(&sampler_info, None)?;

            // vulkan takes the sampler of a ycbcr conversion only as an immutable sampler
            let immutable = [sampler];
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .immutable_samplers(&immutable),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let set_layout = device.create_descriptor_set_layout(&set_layout_info, None)?;
            let set_layouts = [set_layout];
            let push_constants = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(YCBCR_PUSH_CONSTANT_SIZE)];
            let layout_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_constants);
            let pipeline_layout = device.create_pipeline_layout(&layout_info, None)?;

            let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
                .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
            let shader_info = vk::ShaderModuleCreateInfo::default().code(&code);
            let shader = device.create_shader_module(&shader_info, None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(c"main");
            let pipeline_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pipeline_layout);
            let pipeline = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
                .map_err(|(_, error)| error)?[0];
            Ok(Self {
                sampler,
                set_layout,
                pipeline_layout,
                shader,
                pipeline,
            })
        }
    }
}

// SAFETY (caller): `set` has the layout `YcbcrPipeline::new` creates around `sampler`, no pending
// command buffer uses it, and both views were created on `device`.
pub(crate) unsafe fn write_ycbcr_descriptors(
    device: &ash::Device,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,
    source_view: vk::ImageView,
    rgba_view: vk::ImageView,
) {
    let source = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(source_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let rgba = [vk::DescriptorImageInfo::default()
        .image_view(rgba_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&source),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&rgba),
    ];
    // SAFETY: the caller guarantees the set, the sampler and the views.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}
