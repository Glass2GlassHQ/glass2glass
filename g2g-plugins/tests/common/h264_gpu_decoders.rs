// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // no one test file uses every helper here

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::block_on;
use g2g_core::{
    AllocationParams, AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, Frame, FrameTiming,
    Interlace, PipelinePacket, PixelAspect, Rate, RawVideoFormat, VideoCodec,
};

use crate::collect_sink::CollectSink;
use crate::decode_ref::two_plane_to_planar;
use crate::decoded_texture::{decoded_texture, read_texture};
use crate::framemd5_common::{ffmpeg_frame_md5s, frame_md5};

#[derive(Debug)]
pub(crate) struct DecodedPicture {
    pub(crate) pts_ns: u64,
    pub(crate) md5: String,
}

#[derive(Debug)]
pub(crate) struct StampedUnit {
    pub(crate) bytes: Vec<u8>,
    pub(crate) pts_ns: u64,
}

pub(crate) fn decode<E: AsyncElement>(
    decoder: &mut E,
    access_units: &[StampedUnit],
    picture: (u32, u32),
    domain: MemoryDomainKind,
) -> Vec<DecodedPicture> {
    let (width, height) = (Dim::Fixed(picture.0), Dim::Fixed(picture.1));
    decoder.configure_allocation(&AllocationParams {
        size_bytes: 0,
        min_buffers: 1,
        align: 1,
        domain,
        accepts: DomainSet::only(domain),
        ..Default::default()
    });
    decoder
        .configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: width.clone(),
            height: height.clone(),
            framerate: Rate::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        })
        .expect("configure opens the decode device");
    // the runner sends an element its solved output caps, which pick NV12 textures over RGBA
    let output_caps = PipelinePacket::CapsChanged(Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width,
        height,
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    });
    let frames = access_units.iter().enumerate().map(|(index, unit)| {
        let timing = FrameTiming {
            pts_ns: unit.pts_ns,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            unit.bytes.clone(),
            timing,
            index as u64,
        ))
    });
    let mut sink = CollectSink::default();
    for packet in [output_caps]
        .into_iter()
        .chain(frames)
        .chain([PipelinePacket::Eos])
    {
        block_on(decoder.process(packet, &mut sink)).expect("decode");
    }
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .map(|frame| {
            let two_plane = match frame.domain.as_system_slice() {
                Some(bytes) => bytes.to_vec(),
                None => read_texture(decoded_texture(frame), picture),
            };
            DecodedPicture {
                pts_ns: frame.timing.pts_ns,
                md5: frame_md5(&two_plane_to_planar(&two_plane, 8, picture)),
            }
        })
        .collect()
}

pub(crate) fn md5s(pictures: &[DecodedPicture]) -> Vec<String> {
    pictures.iter().map(|picture| picture.md5.clone()).collect()
}

pub(crate) fn ffmpeg_md5s(fixture: &str) -> Vec<String> {
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    ffmpeg_frame_md5s(&path).md5s
}

// libtest runs tests in parallel and concurrent device creation crashes some drivers
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
pub(crate) fn on_a_d3d12_gpu(test: impl FnOnce()) {
    use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12VideoError};
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match &D3D12DecodeSupport::get().h264 {
        Ok(()) => test(),
        Err(D3D12VideoError::NoD3D12Adapter | D3D12VideoError::DecodeUnsupported(_)) => {
            eprintln!("skipping: no D3D12 GPU decodes H.264");
        }
        Err(error) => panic!("probe D3D12 H.264 decode: {error:?}"),
    }
}

#[cfg(feature = "vulkan-video")]
pub(crate) fn on_a_vulkan_gpu(test: impl FnOnce()) {
    use g2g_plugins::vulkanvideo::{open_h264_decode_device, VulkanVideoError};
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match block_on(open_h264_decode_device()) {
        Ok(_) => test(),
        Err(
            VulkanVideoError::NoVulkanAdapter
            | VulkanVideoError::ExtensionUnsupported
            | VulkanVideoError::NoDecodeQueue,
        ) => eprintln!("skipping: no Vulkan GPU decodes H.264"),
        Err(error) => panic!("open the Vulkan H.264 decode device: {error:?}"),
    }
}

// false on a driver that decodes H.264 frames only, and the test is skipped
#[cfg(feature = "vulkan-video")]
pub(crate) fn vulkan_decodes_fields() -> bool {
    use g2g_plugins::vulkanvideo::open_h264_decode_device;
    let device = block_on(open_h264_decode_device()).expect("open the decode device");
    let decodes_fields = device.caps().h264_interleaved_fields;
    if !decodes_fields {
        eprintln!("skipping: the Vulkan driver decodes no H.264 field pictures");
    }
    decodes_fields
}
