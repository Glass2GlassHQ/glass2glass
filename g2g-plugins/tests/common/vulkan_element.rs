// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // no one test file uses every helper here

use g2g_core::frame::Frame;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::block_on;
use g2g_core::{
    AllocationParams, AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, FrameTiming,
    G2gError, PipelinePacket, PixelAspect, Rate, Reconfigure, VideoCodec,
};
use g2g_plugins::vulkanvideo::{
    open_decode_device, VulkanVideoCodec, VulkanVideoDec, VulkanVideoError,
};

use crate::collect_sink::CollectSink;

// libtest runs tests in parallel and concurrent device creation crashes some drivers
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn on_a_gpu_that_decodes(codec: VideoCodec, test: impl FnOnce()) {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let vulkan_codec = VulkanVideoCodec::from_video_codec(codec).expect("a Vulkan Video codec");
    match block_on(open_decode_device(vulkan_codec)) {
        Ok(_) => test(),
        Err(
            VulkanVideoError::NoVulkanAdapter
            | VulkanVideoError::ExtensionUnsupported
            | VulkanVideoError::NoDecodeQueue,
        ) => eprintln!("skipping: no Vulkan GPU decodes {codec:?}"),
        Err(error) => panic!("open the {codec:?} decode device: {error:?}"),
    }
}

pub(crate) fn access_unit(bytes: Vec<u8>, index: usize) -> PipelinePacket {
    const FRAME_PERIOD_NS: u64 = 33_000_000;
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes,
        FrameTiming {
            pts_ns: index as u64 * FRAME_PERIOD_NS,
            ..Default::default()
        },
        index as u64,
    ))
}

pub(crate) fn frames(packets: &[PipelinePacket]) -> Vec<&Frame> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

#[derive(Debug)]
pub(crate) struct Decoded {
    pub(crate) packets: Vec<PipelinePacket>,
    pub(crate) keyframe_requests: Vec<usize>,
}

impl Decoded {
    pub(crate) fn frames(&self) -> Vec<&Frame> {
        frames(&self.packets)
    }

    pub(crate) fn system_pictures(&self) -> Vec<&[u8]> {
        self.frames()
            .into_iter()
            .map(|frame| frame.domain.as_system_slice().expect("system frame"))
            .collect()
    }

    pub(crate) fn pts(&self) -> Vec<u64> {
        self.frames()
            .iter()
            .map(|frame| frame.timing.pts_ns)
            .collect()
    }
}

pub(crate) fn compressed_caps(codec: VideoCodec, (width, height): (u32, u32)) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

pub(crate) fn configured_decoder(
    codec: VideoCodec,
    picture: (u32, u32),
    domain: MemoryDomainKind,
) -> VulkanVideoDec {
    let mut decoder = VulkanVideoDec::new();
    decoder.configure_allocation(&AllocationParams {
        size_bytes: 0,
        min_buffers: 1,
        align: 1,
        domain,
        accepts: DomainSet::only(domain),
        ..Default::default()
    });
    decoder
        .configure_pipeline(&compressed_caps(codec, picture))
        .expect("configure opens the decode device");
    decoder
}

pub(crate) fn decode_packets(
    decoder: &mut VulkanVideoDec,
    packets: impl IntoIterator<Item = PipelinePacket>,
) -> Result<Decoded, G2gError> {
    let mut sink = CollectSink::default();
    let mut keyframe_requests = Vec::new();
    for (index, packet) in packets.into_iter().enumerate() {
        block_on(decoder.process(packet, &mut sink))?;
        if decoder.take_reconfigure() == Some(Reconfigure::ForceKeyframe) {
            keyframe_requests.push(index);
        }
    }
    block_on(decoder.process(PipelinePacket::Eos, &mut sink))?;
    Ok(Decoded {
        packets: sink.packets,
        keyframe_requests,
    })
}

pub(crate) fn decode(
    codec: VideoCodec,
    picture: (u32, u32),
    domain: MemoryDomainKind,
    access_units: Vec<Vec<u8>>,
) -> Result<Decoded, G2gError> {
    let packets = access_units
        .into_iter()
        .enumerate()
        .map(|(index, bytes)| access_unit(bytes, index));
    decode_packets(&mut configured_decoder(codec, picture, domain), packets)
}
