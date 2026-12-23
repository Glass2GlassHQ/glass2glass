// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use g2g_core::element::DynAsyncElement;
use g2g_core::runtime::Registry;
use g2g_core::{
    AudioFormat, BitstreamAlignment, ByteStreamEncoding, Caps, ChannelLayout, Colorimetry, Dim,
    Interlace, PixelAspect, Rate, RawVideoFormat, TextFormat, VideoCodec,
};

const NEEDS_A_PEER: &[&str] = &["remote", "webrtc", "whip", "whep"];

pub(crate) fn needs_a_peer(name: &str) -> bool {
    NEEDS_A_PEER.iter().any(|peer| name.contains(peer))
}

const GPU_PREFIXES: &[&str] = &["wgpu", "vello", "cuda", "vulkan", "nv", "d3d1", "hip", "gl"];

pub(crate) fn needs_a_gpu(name: &str) -> bool {
    GPU_PREFIXES.iter().any(|prefix| name.starts_with(prefix))
}

// elements with an output pad that need no network peer
pub(crate) fn registered_transforms(registry: &Registry) -> Vec<&'static str> {
    registry
        .element_names()
        .into_iter()
        .filter(|name| {
            let doc = registry.describe(name).expect("a registered name");
            let has_output = doc.pads.iter().any(|pad| pad.starts_with("SRC"));
            doc.role == "element" && has_output && !needs_a_peer(name)
        })
        .collect()
}

pub(crate) fn takes(element: &mut dyn DynAsyncElement, caps: &Caps) -> bool {
    element.intercept_caps(caps).is_ok() && element.configure_pipeline(caps).is_ok()
}

pub(crate) fn raw_video_caps(format: RawVideoFormat, width: u32, height: u32) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

pub(crate) fn audio_caps(format: AudioFormat, channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

pub(crate) fn candidate_caps() -> Vec<Caps> {
    let raw = [
        RawVideoFormat::I420,
        RawVideoFormat::Nv12,
        RawVideoFormat::Rgba8,
        RawVideoFormat::Bgra8,
    ]
    .map(|format| raw_video_caps(format, 320, 240));
    let compressed = [
        VideoCodec::H264,
        VideoCodec::H265,
        VideoCodec::Av1,
        VideoCodec::Vp8,
        VideoCodec::Vp9,
        VideoCodec::Mpeg2,
        VideoCodec::Mjpeg,
        VideoCodec::Png,
    ]
    .map(|codec| Caps::CompressedVideo {
        codec,
        width: Dim::Fixed(320),
        height: Dim::Fixed(240),
        framerate: Rate::Fixed(25 << 16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    });
    let audio = [
        AudioFormat::PcmS16Le,
        AudioFormat::PcmF32Le,
        AudioFormat::Aac,
        AudioFormat::Mp3,
        AudioFormat::Opus,
        AudioFormat::Vorbis,
        AudioFormat::Flac,
        AudioFormat::Ac3,
        AudioFormat::Dts,
        AudioFormat::Wavpack,
        AudioFormat::Alaw,
        AudioFormat::Mulaw,
    ]
    .map(|format| audio_caps(format, 2, 48_000));
    let bytes = [
        ByteStreamEncoding::MpegTs,
        ByteStreamEncoding::Matroska,
        ByteStreamEncoding::Ogg,
        ByteStreamEncoding::Flv,
        ByteStreamEncoding::IsoBmff,
        ByteStreamEncoding::Mp4,
        ByteStreamEncoding::Ivf,
        ByteStreamEncoding::MpegPs,
        ByteStreamEncoding::Wav,
        ByteStreamEncoding::Aiff,
        ByteStreamEncoding::Au,
        ByteStreamEncoding::Avi,
    ]
    .map(|encoding| Caps::ByteStream { encoding });
    let text =
        [TextFormat::Utf8, TextFormat::Srt, TextFormat::WebVtt].map(|format| Caps::Text { format });
    let mut all: Vec<Caps> = raw.into_iter().chain(compressed).chain(audio).collect();
    all.extend(bytes);
    all.extend(text);
    all
}
