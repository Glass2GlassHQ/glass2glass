// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;

use g2g_core::{
    AudioFormat, Caps, ChannelLayout, Colorimetry, Dim, Frame, FrameTiming, MultiInputElement,
    PipelinePacket, PixelAspect, Rate, VideoCodec,
};
use g2g_plugins::mxfdemux::forwardable_tracks;
use g2g_plugins::mxfmux::MxfMux;
use mxf_klvs::Written;
use parsed_access_units::{parsed_access_units, FRAME_PERIOD_NS};

const S16_BYTES: usize = 2;

fn sound_caps(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn picture_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(640),
        height: Dim::Fixed(480),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::AccessUnit,
    }
}

// a second of sound, every byte `level`
fn second_of(level: u8, channels: usize, sample_rate: usize) -> PipelinePacket {
    let timing = FrameTiming {
        duration_ns: 1_000_000_000,
        ..FrameTiming::default()
    };
    let samples = vec![level; sample_rate * channels * S16_BYTES];
    PipelinePacket::DataFrame(Frame::from_system_bytes(samples, timing, 0))
}

async fn pictures() -> Vec<PipelinePacket> {
    let stream = include_bytes!("fixtures/h264_640x480_bframes.h264");
    parsed_access_units(VideoCodec::H264, stream)
        .await
        .into_iter()
        .map(|mut frame| {
            frame.timing.duration_ns = FRAME_PERIOD_NS;
            PipelinePacket::DataFrame(frame)
        })
        .collect()
}

fn sound_formats(file: &[u8]) -> Vec<Caps> {
    forwardable_tracks(file)
        .into_iter()
        .filter(|track| !track.video)
        .map(|track| track.caps)
        .collect()
}

fn bytes_at(file: &[u8], level: u8) -> usize {
    mxf_klvs::klvs(file)
        .iter()
        .filter(|(_, _, value)| !value.is_empty() && value.iter().all(|&byte| byte == level))
        .map(|(_, _, value)| value.len())
        .sum()
}

// a decoder negotiates 48 kHz stereo and sends its real format ahead of its first frame
#[tokio::test]
async fn sound_formats_are_the_ones_the_first_frames_have() {
    let pictures = pictures().await;
    let picture_count = pictures.len();
    let mut mux = MxfMux::new(3);
    let mut written = Written::default();
    for (input, caps) in [picture_caps(), sound_caps(2, 48_000), sound_caps(2, 48_000)]
        .iter()
        .enumerate()
    {
        mux.configure_pipeline(input, caps).unwrap();
    }
    for picture in pictures {
        mux.process(0, picture, &mut written).await.unwrap();
    }
    assert!(written.0.is_empty(), "the header waits for the sound");
    mux.configure_pipeline(1, &sound_caps(1, 44_100)).unwrap();
    mux.process(1, second_of(1, 1, 44_100), &mut written)
        .await
        .unwrap();
    mux.configure_pipeline(2, &sound_caps(1, 32_000)).unwrap();
    mux.process(2, second_of(2, 1, 32_000), &mut written)
        .await
        .unwrap();
    for input in 0..3 {
        mux.process(input, PipelinePacket::Eos, &mut written)
            .await
            .unwrap();
    }
    let file = written.0;
    assert_eq!(
        sound_formats(&file),
        [sound_caps(1, 44_100), sound_caps(1, 32_000)]
    );
    // at 30 edit units a second
    assert_eq!(bytes_at(&file, 1), picture_count * 44_100 / 30 * S16_BYTES);
    let second = bytes_at(&file, 2);
    let expected = picture_count * 32_000 / 30 * S16_BYTES;
    assert!(second.abs_diff(expected) <= S16_BYTES, "{second} bytes");
}

#[tokio::test]
async fn a_format_that_changes_after_the_first_sound_is_refused() {
    let mut mux = MxfMux::new(2);
    let mut written = Written::default();
    mux.configure_pipeline(0, &picture_caps()).unwrap();
    mux.configure_pipeline(1, &sound_caps(2, 48_000)).unwrap();
    mux.process(1, second_of(1, 2, 48_000), &mut written)
        .await
        .unwrap();
    assert!(mux.configure_pipeline(1, &sound_caps(2, 48_000)).is_ok());
    assert!(mux.configure_pipeline(1, &sound_caps(1, 44_100)).is_err());
}

#[tokio::test]
async fn a_sound_input_that_ends_empty_does_not_hold_the_file() {
    let mut mux = MxfMux::new(2);
    let mut written = Written::default();
    mux.configure_pipeline(0, &picture_caps()).unwrap();
    mux.configure_pipeline(1, &sound_caps(2, 48_000)).unwrap();
    for picture in pictures().await {
        mux.process(0, picture, &mut written).await.unwrap();
    }
    mux.process(1, PipelinePacket::Eos, &mut written)
        .await
        .unwrap();
    assert!(!written.0.is_empty());
}
