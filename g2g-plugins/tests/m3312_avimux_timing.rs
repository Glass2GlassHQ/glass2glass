// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, Caps, ChannelLayout, Segment};
use g2g_plugins::registry::default_registry;
use hls_mux_fixture::{frame, CaptureSink};

const MILLISECOND_NS: u64 = 1_000_000;
const MP3_FRAME_NS: u64 = 24 * MILLISECOND_NS;

fn audio_caps(format: AudioFormat, sample_rate: u32) -> Caps {
    Caps::Audio {
        format,
        channels: 2,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

struct Input {
    caps: Caps,
    segment: Segment,
    pts_ns: Vec<u64>,
    frame_len: usize,
}

impl Input {
    fn new(caps: Caps, pts_ns: impl IntoIterator<Item = u64>) -> Self {
        Self {
            caps,
            segment: Segment::new(),
            pts_ns: pts_ns.into_iter().collect(),
            frame_len: 16,
        }
    }
}

async fn muxed(inputs: Vec<Input>) -> Vec<u8> {
    let mut mux = default_registry()
        .make_muxer("avimux", inputs.len())
        .unwrap();
    let mut out = CaptureSink::default();
    for (index, input) in inputs.iter().enumerate() {
        mux.configure_pipeline(index, &input.caps).unwrap();
    }
    for (index, input) in inputs.iter().enumerate() {
        let segment = PipelinePacket::Segment(input.segment);
        mux.process(index, segment, &mut out).await.unwrap();
        for &pts_ns in &input.pts_ns {
            let timing = FrameTiming {
                pts_ns,
                keyframe: true,
                ..FrameTiming::default()
            };
            let packet = frame(vec![0xff; input.frame_len], timing);
            mux.process(index, packet, &mut out).await.unwrap();
        }
    }
    for index in 0..inputs.len() {
        mux.process(index, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
    out.frames.remove(0).0
}

fn header_bodies<'a>(file: &'a [u8], id: &'a [u8; 4]) -> impl Iterator<Item = &'a [u8]> {
    file.windows(id.len())
        .enumerate()
        .filter(move |(_, window)| *window == id)
        .map(|(at, _)| &file[at + 8..])
}

#[tokio::test]
async fn mp3_and_ac3_declare_the_block_size_readers_time_them_by() {
    const BLOCK_ALIGN: usize = 12;
    for (format, sample_rate, block_align) in [
        (AudioFormat::Mp3, 48_000, 1152),
        (AudioFormat::Mp3, 22_050, 576),
        (AudioFormat::Ac3, 48_000, 3840),
    ] {
        let caps = audio_caps(format, sample_rate);
        let input = Input::new(caps, (0..4).map(|n| n * MP3_FRAME_NS));
        let file = muxed(vec![input]).await;
        let strf = header_bodies(&file, b"strf").next().unwrap();
        let declared = u16::from_le_bytes([strf[BLOCK_ALIGN], strf[BLOCK_ALIGN + 1]]);
        assert_eq!(declared, block_align, "{format:?} at {sample_rate} Hz");
    }
}
