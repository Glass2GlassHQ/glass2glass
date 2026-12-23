// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::time::ticks_to_ns;
use g2g_core::{AudioFormat, Caps, ChannelLayout};

const BUFFERS: u64 = 5;
const BUFFER_SAMPLES: u64 = 700;

pub(crate) fn s16_caps(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

// a rising waveform cut into buffers that fill no whole block of any codec
pub(crate) fn pcm_ramp(channels: u8, sample_rate: u32) -> Vec<PipelinePacket> {
    (0..BUFFERS)
        .map(|index| {
            let first = index * BUFFER_SAMPLES;
            let timing = FrameTiming {
                pts_ns: ticks_to_ns(first, sample_rate),
                duration_ns: ticks_to_ns(BUFFER_SAMPLES, sample_rate),
                ..FrameTiming::default()
            };
            let bytes = (first..first + BUFFER_SAMPLES)
                .flat_map(|sample| vec![(sample * 5) as i16; usize::from(channels)])
                .flat_map(i16::to_le_bytes)
                .collect();
            PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, index))
        })
        .collect()
}
