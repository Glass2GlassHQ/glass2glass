// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "mp4-cenc")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use cenc_fixture::demux;
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, Caps, ChannelLayout, MultiInputElement};
use g2g_plugins::mp4muxn::Mp4MuxN;
use hls_mux_fixture::{frame, h264_caps, synthetic_aus, CaptureSink};

const OPUS_FRAME_NS: u64 = 20_000_000;
const VIDEO_LATENESS_NS: u64 = 520_000_000;

fn opus_head() -> Vec<u8> {
    let mut head = b"OpusHead".to_vec();
    head.extend([1, 2, 0, 0]);
    head.extend(48_000u32.to_le_bytes());
    head.extend([0, 0, 0]);
    head
}

// the header has no timestamp, and the first picture arrives before the first packet
#[tokio::test]
async fn opus_ahead_of_late_video_keeps_its_times() {
    const FULL_BAND_20_MS: u8 = 31;
    const PACKETS: u64 = 40;
    let opus_caps = Caps::Audio {
        format: AudioFormat::Opus,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    for fragmented in [true, false] {
        let mut mux = Mp4MuxN::new(2).with_fragmented(fragmented);
        let mut out = CaptureSink::default();
        mux.configure_pipeline(0, &h264_caps()).unwrap();
        mux.configure_pipeline(1, &opus_caps).unwrap();
        let untimed = FrameTiming {
            pts_ns: FrameTiming::PTS_NONE,
            ..FrameTiming::default()
        };
        mux.process(1, frame(opus_head(), untimed), &mut out)
            .await
            .unwrap();
        for (bytes, mut timing) in synthetic_aus(1) {
            timing.pts_ns += VIDEO_LATENESS_NS;
            timing.dts_ns = timing.pts_ns;
            mux.process(0, frame(bytes, timing), &mut out)
                .await
                .unwrap();
        }
        for index in 0..PACKETS {
            let timing = FrameTiming {
                pts_ns: index * OPUS_FRAME_NS,
                ..FrameTiming::default()
            };
            let packet = vec![FULL_BAND_20_MS << 3, index as u8];
            mux.process(1, frame(packet, timing), &mut out)
                .await
                .unwrap();
        }
        for input in 0..2 {
            mux.process(input, PipelinePacket::Eos, &mut out)
                .await
                .unwrap();
        }
        let file: Vec<u8> = out
            .frames
            .into_iter()
            .flat_map(|(bytes, _)| bytes)
            .collect();
        let [video, audio] = &demux(&file, &[]).await[..] else {
            panic!("two tracks");
        };
        assert_eq!(video.frames[0].1.pts_ns, VIDEO_LATENESS_NS);
        let packets = audio.frames.iter().filter(|(bytes, _)| bytes.len() == 2);
        let times: Vec<u64> = packets.map(|(_, timing)| timing.pts_ns).collect();
        let expected: Vec<u64> = (0..PACKETS).map(|index| index * OPUS_FRAME_NS).collect();
        assert_eq!(times, expected, "fragmented {fragmented}");
    }
}
