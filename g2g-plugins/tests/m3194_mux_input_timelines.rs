// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{MultiInputElement, Segment};
use g2g_plugins::flvmuxn::FlvMuxN;
use g2g_plugins::psdemux::PsDemuxer;
use g2g_plugins::psmux::PsMux;

#[path = "common/flv_tags.rs"]
mod flv_tags;
use flv_tags::{flv_tags, TAG_AUDIO, TAG_VIDEO};
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{frame, h264_caps, synthetic_aus, CaptureSink, FRAME_25FPS_NS};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, audio_access_units, concat};

const CAPTURE_START_NS: u64 = 1_797_998_526_468_238_430;
const FRAMES: usize = 10;
const FRAME_MS: u64 = FRAME_25FPS_NS / 1_000_000;

fn shifted(units: Vec<(Vec<u8>, FrameTiming)>, by_ns: u64) -> Vec<(Vec<u8>, FrameTiming)> {
    units
        .into_iter()
        .map(|(bytes, timing)| {
            let timing = FrameTiming {
                pts_ns: timing.pts_ns + by_ns,
                dts_ns: timing.pts_ns + by_ns,
                ..timing
            };
            (bytes, timing)
        })
        .collect()
}

// video captured at the wall clock beside sound that starts at 0, each in a segment of its own
async fn muxed(mut mux: impl MultiInputElement) -> Vec<u8> {
    let mut video = shifted(synthetic_aus(1), CAPTURE_START_NS);
    video.truncate(FRAMES);
    let audio = audio_access_units(FRAMES);
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    mux.configure_pipeline(1, &aac_caps()).unwrap();
    let mut out = CaptureSink::default();
    for (input, start) in [(0, CAPTURE_START_NS), (1, 0)] {
        let segment = Segment {
            start,
            ..Segment::new()
        };
        mux.process(input, PipelinePacket::Segment(segment), &mut out)
            .await
            .unwrap();
    }
    for (video, audio) in video.into_iter().zip(audio) {
        for (input, (bytes, timing)) in [video, audio].into_iter().enumerate() {
            mux.process(input, frame(bytes, timing), &mut out)
                .await
                .unwrap();
        }
    }
    for input in 0..2 {
        mux.process(input, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
    concat(&out.frames)
}

fn frame_times_ms() -> Vec<u64> {
    (0..FRAMES as u64).map(|index| index * FRAME_MS).collect()
}

#[tokio::test]
async fn flvmux_starts_every_input_at_zero() {
    let file = muxed(FlvMuxN::new(2)).await;
    for tag_type in [TAG_VIDEO, TAG_AUDIO] {
        let times: Vec<u64> = flv_tags(&file)
            .iter()
            .filter(|tag| tag.tag_type == tag_type)
            // a sequence header has packet type 0
            .filter(|tag| tag.body[1] != 0)
            .map(|tag| u64::from(tag.timestamp_ms))
            .collect();
        assert_eq!(times, frame_times_ms(), "tag type {tag_type}");
    }
}

#[tokio::test]
async fn mpegpsmux_starts_every_input_at_the_same_time() {
    let mut demuxer = PsDemuxer::new();
    demuxer.push_data(&muxed(PsMux::new(2)).await);
    let units = demuxer.take_units();
    const FIRST_VIDEO_STREAM: u8 = 0xE0;
    const FIRST_AUDIO_STREAM: u8 = 0xC0;
    let start_of = |stream_id: u8| {
        let first = units.iter().find(|unit| unit.stream_id == stream_id);
        first.unwrap().pts_90khz.unwrap()
    };
    assert_eq!(start_of(FIRST_VIDEO_STREAM), start_of(FIRST_AUDIO_STREAM));
}
