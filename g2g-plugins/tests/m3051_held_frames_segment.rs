// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

#[path = "common/runner_order.rs"]
mod runner_order;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, ChannelLayout, Colorimetry, Dim,
    Interlace, PixelAspect, Rate, RawVideoFormat, Segment,
};
use g2g_plugins::deinterlace::Deinterlace;
use g2g_plugins::scaletempo::ScaleTempo;
use g2g_plugins::tsdemux::{TsDemux, TsStream};
use g2g_plugins::videorate::VideoRate;
use runner_order::RunnerOrder;

const TS: &[u8] = include_bytes!("fixtures/av_seek_h264_aac.ts");
const TS_VIDEO_FRAMES: usize = 50;
const FRAME_NS: u64 = 40_000_000;
const FPS: u32 = 25;
const VIDEO_FRAMES: u64 = 5;
const SAMPLE_RATE: u32 = 48_000;
const BUFFER_SAMPLES: u64 = 1_024;
const AUDIO_BUFFERS: u64 = 40;

fn raw_caps() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(16),
        height: Dim::Fixed(16),
        framerate: Rate::Fixed(FPS << 16),
        interlace: Interlace::Interleaved,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn frame(bytes: Vec<u8>, pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        dts_ns: pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn segment(start: u64, rate: f64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start,
        rate,
        ..Segment::new()
    })
}

// each segment out and the pts of the frames that follow it
async fn played(
    element: impl AsyncElement,
    caps: &Caps,
    packets: Vec<PipelinePacket>,
) -> Vec<(Segment, Vec<u64>)> {
    let mut element = RunnerOrder::new(element);
    element.configure_pipeline(caps).expect("configure");
    let mut sink = CollectSink::default();
    for packet in packets {
        element.process(packet, &mut sink).await.expect("process");
    }
    let mut played: Vec<(Segment, Vec<u64>)> = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::Segment(segment) => played.push((*segment, Vec::new())),
            PipelinePacket::DataFrame(frame) => {
                let (_, frames) = played.last_mut().expect("a segment opens the stream");
                frames.push(frame.timing.pts_ns);
            }
            _ => {}
        }
    }
    played
}

fn assert_presented(played: &[(Segment, Vec<u64>)]) {
    for (segment, frames) in played {
        assert!(
            frames.iter().all(|&pts_ns| segment.presents(pts_ns)),
            "{frames:?} behind a segment that starts at {}",
            segment.start
        );
    }
}

fn video_frames(first: u64) -> impl Iterator<Item = PipelinePacket> {
    (first..first + VIDEO_FRAMES).map(|index| frame(vec![0; 16 * 16 * 3 / 2], index * FRAME_NS))
}

fn two_video_segments() -> Vec<PipelinePacket> {
    let mut packets = vec![segment(0, 1.0)];
    packets.extend(video_frames(0));
    packets.push(segment(VIDEO_FRAMES * FRAME_NS, 1.04));
    packets.extend(video_frames(VIDEO_FRAMES));
    packets.push(PipelinePacket::Eos);
    packets
}

#[tokio::test]
async fn video_filters_send_the_held_frame_before_a_new_segment() {
    let deinterlaced = played(Deinterlace::new(), &raw_caps(), two_video_segments()).await;
    let retimed = played(
        VideoRate::new(f64::from(FPS)),
        &raw_caps(),
        two_video_segments(),
    )
    .await;
    for played in [deinterlaced, retimed] {
        assert_presented(&played);
        let counts: Vec<usize> = played.iter().map(|(_, frames)| frames.len()).collect();
        assert_eq!(counts, [VIDEO_FRAMES as usize; 2]);
    }
}

#[tokio::test]
async fn a_lowered_start_does_not_end_the_held_frame() {
    let mut packets = vec![segment(FRAME_NS, 1.0)];
    packets.extend(video_frames(1));
    packets.insert(2, segment(0, 1.0));
    packets.push(PipelinePacket::Eos);
    let doubled = played(VideoRate::new(f64::from(2 * FPS)), &raw_caps(), packets).await;
    let frames: usize = doubled.iter().map(|(_, frames)| frames.len()).sum();
    assert_eq!(frames as u64, 2 * VIDEO_FRAMES - 1);
}

#[tokio::test]
async fn scaletempo_sends_its_queue_before_a_new_segment() {
    let caps = Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: SAMPLE_RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let buffer_ns = |index: u64| index * BUFFER_SAMPLES * 1_000_000_000 / u64::from(SAMPLE_RATE);
    let mut packets = Vec::new();
    for (section, rate) in [1.04, 0.96, 1.0].into_iter().enumerate() {
        let first = section as u64 * AUDIO_BUFFERS;
        packets.push(segment(buffer_ns(first), rate));
        packets.extend(
            (first..first + AUDIO_BUFFERS)
                .map(|index| frame(vec![0; 2 * BUFFER_SAMPLES as usize], buffer_ns(index))),
        );
    }
    let played = played(ScaleTempo::new(), &caps, packets).await;
    assert_presented(&played);
    for (section, (segment, frames)) in played.iter().enumerate() {
        assert_eq!(frames[0], buffer_ns(section as u64 * AUDIO_BUFFERS));
        assert_eq!(segment.start, frames[0]);
    }
}

#[tokio::test]
async fn tsdemux_sends_the_held_access_unit_before_a_new_segment() {
    const LATER_START_NS: u64 = 100_000_000_000;
    let caps = Caps::ByteStream {
        encoding: ByteStreamEncoding::MpegTs,
    };
    for stream in [TsStream::H264, TsStream::Aac] {
        let played = played(
            TsDemux::new().with_stream(stream),
            &caps,
            vec![
                frame(TS.to_vec(), 0),
                segment(LATER_START_NS, 1.0),
                PipelinePacket::Eos,
            ],
        )
        .await;
        let (_, behind) = played.last().expect("the later segment");
        assert_eq!(behind.len(), 0, "{stream:?} crossed the segment");
        if stream == TsStream::H264 {
            let ahead: usize = played.iter().map(|(_, frames)| frames.len()).sum();
            assert_eq!(ahead, TS_VIDEO_FRAMES);
        }
    }
}
