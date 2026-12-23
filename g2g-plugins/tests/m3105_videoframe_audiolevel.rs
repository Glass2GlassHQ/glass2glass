// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph_with_bus};
use g2g_core::{
    AsyncElement, AudioFormat, Bus, BusMessage, Caps, ChannelLayout, Dim, Interlace, PipelineClock,
    PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::videoframeaudiolevel::{LevelGroup, VideoFrameAudioLevel};

const MILLISECOND: u64 = 1_000_000;
const VIDEO_FRAME_NS: u64 = 40 * MILLISECOND;
const AUDIO_RATE: u32 = 8000;
const SAMPLES_PER_VIDEO_FRAME: usize = 320;
const AUDIO_BUFFER_SAMPLES: usize = 800;
const HALF_SCALE: i16 = 1 << 14;
const HALF_SCALE_DB: f64 = -6.0206;

fn video_caps() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Gray8,
        width: Dim::Fixed(1),
        height: Dim::Fixed(1),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn audio_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 2,
        sample_rate: AUDIO_RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn frame_at(bytes: Vec<u8>, pts_ns: u64, duration_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        duration_ns,
        ..Default::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn video_packets(frames: u64) -> Vec<PipelinePacket> {
    (0..frames)
        .map(|index| frame_at(vec![0], index * VIDEO_FRAME_NS, VIDEO_FRAME_NS))
        .chain([PipelinePacket::Eos])
        .collect()
}

// the left channel is at half scale during every second video frame, the right one always
fn audio_packets(video_frames: usize) -> Vec<PipelinePacket> {
    let samples: Vec<u8> = (0..video_frames * SAMPLES_PER_VIDEO_FRAME)
        .flat_map(|sample| {
            let left = match (sample / SAMPLES_PER_VIDEO_FRAME) % 2 {
                0 => 0,
                _ => -HALF_SCALE,
            };
            [left, HALF_SCALE].map(i16::to_le_bytes).concat()
        })
        .collect();
    samples
        .chunks(AUDIO_BUFFER_SAMPLES * 4)
        .enumerate()
        .map(|(index, pcm)| {
            let first = (index * AUDIO_BUFFER_SAMPLES) as u64;
            let pts_ns = g2g_core::time::ticks_to_ns(first, AUDIO_RATE);
            frame_at(pcm.to_vec(), pts_ns, 0)
        })
        .chain([PipelinePacket::Eos])
        .collect()
}

// element, video frame time and RMS of each level message
fn levels(bus: &Bus) -> Vec<(String, u64, Vec<f64>)> {
    let mut levels = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Level {
            element,
            pts_ns,
            rms_db,
            ..
        } = message
        {
            levels.push((element, pts_ns, rms_db));
        }
    }
    levels
}

#[tokio::test]
async fn each_video_frame_gets_the_level_of_its_own_audio() {
    const VIDEO_FRAMES: usize = 7;
    for audio_first in [false, true] {
        let group = LevelGroup::new();
        let (bus, handle) = Bus::new(64);
        let mut video = VideoFrameAudioLevel::new(group.clone());
        let mut audio = VideoFrameAudioLevel::new(group);
        video.set_bus(handle.clone());
        audio.set_bus(handle);
        video.configure_pipeline(&video_caps()).unwrap();
        audio.configure_pipeline(&audio_caps()).unwrap();
        let mut out = CollectSink::default();
        let mut streams = [
            (&mut video, video_packets(VIDEO_FRAMES as u64)),
            (&mut audio, audio_packets(VIDEO_FRAMES)),
        ];
        if audio_first {
            streams.reverse();
        }
        for (element, packets) in streams {
            for packet in packets {
                element.process(packet, &mut out).await.unwrap();
            }
        }
        const AUDIO_BUFFERS: usize =
            (VIDEO_FRAMES * SAMPLES_PER_VIDEO_FRAME).div_ceil(AUDIO_BUFFER_SAMPLES);
        assert_eq!(out.packets.len(), VIDEO_FRAMES + AUDIO_BUFFERS);

        let levels = levels(&bus);
        assert_eq!(levels.len(), VIDEO_FRAMES, "audio first: {audio_first}");
        for (index, (_, pts_ns, rms_db)) in levels.iter().enumerate() {
            assert_eq!(*pts_ns, index as u64 * VIDEO_FRAME_NS);
            assert!((rms_db[1] - HALF_SCALE_DB).abs() < 0.001);
            match index % 2 {
                0 => assert_eq!(rms_db[0], f64::NEG_INFINITY),
                _ => assert!((rms_db[0] - HALF_SCALE_DB).abs() < 0.001),
            }
        }
    }
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// gst-launch-1.0 1.28 posts 25 messages of 40 ms for these streams, each with this RMS
#[tokio::test]
async fn a_launch_line_reports_what_gstreamer_reports() {
    const GST_RMS: f64 = 0.499969482421875;
    let line = "audiotestsrc num-buffers=10 samplesperbuffer=800 samplerate=8000 channels=1 \
                wave=square freq=50 ! l.asink l.asrc ! fakesink \
                videotestsrc num-buffers=25 \
                ! video/x-raw,format=I420,width=16,height=16,framerate=25/1 ! l.vsink \
                l.vsrc ! fakesink videoframe-audiolevel name=l";
    let graph = parse_launch(&default_registry(), line).unwrap();
    let (bus, handle) = Bus::new(256);
    run_graph_with_bus(graph, &ZeroClock, 4, &handle)
        .await
        .unwrap();
    let levels = levels(&bus);
    assert_eq!(levels.len(), 25);
    for (index, (element, pts_ns, rms_db)) in levels.iter().enumerate() {
        assert_eq!(element, "l");
        assert_eq!(*pts_ns, index as u64 * VIDEO_FRAME_NS);
        let rms = 10f64.powf(rms_db[0] / 20.0);
        assert!((rms - GST_RMS).abs() < 0.001, "{rms}");
    }
}
