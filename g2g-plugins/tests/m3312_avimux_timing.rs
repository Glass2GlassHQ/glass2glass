// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, Dim, PixelAspect, Rate, Segment, VideoCodec,
};
use g2g_plugins::avidemux::{AviDemux, AviStreamSelect};
use g2g_plugins::registry::default_registry;
use hls_mux_fixture::{frame, h264_caps, CaptureSink, FRAME_25FPS_NS};

const MILLISECOND_NS: u64 = 1_000_000;
const MP3_FRAME_NS: u64 = 24 * MILLISECOND_NS;

fn mjpeg_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::Mjpeg,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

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

async fn demuxed_pts(file: &[u8], stream: AviStreamSelect) -> Vec<u64> {
    let mut demux = AviDemux::new().with_stream(stream);
    let mut out = CaptureSink::default();
    demux
        .configure_pipeline(&hls_mux_fixture::bytestream(
            g2g_core::ByteStreamEncoding::Avi,
        ))
        .unwrap();
    let bytes = frame(file.to_vec(), FrameTiming::default());
    demux.process(bytes, &mut out).await.unwrap();
    demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
    out.frames.iter().map(|(_, timing)| timing.pts_ns).collect()
}

fn header_bodies<'a>(file: &'a [u8], id: &'a [u8; 4]) -> impl Iterator<Item = &'a [u8]> {
    file.windows(id.len())
        .enumerate()
        .filter(move |(_, window)| *window == id)
        .map(|(at, _)| &file[at + 8..])
}

fn u32_at(body: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(body[at..at + 4].try_into().unwrap())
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

fn frame_times(places: impl IntoIterator<Item = u64>) -> Vec<u64> {
    places
        .into_iter()
        .map(|place| place * FRAME_25FPS_NS)
        .collect()
}

#[tokio::test]
async fn a_late_picture_and_a_gap_keep_their_places() {
    let pictures = frame_times([13, 14, 15, 40, 41, 43]);
    let sound: Vec<u64> = (0..100).map(|n| n * MP3_FRAME_NS).collect();
    let file = muxed(vec![
        Input::new(mjpeg_caps(), pictures.clone()),
        Input::new(audio_caps(AudioFormat::Mp3, 48_000), sound.clone()),
    ])
    .await;
    assert_eq!(demuxed_pts(&file, AviStreamSelect::Video).await, pictures);
    assert_eq!(demuxed_pts(&file, AviStreamSelect::Audio).await, sound);
}

// a camera that sends one picture just ahead of the next one
#[tokio::test]
async fn one_late_picture_does_not_set_the_frame_rate() {
    const LATE_FRAME: usize = 100;
    for late_ms in [25, 36] {
        let mut pts_ns = frame_times(0..500);
        pts_ns[LATE_FRAME] += late_ms * MILLISECOND_NS;
        let file = muxed(vec![Input::new(mjpeg_caps(), pts_ns)]).await;
        assert_eq!(
            demuxed_pts(&file, AviStreamSelect::Video).await,
            frame_times(0..500)
        );
    }
}

#[tokio::test]
async fn late_sound_starts_late() {
    const LATE_NS: u64 = 480 * MILLISECOND_NS;
    let pictures = frame_times(0..25);
    for (format, step_ns, frame_len) in [
        (AudioFormat::Mp3, MP3_FRAME_NS, 16),
        (AudioFormat::PcmS16Le, 10 * MILLISECOND_NS, 480 * 4),
    ] {
        let sound: Vec<u64> = (0..50).map(|n| LATE_NS + n * step_ns).collect();
        let audio = Input {
            frame_len,
            ..Input::new(audio_caps(format, 48_000), sound.clone())
        };
        let file = muxed(vec![Input::new(mjpeg_caps(), pictures.clone()), audio]).await;
        assert_eq!(demuxed_pts(&file, AviStreamSelect::Audio).await, sound);
        assert_eq!(demuxed_pts(&file, AviStreamSelect::Video).await, pictures);
    }
}

#[tokio::test]
async fn a_gap_in_the_sound_leaves_its_frame_length() {
    const STRH_SCALE: usize = 20;
    let sound = (0..10).chain(30..40).map(|n| n * MP3_FRAME_NS);
    let input = Input::new(audio_caps(AudioFormat::Mp3, 48_000), sound);
    let file = muxed(vec![input]).await;
    let strh = header_bodies(&file, b"strh").next().unwrap();
    assert_eq!(u32_at(strh, STRH_SCALE), 1152);
}

#[tokio::test]
async fn inputs_line_up_where_their_segments_start() {
    const SEGMENT_START_NS: u64 = 10_000 * MILLISECOND_NS;
    let video = Input {
        segment: Segment {
            start: SEGMENT_START_NS,
            ..Segment::new()
        },
        ..Input::new(
            mjpeg_caps(),
            frame_times(0..5)
                .iter()
                .map(|pts_ns| SEGMENT_START_NS + pts_ns),
        )
    };
    let sound = (0..10).map(|n| n * MP3_FRAME_NS);
    let audio = Input::new(audio_caps(AudioFormat::Mp3, 48_000), sound);
    let file = muxed(vec![video, audio]).await;
    assert_eq!(
        demuxed_pts(&file, AviStreamSelect::Video).await,
        frame_times(0..5)
    );
}

#[tokio::test]
async fn reordered_video_declares_its_frame_rate() {
    const STRH_SCALE: usize = 20;
    const STRH_RATE: usize = 24;
    const STRH_LENGTH: usize = 32;
    // the last picture in decode order is a B-frame
    let decode_order = [0, 3, 1, 2, 6, 4, 5];
    let input = Input::new(h264_caps(), frame_times(decode_order));
    let file = muxed(vec![input]).await;
    let strh = header_bodies(&file, b"strh").next().unwrap();
    assert_eq!((u32_at(strh, STRH_SCALE), u32_at(strh, STRH_RATE)), (1, 25));
    assert_eq!(u32_at(strh, STRH_LENGTH), 7, "no empty chunks");
}
