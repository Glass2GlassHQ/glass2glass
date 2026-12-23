// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{Frame, MultiInputElement, PropValue, Segment};
use g2g_plugins::flvmuxn::FlvMuxN;
use g2g_plugins::matroska::MatroskaDemuxer;
use g2g_plugins::mkvmuxn::MkvMuxN;
use g2g_plugins::mpegts::{TsDemuxer, STREAM_TYPE_AAC, STREAM_TYPE_H264, TS_PACKET_LEN};
use g2g_plugins::psdemux::PsDemuxer;
use g2g_plugins::psmux::PsMux;
use g2g_plugins::scte35::{shift_pts_adjustment, splice_null};
use g2g_plugins::tsmuxn::TsMux;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;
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

fn segment_from(start: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start,
        ..Segment::new()
    })
}

fn captured_video() -> Vec<(Vec<u8>, FrameTiming)> {
    let mut video = shifted(synthetic_aus(1), CAPTURE_START_NS);
    video.truncate(FRAMES);
    video
}

// video captured at the wall clock beside sound that starts at 0, each in a segment of its own
async fn muxed(mux: impl MultiInputElement) -> Vec<u8> {
    muxed_from(mux, captured_video(), [CAPTURE_START_NS, 0]).await
}

async fn muxed_from(
    mut mux: impl MultiInputElement,
    video: Vec<(Vec<u8>, FrameTiming)>,
    segment_starts: [u64; 2],
) -> Vec<u8> {
    let audio = audio_access_units(FRAMES);
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    mux.configure_pipeline(1, &aac_caps()).unwrap();
    let mut out = CaptureSink::default();
    for (input, start) in segment_starts.into_iter().enumerate() {
        mux.process(input, segment_from(start), &mut out)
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

// first presentation times of the video and the audio, in ns
fn ts_starts_ns(file: &[u8]) -> [u64; 2] {
    let mut demuxer = TsDemuxer::new();
    for packet in file.chunks(TS_PACKET_LEN) {
        demuxer.push_packet(packet);
    }
    demuxer.flush();
    let units = demuxer.take_units();
    [STREAM_TYPE_H264, STREAM_TYPE_AAC].map(|stream_type| {
        let of_stream = units.iter().filter(|unit| unit.stream_type == stream_type);
        ticks_to_ns(
            of_stream.filter_map(|unit| unit.pts_90khz).min().unwrap(),
            90_000,
        )
    })
}

fn ps_starts_ns(file: &[u8]) -> [u64; 2] {
    let mut demuxer = PsDemuxer::new();
    demuxer.push_data(file);
    demuxer.flush().unwrap();
    let units = demuxer.take_units();
    [0xE0, 0xC0].map(|stream_id: u8| {
        let of_stream = units.iter().filter(|unit| unit.stream_id == stream_id);
        ticks_to_ns(
            of_stream.filter_map(|unit| unit.pts_90khz).min().unwrap(),
            90_000,
        )
    })
}

fn mkv_starts_ns(file: &[u8]) -> [u64; 2] {
    let mut demuxer = MatroskaDemuxer::new();
    demuxer.push_data(file);
    let frames = demuxer.take_frames();
    [1, 2].map(|track| {
        let of_track = frames.iter().filter(|frame| frame.track == track);
        of_track.map(|frame| frame.pts_ns).min().unwrap()
    })
}

fn flv_starts_ns(file: &[u8]) -> [u64; 2] {
    let tags = flv_tags(file);
    [TAG_VIDEO, TAG_AUDIO].map(|tag_type| {
        let media = tags
            .iter()
            .filter(|tag| tag.tag_type == tag_type && tag.body[1] != 0);
        let presented_ms = media.map(|tag| {
            let offset_ms = match tag_type {
                TAG_VIDEO => u32::from_be_bytes([0, tag.body[2], tag.body[3], tag.body[4]]),
                _ => 0,
            };
            tag.timestamp_ms + offset_ms
        });
        u64::from(presented_ms.min().unwrap()) * 1_000_000
    })
}

#[tokio::test]
async fn matroskamux_starts_every_input_at_zero() {
    let file = muxed(MkvMuxN::new(2)).await;
    assert_eq!(mkv_starts_ns(&file), [0, 0]);
}

#[tokio::test]
async fn mpegtsmux_starts_every_input_at_the_same_time() {
    let with_segments = ts_starts_ns(&muxed(TsMux::new(2)).await);
    let mut from_zero = synthetic_aus(1);
    from_zero.truncate(FRAMES);
    let expected = ts_starts_ns(&muxed_from(TsMux::new(2), from_zero, [0, 0]).await);
    assert_eq!(expected[0], expected[1]);
    assert_eq!(with_segments, expected);
}

// a B-frame stream decodes its first frame before its segment starts
fn with_decode_lead(video: Vec<(Vec<u8>, FrameTiming)>) -> Vec<(Vec<u8>, FrameTiming)> {
    const DECODE_LEAD_NS: u64 = 2 * FRAME_25FPS_NS;
    let mut video = video;
    for (_, timing) in &mut video {
        timing.dts_ns = timing.pts_ns - DECODE_LEAD_NS;
    }
    video
}

#[tokio::test]
async fn a_decode_lead_moves_no_input_against_the_others() {
    let video = || with_decode_lead(captured_video());
    let starts = [CAPTURE_START_NS, 0];
    let mkv = mkv_starts_ns(&muxed_from(MkvMuxN::new(2), video(), starts).await);
    let ts = ts_starts_ns(&muxed_from(TsMux::new(2), video(), starts).await);
    let ps = ps_starts_ns(&muxed_from(PsMux::new(2), video(), starts).await);
    let flv = flv_starts_ns(&muxed_from(FlvMuxN::new(2), video(), starts).await);
    for (muxer, [video, audio]) in [("mkv", mkv), ("ts", ts), ("ps", ps), ("flv", flv)] {
        assert_eq!(video, audio, "{muxer}");
    }
}

// a demuxer lowers the segment start when a second stream opens before the first one
#[tokio::test]
async fn a_segment_start_lowered_after_the_first_frame_counts() {
    const EARLIER_NS: u64 = 3 * FRAME_25FPS_NS;
    async fn muxed_lowered(mut mux: impl MultiInputElement) -> Vec<u8> {
        mux.configure_pipeline(0, &h264_caps()).unwrap();
        mux.configure_pipeline(1, &aac_caps()).unwrap();
        let mut out = CaptureSink::default();
        let (video_bytes, video_timing) = captured_video().remove(0);
        let lowered = CAPTURE_START_NS - EARLIER_NS;
        let (audio_bytes, audio_timing) =
            shifted(audio_access_units(1), CAPTURE_START_NS - EARLIER_NS).remove(0);
        for (input, packet) in [
            (0, segment_from(CAPTURE_START_NS)),
            (0, frame(video_bytes, video_timing)),
            (0, segment_from(lowered)),
            (1, segment_from(lowered)),
            (1, frame(audio_bytes, audio_timing)),
            (0, PipelinePacket::Eos),
            (1, PipelinePacket::Eos),
        ] {
            mux.process(input, packet, &mut out).await.unwrap();
        }
        concat(&out.frames)
    }
    let mkv = mkv_starts_ns(&muxed_lowered(MkvMuxN::new(2)).await);
    let ts = ts_starts_ns(&muxed_lowered(TsMux::new(2)).await);
    let ps = ps_starts_ns(&muxed_lowered(PsMux::new(2)).await);
    let flv = flv_starts_ns(&muxed_lowered(FlvMuxN::new(2)).await);
    for (muxer, [video, audio]) in [("mkv", mkv), ("ts", ts), ("ps", ps), ("flv", flv)] {
        assert_eq!(video - audio, EARLIER_NS, "{muxer}");
    }
}

#[tokio::test]
async fn mpegtsmux_moves_a_splice_with_its_input() {
    const CUE_AFTER_START_NS: u64 = 5 * FRAME_25FPS_NS;
    let mut mux = TsMux::new(1);
    mux.set_property("scte-35-pid", PropValue::Uint(500))
        .unwrap();
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    let mut out = CollectSink::default();
    mux.process(0, segment_from(CAPTURE_START_NS), &mut out)
        .await
        .unwrap();
    for (bytes, timing) in captured_video() {
        mux.process(0, frame(bytes, timing), &mut out)
            .await
            .unwrap();
    }
    let played_on = Segment {
        start: CAPTURE_START_NS + CUE_AFTER_START_NS,
        base: CUE_AFTER_START_NS,
        ..Segment::new()
    };
    mux.process(0, PipelinePacket::Segment(played_on), &mut out)
        .await
        .unwrap();
    let timing = FrameTiming {
        pts_ns: CAPTURE_START_NS + CUE_AFTER_START_NS,
        ..FrameTiming::default()
    };
    let cue = Frame::from_system_bytes(splice_null(), timing, 0);
    mux.process(0, PipelinePacket::SpliceInfo(cue), &mut out)
        .await
        .unwrap();
    let Some(PipelinePacket::SpliceInfo(moved)) = out.packets.last() else {
        panic!("no cue behind the muxer: {:?}", out.packets.last());
    };
    assert_eq!(moved.timing.pts_ns, CUE_AFTER_START_NS);
    let ticks = ns_to_ticks(CAPTURE_START_NS, 90_000) as i64;
    assert_eq!(
        moved.domain.as_system_slice(),
        shift_pts_adjustment(&splice_null(), -ticks).as_deref()
    );
}
