// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::time::Duration;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::time::ns_to_ticks;
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, MultiInputElement, PropValue, Segment,
    VideoCodec,
};
use g2g_plugins::flvmuxn::FlvMuxN;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::matroska::MatroskaDemuxer;
use g2g_plugins::mkvmuxn::MkvMuxN;
use g2g_plugins::mpegts::{TsDemuxer, TsMuxer, STREAM_TYPE_H264, TS_PACKET_LEN};
use g2g_plugins::psdemux::PsDemuxer;
use g2g_plugins::psmux::PsMux;
use g2g_plugins::scte35::splice_null;
use g2g_plugins::tsmuxn::TsMux;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};
#[path = "common/flv_tags.rs"]
mod flv_tags;
use flv_tags::{flv_tags, TAG_AUDIO, TAG_VIDEO};

// 30 fps, its SPS declares a reorder depth of 2
const VIDEO: &[u8] = include_bytes!("fixtures/h264_64x48_bframes.h264");
const PERIOD_90KHZ: u64 = 3000;
const REORDER_DEPTH: u64 = 2;
const DELAY_90KHZ: u64 = REORDER_DEPTH * PERIOD_90KHZ;
const DELAY_MS: u64 = DELAY_90KHZ / 90;
const AAC_FRAME_NS: u64 = 1024 * 1_000_000_000 / 48_000;
const AAC_FRAMES: u64 = 40;
// AAC-LC, 48 kHz, stereo, one empty payload byte
const ADTS_FRAME: [u8; 8] = [0xFF, 0xF1, 0x4C, 0x80, 0x01, 0x1F, 0xFC, 0x00];

struct Tracks {
    video: Vec<(Vec<u8>, FrameTiming)>,
    muxed: CollectSink,
}

async fn parsed_video() -> Vec<(Vec<u8>, FrameTiming)> {
    let mut parser = H264Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, VIDEO, &mut sink).await;
    frames(sink)
}

fn frames(sink: CollectSink) -> Vec<(Vec<u8>, FrameTiming)> {
    let frames = sink.packets.into_iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame),
        _ => None,
    });
    frames
        .map(|frame| {
            let bytes = frame.domain.require_system_slice("test").unwrap().to_vec();
            (bytes, frame.timing)
        })
        .collect()
}

fn audio_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::Aac,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn audio_timing(index: u64) -> FrameTiming {
    let pts_ns = index * AAC_FRAME_NS;
    FrameTiming {
        pts_ns,
        dts_ns: pts_ns,
        duration_ns: AAC_FRAME_NS,
        keyframe: true,
        ..FrameTiming::default()
    }
}

async fn muxed<M: MultiInputElement>(mut mux: M) -> Tracks {
    let video = parsed_video().await;
    mux.configure_pipeline(0, &elementary_video_caps(VideoCodec::H264))
        .unwrap();
    mux.configure_pipeline(1, &audio_caps()).unwrap();
    let mut out = CollectSink::default();
    for index in 0..AAC_FRAMES {
        let frame = Frame::from_system_bytes(ADTS_FRAME.to_vec(), audio_timing(index), index);
        mux.process(1, PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    for (bytes, timing) in &video {
        let frame = Frame::from_system_bytes(bytes.clone(), *timing, 0);
        mux.process(0, PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    for input in 0..2 {
        mux.process(input, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
    Tracks { video, muxed: out }
}

#[tokio::test]
async fn ts_moves_every_stream_later_by_the_opening_frames() {
    let Tracks { video, muxed } = muxed(TsMux::new(2)).await;
    let written = frames(muxed);
    let base = TsMuxer::new(STREAM_TYPE_H264).decoder_delay_90khz();
    let mut demux = TsDemuxer::new();
    for (bytes, _) in &written {
        for packet in bytes.chunks(TS_PACKET_LEN) {
            demux.push_packet(packet);
        }
    }
    demux.flush();
    let (video_units, audio_units): (Vec<_>, Vec<_>) = demux
        .take_units()
        .into_iter()
        .partition(|unit| unit.stream_type == STREAM_TYPE_H264);
    assert_eq!(video_units.len(), video.len());
    for (index, (unit, (_, timing))) in video_units.iter().zip(&video).enumerate() {
        let pts = ns_to_ticks(timing.pts_ns, 90_000) + DELAY_90KHZ + base;
        assert_eq!(unit.pts_90khz, Some(pts), "frame {index}");
        let decoded = unit.dts_90khz.unwrap_or(pts);
        assert_eq!(decoded, index as u64 * PERIOD_90KHZ + base, "frame {index}");
    }
    assert_eq!(audio_units.len() as u64, AAC_FRAMES);
    assert_eq!(audio_units[0].pts_90khz, Some(DELAY_90KHZ + base));
    let first_pts_ns = written.iter().map(|(_, timing)| timing.pts_ns).min();
    assert_eq!(first_pts_ns, Some(0), "a segmenter times by the input pts");
}

#[tokio::test]
async fn flv_moves_both_tracks_later_by_the_opening_frames() {
    const AVC_NALU: u8 = 1;
    let Tracks { video, muxed } = muxed(FlvMuxN::new(2)).await;
    let file: Vec<u8> = frames(muxed)
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect();
    let tags = flv_tags(&file);
    let pictures: Vec<_> = tags
        .iter()
        .filter(|tag| tag.tag_type == TAG_VIDEO && tag.body[1] == AVC_NALU)
        .collect();
    assert_eq!(pictures.len(), video.len());
    for (index, (tag, (_, timing))) in pictures.iter().zip(&video).enumerate() {
        let decoded_ms = index as u64 * PERIOD_90KHZ / 90;
        assert!(u64::from(tag.timestamp_ms).abs_diff(decoded_ms) <= 1);
        let offset_ms = u32::from_be_bytes([0, tag.body[2], tag.body[3], tag.body[4]]);
        let presented_ms = u64::from(tag.timestamp_ms + offset_ms);
        let expected_ms = timing.pts_ns / 1_000_000 + DELAY_MS;
        assert!(presented_ms.abs_diff(expected_ms) <= 1, "frame {index}");
    }
    let first_audio_ms = tags
        .iter()
        .filter(|tag| tag.tag_type == TAG_AUDIO)
        .map(|tag| tag.timestamp_ms)
        .find(|ms| *ms > 0);
    assert_eq!(first_audio_ms, Some(DELAY_MS as u32));
}

// live, so the file opens with the video alone, then audio arrives with `lead_ns` of it ahead of its segment start
async fn muxed_with_late_audio<M: MultiInputElement>(
    mux: &mut M,
    audio_configs: &[[u8; 2]],
    lead_ns: u64,
) -> CollectSink {
    mux.configure_pipeline(0, &elementary_video_caps(VideoCodec::H264))
        .unwrap();
    mux.configure_pipeline(1, &audio_caps()).unwrap();
    mux.configure_liveness(true);
    // long enough for the reordered opening frames to get their decode times
    mux.set_property("latency", PropValue::Uint(50_000_000))
        .unwrap();
    let mut out = CollectSink::default();
    for config in audio_configs {
        let frame = Frame::from_system_bytes(config.to_vec(), FrameTiming::default(), 0);
        mux.process(1, PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    for (bytes, timing) in parsed_video().await {
        let frame = Frame::from_system_bytes(bytes, timing, 0);
        mux.process(0, PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    const PAST_THE_FIRST_FRAME: Duration = Duration::from_millis(150);
    std::thread::sleep(PAST_THE_FIRST_FRAME);
    mux.process(0, PipelinePacket::Tick, &mut out)
        .await
        .unwrap();
    assert!(!out.packets.is_empty(), "the file opened without the audio");
    let segment = Segment {
        start: lead_ns,
        ..Segment::new()
    };
    mux.process(1, PipelinePacket::Segment(segment), &mut out)
        .await
        .unwrap();
    for index in 0..AAC_FRAMES {
        let frame = Frame::from_system_bytes(ADTS_FRAME.to_vec(), audio_timing(index), index);
        mux.process(1, PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    for input in 0..2 {
        mux.process(input, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
    out
}

// where the audio behind its segment start presents, counted from that start
fn presented_audio_ns(lead_ns: u64) -> Vec<u64> {
    (0..AAC_FRAMES)
        .filter_map(|index| (index * AAC_FRAME_NS).checked_sub(lead_ns))
        .collect()
}

// one within the video's opening delay, one past it
const LATE_AUDIO_LEADS_NS: [u64; 2] = [AAC_FRAME_NS, 9 * AAC_FRAME_NS / 2];

fn assert_late_audio_times(
    name: &str,
    written_90khz: [Vec<u64>; 2],
    output_ns: &[u64],
    lead_ns: u64,
) {
    let [video, audio] = written_90khz;
    let segment_start = *video.iter().min().unwrap();
    let expected = presented_audio_ns(lead_ns);
    assert_eq!(audio.len(), expected.len(), "{name}, lead {lead_ns}");
    for (written, expected_ns) in audio.iter().zip(&expected) {
        let expected = segment_start + ns_to_ticks(*expected_ns, 90_000);
        assert!(
            written.abs_diff(expected) <= 1,
            "{name}, lead {lead_ns}: audio at {written} and not {expected}"
        );
        let in_output = output_ns
            .iter()
            .any(|pts_ns| pts_ns.abs_diff(*expected_ns) <= 1);
        assert!(in_output, "{name}, lead {lead_ns}: {expected_ns} ns");
    }
}

#[tokio::test]
async fn audio_that_starts_after_the_file_stays_in_sync() {
    for lead_ns in LATE_AUDIO_LEADS_NS {
        let written = frames(muxed_with_late_audio(&mut TsMux::new(2), &[], lead_ns).await);
        let mut demux = TsDemuxer::new();
        for packet in written
            .iter()
            .flat_map(|(bytes, _)| bytes.chunks(TS_PACKET_LEN))
        {
            demux.push_packet(packet);
        }
        demux.flush();
        let units = demux.take_units();
        let pts_of = |video: bool| {
            let units = units
                .iter()
                .filter(|unit| (unit.stream_type == STREAM_TYPE_H264) == video);
            units.filter_map(|unit| unit.pts_90khz).collect()
        };
        let output_ns: Vec<u64> = written.iter().map(|(_, timing)| timing.pts_ns).collect();
        assert_late_audio_times("ts", [pts_of(true), pts_of(false)], &output_ns, lead_ns);

        let written = frames(muxed_with_late_audio(&mut PsMux::new(2), &[], lead_ns).await);
        let mut demux = PsDemuxer::new();
        for (bytes, _) in &written {
            demux.push_data(bytes);
        }
        demux.flush().unwrap();
        let units = demux.take_units();
        const VIDEO_STREAM: u8 = 0xE0;
        let pts_of = |video: bool| {
            let units = units
                .iter()
                .filter(|unit| (unit.stream_id == VIDEO_STREAM) == video);
            units.filter_map(|unit| unit.pts_90khz).collect()
        };
        let output_ns: Vec<u64> = written.iter().map(|(_, timing)| timing.pts_ns).collect();
        assert_late_audio_times("ps", [pts_of(true), pts_of(false)], &output_ns, lead_ns);
    }
}

#[tokio::test]
async fn a_cue_of_a_late_input_counts_from_its_segment_start() {
    const AFTER_START_NS: u64 = 500_000_000;
    for lead_ns in LATE_AUDIO_LEADS_NS {
        let mut mux = TsMux::new(2);
        let mut out = muxed_with_late_audio(&mut mux, &[], lead_ns).await;
        let timing = FrameTiming {
            pts_ns: lead_ns + AFTER_START_NS,
            ..FrameTiming::default()
        };
        let cue = Frame::from_system_bytes(splice_null(), timing, 0);
        mux.process(1, PipelinePacket::SpliceInfo(cue), &mut out)
            .await
            .unwrap();
        let Some(PipelinePacket::SpliceInfo(moved)) = out.packets.last() else {
            panic!("no cue behind the muxer");
        };
        assert_eq!(moved.timing.pts_ns, AFTER_START_NS, "lead {lead_ns}");
    }
}

// AAC-LC, 48 kHz, stereo, 960 samples a frame, which has no ADTS form, so a muxer gets it ahead of the frames
const RAW_AAC_CONFIG: [u8; 2] = [0x11, 0x94];

fn millis(times_ns: impl IntoIterator<Item = u64>) -> Vec<u64> {
    times_ns.into_iter().map(|ns| ns / 1_000_000).collect()
}

fn assert_within_a_millisecond(name: &str, written: &[u64], expected: &[u64]) {
    assert_eq!(written.len(), expected.len(), "{name}");
    for (written, expected) in written.iter().zip(expected) {
        assert!(
            written.abs_diff(*expected) <= 1,
            "{name}: {written} and not {expected}"
        );
    }
}

#[tokio::test]
async fn matroskamux_drops_late_audio_ahead_of_the_file() {
    for lead_ns in LATE_AUDIO_LEADS_NS {
        let written =
            frames(muxed_with_late_audio(&mut MkvMuxN::new(2), &[RAW_AAC_CONFIG], lead_ns).await);
        let mut demux = MatroskaDemuxer::new();
        for (bytes, _) in &written {
            demux.push_data(bytes);
        }
        let audio = demux
            .take_frames()
            .into_iter()
            .filter(|frame| frame.track == 2);
        let audio_ms = millis(audio.map(|frame| frame.pts_ns));
        let expected_ms = millis(presented_audio_ns(lead_ns));
        assert_within_a_millisecond("mkv", &audio_ms, &expected_ms);
    }
}

// gst's flvmux maps an early time to the segment start
#[tokio::test]
async fn flvmux_writes_late_audio_ahead_of_the_file_at_its_segment_start() {
    const AAC_RAW: u8 = 1;
    for lead_ns in LATE_AUDIO_LEADS_NS {
        let written =
            frames(muxed_with_late_audio(&mut FlvMuxN::new(2), &[RAW_AAC_CONFIG], lead_ns).await);
        let file: Vec<u8> = written.into_iter().flat_map(|(bytes, _)| bytes).collect();
        let audio_ms: Vec<u64> = flv_tags(&file)
            .iter()
            .filter(|tag| tag.tag_type == TAG_AUDIO && tag.body[1] == AAC_RAW)
            .map(|tag| u64::from(tag.timestamp_ms))
            .collect();
        let expected_ns =
            (0..AAC_FRAMES).map(|index| (index * AAC_FRAME_NS).saturating_sub(lead_ns));
        let expected_ms: Vec<u64> = millis(expected_ns).iter().map(|ms| ms + DELAY_MS).collect();
        assert_within_a_millisecond("flv", &audio_ms, &expected_ms);
    }
}
