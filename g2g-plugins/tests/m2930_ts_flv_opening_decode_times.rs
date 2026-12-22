// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::time::ns_to_ticks;
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, MultiInputElement, VideoCodec};
use g2g_plugins::flvmuxn::FlvMuxN;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::mpegts::{TsDemuxer, TsMuxer, STREAM_TYPE_H264, TS_PACKET_LEN};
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

async fn muxed<M: MultiInputElement>(mut mux: M) -> Tracks {
    let video = parsed_video().await;
    let audio_caps = Caps::Audio {
        format: AudioFormat::Aac,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    mux.configure_pipeline(0, &elementary_video_caps(VideoCodec::H264))
        .unwrap();
    mux.configure_pipeline(1, &audio_caps).unwrap();
    let mut out = CollectSink::default();
    for index in 0..AAC_FRAMES {
        let pts_ns = index * AAC_FRAME_NS;
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns: AAC_FRAME_NS,
            keyframe: true,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(ADTS_FRAME.to_vec(), timing, index);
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
