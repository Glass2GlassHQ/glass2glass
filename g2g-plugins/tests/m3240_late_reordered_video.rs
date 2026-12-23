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
use g2g_plugins::mpegts::{TsDemuxer, STREAM_TYPE_H264, TS_PACKET_LEN};
use g2g_plugins::psdemux::PsDemuxer;
use g2g_plugins::psmux::PsMux;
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
const AAC_FRAME_NS: u64 = 1024 * 1_000_000_000 / 48_000;
// AAC-LC, 48 kHz, stereo, one empty payload byte
const ADTS_FRAME: [u8; 8] = [0xFF, 0xF1, 0x4C, 0x80, 0x01, 0x1F, 0xFC, 0x00];
const LATE_NS: u64 = 1_000_000_000;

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

async fn parsed_video() -> Vec<(Vec<u8>, FrameTiming)> {
    let mut parser = H264Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, VIDEO, &mut sink).await;
    frames(sink)
}

#[derive(Debug, PartialEq)]
enum Opening {
    SoundAlone,
    // flv has the video's config ahead of every frame
    FirstPicture,
}

struct Muxed {
    // presentation times of the video that went in, in ns after the start of the file
    presented_ns: Vec<u64>,
    file: Vec<u8>,
}

// live, with the sound due before the first picture, which presents at `late_ns`
async fn muxed_with_late_video(
    mut mux: impl MultiInputElement,
    opens_with: Opening,
    late_ns: u64,
) -> Muxed {
    mux.configure_pipeline(0, &elementary_video_caps(VideoCodec::H264))
        .unwrap();
    let audio_caps = Caps::Audio {
        format: AudioFormat::Aac,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    mux.configure_pipeline(1, &audio_caps).unwrap();
    mux.configure_liveness(true);
    mux.set_property("latency", PropValue::Uint(10_000_000))
        .unwrap();
    let mut out = CollectSink::default();
    for index in 0..40 {
        let timing = FrameTiming {
            pts_ns: index * AAC_FRAME_NS,
            duration_ns: AAC_FRAME_NS,
            keyframe: true,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(ADTS_FRAME.to_vec(), timing, index);
        mux.process(1, PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    std::thread::sleep(Duration::from_millis(100));
    mux.process(1, PipelinePacket::Tick, &mut out)
        .await
        .unwrap();
    let is_open = !out.packets.is_empty();
    assert_eq!(is_open, opens_with == Opening::SoundAlone);
    mux.process(0, PipelinePacket::Segment(Segment::new()), &mut out)
        .await
        .unwrap();
    let video = parsed_video().await;
    assert!(video[0].1.dts().is_none(), "the parser times later frames");
    let mut presented_ns = Vec::new();
    for (bytes, mut timing) in video {
        timing.pts_ns += late_ns;
        timing.map_dts(|dts_ns| dts_ns + late_ns);
        presented_ns.push(timing.pts_ns);
        let frame = Frame::from_system_bytes(bytes, timing, 0);
        mux.process(0, PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    for input in 0..2 {
        mux.process(input, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
    let file = frames(out).into_iter().flat_map(|(bytes, _)| bytes);
    Muxed {
        presented_ns,
        file: file.collect(),
    }
}

// the presentation and decode times of the video, in 90 kHz ticks after the first sound
type Times = Vec<(i64, i64)>;

fn ticks_after(start: u64, [pts, dts]: [u64; 2]) -> (i64, i64) {
    (pts as i64 - start as i64, dts as i64 - start as i64)
}

fn ts_times(file: &[u8]) -> Times {
    let mut demuxer = TsDemuxer::new();
    for packet in file.chunks(TS_PACKET_LEN) {
        demuxer.push_packet(packet);
    }
    demuxer.flush();
    let (video, audio): (Vec<_>, Vec<_>) = demuxer
        .take_units()
        .into_iter()
        .partition(|unit| unit.stream_type == STREAM_TYPE_H264);
    let start = audio[0].pts_90khz.unwrap();
    video
        .iter()
        .map(|unit| {
            let pts = unit.pts_90khz.unwrap();
            ticks_after(start, [pts, unit.dts_90khz.unwrap_or(pts)])
        })
        .collect()
}

fn ps_times(file: &[u8]) -> Times {
    const VIDEO_STREAM: u8 = 0xE0;
    let mut demuxer = PsDemuxer::new();
    demuxer.push_data(file);
    demuxer.flush().unwrap();
    let (video, audio): (Vec<_>, Vec<_>) = demuxer
        .take_units()
        .into_iter()
        .partition(|unit| unit.stream_id == VIDEO_STREAM);
    let start = audio[0].pts_90khz.unwrap();
    video
        .iter()
        .map(|unit| {
            let pts = unit.pts_90khz.unwrap();
            ticks_after(start, [pts, unit.dts_90khz.unwrap_or(pts)])
        })
        .collect()
}

fn ticks_of_ms(ms: u32) -> u64 {
    u64::from(ms) * 90
}

fn flv_times(file: &[u8]) -> Times {
    let tags = flv_tags(file);
    // packet type 1 is a frame, the others are the sequence header and end
    let media = |tag_type: u8| {
        let of_track = tags.iter().filter(move |tag| tag.tag_type == tag_type);
        of_track.filter(|tag| tag.body[1] == 1)
    };
    let start = ticks_of_ms(media(TAG_AUDIO).next().unwrap().timestamp_ms);
    media(TAG_VIDEO)
        .map(|tag| {
            let offset_ms = u32::from_be_bytes([0, tag.body[2], tag.body[3], tag.body[4]]);
            let pts_ms = tag.timestamp_ms + offset_ms;
            ticks_after(start, [pts_ms, tag.timestamp_ms].map(ticks_of_ms))
        })
        .collect()
}

async fn times_by_muxer(late_ns: u64) -> [(&'static str, Vec<u64>, Times); 3] {
    let ts = muxed_with_late_video(TsMux::new(2), Opening::SoundAlone, late_ns).await;
    let ps = muxed_with_late_video(PsMux::new(2), Opening::SoundAlone, late_ns).await;
    let flv = muxed_with_late_video(FlvMuxN::new(2), Opening::FirstPicture, late_ns).await;
    [
        ("ts", ts.presented_ns, ts_times(&ts.file)),
        ("ps", ps.presented_ns, ps_times(&ps.file)),
        ("flv", flv.presented_ns, flv_times(&flv.file)),
    ]
}

// one millisecond, what FLV counts in
const TOLERANCE_90KHZ: u64 = 90;

#[tokio::test]
async fn late_video_decodes_one_frame_a_period() {
    for (muxer, presented_ns, times) in times_by_muxer(LATE_NS).await {
        assert_eq!(times.len(), presented_ns.len(), "{muxer}");
        let first_dts = (ns_to_ticks(LATE_NS, 90_000) - REORDER_DEPTH * PERIOD_90KHZ) as i64;
        for (index, ((pts, dts), presented_ns)) in times.iter().zip(presented_ns).enumerate() {
            let expected_pts = ns_to_ticks(presented_ns, 90_000) as i64;
            assert!(
                pts.abs_diff(expected_pts) <= TOLERANCE_90KHZ,
                "{muxer} frame {index}: {times:?}"
            );
            let expected_dts = first_dts + index as i64 * PERIOD_90KHZ as i64;
            assert!(
                dts.abs_diff(expected_dts) <= TOLERANCE_90KHZ,
                "{muxer} frame {index}: {dts} and not {expected_dts}"
            );
        }
    }
}

// the opening frames decode ahead of the start of a file that is already written
#[tokio::test]
async fn late_video_from_the_start_of_the_file_never_decodes_back() {
    for (muxer, presented_ns, times) in times_by_muxer(0).await {
        assert_eq!(times.len(), presented_ns.len(), "{muxer}");
        let decoded: Vec<i64> = times.iter().map(|(_, dts)| *dts).collect();
        assert!(decoded.is_sorted(), "{muxer}: {decoded:?}");
        for ((pts, dts), presented_ns) in times.iter().zip(presented_ns) {
            assert!(dts <= pts, "{muxer}: {times:?}");
            let expected_pts = ns_to_ticks(presented_ns, 90_000) as i64;
            assert!(pts.abs_diff(expected_pts) <= TOLERANCE_90KHZ, "{muxer}");
        }
    }
}
