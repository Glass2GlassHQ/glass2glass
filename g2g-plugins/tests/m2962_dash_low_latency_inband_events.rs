// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "dash", feature = "http-server"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{audio_access_units, cmaf_mux, end_inputs, mux, read_mpd};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};
#[path = "common/low_latency_dash.rs"]
mod low_latency_dash;
use low_latency_dash::{low_latency_sink, CHUNK_DURATION_MS};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_insert, splice_packet, splice_ticks};

use g2g_core::frame::FrameTiming;
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};

const SECOND_NS: u64 = 1_000_000_000;
const TICKS_PER_SECOND: u64 = 90_000;
const INBAND_SCHEME: &str = "urn:scte:scte35:2013:bin";
const TS_PACKET_LEN: usize = 188;
const EVENT_PID: u16 = 4;

// the cue arrives just ahead of the first chunk at or after 1.4 s, in the middle of segment 2
const CUE_NS: u64 = 1_400_000_000;
const SPLICE_SECS: f64 = 2.5;

type Frames = Vec<(Vec<u8>, FrameTiming)>;

async fn package(name: &str, encoding: ByteStreamEncoding, chunks: Frames) -> Vec<Vec<u8>> {
    let dir = dash_fixture::work_dir("m2962", name);
    let (mut sink, _) = low_latency_sink(&dir, 1);
    sink.set_property("scte-35", PropValue::Str("inband".into()))
        .unwrap();
    sink.configure_pipeline(0, &bytestream(encoding)).unwrap();
    let mut cue = Some(splice_insert(9, SPLICE_SECS, None));
    for (bytes, timing) in chunks {
        if timing.pts_ns >= CUE_NS {
            if let Some(section) = cue.take() {
                let packet = splice_packet(section, CUE_NS);
                sink.process(0, packet, &mut NullSink).await.unwrap();
            }
        }
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    let video = &read_mpd(&dir).periods[0].adaptation_sets[0];
    assert_eq!(video.inband_event_streams[0].scheme_id_uri, INBAND_SCHEME);
    end_inputs(&mut sink, 1).await;
    let extension = match encoding {
        ByteStreamEncoding::MpegTs => "ts",
        _ => "m4s",
    };
    (1..=4)
        .map(|number| std::fs::read(dir.join(format!("video_0_{number:05}.{extension}"))).unwrap())
        .collect()
}

fn top_level_boxes(mut bytes: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut boxes = Vec::new();
    while !bytes.is_empty() {
        let size = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize;
        boxes.push((bytes[4..8].try_into().unwrap(), &bytes[8..size]));
        bytes = &bytes[size..];
    }
    boxes
}

fn moofs_ahead_of_events(segment: &[u8]) -> Vec<usize> {
    let boxes = top_level_boxes(segment);
    let events = boxes
        .iter()
        .enumerate()
        .filter(|(_, (kind, _))| kind == b"emsg");
    events
        .map(|(at, _)| {
            boxes[..at]
                .iter()
                .filter(|(kind, _)| kind == b"moof")
                .count()
        })
        .collect()
}

#[tokio::test]
async fn a_cue_goes_ahead_of_the_next_chunk_and_again_ahead_of_the_next_segment() {
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION_MS);
    let chunks = mux(muxer, &h264_caps(), &synthetic_aus(4)).await;
    let segments = package("cmaf", ByteStreamEncoding::IsoBmff, chunks).await;
    let chunks_before_cue = ((CUE_NS - SECOND_NS) / 1_000_000 / CHUNK_DURATION_MS) as usize;
    let placed: Vec<Vec<usize>> = segments
        .iter()
        .map(|segment| moofs_ahead_of_events(segment))
        .collect();
    assert_eq!(placed, [vec![], vec![chunks_before_cue], vec![0], vec![]]);
    let event = |segment: &[u8]| {
        let boxes = top_level_boxes(segment);
        let (_, payload) = boxes.iter().find(|(kind, _)| kind == b"emsg").unwrap();
        payload.to_vec()
    };
    let first = event(&segments[1]);
    assert_eq!(first, event(&segments[2]), "the repeat is the same event");
    let presentation_time = u64::from_be_bytes(first[8..16].try_into().unwrap());
    assert_eq!(
        presentation_time,
        (SPLICE_SECS * TICKS_PER_SECOND as f64) as u64
    );
}

// where the event starts after its segment, and the position of its packet
fn ts_event(segment: &[u8]) -> Option<(u32, usize)> {
    let packets: Vec<&[u8]> = segment.chunks(TS_PACKET_LEN).collect();
    let at = packets
        .iter()
        .position(|packet| u16::from_be_bytes([packet[1] & 0x1F, packet[2]]) == EVENT_PID)?;
    let packet = packets[at];
    let emsg_at = packet.windows(4).position(|kind| kind == b"emsg").unwrap();
    // version and flags, the scheme and an empty value, then the timescale
    let delta_at = emsg_at + 4 + 4 + INBAND_SCHEME.len() + 2 + 4;
    let delta = u32::from_be_bytes(packet[delta_at..delta_at + 4].try_into().unwrap());
    Some((delta, at))
}

#[tokio::test]
async fn a_transport_stream_carries_the_cue_in_both_segments() {
    let video = with_parameter_sets(synthetic_aus(4));
    let frames = mux_av_ts(&video, &audio_access_units(4 * GOP)).await;
    let segments = package("ts", ByteStreamEncoding::MpegTs, frames).await;
    assert_eq!(ts_event(&segments[0]), None);
    let (delta, packet) = ts_event(&segments[1]).unwrap();
    let splice_ticks = splice_ticks(&splice_insert(9, SPLICE_SECS, None)) as u32;
    assert!(packet > 0, "in the middle of the segment");
    assert_eq!(delta, splice_ticks - TICKS_PER_SECOND as u32);
    assert_eq!(
        ts_event(&segments[2]),
        Some((splice_ticks - 2 * TICKS_PER_SECOND as u32, 0))
    );
    assert_eq!(ts_event(&segments[3]), None);
}
