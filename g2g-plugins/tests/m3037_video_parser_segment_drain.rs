// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Segment, VideoCodec};
use g2g_plugins::av1parse::Av1Parse;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::mpegvideoparse::MpegVideoParse;
use g2g_plugins::typefind::elementary_video_caps;

const H264: &[u8] = include_bytes!("fixtures/h264_64x48_bframes.h264");
const MPEG2: &[u8] = include_bytes!("fixtures/mpeg2_64x48_25fps_bframes.m2v");
const AV1: &[u8] = include_bytes!("fixtures/av1_321x181.obu");
// shorter than an access unit, so the parser waits for the start of the next one
const CHUNK_BYTES: usize = 100;

fn segment(start: u64, base: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        start,
        base,
        ..Segment::new()
    })
}

// how many access units leave the parser ahead of each segment, and after the last one
async fn units_between_segments(
    mut parser: impl AsyncElement,
    codec: VideoCodec,
    packets: Vec<PipelinePacket>,
) -> Vec<usize> {
    parser
        .configure_pipeline(&elementary_video_caps(codec))
        .expect("configure");
    let mut sink = CollectSink::default();
    for packet in packets {
        parser.process(packet, &mut sink).await.expect("parse");
    }
    let mut units = vec![0];
    for packet in &sink.packets {
        match packet {
            PipelinePacket::Segment(_) => units.push(0),
            PipelinePacket::DataFrame(_) => *units.last_mut().expect("never empty") += 1,
            _ => {}
        }
    }
    units
}

fn chunks(stream: &[u8]) -> Vec<PipelinePacket> {
    stream
        .chunks(CHUNK_BYTES)
        .map(|chunk| {
            let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), 0);
            PipelinePacket::DataFrame(frame)
        })
        .collect()
}

async fn assert_the_held_unit_stays_in_its_segment<P: AsyncElement>(
    parser: fn() -> P,
    codec: VideoCodec,
    stream: &[u8],
) {
    let mut once = vec![segment(1_000, 0)];
    once.extend(chunks(stream));
    let mut twice = once;
    twice.push(segment(5_000, 4_000));
    twice.extend(chunks(stream));
    twice.push(PipelinePacket::Eos);
    let units = units_between_segments(parser(), codec, twice).await;
    assert_eq!(units.len(), 3);
    assert!(units[1] > 1);
    assert_eq!(units[1], units[2], "{codec:?}: a unit crossed the segment");

    // the demuxer lowers the start of the same stream's segment in the middle of an access unit
    let mut lowered = vec![segment(1_000, 0)];
    lowered.extend(chunks(stream));
    lowered.insert(lowered.len() / 2, segment(500, 0));
    lowered.push(PipelinePacket::Eos);
    let split = units_between_segments(parser(), codec, lowered).await;
    assert_eq!(
        split.iter().sum::<usize>(),
        units[1],
        "{codec:?}: a unit was split"
    );
}

#[tokio::test]
async fn video_parsers_finish_the_held_unit_before_a_new_segment() {
    assert_the_held_unit_stays_in_its_segment(H264Parse::reframing, VideoCodec::H264, H264).await;
    assert_the_held_unit_stays_in_its_segment(MpegVideoParse::new, VideoCodec::Mpeg2, MPEG2).await;
    assert_the_held_unit_stays_in_its_segment(Av1Parse::reframing, VideoCodec::Av1, AV1).await;
}
