// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// reads what tools/mpegh-fixtures.sh fetches, and skips without it
#![cfg(feature = "mpegh")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/mpegh_fixtures.rs"]
mod mpegh_fixtures;

use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, PropValue, Segment};
use g2g_plugins::mpeghdec::MpeghDec;

use collect_sink::CollectSink;
use mpegh_fixtures::{
    data_frames, demux_mp4_audio, demux_ts_mpegh, first_caps, mpegh_fixture, MHA1_MP4, STEREO_MP4,
};

const CICP_STEREO: i64 = 2;
const STEREO_TS: &str = "mpegh_cicp_02_baseline_32kbps_cont_2000.ts";
const LATER_PERIOD_NS: u64 = 3_600_000_000_000;

fn copied(packet: &PipelinePacket) -> PipelinePacket {
    match packet {
        PipelinePacket::DataFrame(frame) => PipelinePacket::DataFrame(frame.share()),
        PipelinePacket::CapsChanged(caps) => PipelinePacket::CapsChanged(caps.clone()),
        PipelinePacket::Segment(segment) => PipelinePacket::Segment(*segment),
        PipelinePacket::Tags { tags, scope } => PipelinePacket::Tags {
            tags: tags.clone(),
            scope: *scope,
        },
        PipelinePacket::Flush => PipelinePacket::Flush,
        PipelinePacket::Eos => PipelinePacket::Eos,
        other => panic!("{other:?} from a demuxer"),
    }
}

fn all_copied(packets: &[PipelinePacket]) -> Vec<PipelinePacket> {
    packets.iter().map(copied).collect()
}

async fn decode(packets: &[PipelinePacket]) -> Vec<PipelinePacket> {
    let mut decoder = MpeghDec::new();
    decoder
        .set_property("target-layout", PropValue::Int(CICP_STEREO))
        .expect("a CICP layout");
    decoder
        .configure_pipeline(&first_caps(packets).expect("the demuxer announces caps"))
        .expect("MPEG-H caps");
    let mut sink = CollectSink::default();
    for packet in packets {
        decoder
            .process(copied(packet), &mut sink)
            .await
            .expect("decode");
    }
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("drain");
    sink.packets
}

fn samples(packets: &[PipelinePacket]) -> Vec<u8> {
    data_frames(packets)
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect()
}

fn segments(packets: &[PipelinePacket]) -> Vec<Segment> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::Segment(segment) => Some(*segment),
            _ => None,
        })
        .collect()
}

fn index_of_segment(packets: &[PipelinePacket], wanted: Segment) -> usize {
    packets
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Segment(segment) if *segment == wanted))
        .expect("the segment is passed on")
}

fn shifted(packets: &[PipelinePacket], by_ns: u64) -> Vec<PipelinePacket> {
    packets
        .iter()
        .map(copied)
        .map(|packet| match packet {
            PipelinePacket::DataFrame(mut frame) => {
                if let Some(pts_ns) = frame.timing.pts() {
                    frame.timing.pts_ns = pts_ns + by_ns;
                    frame.timing.dts_ns = pts_ns + by_ns;
                }
                PipelinePacket::DataFrame(frame)
            }
            PipelinePacket::Segment(segment) => PipelinePacket::Segment(Segment {
                start: segment.start + by_ns,
                position: segment.position + by_ns,
                ..segment
            }),
            other => other,
        })
        .collect()
}

async fn assert_a_rate_change_loses_no_sample(demuxed: Vec<PipelinePacket>) {
    let opened_by = *segments(&demuxed).last().unwrap_or(&Segment::new());
    let frames: Vec<(usize, u64)> = demuxed
        .iter()
        .enumerate()
        .filter_map(|(index, packet)| match packet {
            PipelinePacket::DataFrame(frame) => Some((index, frame.timing.pts()?)),
            _ => None,
        })
        .collect();
    let (middle, start) = frames[frames.len() / 2];
    let faster = Segment {
        start,
        position: start,
        rate: 1.02,
        ..opened_by
    };
    let mut packets = all_copied(&demuxed);
    packets.insert(middle, PipelinePacket::Segment(faster));

    let uninterrupted = decode(&demuxed).await;
    let decoded = decode(&packets).await;
    assert!(
        samples(&decoded) == samples(&uninterrupted),
        "a new segment in a continuous stream changes no sample"
    );
    let changed_at = index_of_segment(&decoded, faster);
    let before = data_frames(&decoded[..changed_at]);
    let after = data_frames(&decoded[changed_at..]);
    assert!(before.iter().all(|(_, timing)| timing.pts_ns < start));
    assert!(after
        .iter()
        .all(|(_, timing)| timing.pts_ns + timing.duration_ns > start));
    assert!(!before.is_empty() && !after.is_empty());
}

#[tokio::test]
async fn a_rate_change_splits_the_samples_where_its_segment_starts() {
    if let Some(mp4) = mpegh_fixture(STEREO_MP4) {
        assert_a_rate_change_loses_no_sample(demux_mp4_audio(mp4, "mpegh").await).await;
    }
    if let Some(mp4) = mpegh_fixture(MHA1_MP4) {
        assert_a_rate_change_loses_no_sample(demux_mp4_audio(mp4, "mpegh-raw").await).await;
    }
    if let Some(ts) = mpegh_fixture(STEREO_TS) {
        assert_a_rate_change_loses_no_sample(demux_ts_mpegh(&ts).await).await;
    }
}

async fn assert_a_jump_loses_no_sample(first: Vec<PipelinePacket>, second: Vec<PipelinePacket>) {
    let new_segment = Segment {
        base: 1,
        ..*segments(&second).last().unwrap_or(&Segment::new())
    };
    let media = |packets: &[PipelinePacket]| {
        packets
            .iter()
            .filter(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
            .map(copied)
            .collect::<Vec<_>>()
    };
    let mut packets = all_copied(&first);
    packets.push(PipelinePacket::Segment(new_segment));
    packets.extend(media(&second));

    let decoded = decode(&packets).await;
    let changed_at = index_of_segment(&decoded, new_segment);
    assert!(
        samples(&decoded[..changed_at]) == samples(&decode(&first).await),
        "the whole stream before the jump leaves ahead of the new segment"
    );
    assert!(
        samples(&decoded[changed_at..]) == samples(&decode(&second).await),
        "the stream after the jump decodes as it does alone"
    );
}

#[tokio::test]
async fn a_jump_in_time_drains_the_samples_ahead_of_its_segment() {
    for (file, stream) in [(STEREO_MP4, "mpegh"), (MHA1_MP4, "mpegh-raw")] {
        let Some(mp4) = mpegh_fixture(file) else {
            continue;
        };
        let demuxed = demux_mp4_audio(mp4, stream).await;
        assert_a_jump_loses_no_sample(all_copied(&demuxed), shifted(&demuxed, LATER_PERIOD_NS))
            .await;
        assert_a_jump_loses_no_sample(all_copied(&demuxed), demuxed).await;
    }
}

#[tokio::test]
async fn a_segment_at_the_end_or_ahead_of_a_flush_is_passed_on() {
    let Some(mp4) = mpegh_fixture(STEREO_MP4) else {
        return;
    };
    let demuxed = demux_mp4_audio(mp4, "mpegh").await;
    let last = Segment {
        base: 1,
        ..Segment::new()
    };
    let mut at_the_end = all_copied(&demuxed);
    at_the_end.push(PipelinePacket::Segment(last));
    let decoded = decode(&at_the_end).await;
    assert!(
        samples(&decoded[..index_of_segment(&decoded, last)]) == samples(&decode(&demuxed).await)
    );

    at_the_end.push(PipelinePacket::Flush);
    let decoded = decode(&at_the_end).await;
    let flushed_at = decoded
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Flush))
        .expect("the flush is passed on");
    assert!(index_of_segment(&decoded, last) < flushed_at);
}
