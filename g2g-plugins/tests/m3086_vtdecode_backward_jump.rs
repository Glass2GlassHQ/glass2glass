// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "macos", feature = "vtdecode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, Frame, PipelinePacket, VideoCodec};
use g2g_plugins::mp4demux::Mp4Demux;
use g2g_plugins::typefind::elementary_video_caps;
use g2g_plugins::vtdecode::VtDecode;
use parsed_access_units::parsed_access_units;

const B_FRAME_MP4: &[u8] = include_bytes!("fixtures/h264_64x48_bframes_elst.mp4");

struct Stream {
    caps: Caps,
    packets: Vec<PipelinePacket>,
}

impl Stream {
    async fn demuxed() -> Self {
        let mut demuxer = Mp4Demux::new();
        let container = Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        };
        demuxer.configure_pipeline(&container).unwrap();
        let mut sink = CollectSink::default();
        feed_in_chunks(&mut demuxer, B_FRAME_MP4, &mut sink).await;
        let caps = sink.packets.iter().find_map(|packet| match packet {
            PipelinePacket::CapsChanged(caps) => Some(caps.clone()),
            _ => None,
        });
        let packets = sink.packets.into_iter();
        Self {
            caps: caps.expect("the demuxer reports the stream"),
            packets: packets
                .filter(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
                .collect(),
        }
    }

    fn presentation_times(&self) -> Vec<u64> {
        sorted_times(&self.packets)
    }

    async fn feed(&self, decoder: &mut VtDecode, sink: &mut CollectSink) {
        feed(&self.packets, decoder, sink).await;
    }
}

async fn feed(units: &[PipelinePacket], decoder: &mut VtDecode, sink: &mut CollectSink) {
    for packet in units {
        let PipelinePacket::DataFrame(unit) = packet else {
            unreachable!("only access units are kept");
        };
        let bytes = unit.domain.as_system_slice().unwrap().to_vec();
        let unit = Frame::from_system_bytes(bytes, unit.timing, unit.sequence);
        let unit = PipelinePacket::DataFrame(unit);
        decoder.process(unit, sink).await.unwrap();
    }
}

fn picture_times(packets: &[PipelinePacket]) -> Vec<u64> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
            _ => None,
        })
        .collect()
}

fn sorted_times(packets: &[PipelinePacket]) -> Vec<u64> {
    let mut times = picture_times(packets);
    times.sort_unstable();
    times
}

#[tokio::test]
async fn pictures_held_at_a_jump_back_leave_before_the_replayed_ones() {
    let stream = Stream::demuxed().await;
    let mut decoder = VtDecode::h264();
    decoder.configure_pipeline(&stream.caps).unwrap();
    let mut sink = CollectSink::default();
    for _ in 0..3 {
        stream.feed(&mut decoder, &mut sink).await;
    }
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    assert_eq!(
        picture_times(&sink.packets),
        stream.presentation_times().repeat(3)
    );
}

#[tokio::test]
async fn a_replay_after_a_flush_or_an_eos_starts_with_its_first_picture() {
    let stream = Stream::demuxed().await;
    let times = stream.presentation_times();
    let mut decoder = VtDecode::h264();
    decoder.configure_pipeline(&stream.caps).unwrap();

    let mut sink = CollectSink::default();
    stream.feed(&mut decoder, &mut sink).await;
    let before_flush = picture_times(&sink.packets);
    assert!(before_flush.len() < times.len(), "pictures are still held");
    assert_eq!(before_flush, times[..before_flush.len()]);

    for end in [PipelinePacket::Flush, PipelinePacket::Eos] {
        decoder.process(end, &mut sink).await.unwrap();
        sink.packets.clear();
        stream.feed(&mut decoder, &mut sink).await;
        assert_eq!(picture_times(&sink.packets), before_flush);
    }
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    assert_eq!(picture_times(&sink.packets), times);
}

#[tokio::test]
async fn a_jump_back_before_the_first_output_keeps_the_order() {
    const UNITS_BEFORE_JUMP: usize = 10;
    let stream = Stream::demuxed().await;
    let mut decoder = VtDecode::h264();
    decoder.configure_pipeline(&stream.caps).unwrap();
    let mut sink = CollectSink::default();
    let units_before_jump = &stream.packets[..UNITS_BEFORE_JUMP];
    feed(units_before_jump, &mut decoder, &mut sink).await;
    assert_eq!(picture_times(&sink.packets), [0u64; 0]);
    stream.feed(&mut decoder, &mut sink).await;
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let before_jump = sorted_times(units_before_jump);
    assert_eq!(
        picture_times(&sink.packets),
        [before_jump, stream.presentation_times()].concat()
    );
}

// a CRA picture starts no coded video sequence, so the bitstream does not mark the jump
#[tokio::test]
async fn a_jump_back_to_an_open_gop_keeps_the_order() {
    const OPEN_GOP_H265: &[u8] = include_bytes!("fixtures/h265_640x480_opengop.hevc");
    const CRA_UNIT: usize = 10;
    let units: Vec<PipelinePacket> = parsed_access_units(VideoCodec::H265, OPEN_GOP_H265)
        .await
        .into_iter()
        .map(PipelinePacket::DataFrame)
        .collect();
    let mut decoder = VtDecode::h265();
    decoder
        .configure_pipeline(&elementary_video_caps(VideoCodec::H265))
        .unwrap();
    let mut sink = CollectSink::default();
    feed(&units, &mut decoder, &mut sink).await;
    feed(&units[CRA_UNIT..], &mut decoder, &mut sink).await;
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let times = picture_times(&sink.packets);
    let (before_jump, replayed) = times.split_at(units.len());
    assert_eq!(before_jump, sorted_times(&units));
    // VideoToolbox can skip the leading pictures, whose references are gone
    assert_eq!(replayed.first(), picture_times(&units).get(CRA_UNIT));
    assert!(replayed.is_sorted(), "{replayed:?}");
}
