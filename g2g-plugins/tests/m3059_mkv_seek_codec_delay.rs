// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/demux_ports.rs"]
mod demux_ports;

use g2g_core::runtime::SeekController;
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, PipelinePacket, Seek, SeekType, Segment};
use g2g_plugins::matroska::MatroskaDemuxer;
use g2g_plugins::mkvdemux::{forwardable_streams, MkvDemux, MkvDemuxN, MkvStream};

use collect_sink::{feed_in_chunks, CollectSink};
use demux_ports::Port;

// H.264 without a delay, AAC with a `CodecDelay` of 21.333 ms
const FILE: &[u8] = include_bytes!("fixtures/av_seek_h264_aac.mkv");
const TARGET_NS: u64 = 1_020_000_000;
const STOP_NS: u64 = 1_500_000_000;

fn codec_delays_ns() -> Vec<u64> {
    let mut file = MatroskaDemuxer::new();
    file.push_data(FILE);
    let delays: Vec<u64> = file.tracks().iter().map(|t| t.codec_delay_ns).collect();
    assert!(delays[0] == 0 && delays[1] > 21_000_000, "{delays:?}");
    delays
}

async fn play(seek: Option<Seek>, seek_at: usize) -> Vec<Port> {
    let mut file = MatroskaDemuxer::new();
    file.push_data(FILE);
    let demux = MkvDemuxN::from_stream_infos(&forwardable_streams(&file));
    demux_ports::play(demux, ByteStreamEncoding::Matroska, FILE, seek, seek_at).await
}

fn assert_starts_at_target(segment: Segment, delay_ns: u64, at: &str) {
    let start_ns = TARGET_NS + delay_ns;
    assert_eq!(segment.start, start_ns, "{at}");
    assert_eq!(segment.to_stream_time(start_ns), Some(TARGET_NS), "{at}");
    assert_eq!(segment.to_running_time(start_ns), Some(0), "{at}");
}

#[tokio::test]
async fn a_seek_moves_each_track_by_its_codec_delay() {
    let delays_ns = codec_delays_ns();
    for (port, &delay_ns) in play(None, 0).await.iter().zip(&delays_ns) {
        assert_eq!(port.segment.start, delay_ns);
    }
    for seek_at in [0, FILE.len() / 2] {
        let ports = play(Some(Seek::flush_to(TARGET_NS)), seek_at).await;
        for (index, (port, &delay_ns)) in ports.iter().zip(&delays_ns).enumerate() {
            let at = format!("port {index}, sought at {seek_at}");
            assert_starts_at_target(port.segment, delay_ns, &at);
            assert!(port.pts_ns[0] <= port.segment.start, "{at}");
        }
        // one AAC frame is 21.333 ms, the unit at the head is the last one at or before the target
        assert!(ports[1].pts_ns[1] > ports[1].segment.start);
    }
}

#[tokio::test]
async fn a_seek_stop_moves_by_the_codec_delay() {
    let seek = Seek {
        stop_type: SeekType::Set,
        stop: STOP_NS,
        ..Seek::flush_to(TARGET_NS)
    };
    let ports = play(Some(seek), 0).await;
    for (port, delay_ns) in ports.iter().zip(codec_delays_ns()) {
        assert_eq!(port.segment.stop, Some(STOP_NS + delay_ns));
    }
}

#[tokio::test]
async fn a_single_track_demuxer_moves_a_seek_by_the_codec_delay() {
    let (app, bytes) = (SeekController::new(), SeekController::new());
    app.seek(Seek::flush_to(TARGET_NS));
    let mut demux = MkvDemux::new()
        .with_stream(MkvStream::Aac)
        .with_seek(app, bytes.clone());
    assert_eq!(bytes.take_seek(Ok).map(|seek| seek.start), Some(0));
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    demux
        .process(PipelinePacket::Flush, &mut sink)
        .await
        .unwrap();
    feed_in_chunks(&mut demux, FILE, &mut sink).await;
    let segments: Vec<Segment> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::Segment(segment) => Some(*segment),
            _ => None,
        })
        .collect();
    let [segment] = segments[..] else {
        panic!("one segment expected: {segments:?}");
    };
    assert_starts_at_target(segment, codec_delays_ns()[1], "aac");
}
