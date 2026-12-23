// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/demux_ports.rs"]
mod demux_ports;

use g2g_core::{ByteStreamEncoding, Seek, SeekFlags, SeekType};
use g2g_plugins::mkvdemux::{MkvDemuxN, MkvStream};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::tsdemux::{TsDemuxN, TsStream};

use demux_ports::Port;

const MKV: &[u8] = include_bytes!("fixtures/av_seek_h264_aac.mkv");
const MP4: &[u8] = include_bytes!("fixtures/av_seek_h264_aac.mp4");
const TS: &[u8] = include_bytes!("fixtures/av_seek_h264_aac.ts");
const TARGET_NS: u64 = 1_020_000_000;
const STOP_NS: u64 = 1_820_000_000;
const RATE: f64 = 2.0;

async fn play(seek: Seek, seek_at: impl Fn(&[u8]) -> usize) -> [(&'static str, Vec<Port>); 3] {
    let mkv = MkvDemuxN::new(vec![MkvStream::H264, MkvStream::Aac]);
    let mp4 = Mp4DemuxN::new(
        forwardable_streams(MP4)
            .into_iter()
            .map(|stream| Mp4Port {
                track_id: stream.track_id,
                caps: stream.caps,
            })
            .collect(),
    );
    let ts = TsDemuxN::new(vec![TsStream::H264, TsStream::Aac]);
    let seek = Some(seek);
    [
        (
            "mkv",
            demux_ports::play(mkv, ByteStreamEncoding::Matroska, MKV, seek, seek_at(MKV)).await,
        ),
        (
            "mp4",
            demux_ports::play(mp4, ByteStreamEncoding::IsoBmff, MP4, seek, seek_at(MP4)).await,
        ),
        (
            "ts",
            demux_ports::play(ts, ByteStreamEncoding::MpegTs, TS, seek, seek_at(TS)).await,
        ),
    ]
}

fn assert_plays_at_rate(name: &str, ports: &[Port], stop_ns: u64, target_ns: u64) {
    assert_eq!(ports.len(), 2, "{name}");
    for (index, port) in ports.iter().enumerate() {
        let segment = port.segment;
        let at = format!("{name} port {index}: {segment:?}");
        assert_eq!(segment.rate, RATE, "{at}");
        let end_ns = segment.stop.unwrap();
        let played_ns = (stop_ns - target_ns) as f64 / RATE;
        assert_eq!(
            segment.to_running_time(end_ns),
            Some(segment.base + played_ns as u64),
            "{at}"
        );
        assert_eq!(segment.to_stream_time(end_ns), Some(stop_ns), "{at}");
    }
}

#[tokio::test]
async fn a_seek_plays_at_its_rate() {
    for flags in [SeekFlags::FLUSH, SeekFlags::NONE] {
        let seek = Seek {
            rate: RATE,
            flags,
            stop_type: SeekType::Set,
            stop: STOP_NS,
            ..Seek::flush_to(TARGET_NS)
        };
        for (name, ports) in play(seek, |file| file.len() / 2).await {
            assert_plays_at_rate(name, &ports, STOP_NS, TARGET_NS);
        }
    }
}

// the first unit out sets the segment, and one of the other track that starts earlier lowers it
#[tokio::test]
async fn a_seek_to_the_start_before_the_first_unit_plays_at_its_rate() {
    let seek = Seek {
        rate: RATE,
        stop_type: SeekType::Set,
        stop: STOP_NS,
        ..Seek::flush_to(0)
    };
    for (name, ports) in play(seek, |_| 0).await {
        assert_plays_at_rate(name, &ports, STOP_NS, 0);
    }
}

#[tokio::test]
async fn the_next_seek_sets_its_own_rate() {
    for (name, ports) in play(Seek::flush_to(TARGET_NS), |_| 0).await {
        for port in ports {
            assert_eq!(port.segment.rate, 1.0, "{name}");
        }
    }
}
