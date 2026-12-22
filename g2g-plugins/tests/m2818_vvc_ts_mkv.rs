// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::{checksum_lines, launch, written_bytes};
use g2g_plugins::mpegts::{TsDemuxer, STREAM_TYPE_H266, TS_PACKET_LEN};

const ELEMENTARY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h266_322x182_main10.266"
);
// ffmpeg's MP4 of the same stream, whose samples demux with four-byte start codes as Matroska blocks do
const FFMPEG_MP4: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h266_322x182_main10_ffmpeg.mp4"
);
const FRAMES: usize = 40;

fn muxed(muxer: &str, file_name: &str) -> (String, Vec<u8>) {
    let bytes = written_bytes(
        &format!("filesrc location={ELEMENTARY} ! h266parse ! {muxer}"),
        file_name,
    );
    (
        format!("{}/{file_name}", env!("CARGO_TARGET_TMPDIR")),
        bytes,
    )
}

fn checksums(pipeline: &str) -> Vec<String> {
    checksum_lines(&launch(&[], &format!("{pipeline} ! checksumsink hash=md5")))
}

fn digests(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .map(|line| line.rsplit_once(' ').expect("pts and digest").1.to_string())
        .collect()
}

#[test]
fn mpegtsmux_carries_vvc_under_stream_type_0x33_and_tsdemux_returns_it() {
    let (path, ts) = muxed("mpegtsmux", "m2818.ts");
    let mut demux = TsDemuxer::new();
    for packet in ts.as_chunks::<TS_PACKET_LEN>().0 {
        demux.push_packet(packet);
    }
    let stream_types: Vec<u8> = demux.streams().iter().map(|es| es.stream_type).collect();
    assert_eq!(stream_types, vec![STREAM_TYPE_H266]);

    let parsed = checksums(&format!("filesrc location={ELEMENTARY} ! h266parse"));
    let demuxed = checksums(&format!(
        "filesrc location={path} ! tsdemux stream=h266 ! h266parse"
    ));
    assert_eq!(parsed.len(), FRAMES);
    assert_eq!(digests(&demuxed), digests(&parsed), "the same access units");
    // the transport stream starts its clock past zero, so the pts move by one offset
    let offsets: Vec<i128> = demuxed
        .iter()
        .zip(&parsed)
        .map(|(demuxed, parsed)| pts_ns(demuxed) - pts_ns(parsed))
        .collect();
    assert!(offsets.iter().all(|offset| *offset == offsets[0]));
}

// "H:MM:SS.NNNNNNNNN <digest>"
fn pts_ns(line: &str) -> i128 {
    let clock = line.split_once(' ').expect("pts and digest").0;
    let (hours_minutes, seconds) = clock.rsplit_once(':').unwrap();
    let (hours, minutes) = hours_minutes.split_once(':').unwrap();
    let (whole, fraction) = seconds.split_once('.').unwrap();
    let whole_seconds = (hours.parse::<i128>().unwrap() * 60 + minutes.parse::<i128>().unwrap())
        * 60
        + whole.parse::<i128>().unwrap();
    whole_seconds * 1_000_000_000 + fraction.parse::<i128>().unwrap()
}

#[test]
fn matroskamux_writes_a_vvc_track_matroskademux_reads_back() {
    let (path, mkv) = muxed("matroskamux", "m2818.mkv");
    assert!(mkv
        .windows(b"V_MPEGI/ISO/VVC".len())
        .any(|window| window == b"V_MPEGI/ISO/VVC"));
    let demuxed = checksums(&format!(
        "filesrc location={path} ! matroskademux stream=h266"
    ));
    let reference = checksums(&format!("filesrc location={FFMPEG_MP4} ! qtdemux"));
    assert_eq!(demuxed.len(), FRAMES);
    assert_eq!(digests(&demuxed), digests(&reference));
}
