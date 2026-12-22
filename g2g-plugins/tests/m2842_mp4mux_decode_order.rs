// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2842: a progressive mp4mux file keeps a reordered stream that carries no
// decode times in decode order, presenting each frame where its PTS says.

#![cfg(feature = "std")]

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{AsyncElement, PipelineClock, VideoCodec};
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::registry::default_registry;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/mp4_demux.rs"]
mod mp4_demux;
use annexb::nal_payloads;
use collect_sink::{feed_in_chunks, CollectSink};
use mp4_demux::demux;

const FIXTURE: &str = "h265_320x180.hevc";
const FULL_BOX_HEADER: usize = 4;
// VPS, SPS, PPS and access unit delimiters, which the muxer moves or drops
const H265_HEADER_NAL_TYPES: core::ops::RangeInclusive<u8> = 32..=35;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn fixture() -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{FIXTURE}")).unwrap()
}

struct ParsedUnit {
    slices: Vec<Vec<u8>>,
    pts_ns: u64,
}

fn slices(access_unit: &[u8]) -> Vec<Vec<u8>> {
    nal_payloads(access_unit)
        .into_iter()
        .filter(|nal| !H265_HEADER_NAL_TYPES.contains(&((nal[0] >> 1) & 0x3F)))
        .collect()
}

async fn parsed_units() -> Vec<ParsedUnit> {
    let mut parser = H265Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H265))
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, &fixture(), &mut sink).await;
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(ParsedUnit {
                slices: slices(frame.domain.as_system_slice().unwrap()),
                pts_ns: frame.timing.pts_ns,
            }),
            _ => None,
        })
        .collect()
}

async fn mux(test_name: &str) -> Vec<u8> {
    let out =
        std::env::temp_dir().join(format!("g2g-m2842-{test_name}-{}.mp4", std::process::id()));
    let line = format!(
        "filesrc location={FIXTURES}/{FIXTURE} ! h265parse ! mp4mux fragmented=false \
         ! filesink location={}",
        out.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let file = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    file
}

fn boxes(mut data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut children = Vec::new();
    while data.len() >= 8 {
        let size = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        children.push((data[4..8].try_into().unwrap(), &data[8..size]));
        data = &data[size..];
    }
    children
}

fn path<'a>(data: &'a [u8], kinds: &[&[u8; 4]]) -> Option<&'a [u8]> {
    kinds.iter().try_fold(data, |data, kind| {
        boxes(data)
            .into_iter()
            .find(|(found, _)| found == *kind)
            .map(|(_, payload)| payload)
    })
}

// (count, value) runs of an stts or ctts version 0 table, expanded to one value per sample
fn expand_runs(table: &[u8]) -> Vec<u64> {
    let (entries, _) = table[FULL_BOX_HEADER + 4..].as_chunks::<8>();
    entries
        .iter()
        .flat_map(|entry| {
            let count = u32::from_be_bytes(entry[..4].try_into().unwrap()) as usize;
            let value = u32::from_be_bytes(entry[4..].try_into().unwrap());
            std::iter::repeat_n(u64::from(value), count)
        })
        .collect()
}

fn ranks(times: &[u64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by_key(|&i| times[i]);
    let mut rank = vec![0; times.len()];
    for (position, i) in order.into_iter().enumerate() {
        rank[i] = position;
    }
    rank
}

#[tokio::test]
async fn samples_stay_in_decode_order() {
    let parsed = parsed_units().await;
    let parsed_pts: Vec<u64> = parsed.iter().map(|unit| unit.pts_ns).collect();
    assert!(
        parsed_pts.windows(2).any(|pair| pair[1] < pair[0]),
        "the fixture reorders frames"
    );
    let read = demux(&mux("decode-order").await).await;
    let written: Vec<Vec<Vec<u8>>> = read.frames.iter().map(|frame| slices(frame)).collect();
    let arrived: Vec<Vec<Vec<u8>>> = parsed.into_iter().map(|unit| unit.slices).collect();
    assert_eq!(written, arrived);
}

#[tokio::test]
async fn each_frame_presents_in_its_pts_slot() {
    let parsed_pts: Vec<u64> = parsed_units()
        .await
        .iter()
        .map(|unit| unit.pts_ns)
        .collect();
    let file = mux("presentation").await;
    let stbl = path(&file, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]).unwrap();
    let durations = expand_runs(path(stbl, &[b"stts"]).unwrap());
    let offsets = expand_runs(path(stbl, &[b"ctts"]).expect("a reordered track has a ctts"));
    assert!(durations.iter().all(|&duration| duration > 0));
    let decode_times: Vec<u64> = durations
        .iter()
        .scan(0, |decode_time, duration| {
            let start = *decode_time;
            *decode_time += duration;
            Some(start)
        })
        .collect();
    let presentation_times: Vec<u64> = decode_times
        .iter()
        .zip(&offsets)
        .map(|(decode, offset)| decode + offset)
        .collect();
    assert_eq!(ranks(&presentation_times), ranks(&parsed_pts));

    let elst = path(&file, &[b"moov", b"trak", b"edts", b"elst"]).expect("an edit list");
    // version 0: entry count, then segment duration and media time
    let media_time = u32::from_be_bytes(
        elst[FULL_BOX_HEADER + 8..FULL_BOX_HEADER + 12]
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        u64::from(media_time),
        *presentation_times.iter().min().unwrap(),
        "the first frame presents at the start of the movie"
    );
}
