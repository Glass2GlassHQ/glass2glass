// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2887: the H.26x parsers time decoding for a raw stream with B frames, and
// fragmented mp4mux writes those times, back to the frames ahead of zero.

#![cfg(feature = "std")]

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{AsyncElement, Frame, PipelineClock, VideoCodec};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::h266parse::H266Parse;
use g2g_plugins::registry::default_registry;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const MP4_TIMESCALE: i64 = 90_000;
const NANOS_PER_SECOND: i64 = 1_000_000_000;

struct Stream {
    fixture: &'static str,
    parser: &'static str,
    codec: VideoCodec,
    // the SPS's reorder depth
    reorder_depth: usize,
    frame_period_ns: i64,
}

const H264: Stream = Stream {
    fixture: "h264_64x48_bframes.h264",
    parser: "h264parse",
    codec: VideoCodec::H264,
    reorder_depth: 2,
    frame_period_ns: NANOS_PER_SECOND / 30,
};
const H265: Stream = Stream {
    fixture: "h265_320x180.hevc",
    parser: "h265parse",
    codec: VideoCodec::H265,
    reorder_depth: 2,
    frame_period_ns: NANOS_PER_SECOND / 30,
};
// its IDR is coded first and shown 24th
const H266: Stream = Stream {
    fixture: "h266_322x182_main10.266",
    parser: "h266parse",
    codec: VideoCodec::H266,
    reorder_depth: 5,
    frame_period_ns: NANOS_PER_SECOND / 25,
};

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn frame_timings(sink: CollectSink) -> Vec<FrameTiming> {
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect()
}

async fn parsed(stream: &Stream) -> Vec<FrameTiming> {
    let bytes = std::fs::read(format!("{FIXTURES}/{}", stream.fixture)).unwrap();
    let caps = elementary_video_caps(stream.codec);
    let mut sink = CollectSink::default();
    match stream.codec {
        VideoCodec::H264 => {
            let mut parser = H264Parse::reframing();
            parser.configure_pipeline(&caps).unwrap();
            feed_in_chunks(&mut parser, &bytes, &mut sink).await;
        }
        VideoCodec::H265 => {
            let mut parser = H265Parse::reframing();
            parser.configure_pipeline(&caps).unwrap();
            feed_in_chunks(&mut parser, &bytes, &mut sink).await;
        }
        _ => {
            let mut parser = H266Parse::reframing();
            parser.configure_pipeline(&caps).unwrap();
            feed_in_chunks(&mut parser, &bytes, &mut sink).await;
        }
    }
    frame_timings(sink)
}

async fn check_parsed_decode_times(stream: &Stream) {
    let timings = parsed(stream).await;
    let (opening, timed) = timings.split_at(stream.reorder_depth);
    assert!(
        opening.iter().all(|timing| timing.dts().is_none()),
        "{}: the opening frames decode before zero",
        stream.fixture
    );
    assert_eq!(timed[0].dts(), Some(0), "{}", stream.fixture);
    for (index, timing) in timed.iter().enumerate() {
        let dts_ns = timing.dts().expect("a decode time") as i64;
        let expected = index as i64 * stream.frame_period_ns;
        assert!(
            (dts_ns - expected).abs() <= index as i64 + 1,
            "{}: frame {index} decodes at {dts_ns}, not {expected}",
            stream.fixture
        );
        assert!(dts_ns as u64 <= timing.pts_ns);
    }
}

#[tokio::test]
async fn h26x_parsers_count_decode_times_from_the_reorder_depth() {
    for stream in [&H264, &H265, &H266] {
        check_parsed_decode_times(stream).await;
    }
}

#[tokio::test]
async fn a_stream_without_reordering_is_left_to_decode_when_it_presents() {
    let timings = parsed(&Stream {
        fixture: "h265_640x480.h265",
        reorder_depth: 0,
        ..H265
    })
    .await;
    assert!(timings.len() > 1);
    assert!(timings.iter().all(|timing| timing.dts().is_none()));
}

#[tokio::test]
async fn an_upstream_decode_time_is_kept() {
    let bytes = std::fs::read(format!("{FIXTURES}/{}", H265.fixture)).unwrap();
    let mut parser = H265Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H265))
        .unwrap();
    let upstream = FrameTiming {
        dts_ns: 7,
        ..FrameTiming::default()
    };
    let mut sink = CollectSink::default();
    let frame = Frame::from_system_bytes(bytes, upstream, 0);
    parser
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    parser
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let timings = frame_timings(sink);
    assert!(timings.len() > H265.reorder_depth);
    assert_eq!(timings[0].dts_ns, upstream.dts_ns);
    assert!(
        timings[1..].iter().all(|timing| timing.dts().is_none()),
        "the parser adds no decode times of its own"
    );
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

fn child<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> &'a [u8] {
    path.iter().fold(data, |data, kind| {
        boxes(data)
            .into_iter()
            .find(|(found, _)| found == *kind)
            .unwrap_or_else(|| panic!("no {} box", String::from_utf8_lossy(*kind)))
            .1
    })
}

fn be32(data: &[u8], offset: usize) -> i64 {
    i64::from(u32::from_be_bytes(
        data[offset..offset + 4].try_into().unwrap(),
    ))
}

struct Sample {
    decode: i64,
    presentation: i64,
}

// reads the tfdt version 1 and the trun rows of duration, size, flags and composition offset mp4mux writes
fn fragment_samples(file: &[u8]) -> Vec<Sample> {
    const COMPOSITION_OFFSETS: u8 = 0x08;
    let mut samples = Vec::new();
    for (_, moof) in boxes(file).into_iter().filter(|(kind, _)| kind == b"moof") {
        let mut decode = be32(child(moof, &[b"traf", b"tfdt"]), 8);
        let trun = child(moof, &[b"traf", b"trun"]);
        let has_offsets = trun[2] & COMPOSITION_OFFSETS != 0;
        let row_len = if has_offsets { 16 } else { 12 };
        for row in trun[12..].chunks_exact(row_len) {
            let offset = if has_offsets { be32(row, 12) } else { 0 };
            samples.push(Sample {
                decode,
                presentation: decode + offset,
            });
            decode += be32(row, 0);
        }
    }
    samples
}

async fn mux_fragmented(stream: &Stream, mux: &str) -> Vec<u8> {
    let out = std::env::temp_dir().join(format!(
        "g2g-m2887-{}-{}-{}.mp4",
        stream.parser,
        mux.len(),
        std::process::id()
    ));
    let line = format!(
        "filesrc location={FIXTURES}/{} ! {} ! {mux} ! filesink location={}",
        stream.fixture,
        stream.parser,
        out.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let file = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    file
}

async fn check_fragmented(stream: &Stream, mux: &str) {
    let parsed = parsed(stream).await;
    let file = mux_fragmented(stream, mux).await;
    let samples = fragment_samples(&file);
    assert_eq!(samples.len(), parsed.len(), "{}", stream.fixture);
    let ticks = |ns: i64| (ns * MP4_TIMESCALE + NANOS_PER_SECOND / 2) / NANOS_PER_SECOND;
    let period = ticks(stream.frame_period_ns);
    for pair in samples.windows(2) {
        assert_eq!(pair[1].decode - pair[0].decode, period);
    }
    let elst = child(&file, &[b"moov", b"trak", b"edts", b"elst"]);
    let (segment_duration_ms, media_time) = (be32(elst, 8), be32(elst, 12));
    assert_eq!(media_time, stream.reorder_depth as i64 * period);
    for (sample, timing) in samples.iter().zip(&parsed) {
        assert_eq!(
            sample.presentation - media_time,
            ticks(timing.pts_ns as i64)
        );
    }
    let duration_ms = samples.len() as i64 * stream.frame_period_ns / 1_000_000;
    assert!(
        (segment_duration_ms - duration_ms).abs() <= 1,
        "the edit keeps every frame: {segment_duration_ms} ms of {duration_ms}"
    );
}

#[tokio::test]
async fn fragmented_mp4_presents_every_frame_at_its_pts() {
    for stream in [&H264, &H265, &H266] {
        check_fragmented(stream, "mp4mux").await;
        check_fragmented(stream, "mp4mux fragment-duration=200").await;
    }
}
