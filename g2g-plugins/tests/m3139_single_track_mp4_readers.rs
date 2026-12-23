// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::FrameTiming;
use g2g_core::runtime::SourceLoop;
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, PipelinePacket, Rate};
use g2g_plugins::fmp4demux::Fmp4Demux;
use g2g_plugins::mp4audiosrc::Mp4AudioSrc;
use g2g_plugins::mp4src::Mp4Src;

const FRAME_NS: u64 = 40_000_000;
// ffmpeg -c:v libx264 -bf 2 -movflags frag_keyframe, so the moov has the first samples
const SAMPLES_IN_MOOV: &str = "h264_aac_frag_keyframe.mp4";
// ffprobe's packet count of its video track
const SAMPLES_IN_MOOV_PICTURES: usize = 75;
// ffmpeg's fragmented files with the default sample duration moved from every tfhd to the trex
const TREX_DURATION: &str = "h264_64x48_25fps_trex_duration_frag.mp4";
const TREX_DURATION_SOUND: &str = "aac_48000_trex_duration_frag.mp4";

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn timings(sink: &CollectSink) -> Vec<FrameTiming> {
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect()
}

async fn play(mut source: impl SourceLoop) -> CollectSink {
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    source.run(&mut sink).await.unwrap();
    sink
}

// a decode time an ffprobe packet has every 40 ms, whatever order the pictures are shown in
#[tokio::test]
async fn mp4src_reads_the_moovs_samples_and_every_decode_time() {
    let read = timings(&play(Mp4Src::new(fixture(SAMPLES_IN_MOOV))).await);
    let decoded: Vec<u64> = read.iter().map(|timing| timing.dts_ns).collect();
    let expected: Vec<u64> = (0..SAMPLES_IN_MOOV_PICTURES as u64)
        .map(|picture| picture * FRAME_NS)
        .collect();
    assert_eq!(decoded, expected);
    // ffprobe's first pts
    let presented: Vec<u64> = read[..5].iter().map(|timing| timing.pts_ns).collect();
    assert_eq!(presented, [2, 5, 3, 4, 8].map(|frame| frame * FRAME_NS));
}

fn assert_25_fps(sink: &CollectSink) {
    let read = timings(sink);
    assert_eq!(read.len(), 25);
    for (picture, timing) in (0u64..).zip(&read) {
        assert_eq!(timing.pts_ns, picture * FRAME_NS);
        assert_eq!(timing.duration_ns, FRAME_NS);
    }
    let framerate = sink.packets.iter().find_map(|packet| match packet {
        PipelinePacket::CapsChanged(Caps::CompressedVideo { framerate, .. }) => Some(framerate),
        _ => None,
    });
    assert_eq!(framerate, Some(&Rate::Fixed(25 << 16)));
}

#[tokio::test]
async fn a_duration_in_the_trex_times_the_pictures() {
    assert_25_fps(&play(Mp4Src::new(fixture(TREX_DURATION))).await);

    let mut demux = Fmp4Demux::new();
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    let file = std::fs::read(fixture(TREX_DURATION)).unwrap();
    feed_in_chunks(&mut demux, &file, &mut sink).await;
    assert_25_fps(&sink);
}

#[tokio::test]
async fn a_duration_in_the_trex_times_the_sound() {
    let read = timings(&play(Mp4AudioSrc::new(fixture(TREX_DURATION_SOUND))).await);
    let started: Vec<u64> = read[..3]
        .iter()
        .map(|timing| timing.pts_ns / 1000)
        .collect();
    // 1024 samples at 48 kHz
    assert_eq!(started, [0, 21_333, 42_666]);
}
