// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use std::path::Path;

use dash_fixture::{concat, work_dir};
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, Caps, ChannelLayout, Segment};
use g2g_plugins::registry::default_registry;
use hls_mux_fixture::{frame, CaptureSink};
use launch::launch_path;
use separate_audio::presented_frames;

const MS: u64 = 1_000_000;
const MUXERS: [(&str, &str); 5] = [
    ("matroskamux", "mkv"),
    ("webmmux", "webm"),
    ("mpegtsmux", "ts"),
    ("eflvmux", "flv"),
    ("mp4mux", "mp4"),
];

// `frames` frames of 20 ms each, in a code 3 packet
fn opus_packet(frames: u8) -> Vec<u8> {
    const FULL_BAND_20_MS: u8 = 31;
    vec![FULL_BAND_20_MS << 3 | 3, frames, 0, 0, 0, 0, 0, 0]
}

fn opus_head() -> Vec<u8> {
    let mut head = b"OpusHead".to_vec();
    head.extend([1, 1, 0, 0]);
    head.extend(48_000u32.to_le_bytes());
    head.extend([0, 0, 0]);
    head
}

// the running times in ms of the packets, given as their frames and pts in ms, written by `muxer`
async fn written_times(
    dir: &Path,
    (muxer, extension): (&str, &str),
    segment_start_ms: u64,
    packets: &[(u8, Option<u64>)],
) -> Vec<u64> {
    let mut mux = default_registry().make_muxer(muxer, 1).unwrap();
    mux.configure_pipeline(
        0,
        &Caps::Audio {
            format: AudioFormat::Opus,
            channels: 1,
            sample_rate: 48_000,
            channel_layout: ChannelLayout::UNSPECIFIED,
        },
    )
    .unwrap();
    let mut out = CaptureSink::default();
    let segment = Segment {
        start: segment_start_ms * MS,
        ..Segment::new()
    };
    mux.process(0, PipelinePacket::Segment(segment), &mut out)
        .await
        .unwrap();
    let timing = |pts_ms: Option<u64>| FrameTiming {
        pts_ns: pts_ms.map_or(FrameTiming::PTS_NONE, |ms| ms * MS),
        dts_ns: FrameTiming::DTS_NONE,
        ..FrameTiming::default()
    };
    mux.process(0, frame(opus_head(), timing(None)), &mut out)
        .await
        .unwrap();
    for &(frames, pts_ms) in packets {
        let packet = frame(opus_packet(frames), timing(pts_ms));
        mux.process(0, packet, &mut out).await.unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut out).await.unwrap();
    let path = dir.join(format!("untimed.{extension}"));
    std::fs::write(&path, concat(&out.frames)).unwrap();
    let location = launch_path(&path);
    let line = format!("filesrc location={location} ! parsebin ! {{sink}}");
    let presented = &presented_frames(&line).await["audio"];
    // the demuxers send the `OpusHead` ahead of the packets
    let headers = presented.len() - packets.len();
    let packets = presented[headers..].iter();
    packets.map(|packet| packet.running_ns / MS).collect()
}

fn steps(times: &[u64]) -> Vec<u64> {
    times.windows(2).map(|pair| pair[1] - pair[0]).collect()
}

#[tokio::test]
async fn packets_ahead_of_the_first_timestamp_count_back_from_it() {
    let dir = work_dir("m3319", "ahead");
    let packets = [(1, None), (3, None), (1, Some(100)), (1, Some(120))];
    for muxer in MUXERS {
        let times = written_times(&dir, muxer, 0, &packets).await;
        assert_eq!(steps(&times), [20, 60, 20], "{muxer:?}: {times:?}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn a_stream_without_timestamps_counts_from_its_segment() {
    let dir = work_dir("m3319", "none");
    for muxer in MUXERS {
        let times = written_times(&dir, muxer, 5000, &[(1, None), (3, None), (1, None)]).await;
        assert_eq!(steps(&times), [20, 60], "{muxer:?}: {times:?}");
        let times = written_times(&dir, muxer, 5000, &[(1, None); 100]).await;
        assert_eq!(steps(&times), [20; 99], "{muxer:?}: {times:?}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
