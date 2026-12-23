// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "ffmpeg")]

use g2g_core::runtime::{attach_seek, parse_launch, run_graph_with_bus, LatencyProfile};
use g2g_core::{Bus, BusMessage, Seek};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

#[path = "common/sink_times.rs"]
mod sink_times;
use sink_times::{fixture, frame_times};

const MS: u64 = 1_000_000;
// one per demuxer
const AUDIO_VIDEO: [&str; 9] = [
    "av_seek_h264_aac.mp4",
    "fmp4_late_video.mp4",
    "av_seek_h264_aac.mkv",
    "av_seek_h264_aac.ts",
    "av_seek_h264_aac.flv",
    "av_seek_mpeg2_mp2.mpg",
    "av_seek_h264_mp3.avi",
    "av_seek_vp8_vorbis.ogg",
    "mxf_mpeg2_pcm.mxf",
];

async fn times_after_seek(line: &str, target_ns: u64) -> Vec<u64> {
    const BUS_CAPACITY: usize = 1024;
    let mut graph =
        parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    attach_seek(&mut graph, Seek::flush_to(target_ns)).expect("the line seeks");
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    run_graph_with_bus(
        graph,
        &WallClock::new(),
        LatencyProfile::Throughput,
        &handle,
    )
    .await
    .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
    let mut times = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Checksum { pts_ns, .. } = message {
            times.push(pts_ns);
        }
    }
    times
}

#[tokio::test]
async fn the_last_sound_plays_for_a_target_inside_it() {
    const INTO_THE_SOUND_NS: u64 = 5 * MS;
    let has_decoder = |name: &&str| cfg!(feature = "vorbis") || !name.ends_with(".ogg");
    for name in AUDIO_VIDEO.into_iter().filter(has_decoder) {
        for decodebin in ["decodebin", "decodebin name=d d.audio_0"] {
            // these two demuxers seek in their fan-out form alone
            let fans_out_only = name.ends_with(".mpg") || name.ends_with(".avi");
            if fans_out_only && decodebin == "decodebin" {
                continue;
            }
            let line = format!(
                "filesrc location={} ! {decodebin} ! audioconvert ! checksumsink name=sound",
                fixture(name)
            );
            let whole = frame_times(&line, "sound").await;
            let target = whole.last().unwrap() - whole[0] + INTO_THE_SOUND_NS;
            let after_seek = times_after_seek(&line, target).await;
            assert!(
                (1..=2).contains(&after_seek.len()),
                "{line}: {after_seek:?}"
            );
        }
    }
}

#[tokio::test]
async fn the_last_flac_packet_of_a_matroska_file_plays() {
    // ffprobe: the last packet starts at 0.192 s and the file ends at 0.24 s
    const TARGET_NS: u64 = 221 * MS;
    let line = format!(
        "filesrc location={} ! decodebin ! audioconvert ! checksumsink name=sound",
        fixture("flac_stereo_48k.mka")
    );
    assert_eq!(times_after_seek(&line, TARGET_NS).await.len(), 1);
}
