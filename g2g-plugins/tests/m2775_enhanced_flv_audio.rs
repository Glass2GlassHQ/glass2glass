// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/ffmpeg_md5.rs"]
mod ffmpeg_md5;
#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;

use std::path::{Path, PathBuf};

use ffmpeg_md5::ffmpeg_stream_md5;
use ffmpeg_tool::have_ffmpeg;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

const CODECS: [&str; 4] = ["opus", "flac", "ac3", "eac3"];

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(codec: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("flv_{codec}_48k.flv"))
}

fn output(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m2775");
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory.join(name)
}

async fn run(line: &str) {
    let graph =
        parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
}

#[tokio::test]
async fn flvdemux_hands_each_codec_to_matroskamux_intact() {
    if !have_ffmpeg() {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    for codec in CODECS {
        let remux = output(&format!("{codec}.mkv"));
        run(&format!(
            "filesrc location={} ! flvdemux stream={codec} ! matroskamux ! filesink location={}",
            fixture(codec).display(),
            remux.display()
        ))
        .await;
        assert_eq!(
            ffmpeg_stream_md5(&remux, 0),
            ffmpeg_stream_md5(&fixture(codec), 0),
            "{codec}"
        );
    }
}

#[tokio::test]
async fn ffmpeg_decodes_eflvmux_enhanced_audio() {
    if !have_ffmpeg() {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    for codec in CODECS {
        let remux = output(&format!("{codec}.flv"));
        run(&format!(
            "filesrc location={} ! flvdemux stream={codec} ! eflvmux ! filesink location={}",
            fixture(codec).display(),
            remux.display()
        ))
        .await;
        assert_eq!(
            ffmpeg_stream_md5(&remux, 0),
            ffmpeg_stream_md5(&fixture(codec), 0),
            "{codec}"
        );
    }
}

#[tokio::test]
async fn ffmpeg_decodes_each_eflvmux_audio_track() {
    if !have_ffmpeg() {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    let remux = output("three_tracks.flv");
    run(&format!(
        "filesrc location={} ! flvdemux stream=flac ! m.audio \
         filesrc location={} ! flvdemux stream=opus ! m.audio_1 \
         filesrc location={} ! flvdemux stream=ac3 ! m.audio_2 \
         eflvmux name=m ! filesink location={}",
        fixture("flac").display(),
        fixture("opus").display(),
        fixture("ac3").display(),
        remux.display()
    ))
    .await;
    for (track, codec) in ["flac", "opus", "ac3"].into_iter().enumerate() {
        assert_eq!(
            ffmpeg_stream_md5(&remux, track),
            ffmpeg_stream_md5(&fixture(codec), 0),
            "track {track}, {codec}"
        );
    }
}
