// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! A bare `decodebin` decode checked frame by frame against ffmpeg's
//! `-f framemd5` checksums of the same fixture, kept beside it as `<fixture>.framemd5`.

#![allow(dead_code)] // no one test file uses every helper here

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_plugins::registry::default_registry;
use md5::{Digest, Md5};

struct ZeroClock;
impl g2g_core::PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

pub(crate) struct FrameChecksums {
    pub(crate) frame_size: usize,
    pub(crate) md5s: Vec<String>,
}

// ffmpeg's framemd5 lines: `stream, dts, pts, duration, size, hash`
pub(crate) fn ffmpeg_frame_md5s(fixture: &str) -> FrameChecksums {
    let text = std::fs::read_to_string(format!("{fixture}.framemd5")).expect("framemd5 sidecar");
    let rows: Vec<Vec<&str>> = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split(',').map(str::trim).collect())
        .collect();
    FrameChecksums {
        frame_size: rows[0][4].parse().expect("frame size"),
        md5s: rows.iter().map(|row| row[5].to_string()).collect(),
    }
}

pub(crate) async fn decoded_md5s(fixture: &str, format: &str, frame_size: usize) -> Vec<String> {
    pipeline_md5s(
        &format!("filesrc location={fixture} ! decodebin"),
        format,
        frame_size,
    )
    .await
}

// `decode` is a launch line up to the decoded video, which is then written in the raw `format`
pub(crate) async fn pipeline_md5s(decode: &str, format: &str, frame_size: usize) -> Vec<String> {
    static RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let run = RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let yuv = std::env::temp_dir().join(format!("g2g-framemd5-{}-{run}.yuv", std::process::id()));
    let line = format!(
        "{decode} ! video/x-raw,format={format} ! filesink location={}",
        yuv.display()
    );
    let graph =
        parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
    let decoded = std::fs::read(&yuv).expect("decoded yuv");
    std::fs::remove_file(&yuv).ok();
    decoded.chunks(frame_size).map(frame_md5).collect()
}

pub(crate) fn frame_md5(frame: &[u8]) -> String {
    Md5::digest(frame)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
