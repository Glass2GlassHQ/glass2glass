// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // not every test file uses every helper here

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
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

pub(crate) fn child<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> &'a [u8] {
    path.iter().fold(data, |data, kind| {
        boxes(data)
            .into_iter()
            .find(|(found, _)| found == *kind)
            .unwrap_or_else(|| panic!("no {} box", String::from_utf8_lossy(*kind)))
            .1
    })
}

pub(crate) fn be32(data: &[u8], offset: usize) -> i64 {
    i64::from(u32::from_be_bytes(
        data[offset..offset + 4].try_into().unwrap(),
    ))
}

pub(crate) struct Sample {
    pub(crate) decode: i64,
    pub(crate) presentation: i64,
    pub(crate) duration: i64,
}

// reads the tfdt version 1 and the trun rows of duration, size, flags and composition offset mp4mux writes
pub(crate) fn fragment_samples(file: &[u8]) -> Vec<Sample> {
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
                duration: be32(row, 0),
            });
            decode += be32(row, 0);
        }
    }
    samples
}

fn unique_temp_path(extension: &str) -> PathBuf {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    std::env::temp_dir().join(format!(
        "g2g-raw-video-{}-{}.{extension}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

// the file `parser ! mux` writes from a raw video stream
pub(crate) async fn mux_raw_video(stream: &[u8], parser: &str, mux: &str) -> Vec<u8> {
    let extension = parser.strip_suffix("parse").expect("a parser element");
    let source = unique_temp_path(extension);
    let out = unique_temp_path("mp4");
    std::fs::write(&source, stream).unwrap();
    let line = format!(
        "filesrc location={} ! {parser} ! {mux} ! filesink location={}",
        source.display(),
        out.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let file = std::fs::read(&out).unwrap();
    std::fs::remove_file(&source).unwrap();
    std::fs::remove_file(&out).unwrap();
    file
}
