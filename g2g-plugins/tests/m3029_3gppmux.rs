// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g-m3029-{}-{name}", std::process::id()))
}

async fn muxed(name: &str, muxer: &str) -> Vec<u8> {
    let path = temp_path(name);
    let line = format!(
        "filesrc location={} ! h264parse ! m.  filesrc location={} ! aacparse ! m.  \
         {muxer} name=m ! filesink location={}",
        fixture("h264_640x480_bframes.h264"),
        fixture("aac_stereo_44100_adts.aac"),
        path.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    bytes
}

fn boxes(file: &[u8]) -> Vec<(&[u8], &[u8])> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < file.len() {
        let len = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        found.push((&file[at + 4..at + 8], &file[at + 8..at + len]));
        at += len;
    }
    found
}

#[tokio::test]
async fn the_file_is_progressive_mp4_with_the_3gpp_brand() {
    let file = muxed("progressive.3gp", "3gppmux").await;
    let plain = muxed("progressive.mp4", "mp4mux fragmented=false").await;
    let (three_gpp, mp4) = (boxes(&file), boxes(&plain));
    assert_eq!(three_gpp[0].0, b"ftyp");
    // the file type box gst 1.28's 3gppmux writes for the same streams
    assert_eq!(three_gpp[0].1, b"3gp6\x00\x00\x01\x003gp6isomiso2");
    let kinds: Vec<&[u8]> = three_gpp.iter().map(|(kind, _)| *kind).collect();
    assert_eq!(kinds, [b"ftyp", b"mdat", b"moov"]);
    assert!(three_gpp[1] == mp4[1], "the media is mp4mux's");

    let fragmented = muxed("fragmented.3gp", "3gppmux fragmented=true").await;
    let fragmented = boxes(&fragmented);
    assert_eq!(fragmented[0].1, b"3gp6\x00\x00\x01\x003gp6isomiso2iso5");
    assert!(fragmented.iter().any(|(kind, _)| *kind == b"moof"));
}

#[tokio::test]
async fn codecs_and_properties_outside_3gpp_are_refused() {
    let mp2_into = |mux: &str| {
        let source = fixture("av_mpeg2_mp2.mpg");
        format!("filesrc location={source} ! parsebin name=d  d.audio_0 ! queue ! m.  {mux} name=m ! fakesink")
    };
    for (mux, taken) in [("mp4mux", true), ("3gppmux", false)] {
        let graph = parse_launch(&default_registry(), &mp2_into(mux)).unwrap();
        assert_eq!(run_graph(graph, &ZeroClock, 4).await.is_ok(), taken);
    }
    let parses = |mux: &str| {
        let line = format!("videotestsrc ! {mux} ! fakesink");
        parse_launch(&default_registry(), &line).is_ok()
    };
    assert!(parses("3gppmux faststart=true"));
    assert!(!parses("3gppmux cmaf=true"));
    assert!(parses("mp4mux cmaf=true"));
}
