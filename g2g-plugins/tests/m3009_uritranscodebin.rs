// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "mjpeg", feature = "mjpeg-encode"))]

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

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let directory =
            std::env::temp_dir().join(format!("g2g-m3009-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        Self(directory)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().replace('\\', "/")
    }

    fn uri(&self, name: &str) -> String {
        format!("file:///{}", self.path(name).trim_start_matches('/'))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn run(line: &str) {
    let graph = parse_launch(&default_registry(), line)
        .unwrap_or_else(|error| panic!("`{line}` does not parse: {error}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|error| panic!("`{line}` fails: {error:?}"));
}

async fn write_source(scratch: &Scratch) {
    run(&format!(
        "videotestsrc num-buffers=5 ! video/x-raw,width=64,height=48,framerate=25/1 ! videoconvert ! mjpegenc ! m. \
         audiotestsrc num-buffers=8 ! audioconvert ! audio/x-raw,format=S16LE,rate=48000,channels=2 ! m. \
         matroskamux name=m ! filesink location={}",
        scratch.path("source.mkv")
    ))
    .await;
}

fn read(path: String) -> Vec<u8> {
    std::fs::read(path).unwrap()
}

#[tokio::test]
async fn every_stream_the_profile_names_is_transcoded_into_its_container() {
    let scratch = Scratch::new("both");
    write_source(&scratch).await;
    run(&format!(
        "uritranscodebin source-uri={} dest-uri={} video-filter=\"videoflip method=rotate-180\" \
         profile=\"video/x-matroska:image/jpeg:audio/x-raw\"",
        scratch.uri("source.mkv"),
        scratch.uri("transcoded.mkv"),
    ))
    .await;
    run(&format!(
        "uridecodebin uri={} name=d d.audio_0 ! m. \
         d.video_0 ! videoflip method=rotate-180 ! videoconvert ! mjpegenc ! matroskamux name=m \
         ! filesink location={}",
        scratch.uri("source.mkv"),
        scratch.path("by_hand.mkv"),
    ))
    .await;
    for (stream, codec) in [("video", "mjpeg"), ("audio", "pcm")] {
        for file in ["transcoded", "by_hand"] {
            run(&format!(
                "uridecodebin uri={} name=d d.{stream}_0 ! filesink location={}",
                scratch.uri(&format!("{file}.mkv")),
                scratch.path(&format!("{file}.{codec}")),
            ))
            .await;
        }
        let transcoded = read(scratch.path(&format!("transcoded.{codec}")));
        assert!(!transcoded.is_empty(), "no {stream}");
        assert!(
            transcoded == read(scratch.path(&format!("by_hand.{codec}"))),
            "the {stream} differs from the hand-written line's"
        );
    }
}

#[tokio::test]
async fn a_stream_outside_the_profile_is_left_out() {
    let scratch = Scratch::new("video");
    write_source(&scratch).await;
    run(&format!(
        "uritranscodebin source-uri={} dest-uri={} profile=image/jpeg",
        scratch.uri("source.mkv"),
        scratch.uri("pictures.mjpeg"),
    ))
    .await;
    run(&format!(
        "uridecodebin uri={} name=d d.video_0 ! videoconvert ! mjpegenc ! filesink location={}",
        scratch.uri("source.mkv"),
        scratch.path("by_hand.mjpeg"),
    ))
    .await;
    assert!(read(scratch.path("pictures.mjpeg")) == read(scratch.path("by_hand.mjpeg")));
}

#[test]
fn a_line_that_cannot_transcode_does_not_parse() {
    let registry = default_registry();
    for (line, reason) in [
        (
            "uritranscodebin dest-uri=file:///x profile=image/jpeg",
            "source-uri",
        ),
        (
            "uritranscodebin source-uri=file:///x dest-uri=nosuch://y profile=image/jpeg",
            "nosuch://y",
        ),
        (
            "uritranscodebin source-uri=file:///x dest-uri=file:///y profile=image/jpeg ! fakesink",
            "whole pipeline",
        ),
        (
            "uritranscodebin source-uri=file:///x dest-uri=file:///y profile=image/jpeg cpu-usage=50",
            "cpu-usage",
        ),
    ] {
        let Err(error) = parse_launch(&registry, line) else {
            panic!("`{line}` parsed");
        };
        assert!(error.to_string().contains(reason), "`{line}`: {error}");
    }
}
