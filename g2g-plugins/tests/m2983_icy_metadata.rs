// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "http-src")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

use g2g_core::runtime::{parse_launch, run_graph_with_bus, SourceLoop};
use g2g_core::{Bus, BusMessage, ByteStreamEncoding, Caps, PipelineClock, PipelinePacket};
use g2g_plugins::httpsrc::HttpSrc;
use g2g_plugins::registry::default_registry;

#[path = "common/collect_sink.rs"]
mod collect_sink;
mod ffprobe;
use collect_sink::CollectSink;
use ffprobe::fixture_path;

const SONG: &str = "lame_bare_mono_44100_11000_samples.mp3";
// ffprobe -count_packets
const SONG_FRAMES: u64 = 11;
const METADATA_INTERVAL: usize = 500;
// after each interval of audio, an empty one meaning the title is unchanged
const TITLES: [&str; 3] = [
    "StreamTitle='Artist - It's a title';StreamUrl='http://127.0.0.1/a';",
    "",
    "StreamTitle='Second';",
];

fn song() -> Vec<u8> {
    std::fs::read(fixture_path(SONG)).unwrap()
}

fn interleaved(audio: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    let mut titles = TITLES.iter();
    for piece in audio.chunks(METADATA_INTERVAL) {
        body.extend_from_slice(piece);
        if piece.len() == METADATA_INTERVAL {
            let title = titles.next().copied().unwrap_or_default();
            let blocks = title.len().div_ceil(16);
            body.push(blocks as u8);
            body.extend_from_slice(title.as_bytes());
            body.resize(body.len() + blocks * 16 - title.len(), 0);
        }
    }
    body
}

// an Icecast server: metadata only for a client that asks for it, and no Content-Length
fn serve() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for connection in listener.incoming() {
            let mut stream = connection.unwrap();
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                request.push(byte[0]);
            }
            let request = String::from_utf8_lossy(&request).to_ascii_lowercase();
            let mut head = String::from(
                "HTTP/1.0 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Test Radio\r\nicy-genre: Sine\r\n",
            );
            let body = if request.contains("icy-metadata: 1\r\n") {
                head.push_str(&format!("icy-metaint: {METADATA_INTERVAL}\r\n"));
                interleaved(&song())
            } else {
                song()
            };
            head.push_str("\r\n");
            let _ = stream.write_all(head.as_bytes());
            // an odd piece length, so metadata blocks are split between reads
            for piece in body.chunks(337) {
                if stream
                    .write_all(piece)
                    .and_then(|()| stream.flush())
                    .is_err()
                {
                    break;
                }
            }
        }
    });
    format!("http://127.0.0.1:{port}/radio.mp3")
}

fn posted_tags(bus: &Bus) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Tag { tags: posted, .. } = message {
            tags.extend(
                posted
                    .tags()
                    .iter()
                    .map(|tag| (tag.key().into_owned(), tag.value_string().into_owned())),
            );
        }
    }
    tags
}

async fn fetch(source: HttpSrc) -> (Vec<u8>, Vec<(String, String)>) {
    let (bus, handle) = Bus::new(32);
    let mut source = source.with_bus(handle);
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    source.run(&mut sink).await.unwrap();
    let mut audio = Vec::new();
    for packet in &sink.packets {
        if let PipelinePacket::DataFrame(frame) = packet {
            audio.extend_from_slice(frame.domain.as_system_slice().unwrap());
        }
    }
    (audio, posted_tags(&bus))
}

fn source() -> HttpSrc {
    let raw = Caps::ByteStream {
        encoding: ByteStreamEncoding::Raw,
    };
    HttpSrc::new(serve(), raw)
}

const STATION: [(&str, &str); 2] = [("organization", "Test Radio"), ("genre", "Sine")];

fn owned(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

fn radio_tags() -> Vec<(String, String)> {
    let mut tags = owned(&STATION);
    tags.extend(owned(&[
        ("title", "Artist - It's a title"),
        ("homepage", "http://127.0.0.1/a"),
        ("title", "Second"),
    ]));
    tags
}

#[tokio::test]
async fn metadata_becomes_tags_and_leaves_the_audio_whole() {
    for source in [source(), source().with_prebuffer_bytes(700)] {
        let (audio, tags) = fetch(source).await;
        assert!(audio == song());
        assert_eq!(tags, radio_tags());
    }
}

#[tokio::test]
async fn without_iradio_mode_the_server_sends_no_metadata() {
    let (audio, tags) = fetch(source().with_iradio_mode(false)).await;
    assert!(audio == song());
    assert_eq!(tags, owned(&STATION));
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_plays_a_radio_stream_and_posts_its_tags() {
    let line = format!(
        "httpsrc location={} caps=audio/mpeg,mpegversion=1,layer=3 ! mpegaudioparse ! fakesink",
        serve()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    let (bus, handle) = Bus::new(64);
    let stats = run_graph_with_bus(graph, &ZeroClock, 4, &handle)
        .await
        .unwrap();
    assert_eq!(stats.frames_consumed, SONG_FRAMES);
    assert_eq!(posted_tags(&bus), radio_tags());
}
