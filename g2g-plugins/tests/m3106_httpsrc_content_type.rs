// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "http-src")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use g2g_core::runtime::SourceLoop;
use g2g_core::{AudioFormat, ByteStreamEncoding, Caps, PipelinePacket, PropValue, TextFormat};
use g2g_plugins::httpsrc::HttpSrc;

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;
use collect_sink::CollectSink;

// no multiple of a stereo 16-bit frame
const PIECE_LEN: usize = 333;

struct Server {
    url: String,
    requests: Arc<AtomicUsize>,
}

fn serve(content_type: Option<&'static str>, body: Vec<u8>) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/live", listener.local_addr().unwrap());
    let requests = Arc::new(AtomicUsize::new(0));
    let counted = requests.clone();
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                request.push(byte[0]);
            }
            counted.fetch_add(1, Ordering::SeqCst);
            let header = content_type.map_or(String::new(), |media_type| {
                format!("Content-Type: {media_type}\r\n")
            });
            let head = format!(
                "HTTP/1.1 200 OK\r\n{header}Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            for piece in body.chunks(PIECE_LEN) {
                if stream.write_all(piece).is_err() {
                    break;
                }
            }
        }
    });
    Server { url, requests }
}

fn received(sink: &CollectSink) -> Vec<Vec<u8>> {
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                Some(frame.domain.as_system_slice().unwrap().to_vec())
            }
            _ => None,
        })
        .collect()
}

async fn negotiate_and_run(mut source: HttpSrc) -> (Caps, Vec<Vec<u8>>) {
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    source.run(&mut sink).await.unwrap();
    (caps, received(&sink))
}

fn container(encoding: ByteStreamEncoding) -> Caps {
    Caps::ByteStream { encoding }
}

fn audio(format: AudioFormat) -> Caps {
    g2g_plugins::typefind::elementary_audio_caps(format)
}

#[tokio::test]
async fn the_content_type_sets_the_caps() {
    let cases = [
        ("audio/mpeg", audio(AudioFormat::Mp3)),
        ("audio/aacp", audio(AudioFormat::Aac)),
        ("Audio/OGG; codecs=opus", container(ByteStreamEncoding::Ogg)),
        ("video/mp4", container(ByteStreamEncoding::Mp4)),
        ("video/webm", container(ByteStreamEncoding::Matroska)),
        (
            "multipart/x-mixed-replace;boundary=frame",
            container(ByteStreamEncoding::Multipart),
        ),
        (
            "text/vtt; charset=utf-8",
            Caps::Text {
                format: TextFormat::WebVtt,
            },
        ),
    ];
    for (content_type, expected) in cases {
        let server = serve(Some(content_type), b"body".to_vec());
        let mut source = HttpSrc::typed_by_response(server.url);
        assert_eq!(
            source.intercept_caps().await.unwrap(),
            expected,
            "{content_type}"
        );
    }
}

#[tokio::test]
async fn a_type_that_names_no_format_leaves_the_mpegts_default() {
    for content_type in [
        None,
        Some("application/octet-stream"),
        Some("audio/L16;rate=0"),
    ] {
        let server = serve(content_type, b"body".to_vec());
        let mut source = HttpSrc::typed_by_response(server.url);
        assert_eq!(
            source.intercept_caps().await.unwrap(),
            container(ByteStreamEncoding::MpegTs),
            "{content_type:?}"
        );
    }
}

#[tokio::test]
async fn one_request_serves_the_negotiation_and_the_run() {
    let body: Vec<u8> = (0..100_000u32).map(|at| at as u8).collect();
    let server = serve(Some("audio/mpeg"), body.clone());
    let (_, chunks) = negotiate_and_run(HttpSrc::typed_by_response(server.url)).await;
    assert_eq!(chunks.concat(), body);
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn declared_caps_win_over_the_content_type() {
    let server = serve(Some("audio/mpeg"), b"body".to_vec());
    let mut source = HttpSrc::typed_by_response(server.url);
    source
        .set_property("bytestream-format", PropValue::Str("matroska".into()))
        .unwrap();
    assert_eq!(
        source.intercept_caps().await.unwrap(),
        container(ByteStreamEncoding::Matroska)
    );
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
}

// RFC 2586 samples are big-endian
#[tokio::test]
async fn linear_pcm_arrives_as_whole_little_endian_frames() {
    let samples: Vec<i16> = (0..4000).map(|at| at * 7 - 14_000).collect();
    let on_the_wire = samples.iter().flat_map(|s| s.to_be_bytes()).collect();
    let server = serve(Some("audio/L16;rate=48000;channels=2"), on_the_wire);
    let (caps, chunks) = negotiate_and_run(HttpSrc::typed_by_response(server.url)).await;
    let Caps::Audio {
        format,
        channels,
        sample_rate,
        ..
    } = caps
    else {
        panic!("{caps:?}");
    };
    assert_eq!(
        (format, channels, sample_rate),
        (AudioFormat::PcmS16Le, 2, 48_000)
    );
    assert!(chunks.iter().all(|chunk| chunk.len().is_multiple_of(4)));
    let expected: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(chunks.concat(), expected);
}

#[tokio::test]
async fn decodebin_picks_the_demuxer_from_the_content_type() {
    let wav = std::fs::read(launch::fixture("sine_8k_mono_s16le.wav")).unwrap();
    // ffmpeg writes a LIST chunk ahead of the data chunk, whose samples run to the end
    let samples = wav[78..].to_vec();
    let server = serve(Some("audio/x-wav"), wav);
    let decoded = launch::launch(&format!("httpsrc location={} ! decodebin", server.url)).await;
    assert_eq!(decoded.concat(), samples);
}
