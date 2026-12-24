// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "rtsp-server")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use std::io::{ErrorKind, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, FrameTiming, PipelinePacket,
    PixelAspect, Rate, VideoCodec,
};
use g2g_plugins::rtspserversink::RtspServerSink;

const KEYFRAME: &[u8] = &[
    0, 0, 0, 1, 0x67, 0x42, 0, 30, 0x95, 0, 0, 0, 1, 0x68, 0xce, 6, 0, 0, 0, 1, 0x65, 1, 2, 3,
];
const FRAME_INTERVAL: Duration = Duration::from_millis(33);
const PLAYER_BLOCKED: Duration = Duration::from_millis(500);
const DESCRIBE: &[u8] = b"DESCRIBE rtsp://x/ RTSP/1.0\r\nCSeq: 1\r\n\r\n";

fn h264() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(320),
        height: Dim::Fixed(240),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

// sends requests until the server closes the connection, and reads no response
fn ask_without_reading(server: SocketAddr) {
    let mut player = TcpStream::connect(server).unwrap();
    player.set_write_timeout(Some(PLAYER_BLOCKED)).unwrap();
    let requests = DESCRIBE.repeat(1000);
    loop {
        match player.write(&requests) {
            Ok(_) => {}
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(_) => return,
        }
    }
}

#[tokio::test]
async fn a_player_that_reads_no_response_is_dropped() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let mut sink = RtspServerSink::from_listener(listener).unwrap();
    AsyncElement::configure_pipeline(&mut sink, &h264()).unwrap();
    let mut out = CollectSink::default();

    let player = std::thread::spawn(move || ask_without_reading(address));
    let streaming = async {
        for sequence in 0u64.. {
            let pts_ns = sequence * FRAME_INTERVAL.as_nanos() as u64;
            let timing = FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            };
            let frame = Frame::from_system_bytes(KEYFRAME.to_vec(), timing, sequence);
            let started = Instant::now();
            AsyncElement::process(&mut sink, PipelinePacket::DataFrame(frame), &mut out)
                .await
                .unwrap();
            assert!(started.elapsed() < Duration::from_secs(4));
            if player.is_finished() {
                return;
            }
            tokio::time::sleep(FRAME_INTERVAL).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(20), streaming)
        .await
        .expect("the player blocks the sink");
    assert_eq!(sink.client_count(), 0);
}
