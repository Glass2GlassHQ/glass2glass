// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "rtsp-server"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;
#[path = "common/descriptor_limit.rs"]
mod descriptor_limit;
use descriptor_limit::DescriptorLimit;

use std::net::{SocketAddr, TcpListener};
use std::time::Duration;

use g2g_core::runtime::SourceLoop;
use g2g_plugins::rtspserversrc::RtspServerSrc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const ACCEPTED: &str = "RTSP/1.0 200";
const BUSY: &str = "RTSP/1.0 503";
const ANSWER_LIMIT: Duration = Duration::from_secs(5);

// the publisher's connection and the status line that answers its ANNOUNCE
async fn announce(server: SocketAddr, tracks: usize) -> (TcpStream, String) {
    let sdp = format!("v=0\r\n{}", "m=audio 0 RTP/AVP 0\r\n".repeat(tracks));
    let request = format!(
        "ANNOUNCE rtsp://x/ RTSP/1.0\r\nCSeq: 1\r\nContent-Type: application/sdp\r\n\
         Content-Length: {}\r\n\r\n{sdp}",
        sdp.len()
    );
    let mut stream = TcpStream::connect(server).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = [0u8; 256];
    let read = tokio::time::timeout(ANSWER_LIMIT, stream.read(&mut answer))
        .await
        .expect("the server answers")
        .unwrap();
    let answer = String::from_utf8_lossy(&answer[..read]);
    let status = answer.lines().next().unwrap_or_default().to_string();
    (stream, status)
}

#[tokio::test]
async fn an_announce_of_many_tracks_costs_only_its_publisher() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let mut source = RtspServerSrc::from_listener(listener).unwrap();
    let publishers = async {
        let (refused, status) = announce(address, 1500).await;
        assert!(status.starts_with("RTSP/1.0 4"), "{status}");
        drop(refused);

        let limit = DescriptorLimit::above_open(12);
        // the server answers 503 until it has let the refused publisher go
        let mut without_sockets = loop {
            let (stream, status) = announce(address, 16).await;
            if !status.starts_with(BUSY) {
                break stream;
            }
        };
        let mut rest = Vec::new();
        tokio::time::timeout(ANSWER_LIMIT, without_sockets.read_to_end(&mut rest))
            .await
            .expect("the server closes the connection")
            .unwrap();
        drop(limit);

        let (_accepted, status) = announce(address, 3).await;
        assert!(status.starts_with(ACCEPTED), "{status}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    let mut out = CollectSink::default();
    tokio::select! {
        ended = source.run(&mut out) => panic!("the run ended: {ended:?}"),
        () = publishers => {}
    }
}
