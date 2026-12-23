// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "http-src")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AudioFormat, Bus, BusMessage, Caps, G2gError, HardwareError, HttpTransportFailure,
    PipelinePacket,
};
use g2g_plugins::httpsrc::HttpSrc;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const METADATA_INTERVAL: usize = 100;
// a length byte of one 16 byte unit, then the metadata
const METADATA_BLOCK: &[u8] = b"\x01StreamTitle='A';";
// SHOUTcast 1.9.8 sends its header names in lower case with no space after the colon
const HEAD: &str = "ICY 200 OK\r\nicy-notice1:<BR>This stream requires <a href=\"http://www.winamp.com/\">Winamp</a><BR>\r\nicy-name:Test Radio\r\nicy-genre:Sine\r\ncontent-type:audio/mpeg\r\nicy-pub:1\r\nicy-metaint:100\r\nicy-br:128\r\n\r\n";

fn audio() -> Vec<u8> {
    (0..1000u32).map(|at| (at * 7) as u8).collect()
}

fn radio() -> Vec<u8> {
    let mut response = HEAD.as_bytes().to_vec();
    for interval in audio().chunks(METADATA_INTERVAL) {
        response.extend_from_slice(interval);
        response.extend_from_slice(METADATA_BLOCK);
    }
    response
}

fn serve(response: Vec<u8>, piece_len: usize) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/;stream", listener.local_addr().unwrap());
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            stream.set_nodelay(true).unwrap();
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                request.push(byte[0]);
            }
            for piece in response.chunks(piece_len) {
                if stream.write_all(piece).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
        }
    });
    url
}

#[tokio::test]
async fn an_icy_status_line_opens_the_stream() {
    let whole = radio().len();
    // the first piece ends inside `ICY`, inside the head, and past it
    for piece_len in [2, 50, whole] {
        let (bus, handle) = Bus::new(64);
        let mut source = HttpSrc::typed_by_response(serve(radio(), piece_len)).with_bus(handle);
        let caps = source.intercept_caps().await.unwrap();
        assert!(matches!(
            caps,
            Caps::Audio {
                format: AudioFormat::Mp3,
                ..
            }
        ));
        source.configure_pipeline(&caps).unwrap();
        let mut sink = CollectSink::default();
        source.run(&mut sink).await.unwrap();

        let mut received = Vec::new();
        for packet in &sink.packets {
            if let PipelinePacket::DataFrame(frame) = packet {
                received.extend_from_slice(frame.domain.as_system_slice().unwrap());
            }
        }
        assert_eq!(received, audio(), "pieces of {piece_len}");
        let mut posted = Vec::new();
        while let Some(message) = bus.try_recv() {
            if let BusMessage::Tag { tags, .. } = message {
                posted.extend(
                    tags.tags()
                        .iter()
                        .map(|tag| tag.value_string().into_owned()),
                );
            }
        }
        for expected in ["Test Radio", "Sine", "A"] {
            assert!(posted.iter().any(|tag| tag == expected), "{posted:?}");
        }
    }
}

#[tokio::test]
async fn refusals_and_other_protocols_fail_the_negotiation() {
    const NOT_A_RESPONSE: HardwareError =
        HardwareError::HttpTransport(HttpTransportFailure::Request);
    let endless_head = [b"ICY 200 OK\r\n".as_slice(), &[b'a'; 100_000]].concat();
    let cases = [
        (
            b"ICY 404 Resource Not Found\r\n\r\n".to_vec(),
            HardwareError::Http(404),
        ),
        (b"ICY OK\r\n\r\n".to_vec(), NOT_A_RESPONSE),
        (b"ICY 200 OK\r\n".to_vec(), NOT_A_RESPONSE),
        (b"SSH-2.0-OpenSSH_10.0\r\n\r\n".to_vec(), NOT_A_RESPONSE),
        (endless_head, NOT_A_RESPONSE),
    ];
    for (response, expected) in cases {
        let shown = String::from_utf8_lossy(&response[..10]).into_owned();
        let mut source = HttpSrc::typed_by_response(serve(response, 8192));
        assert_eq!(
            source.intercept_caps().await,
            Err(G2gError::Hardware(expected)),
            "{shown}"
        );
    }
}
