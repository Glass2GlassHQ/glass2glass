// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(any(target_os = "linux", windows), feature = "shm"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::time::Duration;

use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, Frame, FrameTiming, PipelinePacket, PropValue,
};
use g2g_plugins::shm::ShmSink;
use g2g_plugins::shmpipe::{Command, COMMAND_BYTES};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
#[cfg(windows)]
use tokio::net::windows::named_pipe::{ClientOptions, NamedPipeClient};
#[cfg(unix)]
use tokio::net::UnixStream;

use collect_sink::CollectSink;

const DEADLINE: Duration = Duration::from_secs(20);
const PAYLOAD: [u8; 4] = [1, 2, 3, 4];
// more commands than a socket queues, 278 on linux and 2730 on windows, in far less than the area
const FRAMES: u64 = 10_000;

fn socket_path(test: &str) -> String {
    let name = format!("g2g-m3156-{test}-{}", std::process::id());
    if cfg!(windows) {
        name
    } else {
        std::env::temp_dir().join(name).display().to_string()
    }
}

#[cfg(windows)]
async fn connect(path: &str) -> NamedPipeClient {
    loop {
        match ClientOptions::new().open(format!(r"\\.\pipe\{path}")) {
            Ok(client) => return client,
            Err(_) => tokio::time::sleep(Duration::from_millis(5)).await,
        }
    }
}

#[cfg(unix)]
async fn connect(path: &str) -> UnixStream {
    UnixStream::connect(path).await.unwrap()
}

fn byte_stream() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::MpegTs,
    }
}

async fn send(sink: &mut ShmSink, packet: PipelinePacket) {
    tokio::time::timeout(DEADLINE, sink.process(packet, &mut CollectSink::default()))
        .await
        .expect("a stalled client does not hold the sink")
        .unwrap();
}

fn payload_packet() -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        PAYLOAD.to_vec(),
        FrameTiming::default(),
        0,
    ))
}

fn open_sink(path: &str) -> ShmSink {
    let mut sink = ShmSink::new(path);
    sink.set_property("buffer-time", PropValue::Int(0)).unwrap();
    sink.configure_pipeline(&byte_stream()).unwrap();
    sink
}

#[tokio::test]
async fn frames_are_dropped_while_a_client_reads_nothing() {
    let path = socket_path("drop");
    let mut sink = open_sink(&path);
    let (mut client, ()) = tokio::join!(connect(&path), send(&mut sink, payload_packet()));
    for _ in 1..FRAMES {
        send(&mut sink, payload_packet()).await;
    }
    assert!(sink.frames_dropped() > 0);
    assert_eq!(sink.frames_sent() + sink.frames_dropped(), FRAMES);
    assert_eq!(sink.client_count(), 1, "the client can still catch up");

    let queued = sink.frames_sent();
    let acknowledge = async {
        let mut head = [0u8; COMMAND_BYTES];
        client.read_exact(&mut head).await.unwrap();
        let Some(Command::NewShmArea { path_size, .. }) = Command::decode(&head) else {
            panic!("{head:?}");
        };
        let mut name = vec![0; path_size as usize];
        client.read_exact(&mut name).await.unwrap();
        for _ in 0..queued {
            let mut raw = [0u8; COMMAND_BYTES];
            client.read_exact(&mut raw).await.unwrap();
            let Some(Command::NewBuffer {
                area_id, offset, ..
            }) = Command::decode(&raw)
            else {
                panic!("{raw:?}");
            };
            let answer = Command::AckBuffer { area_id, offset };
            client.write_all(&answer.encode()).await.unwrap();
        }
    };
    let resume = async {
        while sink.frames_sent() == queued {
            send(&mut sink, payload_packet()).await;
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(DEADLINE, async { tokio::join!(acknowledge, resume) })
        .await
        .expect("frames go out again once the client reads");
}

#[tokio::test]
async fn the_stream_ends_with_a_client_that_reads_nothing() {
    let path = socket_path("end");
    let mut sink = open_sink(&path);
    let (_client, ()) = tokio::join!(connect(&path), send(&mut sink, payload_packet()));
    for _ in 1..FRAMES {
        send(&mut sink, payload_packet()).await;
    }
    send(&mut sink, PipelinePacket::Eos).await;
    assert_eq!(sink.client_count(), 0);
}
