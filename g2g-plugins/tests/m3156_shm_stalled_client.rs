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
// sockets queue 278 commands on linux and 2730 on windows, whose frames take far less than the area
const MOST_FRAMES_QUEUED: u64 = 10_000;
const DROPPED_FRAMES: u64 = 5;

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

async fn send_until_frames_are_dropped(sink: &mut ShmSink) {
    while sink.frames_dropped() < DROPPED_FRAMES {
        send(sink, payload_packet()).await;
        assert!(sink.frames_sent() < MOST_FRAMES_QUEUED);
    }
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
    send_until_frames_are_dropped(&mut sink).await;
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
    send_until_frames_are_dropped(&mut sink).await;
    send(&mut sink, PipelinePacket::Eos).await;
    assert_eq!(sink.client_count(), 0);
}

#[tokio::test]
async fn a_client_that_still_holds_a_buffer_is_not_told_its_area_closed() {
    let path = socket_path("held");
    let mut sink = open_sink(&path);
    let (mut client, ()) = tokio::join!(connect(&path), send(&mut sink, payload_packet()));
    let mut head = [0u8; COMMAND_BYTES];
    client.read_exact(&mut head).await.unwrap();
    let Some(Command::NewShmArea { path_size, .. }) = Command::decode(&head) else {
        panic!("{head:?}");
    };
    let mut name = vec![0; path_size as usize];
    client.read_exact(&mut name).await.unwrap();
    client.read_exact(&mut head).await.unwrap();
    assert!(matches!(
        Command::decode(&head),
        Some(Command::NewBuffer { .. })
    ));
    let mut rest = Vec::new();
    let (_, end) = tokio::join!(
        send(&mut sink, PipelinePacket::Eos),
        client.read_to_end(&mut rest)
    );
    // windows reports the closed pipe as an error
    assert!(end.is_ok() || cfg!(windows), "{end:?}");
    assert_eq!(rest, [0u8; 0]);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn an_area_cut_short_ends_the_source_with_an_error() {
    use g2g_core::runtime::SourceLoop;
    use g2g_plugins::shm::ShmSrc;
    use tokio::net::UnixListener;

    const AREA_ID: i32 = 1;
    const AREA_BYTES: usize = 65_536;
    let path = socket_path("cut");
    let area_name = format!("/g2g-m3156-{}", std::process::id());
    let area_file = format!("/dev/shm{area_name}");
    let area = std::fs::File::create(&area_file).unwrap();
    area.set_len(AREA_BYTES as u64).unwrap();
    let listener = UnixListener::bind(&path).unwrap();
    let hostile_sink = async {
        let (mut stream, _) = listener.accept().await.unwrap();
        let announce = Command::NewShmArea {
            area_id: AREA_ID,
            size: AREA_BYTES as u64,
            path_size: area_name.len() as u32,
        };
        stream.write_all(&announce.encode()).await.unwrap();
        stream.write_all(area_name.as_bytes()).await.unwrap();
        let buffer = Command::NewBuffer {
            area_id: AREA_ID,
            offset: 0,
            size: AREA_BYTES as u64,
        };
        stream.write_all(&buffer.encode()).await.unwrap();
        // the acknowledgement shows that the source has the area open
        stream.read_exact(&mut [0; COMMAND_BYTES]).await.unwrap();
        area.set_len(0).unwrap();
        stream.write_all(&buffer.encode()).await.unwrap();
        // the source closes its end when it gives up
        let _ = stream.read(&mut [0u8; 1]).await;
    };
    let mut source = ShmSrc::new(&path).with_caps(byte_stream());
    source.configure_pipeline(&byte_stream()).unwrap();
    let mut received = CollectSink::default();
    let both = async { tokio::join!(source.run(&mut received), hostile_sink).0 };
    let ended = tokio::time::timeout(DEADLINE, both).await.unwrap();
    std::fs::remove_file(&area_file).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(ended.is_err());
    assert_eq!(received.packets.len(), 1);
}
