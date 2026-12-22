// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(windows, feature = "shm"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use std::time::Duration;

use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, Frame, FrameTiming, G2gError, PipelinePacket, PropValue,
};
use g2g_plugins::shm::{ShmSink, ShmSrc};
use g2g_plugins::shmpipe::Command;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::windows::named_pipe::{ClientOptions, NamedPipeServer, ServerOptions};

const DEADLINE: Duration = Duration::from_secs(20);
const AREA_ID: i32 = 1;
const AREA_BYTES: usize = 65_536;
const PAYLOAD: [u8; 4] = [1, 2, 3, 4];

fn pipe_path(test: &str) -> String {
    format!(r"\\.\pipe\g2g-m3016-{test}-{}", std::process::id())
}

fn byte_stream() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::MpegTs,
    }
}

fn payload_packet() -> PipelinePacket {
    let frame = Frame::from_system_bytes(PAYLOAD.to_vec(), FrameTiming::default(), 0);
    PipelinePacket::DataFrame(frame)
}

fn open_sink(path: &str) -> ShmSink {
    let mut sink = ShmSink::new(path).with_shm_size(AREA_BYTES);
    sink.configure_pipeline(&byte_stream()).unwrap();
    sink
}

async fn run_source(path: &str) -> Result<u64, G2gError> {
    let mut source = ShmSrc::new(path).with_caps(byte_stream());
    source.configure_pipeline(&byte_stream()).unwrap();
    source.run(&mut CollectSink::default()).await
}

// what a source makes of a sink that sends `commands` with `area_name` after the first
async fn source_against(
    test: &str,
    area_name: &str,
    commands: &[Command],
) -> Result<u64, G2gError> {
    let path = pipe_path(test);
    let mut server: NamedPipeServer = ServerOptions::new().create(&path).unwrap();
    let hostile_sink = async {
        server.connect().await.unwrap();
        for (index, command) in commands.iter().enumerate() {
            server.write_all(&command.encode()).await.unwrap();
            if index == 0 {
                server.write_all(area_name.as_bytes()).await.unwrap();
            }
        }
        // the source closes its end when it gives up
        let _ = server.read(&mut [0u8; 1]).await;
    };
    let both = async { tokio::join!(run_source(&path), hostile_sink).0 };
    tokio::time::timeout(DEADLINE, both)
        .await
        .expect("the source stops reading a sink that breaks the protocol")
}

fn announce(area_name: &str, size: usize) -> Command {
    Command::NewShmArea {
        area_id: AREA_ID,
        size: size as u64,
        path_size: area_name.len() as u32,
    }
}

#[tokio::test]
async fn a_source_refuses_areas_and_buffers_outside_the_mapping() {
    let mut sink = open_sink(&pipe_path("real"));
    let area_name = sink.shm_area_name().unwrap().to_string();
    let buffer = |offset, size| Command::NewBuffer {
        area_id: AREA_ID,
        offset,
        size,
    };
    let area_end = AREA_BYTES as u64;

    let oversized = [announce(&area_name, 16 * AREA_BYTES)];
    assert!(source_against("oversized", &area_name, &oversized)
        .await
        .is_err());
    for (test, offset, size) in [("past-end", area_end - 2, 4), ("wrapping", u64::MAX, 4)] {
        let commands = [announce(&area_name, AREA_BYTES), buffer(offset, size)];
        assert!(source_against(test, &area_name, &commands).await.is_err());
    }
    for unusable in [r"Global\area", r"Local\a\b", "area"] {
        let commands = [announce(unusable, AREA_BYTES)];
        assert!(source_against("name", unusable, &commands).await.is_err());
    }
    sink.process(PipelinePacket::Eos, &mut CollectSink::default())
        .await
        .unwrap();
}

#[tokio::test]
async fn a_client_that_leaves_or_sends_garbage_does_not_stop_the_sink() {
    let path = pipe_path("garbage");
    let mut sink = open_sink(&path);
    let send = async {
        loop {
            sink.process(payload_packet(), &mut CollectSink::default())
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    let receive = async {
        let mut garbage = loop {
            match ClientOptions::new().open(&path) {
                Ok(client) => break client,
                Err(_) => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        };
        let mut greeting = [0u8; 24];
        garbage.read_exact(&mut greeting).await.unwrap();
        garbage.write_all(&[0xff; 24]).await.unwrap();
        drop(garbage);

        let mut source = ShmSrc::new(&path).with_caps(byte_stream());
        source
            .set_property("num-buffers", PropValue::Int(1))
            .unwrap();
        source.configure_pipeline(&byte_stream()).unwrap();
        let mut received = CollectSink::default();
        source.run(&mut received).await.unwrap();
        received.packets
    };
    let received = tokio::time::timeout(DEADLINE, async {
        tokio::select! {
            () = send => unreachable!("the sink sends until the source is done"),
            received = receive => received,
        }
    })
    .await
    .expect("the sink outlives the client");
    let PipelinePacket::DataFrame(frame) = &received[0] else {
        panic!("the source starts with a frame: {received:?}");
    };
    assert_eq!(frame.domain.as_system_slice(), Some(&PAYLOAD[..]));
}

#[tokio::test]
async fn a_second_sink_cannot_take_the_pipe_over() {
    let path = pipe_path("taken");
    let _owner = ServerOptions::new()
        .first_pipe_instance(true)
        .create(&path)
        .unwrap();
    let mut sink = open_sink(&path);
    let sent = sink
        .process(payload_packet(), &mut CollectSink::default())
        .await;
    assert!(sent.is_err());
}
