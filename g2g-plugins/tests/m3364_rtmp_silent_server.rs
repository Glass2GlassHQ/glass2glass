// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "rtmp")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use std::future::Future;
use std::net::TcpListener;
use std::time::Duration;

use g2g_core::frame::Frame;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, FrameTiming, G2gError, HardwareError, NetworkFailure,
    PipelinePacket, PropValue,
};
use g2g_plugins::rtmpsink::RtmpSink;
use g2g_plugins::rtmpsrc::RtmpSrc;

const FLV: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::Flv,
};
const TEST_LIMIT: Duration = Duration::from_secs(60);

// the kernel completes the connection, nothing reads it or answers
fn silent_server() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("rtmp://{}/live/x", listener.local_addr().unwrap());
    (listener, url)
}

async fn gives_up<T: std::fmt::Debug>(session: impl Future<Output = Result<T, G2gError>>) {
    let error = tokio::time::timeout(TEST_LIMIT, session)
        .await
        .expect("still waiting for the server")
        .expect_err("a silent server is no session");
    let timed_out = matches!(error, G2gError::Network(NetworkFailure::Connect));
    assert!(
        timed_out || matches!(error, G2gError::Hardware(HardwareError::Io(_))),
        "{error:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn rtmpsink_gives_up_on_a_silent_server() {
    let (_server, url) = silent_server();
    let mut sink = RtmpSink::new(url);
    sink.configure_pipeline(&FLV).unwrap();
    let frame = Frame::from_system_bytes(
        b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec(),
        FrameTiming::default(),
        0,
    );
    gives_up(sink.process(
        PipelinePacket::DataFrame(frame),
        &mut CollectSink::default(),
    ))
    .await;
}

#[tokio::test(start_paused = true)]
async fn rtmpsrc_gives_up_on_a_silent_server() {
    let (_server, url) = silent_server();
    let mut source = RtmpSrc::default();
    source
        .set_property("location", PropValue::Str(url))
        .unwrap();
    source.configure_pipeline(&FLV).unwrap();
    gives_up(source.run(&mut CollectSink::default())).await;
}
