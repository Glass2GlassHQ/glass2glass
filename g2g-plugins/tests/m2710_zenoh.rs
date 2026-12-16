// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "zenoh")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use std::net::TcpListener;
use std::sync::Arc;
use std::time::Duration;

use g2g_core::clock::{ClockSync, MonotonicClock};
use g2g_core::element::AsyncElement;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, Caps, PropValue};
use g2g_plugins::zenohsink::ZenohSink;
use g2g_plugins::zenohsrc::ZenohSrc;

const KEY_EXPR: &str = "g2g/m2710/telemetry";
const MESSAGES: u64 = 3;
const SESSION_TIMEOUT: Duration = Duration::from_secs(20);
// zenoh routes a sample only once the subscriber's declaration reached the publisher
const PUBLISH_INTERVAL: Duration = Duration::from_millis(50);

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind an ephemeral port")
        .local_addr()
        .expect("local address")
        .port()
}

fn text(value: &str) -> PropValue {
    PropValue::Str(value.to_string())
}

// zenoh panics when called on a current-thread runtime, which is what this test and g2g-launch run
#[tokio::test]
async fn a_sink_publishes_frames_a_source_on_another_session_emits() {
    let endpoint = format!("tcp/127.0.0.1:{}", free_port());
    let caps = Caps::ByteStream {
        encoding: ByteStreamEncoding::Raw,
    };
    let mut sink = ZenohSink::new();
    AsyncElement::set_property(&mut sink, "key-expr", text(KEY_EXPR)).expect("key-expr");
    AsyncElement::set_property(&mut sink, "listen", text(&endpoint)).expect("listen");
    sink.configure_pipeline(&caps).expect("configure the sink");
    let mut source = ZenohSrc::new();
    SourceLoop::set_property(&mut source, "key-expr", text(KEY_EXPR)).expect("key-expr");
    SourceLoop::set_property(&mut source, "connect", text(&endpoint)).expect("connect");
    SourceLoop::set_property(&mut source, "num-buffers", PropValue::Int(MESSAGES as i64))
        .expect("num-buffers");
    source
        .configure_pipeline(&caps)
        .expect("configure the source");
    source.set_clock_sync(ClockSync::new(Arc::new(MonotonicClock), 0));

    let mut collected = CollectSink::default();
    let receive = source.run(&mut collected);
    let publish = async {
        let mut index = 0u64;
        loop {
            let payload = format!("message {index}").into_bytes();
            let frame = Frame::from_system_bytes(payload, FrameTiming::default(), index);
            sink.process(
                PipelinePacket::DataFrame(frame),
                &mut CollectSink::default(),
            )
            .await
            .expect("publish");
            index += 1;
            tokio::time::sleep(PUBLISH_INTERVAL).await;
        }
    };
    let received = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::select! {
            received = receive => received,
            () = publish => unreachable!("the publisher loops until the source finishes"),
        }
    })
    .await
    .expect("the source finishes in time")
    .expect("receive");

    assert_eq!(received, MESSAGES);
    let payloads: Vec<String> = collected
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame
                .domain
                .as_system_slice()
                .map(|bytes| String::from_utf8_lossy(bytes).into_owned()),
            _ => None,
        })
        .collect();
    assert_eq!(payloads.len() as u64, MESSAGES);
    assert!(
        payloads
            .iter()
            .all(|payload| payload.starts_with("message ")),
        "{payloads:?}"
    );
    assert!(matches!(
        collected.packets.last(),
        Some(PipelinePacket::Eos)
    ));
}
