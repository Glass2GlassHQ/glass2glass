// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(feature = "webrtc", feature = "onvif"))]

#[cfg(feature = "webrtc")]
#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::fmt::Debug;
use std::future::Future;
use std::net::TcpListener;
use std::time::Duration;

use g2g_core::{G2gError, HardwareError, HttpTransportFailure};

const TEST_LIMIT: Duration = Duration::from_secs(60);

// the kernel completes the connection, nothing reads it or answers
fn silent_server() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/", listener.local_addr().unwrap());
    (listener, url)
}

async fn times_out<T: Debug>(request: impl Future<Output = Result<T, G2gError>>) {
    let error = tokio::time::timeout(TEST_LIMIT, request)
        .await
        .expect("still waiting for the server")
        .expect_err("a silent server gives no answer");
    let expected = G2gError::Hardware(HardwareError::HttpTransport(HttpTransportFailure::Timeout));
    assert_eq!(error, expected);
}

#[cfg(feature = "webrtc")]
#[tokio::test(start_paused = true)]
async fn webrtcwhepsrc_gives_up_on_a_silent_server() {
    use g2g_core::runtime::SourceLoop;
    let (_server, url) = silent_server();
    let mut source = g2g_plugins::webrtcwhepsrc::WebRtcWhepSrc::new(url);
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    times_out(source.run(&mut collect_sink::CollectSink::default())).await;
}

#[cfg(feature = "onvif")]
#[tokio::test(start_paused = true)]
async fn onvif_gives_up_on_a_silent_camera() {
    let (_camera, url) = silent_server();
    times_out(g2g_plugins::onvif::resolve_stream_uri(&url, "", "")).await;
}
