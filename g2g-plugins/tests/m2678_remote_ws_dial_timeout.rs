// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "remote-ws")]

use std::net::TcpListener;
use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, RunStats};
use g2g_core::{G2gError, Graph, NetworkFailure, PipelineClock};
use g2g_plugins::remotewssink::RemoteWsSink;
use g2g_plugins::videotestsrc::VideoTestSrc;

const FRAMES: u64 = 4;
const LINK_CAPACITY: usize = 4;
// the dial gives up after 5 s, this only stops a hang from stalling the suite
const RUN_TIMEOUT: Duration = Duration::from_secs(20);

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

async fn send_to(url: String) -> Result<RunStats, G2gError> {
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let sink = graph.add_sink(GraphNode::element(RemoteWsSink::new(url)));
    graph.link(source, sink).unwrap();
    tokio::time::timeout(RUN_TIMEOUT, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the dial gives up on its own")
}

#[tokio::test]
async fn a_dial_to_a_server_that_never_answers_fails() {
    // the kernel completes the TCP handshake for a listener that never accepts
    let silent = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = silent.local_addr().unwrap().port();

    let (plain, secure) = tokio::join!(
        send_to(format!("ws://127.0.0.1:{port}")),
        send_to(format!("wss://127.0.0.1:{port}"))
    );

    assert_eq!(
        plain.unwrap_err(),
        G2gError::Network(NetworkFailure::Connect)
    );
    assert_eq!(
        secure.unwrap_err(),
        G2gError::Network(NetworkFailure::Connect)
    );
    drop(silent);
}
