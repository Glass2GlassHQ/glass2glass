// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "remote")]

use std::io::Write;
use std::net::{SocketAddr, TcpListener as StdTcpListener, TcpStream as StdTcpStream};
use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, RunStats, SourceLoop};
use g2g_core::{AsyncElement, G2gError, Graph, NetworkFailure, PipelineClock, PropValue};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::remotesink::RemoteSink;
use g2g_plugins::remotesrc::RemoteSrc;
use g2g_plugins::videotestsrc::VideoTestSrc;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

const FRAMES: u64 = 8;
const LINK_CAPACITY: usize = 4;
const RUN_TIMEOUT: Duration = Duration::from_secs(20);
const PASSPHRASE: &str = "correct horse battery";
const WRONG_PASSPHRASE: &str = "wrong horse battery";

fn passphrase(text: &str) -> PropValue {
    PropValue::Str(text.into())
}

fn receiver(passphrase_text: Option<&str>) -> (Graph<GraphNode>, SocketAddr) {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind");
    let address = listener.local_addr().unwrap();
    let mut source = RemoteSrc::from_listener(listener).expect("adopt the listener");
    if let Some(text) = passphrase_text {
        SourceLoop::set_property(&mut source, "passphrase", passphrase(text)).unwrap();
    }
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();
    (graph, address)
}

fn sender(address: SocketAddr, passphrase_text: Option<&str>) -> Graph<GraphNode> {
    let mut sink = RemoteSink::new(address);
    if let Some(text) = passphrase_text {
        AsyncElement::set_property(&mut sink, "passphrase", passphrase(text)).unwrap();
    }
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let sink = graph.add_sink(GraphNode::element(sink));
    graph.link(source, sink).unwrap();
    graph
}

async fn run(graph: Graph<GraphNode>) -> Result<RunStats, G2gError> {
    tokio::time::timeout(RUN_TIMEOUT, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the run ends")
}

#[tokio::test]
async fn a_shared_passphrase_carries_the_stream_over_tls() {
    let (receiving, address) = receiver(Some(PASSPHRASE));
    let sending = sender(address, Some(PASSPHRASE));

    let (received, sent) = tokio::join!(run(receiving), run(sending));

    sent.expect("sender run");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn a_sender_with_the_wrong_passphrase_fails_and_the_source_waits_for_the_next() {
    let (receiving, address) = receiver(Some(PASSPHRASE));
    let senders = async {
        let refused = run(sender(address, Some(WRONG_PASSPHRASE))).await;
        let mut plain = StdTcpStream::connect(address).expect("connect without tls");
        plain.write_all(b"not a tls handshake").unwrap();
        drop(plain);
        let accepted = run(sender(address, Some(PASSPHRASE))).await;
        (refused, accepted)
    };

    let (received, (refused, accepted)) = tokio::join!(run(receiving), senders);

    assert_eq!(
        refused.expect_err("the wrong passphrase fails"),
        G2gError::Network(NetworkFailure::Connect)
    );
    accepted.expect("the right passphrase connects");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn a_source_refuses_to_listen_beyond_loopback_without_a_passphrase() {
    let listener = StdTcpListener::bind("0.0.0.0:0").expect("bind");
    let source = RemoteSrc::from_listener(listener).expect("adopt the listener");
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();

    assert_eq!(run(graph).await.unwrap_err(), G2gError::NotConfigured);
}
