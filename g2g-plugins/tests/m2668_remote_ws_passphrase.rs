// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "remote-ws")]

use std::net::TcpListener as StdTcpListener;
use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, GraphNodeRef, RunStats, SourceLoop};
use g2g_core::{AsyncElement, Bin, G2gError, Graph, NetworkFailure, PipelineClock, PropValue};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::identity::IdentityTransform;
use g2g_plugins::remotepassphrase::Passphrase;
use g2g_plugins::remotewssink::RemoteWsSink;
use g2g_plugins::remotewssrc::RemoteWsSrc;
use g2g_plugins::remotewsstage::{serve_ws_stage_on, WsCredentials};
use g2g_plugins::remotewstransform::RemoteWsTransform;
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

fn bound_listener() -> (StdTcpListener, String) {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    (listener, format!("ws://127.0.0.1:{port}"))
}

fn receiver(listener: StdTcpListener, passphrase_text: Option<&str>) -> Graph<GraphNode> {
    let mut source = RemoteWsSrc::from_listener(listener).expect("adopt the listener");
    if let Some(text) = passphrase_text {
        SourceLoop::set_property(&mut source, "passphrase", passphrase(text)).unwrap();
    }
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();
    graph
}

fn sender(url: &str, passphrase_text: Option<&str>) -> Graph<GraphNode> {
    let mut sink = RemoteWsSink::new(url);
    if let Some(text) = passphrase_text {
        AsyncElement::set_property(&mut sink, "passphrase", passphrase(text)).unwrap();
    }
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let sink = graph.add_sink(GraphNode::element(sink));
    graph.link(source, sink).unwrap();
    graph
}

fn offloading(url: &str, passphrase_text: &str) -> Graph<GraphNode> {
    let mut transform = RemoteWsTransform::new(url);
    AsyncElement::set_property(&mut transform, "passphrase", passphrase(passphrase_text)).unwrap();
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let transform = graph.add_transform(GraphNode::element(transform));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, transform).unwrap();
    graph.link(transform, sink).unwrap();
    graph
}

fn identity_stage() -> Bin<GraphNodeRef<'static>> {
    let mut bin = Bin::new();
    let identity = bin.add_transform(GraphNodeRef::element(IdentityTransform::new()));
    bin.ghost_input(identity).unwrap();
    bin.ghost_output(identity).unwrap();
    bin
}

async fn run(graph: Graph<GraphNode>) -> Result<RunStats, G2gError> {
    tokio::time::timeout(RUN_TIMEOUT, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the run ends")
}

#[tokio::test]
async fn a_shared_passphrase_carries_the_stream_over_a_websocket() {
    let (listener, url) = bound_listener();

    let (received, sent) = tokio::join!(
        run(receiver(listener, Some(PASSPHRASE))),
        run(sender(&url, Some(PASSPHRASE)))
    );

    sent.expect("sender run");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn senders_without_the_passphrase_fail_and_the_source_waits_for_the_next() {
    let (listener, url) = bound_listener();
    let senders = async {
        let wrong = run(sender(&url, Some(WRONG_PASSPHRASE))).await;
        let missing = run(sender(&url, None)).await;
        let accepted = run(sender(&url, Some(PASSPHRASE))).await;
        (wrong, missing, accepted)
    };

    let (received, (wrong, missing, accepted)) =
        tokio::join!(run(receiver(listener, Some(PASSPHRASE))), senders);

    assert_eq!(
        wrong.expect_err("the wrong passphrase fails"),
        G2gError::Network(NetworkFailure::Connect)
    );
    missing.expect_err("a plain websocket fails the tls handshake");
    accepted.expect("the right passphrase connects");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn a_websocket_source_refuses_to_listen_beyond_loopback_without_a_passphrase() {
    let listener = StdTcpListener::bind("0.0.0.0:0").expect("bind");

    assert_eq!(
        run(receiver(listener, None)).await.unwrap_err(),
        G2gError::NotConfigured
    );
}

#[tokio::test]
async fn a_transform_offloads_to_a_stage_that_checks_the_passphrase() {
    let (listener, url) = bound_listener();
    let credentials = WsCredentials {
        passphrase: Some(Passphrase::new(PASSPHRASE).unwrap()),
        ..WsCredentials::default()
    };
    let host = serve_ws_stage_on(
        listener,
        identity_stage(),
        &ZeroClock,
        LINK_CAPACITY,
        false,
        &credentials,
    );

    let (client, hosted) = tokio::join!(run(offloading(&url, PASSPHRASE)), host);

    assert_eq!(client.expect("client run").frames_consumed, FRAMES);
    assert_eq!(hosted.expect("host run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn a_stage_refuses_to_listen_beyond_loopback_without_a_passphrase() {
    let listener = StdTcpListener::bind("0.0.0.0:0").expect("bind");

    let hosted = serve_ws_stage_on(
        listener,
        identity_stage(),
        &ZeroClock,
        LINK_CAPACITY,
        false,
        &WsCredentials::default(),
    )
    .await;

    assert_eq!(hosted.unwrap_err(), G2gError::NotConfigured);
}
