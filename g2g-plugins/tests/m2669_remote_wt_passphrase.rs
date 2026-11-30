// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "webtransport")]

use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, RunStats, SourceLoop};
use g2g_core::{AsyncElement, G2gError, Graph, NetworkFailure, PropValue};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::remotewtio::generate_certificate;
use g2g_plugins::remotewtsink::RemoteWtSink;
use g2g_plugins::remotewtsrc::RemoteWtSrc;
use g2g_plugins::videotestsrc::VideoTestSrc;

mod webtransport_common;

use webtransport_common::{TestCert, ZeroClock};

const FRAMES: u64 = 8;
const LINK_CAPACITY: usize = 4;
const RUN_TIMEOUT: Duration = Duration::from_secs(20);
const PASSPHRASE: &str = "correct horse battery";
const WRONG_PASSPHRASE: &str = "wrong horse battery";

fn passphrase(text: &str) -> PropValue {
    PropValue::Str(text.into())
}

fn receiving(mut source: RemoteWtSrc, passphrase_text: Option<&str>) -> Graph<GraphNode> {
    if let Some(text) = passphrase_text {
        SourceLoop::set_property(&mut source, "passphrase", passphrase(text)).unwrap();
    }
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();
    graph
}

fn sending(sink: RemoteWtSink) -> Graph<GraphNode> {
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let sink = graph.add_sink(GraphNode::element(sink));
    graph.link(source, sink).unwrap();
    graph
}

fn with_passphrase(mut sink: RemoteWtSink, passphrase_text: Option<&str>) -> RemoteWtSink {
    if let Some(text) = passphrase_text {
        AsyncElement::set_property(&mut sink, "passphrase", passphrase(text)).unwrap();
    }
    sink
}

async fn run(graph: Graph<GraphNode>) -> Result<RunStats, G2gError> {
    tokio::time::timeout(RUN_TIMEOUT, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the run ends")
}

async fn listening_source(certificate: &TestCert) -> (RemoteWtSrc, u16) {
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_certificate(certificate.cert(), certificate.key());
    SourceLoop::set_property(&mut source, "passphrase", passphrase(PASSPHRASE)).unwrap();
    let port = source.listen().await.expect("bind the source").port();
    (source, port)
}

fn calling_sink(port: u16, hash: &str, passphrase_text: Option<&str>) -> RemoteWtSink {
    let sink =
        RemoteWtSink::new(format!("https://127.0.0.1:{port}")).with_server_certificate_hashes(hash);
    with_passphrase(sink, passphrase_text)
}

async fn caller_reaches_a_listening_sink(scheme: &str) {
    let certificate = generate_certificate().unwrap();
    let hash = certificate.sha256_hex.clone();
    let mut sink = with_passphrase(
        RemoteWtSink::new("quic://127.0.0.1:0").with_self_signed_listener(certificate),
        Some(PASSPHRASE),
    );
    let port = sink.listen().expect("bind the sink").port();
    let source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(format!("{scheme}://127.0.0.1:{port}"), hash);

    let (received, sent) =
        tokio::join!(run(receiving(source, Some(PASSPHRASE))), run(sending(sink)));

    sent.expect("sender run");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn a_calling_source_proves_the_passphrase_to_a_listening_sink_over_quic() {
    caller_reaches_a_listening_sink("quic").await;
}

#[tokio::test]
async fn a_calling_source_proves_the_passphrase_to_a_listening_sink_over_the_websocket_fallback() {
    caller_reaches_a_listening_sink("wss").await;
}

#[tokio::test]
async fn senders_without_the_passphrase_fail_and_the_source_waits_for_the_next() {
    let certificate = TestCert::generate("m2669-wrong");
    let (source, port) = listening_source(&certificate).await;
    let hash = certificate.hash_hex.clone();
    let senders = async {
        let wrong = run(sending(calling_sink(port, &hash, Some(WRONG_PASSPHRASE)))).await;
        let missing = run(sending(calling_sink(port, &hash, None))).await;
        let accepted = run(sending(calling_sink(port, &hash, Some(PASSPHRASE)))).await;
        (wrong, missing, accepted)
    };

    let (received, (wrong, missing, accepted)) =
        tokio::join!(run(receiving(source, None)), senders);

    assert_eq!(
        wrong.expect_err("the wrong passphrase fails"),
        G2gError::Network(NetworkFailure::Connect)
    );
    missing.expect_err("the listener never confirms a stream from a sender without the key");
    accepted.expect("the right passphrase connects");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn webtransport_listeners_refuse_to_listen_beyond_loopback_without_a_passphrase() {
    let certificate = TestCert::generate("m2669-open");
    let mut source = RemoteWtSrc::new("0.0.0.0:0".parse().unwrap())
        .with_certificate(certificate.cert(), certificate.key());
    let mut sink = RemoteWtSink::new("quic://0.0.0.0:0")
        .with_self_signed_listener(generate_certificate().unwrap());

    assert_eq!(source.listen().await.unwrap_err(), G2gError::NotConfigured);
    assert_eq!(sink.listen().unwrap_err(), G2gError::NotConfigured);
}
