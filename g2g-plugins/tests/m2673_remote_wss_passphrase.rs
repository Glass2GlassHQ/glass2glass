// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "remote-ws", feature = "webtransport"))]

use std::net::TcpListener as StdTcpListener;
use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, GraphNodeRef, RunStats, SourceLoop};
use g2g_core::{AsyncElement, Bin, G2gError, Graph, NetworkFailure, PropValue};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::identity::IdentityTransform;
use g2g_plugins::remotepassphrase::Passphrase;
use g2g_plugins::remotewssink::RemoteWsSink;
use g2g_plugins::remotewssrc::RemoteWsSrc;
use g2g_plugins::remotewsstage::{serve_ws_stage_on, WsCredentials};
use g2g_plugins::remotewstransform::RemoteWsTransform;
use g2g_plugins::videotestsrc::VideoTestSrc;

mod webtransport_common;

use webtransport_common::{TestCert, ZeroClock};

const FRAMES: u64 = 8;
const LINK_CAPACITY: usize = 4;
const RUN_TIMEOUT: Duration = Duration::from_secs(20);
const PASSPHRASE: &str = "correct horse battery";
const WRONG_PASSPHRASE: &str = "wrong horse battery";

fn text(value: &str) -> PropValue {
    PropValue::Str(value.into())
}

fn bound_listener() -> (StdTcpListener, String) {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    (listener, format!("wss://127.0.0.1:{port}"))
}

fn certified_receiver(listener: StdTcpListener, certificate: &TestCert) -> Graph<GraphNode> {
    let mut source = RemoteWsSrc::from_listener(listener).expect("adopt the listener");
    for (name, value) in [
        ("passphrase", PASSPHRASE.into()),
        ("certificate", certificate.cert()),
        ("private-key", certificate.key()),
    ] {
        SourceLoop::set_property(&mut source, name, text(&value)).unwrap();
    }
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();
    graph
}

fn dialing<E: AsyncElement>(element: &mut E, hashes: &str, passphrase_text: &str) {
    AsyncElement::set_property(element, "passphrase", text(passphrase_text)).unwrap();
    pinning(element, hashes);
}

fn pinning<E: AsyncElement>(element: &mut E, hashes: &str) {
    AsyncElement::set_property(element, "server-certificate-hashes", text(hashes)).unwrap();
}

fn streaming(sink: RemoteWsSink) -> Graph<GraphNode> {
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let sink = graph.add_sink(GraphNode::element(sink));
    graph.link(source, sink).unwrap();
    graph
}

fn sender(url: &str, hashes: &str, passphrase_text: &str) -> Graph<GraphNode> {
    let mut sink = RemoteWsSink::new(url);
    dialing(&mut sink, hashes, passphrase_text);
    streaming(sink)
}

fn sender_without_passphrase(url: &str, hashes: &str) -> Graph<GraphNode> {
    let mut sink = RemoteWsSink::new(url);
    pinning(&mut sink, hashes);
    streaming(sink)
}

fn offloading(url: &str, hashes: &str) -> Graph<GraphNode> {
    let mut transform = RemoteWsTransform::new(url);
    dialing(&mut transform, hashes, PASSPHRASE);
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
async fn a_wss_sender_proves_the_passphrase_to_a_certified_source() {
    let certificate = TestCert::generate("m2673-source");
    let (listener, url) = bound_listener();

    let (received, sent) = tokio::join!(
        run(certified_receiver(listener, &certificate)),
        run(sender(&url, &certificate.hash_hex, PASSPHRASE))
    );

    sent.expect("sender run");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn senders_without_the_passphrase_fail_and_the_certified_source_waits_for_the_next() {
    let certificate = TestCert::generate("m2673-wrong");
    let (listener, url) = bound_listener();
    let hash = certificate.hash_hex.clone();
    let senders = async {
        let wrong = run(sender(&url, &hash, WRONG_PASSPHRASE)).await;
        let missing = run(sender_without_passphrase(&url, &hash)).await;
        let accepted = run(sender(&url, &hash, PASSPHRASE)).await;
        (wrong, missing, accepted)
    };

    let (received, (wrong, missing, accepted)) =
        tokio::join!(run(certified_receiver(listener, &certificate)), senders);

    assert_eq!(
        wrong.expect_err("the wrong passphrase fails"),
        G2gError::Network(NetworkFailure::Connect)
    );
    missing.expect_err("the listener never confirms a stream from a sender without the key");
    accepted.expect("the right passphrase connects");
    assert_eq!(received.expect("receiver run").frames_consumed, FRAMES);
}

#[tokio::test]
async fn a_wss_sender_refuses_a_certificate_it_was_not_given() {
    let certificate = TestCert::generate("m2673-pinned");
    let other = TestCert::generate("m2673-other");
    let (listener, url) = bound_listener();

    let sent = tokio::select! {
        sent = run(sender(&url, &other.hash_hex, PASSPHRASE)) => sent,
        received = run(certified_receiver(listener, &certificate)) => panic!("no sender reaches the receiver: {received:?}"),
    };

    sent.expect_err("the certificate does not match the pinned hash");
}

#[tokio::test]
async fn a_wss_transform_offloads_to_a_certified_stage() {
    let certificate = TestCert::generate("m2673-stage");
    let (listener, url) = bound_listener();
    let credentials = WsCredentials {
        passphrase: Some(Passphrase::new(PASSPHRASE).unwrap()),
        certificate: certificate.cert(),
        private_key: certificate.key(),
    };
    let host = serve_ws_stage_on(
        listener,
        identity_stage(),
        &ZeroClock,
        LINK_CAPACITY,
        false,
        &credentials,
    );

    let (client, hosted) = tokio::join!(run(offloading(&url, &certificate.hash_hex)), host);

    assert_eq!(client.expect("client run").frames_consumed, FRAMES);
    assert_eq!(hosted.expect("host run").frames_consumed, FRAMES);
}

fn source_on(bind: &str, properties: &[(&str, String)]) -> Graph<GraphNode> {
    let listener = StdTcpListener::bind(bind).expect("bind");
    let mut source = RemoteWsSrc::from_listener(listener).expect("adopt the listener");
    for (name, value) in properties {
        SourceLoop::set_property(&mut source, name, text(value)).unwrap();
    }
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();
    graph
}

#[tokio::test]
async fn a_certificate_without_its_private_key_is_refused() {
    let certificate = TestCert::generate("m2673-keyless");
    let keyless = source_on(
        "127.0.0.1:0",
        &[
            ("passphrase", PASSPHRASE.into()),
            ("certificate", certificate.cert()),
        ],
    );

    assert_eq!(run(keyless).await.unwrap_err(), G2gError::NotConfigured);
}

#[tokio::test]
async fn a_certified_listener_beyond_loopback_needs_a_passphrase() {
    let certificate = TestCert::generate("m2673-open");
    let open = source_on(
        "0.0.0.0:0",
        &[
            ("certificate", certificate.cert()),
            ("private-key", certificate.key()),
        ],
    );

    assert_eq!(run(open).await.unwrap_err(), G2gError::NotConfigured);
}
