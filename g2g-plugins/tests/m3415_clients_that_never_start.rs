// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "remote", feature = "remote-ws", feature = "webtransport"))]

use std::future::Future;
use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, GraphNodeRef, RunStats, SourceLoop};
use g2g_core::{
    AsyncElement, Bin, G2gError, Graph, HardwareError, NetworkFailure, PipelinePacket, PropValue,
};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::identity::IdentityTransform;
use g2g_plugins::remotesink::RemoteSink;
use g2g_plugins::remotesrc::RemoteSrc;
use g2g_plugins::remotewssink::RemoteWsSink;
use g2g_plugins::remotewssrc::RemoteWsSrc;
use g2g_plugins::remotewsstage::{serve_ws_stage_on, WsCredentials};
use g2g_plugins::remotewstransform::RemoteWsTransform;
use g2g_plugins::remotewtsink::RemoteWtSink;
use g2g_plugins::remotewtsrc::RemoteWtSrc;
use g2g_plugins::videotestsrc::VideoTestSrc;

mod webtransport_common;
use webtransport_common::{test_caps, test_frame, NullOut, TestCert, ZeroClock};

const FRAMES: u64 = 8;
const LINK_CAPACITY: usize = 4;
const RUN_TIMEOUT: Duration = Duration::from_secs(20);
const CLIENT_TURN: Duration = Duration::from_millis(200);
const PASSPHRASE: &str = "correct horse battery";
// more than any source keeps waiting at once
const SILENT_CLIENTS: usize = 40;

async fn run(graph: Graph<GraphNode>) -> Result<RunStats, G2gError> {
    tokio::time::timeout(RUN_TIMEOUT, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the run ends")
}

fn receiving(source: impl SourceLoop + Send + 'static) -> Graph<GraphNode> {
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();
    graph
}

fn sending(sink: impl AsyncElement + Send + 'static) -> Graph<GraphNode> {
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let sink = graph.add_sink(GraphNode::element(sink));
    graph.link(source, sink).unwrap();
    graph
}

fn bound_listener() -> (TcpListener, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    (listener, address)
}

// one that leaves, one that sends no packet and no handshake, one that stays silent
fn bad_tcp_clients(address: SocketAddr) -> Vec<TcpStream> {
    drop(TcpStream::connect(address).unwrap());
    let mut garbage = TcpStream::connect(address).unwrap();
    garbage.write_all(&[0xff; 64]).unwrap();
    let silent = TcpStream::connect(address).unwrap();
    vec![garbage, silent]
}

async fn streams_after_bad_clients(
    listening: impl Future<Output = Result<RunStats, G2gError>>,
    bad_clients: impl Future<Output = impl Sized>,
    dialing: impl Future<Output = Result<RunStats, G2gError>>,
) {
    let clients = async {
        let _bad = bad_clients.await;
        tokio::time::sleep(CLIENT_TURN).await;
        dialing.await
    };
    let (listened, dialed) = tokio::join!(listening, clients);
    let listened = listened.expect("the listening run");
    let dialed = dialed.expect("the dialing run");
    assert_eq!(listened.frames_consumed, FRAMES);
    assert_eq!(dialed.frames_consumed, FRAMES);
}

#[tokio::test]
async fn remotesrc_goes_on_after_bad_clients() {
    let (listener, address) = bound_listener();
    streams_after_bad_clients(
        run(receiving(RemoteSrc::from_listener(listener).unwrap())),
        async { bad_tcp_clients(address) },
        run(sending(RemoteSink::new(address))),
    )
    .await;
}

#[tokio::test]
async fn remotewssrc_goes_on_after_bad_clients() {
    let (listener, address) = bound_listener();
    let url = format!("ws://{address}");
    let bad_clients = async {
        let (mut left, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        left.close(None).await.unwrap();
        let (silent, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        (silent, bad_tcp_clients(address))
    };
    streams_after_bad_clients(
        run(receiving(RemoteWsSrc::from_listener(listener).unwrap())),
        bad_clients,
        run(sending(RemoteWsSink::new(url.clone()))),
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn many_silent_clients_give_way_to_a_sender() {
    let (listener, address) = bound_listener();
    streams_after_bad_clients(
        run(receiving(RemoteSrc::from_listener(listener).unwrap())),
        async {
            let connect = |_| TcpStream::connect(address).unwrap();
            (0..SILENT_CLIENTS).map(connect).collect::<Vec<_>>()
        },
        run(sending(RemoteSink::new(address))),
    )
    .await;
}

// remotesink connects when it is configured and shakes hands with its first packet
#[tokio::test(start_paused = true)]
async fn a_sender_with_a_late_first_frame_is_kept() {
    const FIRST_FRAME_AFTER: Duration = Duration::from_secs(12);
    let (listener, address) = bound_listener();
    let passphrase = || PropValue::Str(PASSPHRASE.into());
    let mut source = RemoteSrc::from_listener(listener).unwrap();
    SourceLoop::set_property(&mut source, "passphrase", passphrase()).unwrap();
    let mut sink = RemoteSink::new(address);
    AsyncElement::set_property(&mut sink, "passphrase", passphrase()).unwrap();
    sink.configure_pipeline(&test_caps()).unwrap();
    let sender = async {
        tokio::time::sleep(FIRST_FRAME_AFTER).await;
        let mut out = NullOut;
        let frame = PipelinePacket::DataFrame(test_frame(0, 16));
        sink.process(frame, &mut out)
            .await
            .expect("the first frame");
    };
    let (caps, ()) = tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::join!(SourceLoop::intercept_caps(&mut source), sender)
    })
    .await
    .expect("the caps arrive");
    assert_eq!(caps.unwrap(), test_caps());
}

fn wrong_hash() -> String {
    "ab".repeat(32)
}

async fn listening_webtransport_source(certificate: &TestCert) -> (RemoteWtSrc, String) {
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_certificate(certificate.cert(), certificate.key());
    let port = source.listen().await.unwrap().port();
    (source, format!("https://127.0.0.1:{port}"))
}

#[tokio::test]
async fn remotewtsrc_goes_on_after_bad_clients() {
    let certificate = TestCert::generate("m3415-source");
    let (source, url) = listening_webtransport_source(&certificate).await;
    let calling = |hash: &str| {
        RemoteWtSink::new(url.clone()).with_server_certificate_hashes(hash.to_string())
    };
    let bad_clients = async {
        run(sending(calling(&wrong_hash())))
            .await
            .expect_err("the certificate has another hash");
        let left = webtransport_client(&url, &certificate).await;
        left.close(0, b"left");
        webtransport_client(&url, &certificate).await
    };
    streams_after_bad_clients(
        run(receiving(source)),
        bad_clients,
        run(sending(calling(&certificate.hash_hex))),
    )
    .await;
}

async fn webtransport_client(url: &str, certificate: &TestCert) -> web_transport_quinn::Session {
    let hash = (0..certificate.hash_hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&certificate.hash_hex[at..at + 2], 16).unwrap())
        .collect();
    web_transport_quinn::ClientBuilder::new()
        .with_server_certificate_hashes(vec![hash])
        .unwrap()
        .connect(url::Url::parse(url).unwrap())
        .await
        .unwrap()
}

#[tokio::test]
async fn a_failed_dial_still_ends_remotewtsrc() {
    let (listener, address) = bound_listener();
    drop(listener);
    let source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(format!("wss://{address}"), wrong_hash());
    let error = run(receiving(source)).await.expect_err("nothing listens");
    assert!(
        matches!(
            error,
            G2gError::Network(NetworkFailure::Connect) | G2gError::Hardware(HardwareError::Io(_))
        ),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_listening_remotewtsink_goes_on_after_bad_clients() {
    let certificate = g2g_plugins::remotewtio::generate_certificate().unwrap();
    let hash = certificate.sha256_hex.clone();
    let mut sink = RemoteWtSink::new("quic://127.0.0.1:0").with_self_signed_listener(certificate);
    let address = sink.listen().unwrap();
    let calling = |hash: String| {
        RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
            .with_caller(format!("quic://{address}"), hash)
    };
    let bad_clients = async {
        run(receiving(calling(wrong_hash())))
            .await
            .expect_err("the certificate has another hash");
        bad_tcp_clients(address)
    };
    streams_after_bad_clients(
        run(sending(sink)),
        bad_clients,
        run(receiving(calling(hash))),
    )
    .await;
}

fn identity_stage() -> Bin<GraphNodeRef<'static>> {
    let mut bin = Bin::new();
    let identity = bin.add_transform(GraphNodeRef::element(IdentityTransform::new()));
    bin.ghost_input(identity).unwrap();
    bin.ghost_output(identity).unwrap();
    bin
}

#[tokio::test]
async fn a_websocket_stage_goes_on_after_bad_clients() {
    let (listener, address) = bound_listener();
    let credentials = WsCredentials::default();
    let hosted = serve_ws_stage_on(
        listener,
        identity_stage(),
        &ZeroClock,
        LINK_CAPACITY,
        false,
        &credentials,
    );
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let transform = RemoteWsTransform::new(format!("ws://{address}"));
    let transform = graph.add_transform(GraphNode::element(transform));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, transform).unwrap();
    graph.link(transform, sink).unwrap();
    streams_after_bad_clients(hosted, async { bad_tcp_clients(address) }, run(graph)).await;
}
