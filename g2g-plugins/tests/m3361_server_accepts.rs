// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    target_os = "linux",
    feature = "http-server",
    feature = "webrtc",
    feature = "rtsp-server",
    feature = "observe"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;
#[path = "common/descriptor_limit.rs"]
mod descriptor_limit;
use descriptor_limit::DescriptorLimit;

use std::future::Future;
use std::net::SocketAddr;
use std::task::{Context, Poll};
use std::time::Duration;

use g2g_core::frame::Frame;
use g2g_core::runtime::{Observer, SourceLoop};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, FrameTiming, G2gError, MultiOutputSink,
    MultiOutputSource, PipelinePacket, PushOutcome,
};
use g2g_plugins::dashboard;
use g2g_plugins::httpserver::HttpServerSink;
use g2g_plugins::rtspserversrc::RtspServerSrc;
use g2g_plugins::whipserversrc::WhipServerSrc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{broadcast, Mutex};

const HTTP_REQUEST: &str = "HEAD / HTTP/1.1\r\nHost: x\r\n\r\n";
const HTTP_ANSWER: &str = "HTTP/1.1 ";
const RTSP_REQUEST: &str = "OPTIONS rtsp://x/ RTSP/1.0\r\nCSeq: 1\r\n\r\n";
const RTSP_ANSWER: &str = "RTSP/1.0 200";
const FREE_DESCRIPTORS: u64 = 20;
const SERVER_TURN: Duration = Duration::from_millis(300);
const ANSWER_LIMIT: Duration = Duration::from_secs(5);
// longer than any server gives a request, under the virtual clock
const SILENCE_LIMIT: Duration = Duration::from_secs(120);

// the descriptor limit is one per process
static ONE_AT_A_TIME: Mutex<()> = Mutex::const_new(());

struct Discard;

impl MultiOutputSink for Discard {
    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        packet.take();
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        2
    }
}

fn free_address() -> SocketAddr {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap()
}

async fn connect(server: SocketAddr) -> TcpStream {
    for _ in 0..100 {
        if let Ok(stream) = TcpStream::connect(server).await {
            return stream;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("nothing listens on {server}");
}

async fn first_bytes(server: SocketAddr, request: &str) -> String {
    let mut stream = connect(server).await;
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = [0u8; 64];
    let read = tokio::time::timeout(ANSWER_LIMIT, stream.read(&mut answer))
        .await
        .expect("the server answers")
        .unwrap();
    String::from_utf8_lossy(&answer[..read]).into_owned()
}

async fn answers_after_running_out_of_descriptors(
    server: impl Future<Output = String>,
    address: SocketAddr,
    request: &str,
    expected: &str,
) {
    let client = async {
        assert!(first_bytes(address, request).await.starts_with(expected));
        tokio::time::sleep(SERVER_TURN).await;
        let limit = DescriptorLimit::above_open(FREE_DESCRIPTORS);
        let mut idle = Vec::new();
        while let Ok(stream) = std::net::TcpStream::connect(address) {
            idle.push(stream);
        }
        assert!(!idle.is_empty());
        tokio::time::sleep(SERVER_TURN).await;
        drop(idle);
        drop(limit);
        tokio::time::sleep(SERVER_TURN).await;
        assert!(first_bytes(address, request).await.starts_with(expected));
    };
    tokio::select! {
        ended = server => panic!("the server ended: {ended}"),
        () = client => {}
    }
}

async fn lets_a_silent_client_go(server: impl Future<Output = String>, address: SocketAddr) {
    let client = async {
        let mut stream = connect(address).await;
        let mut answer = Vec::new();
        tokio::time::timeout(SILENCE_LIMIT, stream.read_to_end(&mut answer))
            .await
            .expect("the server keeps the connection")
            .unwrap();
    };
    tokio::select! {
        ended = server => panic!("the server ended: {ended}"),
        () = client => {}
    }
}

// the first frame starts the accept task
async fn httpserversink() -> (HttpServerSink, SocketAddr) {
    let caps = Caps::ByteStream {
        encoding: ByteStreamEncoding::MpegTs,
    };
    let mut sink = HttpServerSink::new("127.0.0.1", 0);
    let port = sink.bind().unwrap();
    sink.configure_pipeline(&caps).unwrap();
    let frame = Frame::from_system_bytes(vec![0x47; 188], FrameTiming::default(), 0);
    sink.process(
        PipelinePacket::DataFrame(frame),
        &mut CollectSink::default(),
    )
    .await
    .unwrap();
    (sink, SocketAddr::from(([127, 0, 0, 1], port)))
}

async fn whipserversrc(address: SocketAddr) -> String {
    let mut source = WhipServerSrc::new(format!("http://{address}"));
    format!("{:?}", source.run(&mut Discard).await)
}

async fn dashboard_server(address: SocketAddr) -> String {
    let (events, _) = broadcast::channel(1);
    let served = dashboard::serve(
        Observer::new(),
        events,
        "127.0.0.1",
        address.port(),
        std::future::pending(),
    );
    format!("{:?}", served.await)
}

#[tokio::test]
async fn httpserversink_accepts_again_after_a_failed_accept() {
    let _guard = ONE_AT_A_TIME.lock().await;
    let (_sink, address) = httpserversink().await;
    answers_after_running_out_of_descriptors(
        std::future::pending(),
        address,
        HTTP_REQUEST,
        HTTP_ANSWER,
    )
    .await;
}

#[tokio::test]
async fn whipserversrc_accepts_again_after_a_failed_accept() {
    let _guard = ONE_AT_A_TIME.lock().await;
    let address = free_address();
    let server = whipserversrc(address);
    answers_after_running_out_of_descriptors(server, address, HTTP_REQUEST, HTTP_ANSWER).await;
}

#[tokio::test]
async fn dashboard_accepts_again_after_a_failed_accept() {
    let _guard = ONE_AT_A_TIME.lock().await;
    let address = free_address();
    let server = dashboard_server(address);
    answers_after_running_out_of_descriptors(server, address, HTTP_REQUEST, HTTP_ANSWER).await;
}

#[tokio::test]
async fn rtspserversrc_accepts_again_after_a_failed_accept() {
    let _guard = ONE_AT_A_TIME.lock().await;
    let address = free_address();
    let mut source = RtspServerSrc::new(address);
    let caps = SourceLoop::intercept_caps(&mut source).await.unwrap();
    SourceLoop::configure_pipeline(&mut source, &caps).unwrap();
    let mut out = CollectSink::default();
    let server = async { format!("{:?}", SourceLoop::run(&mut source, &mut out).await) };
    answers_after_running_out_of_descriptors(server, address, RTSP_REQUEST, RTSP_ANSWER).await;
}

#[tokio::test(start_paused = true)]
async fn httpserversink_lets_a_silent_client_go() {
    let (_sink, address) = httpserversink().await;
    lets_a_silent_client_go(std::future::pending(), address).await;
}

#[tokio::test(start_paused = true)]
async fn whipserversrc_lets_a_silent_client_go() {
    let address = free_address();
    lets_a_silent_client_go(whipserversrc(address), address).await;
}

#[tokio::test(start_paused = true)]
async fn dashboard_lets_a_silent_client_go() {
    let address = free_address();
    lets_a_silent_client_go(dashboard_server(address), address).await;
}
