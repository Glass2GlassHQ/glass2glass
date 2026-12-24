// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    target_os = "linux",
    feature = "http-server",
    feature = "webrtc",
    feature = "rtsp-server",
    feature = "observe",
    feature = "tcp",
    feature = "rtmp",
    feature = "remote",
    feature = "remote-ws",
    feature = "shm",
    feature = "unixfd"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;
#[path = "common/descriptor_limit.rs"]
mod descriptor_limit;
use descriptor_limit::DescriptorLimit;

use std::fs::File;
use std::future::Future;
use std::io::Write;
use std::net::{Shutdown, SocketAddr};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::pin::pin;
use std::sync::{Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use g2g_core::frame::Frame;
use g2g_core::runtime::{Observer, SourceLoop};
use g2g_core::wire::encode_packet;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, FrameTiming, G2gError, MultiOutputSink,
    MultiOutputSource, PipelinePacket, PushOutcome,
};
use g2g_plugins::dashboard;
use g2g_plugins::httpserver::HttpServerSink;
use g2g_plugins::remotesrc::RemoteSrc;
use g2g_plugins::remotewssrc::RemoteWsSrc;
use g2g_plugins::rtmpsrc::RtmpSrc;
use g2g_plugins::rtspserversrc::RtspServerSrc;
use g2g_plugins::shm::ShmSink;
use g2g_plugins::tcp::{TcpServerSink, TcpServerSrc};
use g2g_plugins::unixfd::UnixFdSink;
use g2g_plugins::whipserversrc::WhipServerSrc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::runtime::Builder;
use tokio::sync::broadcast;

const HTTP_REQUEST: &str = "HEAD / HTTP/1.1\r\nHost: x\r\n\r\n";
const HTTP_ANSWER: &str = "HTTP/1.1 ";
const RTSP_REQUEST: &str = "OPTIONS rtsp://x/ RTSP/1.0\r\nCSeq: 1\r\n\r\n";
const RTSP_ANSWER: &str = "RTSP/1.0 200";
const FREE_DESCRIPTORS: usize = 20;
const SERVER_TURN: Duration = Duration::from_millis(300);
const ANSWER_LIMIT: Duration = Duration::from_secs(5);
// longer than any server gives a request, under the virtual clock
const SILENCE_LIMIT: Duration = Duration::from_secs(120);

// the descriptor limit is one per process, and a runtime needs descriptors before its test starts
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn run_alone(runtime: &mut Builder, test: impl Future<Output = ()>) {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    runtime.enable_all().build().unwrap().block_on(test);
}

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
    let mut sink = HttpServerSink::new("127.0.0.1", 0);
    let port = sink.bind().unwrap();
    sink.configure_pipeline(&MPEG_TS).unwrap();
    sink.process(data(vec![0x47; 188]), &mut CollectSink::default())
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

#[test]
fn httpserversink_accepts_again_after_a_failed_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let (_sink, address) = httpserversink().await;
        answers_after_running_out_of_descriptors(
            std::future::pending(),
            address,
            HTTP_REQUEST,
            HTTP_ANSWER,
        )
        .await;
    });
}

#[test]
fn whipserversrc_accepts_again_after_a_failed_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let address = free_address();
        let server = whipserversrc(address);
        answers_after_running_out_of_descriptors(server, address, HTTP_REQUEST, HTTP_ANSWER).await;
    });
}

#[test]
fn dashboard_accepts_again_after_a_failed_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let address = free_address();
        let server = dashboard_server(address);
        answers_after_running_out_of_descriptors(server, address, HTTP_REQUEST, HTTP_ANSWER).await;
    });
}

#[test]
fn rtspserversrc_accepts_again_after_a_failed_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let address = free_address();
        let mut source = RtspServerSrc::new(address);
        let caps = SourceLoop::intercept_caps(&mut source).await.unwrap();
        SourceLoop::configure_pipeline(&mut source, &caps).unwrap();
        let mut out = CollectSink::default();
        let server = async { format!("{:?}", SourceLoop::run(&mut source, &mut out).await) };
        answers_after_running_out_of_descriptors(server, address, RTSP_REQUEST, RTSP_ANSWER).await;
    });
}

// the only free descriptor goes to the client, so the server that waits for it cannot accept it
async fn waits_until_it_can_accept<C>(
    server: impl Future<Output = String>,
    connect: impl FnOnce() -> C,
) -> String {
    let mut server = pin!(server);
    let waiting = tokio::time::timeout(SERVER_TURN, &mut server).await;
    assert!(waiting.is_err(), "ended with no client: {waiting:?}");
    let limit = DescriptorLimit::above_open(FREE_DESCRIPTORS);
    let mut taken: Vec<File> = std::iter::from_fn(|| File::open("/dev/null").ok()).collect();
    taken.pop().expect("a descriptor");
    let _client = connect();
    let starved = tokio::time::timeout(SERVER_TURN, &mut server).await;
    assert!(starved.is_err(), "a failed accept ended it: {starved:?}");
    drop(taken);
    drop(limit);
    tokio::time::timeout(ANSWER_LIMIT, server)
        .await
        .expect("the client is accepted")
}

// writes `bytes`, then the server reads the end of the stream
fn tcp_client(server: SocketAddr, bytes: impl AsRef<[u8]>) -> impl FnOnce() -> OwnedFd {
    move || {
        let mut client = std::net::TcpStream::connect(server).unwrap();
        client.write_all(bytes.as_ref()).unwrap();
        client.shutdown(Shutdown::Write).unwrap();
        client.into()
    }
}

fn unix_client(path: &str) -> impl FnOnce() -> OwnedFd + '_ {
    move || UnixStream::connect(path).unwrap().into()
}

fn socket_path(name: &str) -> String {
    let path = format!(
        "{}/{name}-{}",
        std::env::temp_dir().display(),
        std::process::id()
    );
    let _ = std::fs::remove_file(&path);
    path
}

fn data(bytes: Vec<u8>) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
}

// the caps discovery accepts the sender
async fn discover<S: SourceLoop>(mut source: S) -> String {
    format!("{:?}", source.intercept_caps().await)
}

const MPEG_TS: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::MpegTs,
};

#[test]
fn tcpserversrc_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let mut source = TcpServerSrc::new("127.0.0.1", 0);
        let address = SocketAddr::from(([127, 0, 0, 1], source.bind().unwrap()));
        source.configure_pipeline(&MPEG_TS).unwrap();
        let mut out = CollectSink::default();
        let server = async { format!("{:?}", source.run(&mut out).await) };
        let ended = waits_until_it_can_accept(server, tcp_client(address, b"bytes")).await;
        assert_eq!(ended, "Ok(1)");
    });
}

#[test]
fn tcpserversink_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let mut sink = TcpServerSink::new("127.0.0.1", 0);
        let address = SocketAddr::from(([127, 0, 0, 1], sink.bind().unwrap()));
        sink.configure_pipeline(&MPEG_TS).unwrap();
        let mut out = CollectSink::default();
        let server = async { format!("{:?}", sink.process(data(vec![0; 188]), &mut out).await) };
        let ended = waits_until_it_can_accept(server, tcp_client(address, b"")).await;
        assert_eq!(ended, "Ok(())");
    });
}

#[test]
fn tcpserversink_streams_on_while_it_cannot_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let mut sink = TcpServerSink::new("127.0.0.1", 0);
        let address = SocketAddr::from(([127, 0, 0, 1], sink.bind().unwrap()));
        sink.configure_pipeline(&MPEG_TS).unwrap();
        let mut out = CollectSink::default();
        let _first = std::net::TcpStream::connect(address).unwrap();
        sink.process(data(vec![0; 188]), &mut out).await.unwrap();

        let limit = DescriptorLimit::above_open(FREE_DESCRIPTORS);
        let mut taken: Vec<File> = std::iter::from_fn(|| File::open("/dev/null").ok()).collect();
        taken.pop().expect("a descriptor");
        let _second = std::net::TcpStream::connect(address).unwrap();
        tokio::time::sleep(SERVER_TURN).await;
        sink.process(data(vec![0; 188]), &mut out).await.unwrap();
        assert_eq!(sink.client_count(), 1);
        drop(taken);
        drop(limit);
        sink.process(data(vec![0; 188]), &mut out).await.unwrap();
        assert_eq!(sink.client_count(), 2);
    });
}

#[test]
fn rtmpsrc_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let mut source = RtmpSrc::from_listener(listener).unwrap();
        let caps = source.intercept_caps().await.unwrap();
        source.configure_pipeline(&caps).unwrap();
        let mut out = CollectSink::default();
        let server = async { format!("{:?}", source.run(&mut out).await) };
        let ended = waits_until_it_can_accept(server, tcp_client(address, b"")).await;
        assert_eq!(ended, "Ok(0)");
    });
}

#[test]
fn remotesrc_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let source = RemoteSrc::from_listener(listener).unwrap();
        let caps = encode_packet(&PipelinePacket::CapsChanged(MPEG_TS)).unwrap();
        let mut framed = (caps.len() as u32).to_le_bytes().to_vec();
        framed.extend(caps);
        let ended = waits_until_it_can_accept(discover(source), tcp_client(address, framed)).await;
        assert_eq!(ended, format!("Ok({MPEG_TS:?})"));
    });
}

fn send_websocket_caps(stream: std::net::TcpStream) {
    use tokio_tungstenite::tungstenite::{client, Message};
    let caps = encode_packet(&PipelinePacket::CapsChanged(MPEG_TS)).unwrap();
    let (mut websocket, _) = client("ws://localhost/", stream).unwrap();
    websocket.send(Message::Binary(caps)).unwrap();
}

#[test]
fn remotewssrc_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let source = RemoteWsSrc::from_listener(listener).unwrap();
        let sender = || {
            let client = std::net::TcpStream::connect(address).unwrap();
            std::thread::spawn(move || send_websocket_caps(client))
        };
        let ended = waits_until_it_can_accept(discover(source), sender).await;
        assert_eq!(ended, format!("Ok({MPEG_TS:?})"));
    });
}

#[cfg(feature = "local-dmabuf")]
#[test]
fn dmabufsrc_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let path = socket_path("dmabufsrc");
        let source = g2g_plugins::localdmabuf::DmaBufSrc::new(path.clone());
        let sender = || {
            let sender = UnixStream::connect(&path).unwrap();
            sender.shutdown(Shutdown::Write).unwrap();
            OwnedFd::from(sender)
        };
        waits_until_it_can_accept(discover(source), sender).await;
    });
}

#[test]
fn shmsink_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let path = socket_path("shmsink");
        let mut sink = ShmSink::new(path.clone());
        sink.configure_pipeline(&MPEG_TS).unwrap();
        let mut out = CollectSink::default();
        let server = async { format!("{:?}", sink.process(data(vec![0; 188]), &mut out).await) };
        let ended = waits_until_it_can_accept(server, unix_client(&path)).await;
        assert_eq!(ended, "Ok(())");
    });
}

#[test]
fn unixfdsink_waits_until_it_can_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let path = socket_path("unixfdsink");
        let mut sink = UnixFdSink::new(path.clone()).with_wait_for_connection(true);
        sink.configure_pipeline(&MPEG_TS).unwrap();
        let mut out = CollectSink::default();
        let server = async { format!("{:?}", sink.process(data(vec![0; 188]), &mut out).await) };
        let ended = waits_until_it_can_accept(server, unix_client(&path)).await;
        assert_eq!(ended, "Ok(())");
    });
}

#[test]
fn unixfdsink_streams_on_while_it_cannot_accept() {
    run_alone(&mut Builder::new_current_thread(), async {
        let path = socket_path("unixfdsink-streaming");
        let mut sink = UnixFdSink::new(path.clone());
        sink.configure_pipeline(&MPEG_TS).unwrap();
        let mut out = CollectSink::default();
        sink.process(data(vec![0; 188]), &mut out).await.unwrap();
        let limit = DescriptorLimit::above_open(FREE_DESCRIPTORS);
        let mut taken: Vec<File> = std::iter::from_fn(|| File::open("/dev/null").ok()).collect();
        taken.pop().expect("a descriptor");
        let _client = UnixStream::connect(&path).unwrap();
        sink.process(data(vec![0; 188]), &mut out).await.unwrap();
        drop(taken);
        drop(limit);
    });
}

#[test]
fn httpserversink_lets_a_silent_client_go() {
    run_alone(Builder::new_current_thread().start_paused(true), async {
        let (_sink, address) = httpserversink().await;
        lets_a_silent_client_go(std::future::pending(), address).await;
    });
}

#[test]
fn whipserversrc_lets_a_silent_client_go() {
    run_alone(Builder::new_current_thread().start_paused(true), async {
        let address = free_address();
        lets_a_silent_client_go(whipserversrc(address), address).await;
    });
}

#[test]
fn dashboard_lets_a_silent_client_go() {
    run_alone(Builder::new_current_thread().start_paused(true), async {
        let address = free_address();
        lets_a_silent_client_go(dashboard_server(address), address).await;
    });
}
