// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "rtsp-server")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use std::net::{IpAddr, SocketAddr, TcpListener};
use std::time::Duration;

use g2g_core::frame::Frame;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, FrameTiming, PipelinePacket,
    PixelAspect, Rate, VideoCodec,
};
use g2g_plugins::rtppay::RtpH264Packetizer;
use g2g_plugins::rtspserversink::RtspServerSink;
use g2g_plugins::rtspserversrc::RtspServerSrc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpStream, UdpSocket};

const KEYFRAME: &[u8] = &[
    0, 0, 0, 1, 0x67, 0x42, 0, 30, 0x95, 0, 0, 0, 1, 0x68, 0xce, 6, 0, 0, 0, 1, 0x65, 1, 2, 3,
];
const FRAME_INTERVAL: Duration = Duration::from_millis(33);
const TEST_LIMIT: Duration = Duration::from_secs(10);
const PACKETS: usize = 5;
const PAYLOAD_TYPE: u8 = 96;
const SDP: &str =
    "v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=control:streamid=0\r\n";

fn h264() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(320),
        height: Dim::Fixed(240),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

async fn ask(control: &mut TcpStream, method: &str, headers: &str, body: &str) -> String {
    let request = format!(
        "{method} rtsp://x/streamid=0 RTSP/1.0\r\nCSeq: 1\r\nContent-Length: {}\r\n{headers}\r\n{body}",
        body.len()
    );
    control.write_all(request.as_bytes()).await.unwrap();
    let mut answer = [0u8; 4096];
    let read = control.read(&mut answer).await.unwrap();
    let answer = String::from_utf8_lossy(&answer[..read]).into_owned();
    assert!(answer.starts_with("RTSP/1.0 200"), "{method}: {answer}");
    answer
}

fn udp_transport(rtp: &UdpSocket) -> String {
    let port = rtp.local_addr().unwrap().port();
    format!(
        "Transport: RTP/AVP;unicast;client_port={port}-{}\r\n",
        port + 1
    )
}

async fn play(server: SocketAddr) {
    let rtp = UdpSocket::bind((server.ip(), 0)).await.unwrap();
    let mut control = TcpStream::connect(server).await.unwrap();
    let description = ask(&mut control, "DESCRIBE", "", "").await;
    let connection = match server {
        SocketAddr::V4(_) => "c=IN IP4 0.0.0.0",
        SocketAddr::V6(_) => "c=IN IP6 ::",
    };
    assert!(description.contains(connection), "{description}");
    ask(&mut control, "SETUP", &udp_transport(&rtp), "").await;
    ask(&mut control, "PLAY", "", "").await;
    let mut packet = [0u8; 2048];
    for _ in 0..PACKETS {
        rtp.recv(&mut packet).await.unwrap();
    }
}

async fn stream(mut sink: RtspServerSink) {
    let mut sequence = 0u64;
    loop {
        let timing = FrameTiming {
            pts_ns: sequence * FRAME_INTERVAL.as_nanos() as u64,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(KEYFRAME.to_vec(), timing, sequence);
        let packet = PipelinePacket::DataFrame(frame);
        AsyncElement::process(&mut sink, packet, &mut CollectSink::default())
            .await
            .unwrap();
        sequence += 1;
        tokio::time::sleep(FRAME_INTERVAL).await;
    }
}

fn dual_stack_listener() -> (TcpListener, u16) {
    let listener = TcpListener::bind("[::]:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    (listener, port)
}

#[tokio::test]
async fn an_ipv6_listener_serves_udp_players_of_both_families() {
    for player in ["::1", "127.0.0.1"] {
        let player: IpAddr = player.parse().unwrap();
        let (listener, port) = dual_stack_listener();
        let mut sink = RtspServerSink::from_listener(listener).unwrap();
        AsyncElement::configure_pipeline(&mut sink, &h264()).unwrap();
        let played = async {
            tokio::select! {
                () = stream(sink) => {}
                () = play(SocketAddr::new(player, port)) => {}
            }
        };
        tokio::time::timeout(TEST_LIMIT, played)
            .await
            .unwrap_or_else(|_| panic!("a player on {player} gets no RTP"));
    }
}

async fn publish(server: SocketAddr) {
    let rtp = UdpSocket::bind((server.ip(), 0)).await.unwrap();
    let mut control = TcpStream::connect(server).await.unwrap();
    ask(
        &mut control,
        "ANNOUNCE",
        "Content-Type: application/sdp\r\n",
        SDP,
    )
    .await;
    let setup = ask(&mut control, "SETUP", &udp_transport(&rtp), "").await;
    let server_port: u16 = setup
        .split("server_port=")
        .nth(1)
        .and_then(|ports| ports.split('-').next())
        .unwrap()
        .parse()
        .unwrap();
    ask(&mut control, "RECORD", "", "").await;
    let mut packetizer = RtpH264Packetizer::new(PAYLOAD_TYPE, 1);
    for timestamp in (0u32..).step_by(3000) {
        for packet in packetizer.packetize(KEYFRAME, timestamp) {
            rtp.send_to(&packet, (server.ip(), server_port))
                .await
                .unwrap();
        }
        tokio::time::sleep(FRAME_INTERVAL).await;
    }
}

#[tokio::test]
async fn an_ipv6_listener_records_udp_publishers_of_both_families() {
    for publisher in ["::1", "127.0.0.1"] {
        let publisher: IpAddr = publisher.parse().unwrap();
        let (listener, port) = dual_stack_listener();
        let mut source = RtspServerSrc::from_listener(listener)
            .unwrap()
            .with_frame_limit(PACKETS as u64);
        let mut out = CollectSink::default();
        let recorded = async {
            tokio::select! {
                frames = source.run(&mut out) => frames.unwrap(),
                () = publish(SocketAddr::new(publisher, port)) => 0,
            }
        };
        let frames = tokio::time::timeout(TEST_LIMIT, recorded)
            .await
            .unwrap_or_else(|_| panic!("a publisher on {publisher} is not heard"));
        assert_eq!(frames, PACKETS as u64);
    }
}
