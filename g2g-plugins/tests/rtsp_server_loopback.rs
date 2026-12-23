// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! RtspServerSink end-to-end over loopback: a minimal RTSP player connects,
//! runs OPTIONS / DESCRIBE / SETUP / PLAY against the server sink, then receives
//! the RTP it streams and depayloads the access units back. Proves the serving
//! path (RTSP control handshake + RTP/UDP transport) without an external client.
#![cfg(feature = "rtsp-server")]

use std::net::TcpListener as StdTcpListener;

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, Dim, FrameTiming, G2gError, OutputSink, PipelinePacket, PushOutcome, Rate,
    VideoCodec,
};

use g2g_plugins::rtcp::{self, RtcpPacket};
use g2g_plugins::rtpdepay::RtpH264Depayloader;
use g2g_plugins::rtspserversink::RtspServerSink;

use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A no-op downstream for driving a sink's `process` directly.
struct NullOut;
impl OutputSink for NullOut {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        packet_slot.take();
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn h264_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(320),
        height: Dim::Fixed(240),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

/// One small Annex-B IDR access unit, tagged at byte 5 so the receiver can tell
/// them apart.
fn access_unit(tag: u8) -> Vec<u8> {
    vec![0u8, 0, 0, 1, 0x65, tag, 0xAB, 0xCD]
}

/// Read one full RTSP response (headers, plus any Content-Length body) from the
/// control socket.
async fn read_response(sock: &mut tokio::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 2048];
    loop {
        let n = sock.read(&mut tmp).await.expect("read response");
        assert!(n > 0, "server closed the control connection");
        buf.extend_from_slice(&tmp[..n]);
        // Have we got the full header block?
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).to_string();
            let want_body = head
                .lines()
                .find_map(|l| l.strip_prefix("Content-Length:"))
                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                .unwrap_or(0);
            if buf.len() >= pos + 4 + want_body {
                return String::from_utf8_lossy(&buf).to_string();
            }
        }
    }
}

#[tokio::test]
async fn rtsp_player_handshakes_then_receives_rtp() {
    const N: u8 = 8;

    // Server sink on an ephemeral RTSP port.
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind rtsp");
    let rtsp_addr = listener.local_addr().unwrap();
    let mut sink = RtspServerSink::from_listener(listener)
        .unwrap()
        .with_rtp(96, 0x1234_5678);
    sink.configure_pipeline(&h264_caps()).expect("configure");

    // Client RTP socket; its port is what we put in the SETUP Transport header.
    let rtp = tokio::net::UdpSocket::bind("127.0.0.1:0")
        .await
        .expect("bind client rtp");
    let client_rtp_port = rtp.local_addr().unwrap().port();

    // The player: connect, run the handshake, then receive RTP and depayload.
    let client = async move {
        let _session = play_over_udp(rtsp_addr, client_rtp_port).await;

        // Now receive the RTP stream and recover the access units.
        let mut depay = RtpH264Depayloader::new();
        let mut tags = Vec::new();
        let mut pkt = [0u8; 2048];
        while tags.len() < N as usize {
            let recv =
                tokio::time::timeout(std::time::Duration::from_secs(5), rtp.recv(&mut pkt)).await;
            let n = recv.expect("rtp arrives within 5s").expect("recv rtp");
            for au in depay.depacketize(&pkt[..n]) {
                // Annex-B payload: [0,0,0,1][NAL][tag ..]; recover the tag byte.
                tags.push(au.data.get(5).copied().unwrap_or(0));
            }
        }
        tags
    };

    // Drive the sink: frames before the player PLAYs are dropped. Stream more
    // than N so the player drains N after its handshake; once the player leaves,
    // a send may fail with ECONNREFUSED, which (after N) just means it is done.
    let server = async move {
        let mut null = NullOut;
        for i in 0u8..(N * 6) {
            let au = access_unit(i);
            let frame = Frame::from_system_bytes(
                au,
                FrameTiming {
                    pts_ns: i as u64 * 33_000_000,
                    ..FrameTiming::default()
                },
                i as u64,
            );
            match sink
                .process(PipelinePacket::DataFrame(frame), &mut null)
                .await
            {
                Ok(()) => {}
                Err(_) if sink.frames_sent() >= N as u64 => break, // player left after draining
                Err(e) => panic!("stream frame: {e:?}"),
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        sink.frames_sent()
    };

    let (tags, frames_sent) = tokio::join!(client, server);
    assert!(frames_sent >= N as u64, "server streamed frames after PLAY");
    assert_consecutive(&tags, "player received and depayloaded every AU in order");
}

// a player starts at the frame current at its PLAY, then misses none
fn assert_consecutive(tags: &[u8], what: &str) {
    for pair in tags.windows(2) {
        assert_eq!(pair[1], pair[0] + 1, "{what}: {tags:?}");
    }
}

/// Bind an RTP/RTCP client socket pair on adjacent ports (the `client_port`
/// pair a SETUP advertises).
async fn bind_client_pair() -> (tokio::net::UdpSocket, tokio::net::UdpSocket) {
    for _ in 0..16 {
        let rtp = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let port = rtp.local_addr().unwrap().port();
        let Some(rtcp_port) = port.checked_add(1) else {
            continue;
        };
        if let Ok(rtcp) = tokio::net::UdpSocket::bind(("127.0.0.1", rtcp_port)).await {
            return (rtp, rtcp);
        }
    }
    panic!("no adjacent udp port pair available");
}

struct UdpSession {
    control: tokio::net::TcpStream,
    setup_response: String,
    server_rtcp: std::net::SocketAddr,
}

// OPTIONS, DESCRIBE, SETUP with RTP/UDP to `client_rtp_port` and the port above it, then PLAY
async fn play_over_udp(rtsp_addr: std::net::SocketAddr, client_rtp_port: u16) -> UdpSession {
    let mut control = tokio::net::TcpStream::connect(rtsp_addr)
        .await
        .expect("connect rtsp");
    let url = "rtsp://127.0.0.1/stream";

    control
        .write_all(format!("OPTIONS {url} RTSP/1.0\r\nCSeq: 1\r\n\r\n").as_bytes())
        .await
        .unwrap();
    assert!(read_response(&mut control).await.contains("200 OK"));

    control
        .write_all(
            format!("DESCRIBE {url} RTSP/1.0\r\nCSeq: 2\r\nAccept: application/sdp\r\n\r\n")
                .as_bytes(),
        )
        .await
        .unwrap();
    assert!(read_response(&mut control)
        .await
        .contains("m=video 0 RTP/AVP 96"));

    let setup = format!(
        "SETUP {url}/streamid=0 RTSP/1.0\r\nCSeq: 3\r\nTransport: RTP/AVP;unicast;client_port={client_rtp_port}-{}\r\n\r\n",
        client_rtp_port + 1,
    );
    control.write_all(setup.as_bytes()).await.unwrap();
    let setup_response = read_response(&mut control).await;
    assert!(
        setup_response.contains("Session:"),
        "SETUP assigns a session"
    );
    let server_rtp_port: u16 = setup_response
        .split("server_port=")
        .nth(1)
        .and_then(|s| s.split('-').next())
        .and_then(|p| p.trim().parse().ok())
        .expect("server_port in SETUP response");

    control
        .write_all(
            format!("PLAY {url} RTSP/1.0\r\nCSeq: 4\r\nSession: 12345678\r\n\r\n").as_bytes(),
        )
        .await
        .unwrap();
    assert!(read_response(&mut control).await.contains("200 OK"));
    UdpSession {
        control,
        setup_response,
        server_rtcp: std::net::SocketAddr::from(([127, 0, 0, 1], server_rtp_port + 1)),
    }
}

// 33 ms is a whole number of 90 kHz ticks, so every frame sits this far past one, under half a tick
#[cfg(feature = "metadata")]
const PAST_TICK_NS: u64 = 5_000;

#[cfg(feature = "metadata")]
#[tokio::test]
async fn sender_reports_name_the_instant_of_their_rtp_timestamp() {
    const FIRST_FRAME_UNIX_NS: i64 = 1_700_000_000_000_000_000;
    const FRAME_PERIOD_NS: u64 = 33_000_000;

    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind rtsp");
    let rtsp_addr = listener.local_addr().unwrap();
    let mut sink = RtspServerSink::from_listener(listener)
        .unwrap()
        .with_rtp(96, 0x1234_5678)
        .with_rtcp_sr_interval(std::time::Duration::from_millis(1));
    sink.configure_pipeline(&h264_caps()).expect("configure");

    let (rtp, rtcp_sock) = bind_client_pair().await;
    let client_rtp_port = rtp.local_addr().unwrap().port();
    let client_done = std::sync::atomic::AtomicBool::new(false);

    let client = async {
        let _session = play_over_udp(rtsp_addr, client_rtp_port).await;
        let mut buf = [0u8; 2048];
        let report = loop {
            let recv =
                tokio::time::timeout(std::time::Duration::from_secs(5), rtcp_sock.recv(&mut buf))
                    .await;
            let n = recv
                .expect("a sender report within 5 s")
                .expect("recv rtcp");
            let report =
                rtcp::parse_compound(&buf[..n])
                    .into_iter()
                    .find_map(|packet| match packet {
                        RtcpPacket::SenderReport { ntp, rtp_ts, .. } => Some((ntp, rtp_ts)),
                        _ => None,
                    });
            if let Some(report) = report {
                break report;
            }
        };
        client_done.store(true, std::sync::atomic::Ordering::Relaxed);
        report
    };

    let server = async {
        let mut null = NullOut;
        let mut i = 0u64;
        while !client_done.load(std::sync::atomic::Ordering::Relaxed) {
            let mut frame = Frame::from_system_bytes(
                access_unit((i % 8) as u8),
                FrameTiming {
                    pts_ns: i * FRAME_PERIOD_NS + PAST_TICK_NS,
                    ..FrameTiming::default()
                },
                i,
            );
            frame.meta.attach(g2g_core::meta::WallClockMeta {
                unix_nanos: FIRST_FRAME_UNIX_NS + (i * FRAME_PERIOD_NS) as i64,
            });
            sink.process(PipelinePacket::DataFrame(frame), &mut null)
                .await
                .expect("stream frame");
            i += 1;
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    };

    let ((ntp, rtp_ts), ()) = tokio::join!(client, server);
    let pts_zero_unix_ns = FIRST_FRAME_UNIX_NS - PAST_TICK_NS as i64;
    let rtp_instant_unix_ns =
        pts_zero_unix_ns + g2g_plugins::rtpklv::pts_ns_from_rtp(rtp_ts) as i64;
    assert_eq!(
        Some(ntp),
        g2g_core::ntp_from_unix_nanos(rtp_instant_unix_ns),
        "the sender report's NTP time is the instant of RTP timestamp {rtp_ts}"
    );
}

#[tokio::test]
async fn sender_reports_flow_and_a_silent_player_is_reaped() {
    // Timeline (generous margins for CI): the player keepalives via RTCP RRs
    // until KEEPALIVE_MS, well past the session timeout, proving RRs count as
    // activity; then it goes silent with the control connection still open, so
    // the reap that follows can only come from the timeout.
    const TIMEOUT_MS: u64 = 300;
    const KEEPALIVE_MS: u64 = 700;
    const END_MS: u64 = 1800;

    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind rtsp");
    let rtsp_addr = listener.local_addr().unwrap();
    let mut sink = RtspServerSink::from_listener(listener)
        .unwrap()
        .with_rtp(96, 0x1234_5678)
        .with_rtcp_sr_interval(std::time::Duration::from_millis(50))
        .with_session_timeout(std::time::Duration::from_millis(TIMEOUT_MS));
    sink.configure_pipeline(&h264_caps()).expect("configure");

    let (rtp, rtcp_sock) = bind_client_pair().await;
    let client_rtp_port = rtp.local_addr().unwrap().port();

    let client = async move {
        let session = play_over_udp(rtsp_addr, client_rtp_port).await;
        // 300 ms rounds up to a whole-second advertisement.
        assert!(
            session.setup_response.contains(";timeout=1"),
            "SETUP advertises the session timeout: {}",
            session.setup_response
        );
        let ctrl = session.control;
        let started = std::time::Instant::now();

        // Keepalive phase: receive RTP + RTCP, send an RR every 100 ms.
        let server_rtcp = session.server_rtcp;
        let mut sr_seen = false;
        let mut last_rtp_at_ms = 0u64;
        let mut pkt = [0u8; 2048];
        let mut ctl = [0u8; 2048];
        while started.elapsed().as_millis() < KEEPALIVE_MS as u128 {
            let rr = rtcp::build_receiver_report(0x0BAD_CAFE, &[]);
            rtcp_sock.send_to(&rr, server_rtcp).await.unwrap();
            let window = tokio::time::sleep(std::time::Duration::from_millis(100));
            tokio::pin!(window);
            loop {
                tokio::select! {
                    _ = &mut window => break,
                    r = rtp.recv(&mut pkt) => {
                        r.expect("recv rtp");
                        last_rtp_at_ms = started.elapsed().as_millis() as u64;
                    }
                    r = rtcp_sock.recv(&mut ctl) => {
                        let n = r.expect("recv rtcp");
                        for p in rtcp::parse_compound(&ctl[..n]) {
                            if let RtcpPacket::SenderReport { ssrc, .. } = p {
                                assert_eq!(ssrc, 0x1234_5678, "SR carries the server SSRC");
                                sr_seen = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(sr_seen, "a sender report arrived on the client RTCP port");
        // Media still flowed well past the session timeout: only the RRs kept
        // the session alive (the control channel sent nothing after PLAY).
        assert!(
            last_rtp_at_ms > TIMEOUT_MS + 200,
            "RTP still flowing at {last_rtp_at_ms} ms, past the {TIMEOUT_MS} ms timeout"
        );

        // Silent phase: no RRs, no requests, control connection held open.
        tokio::time::sleep(std::time::Duration::from_millis(END_MS - KEEPALIVE_MS)).await;
        ctrl // keep the socket alive until the server side has asserted
    };

    let server = async move {
        let mut null = NullOut;
        let started = std::time::Instant::now();
        let mut i = 0u64;
        while started.elapsed().as_millis() < END_MS as u128 {
            let frame = Frame::from_system_bytes(
                access_unit((i % 8) as u8),
                FrameTiming {
                    pts_ns: i * 33_000_000,
                    ..FrameTiming::default()
                },
                i,
            );
            sink.process(PipelinePacket::DataFrame(frame), &mut null)
                .await
                .expect("stream frame");
            i += 1;
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        sink
    };

    let (_ctrl, sink) = tokio::join!(client, server);
    assert!(
        sink.sender_reports_sent() >= 1,
        "server sent sender reports"
    );
    assert_eq!(
        sink.client_count(),
        0,
        "the silent player was reaped by the session timeout"
    );
}

/// Drain the RTSP response header block from `buf`, reading more if needed;
/// leaves any trailing bytes (interleaved data) in `buf`.
async fn consume_response(sock: &mut tokio::net::TcpStream, buf: &mut Vec<u8>) -> String {
    let mut tmp = [0u8; 2048];
    loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).to_string();
            buf.drain(..pos + 4);
            return head;
        }
        let n = sock.read(&mut tmp).await.expect("read");
        assert!(n > 0, "server closed control connection");
        buf.extend_from_slice(&tmp[..n]);
    }
}

#[tokio::test]
async fn rtsp_player_receives_interleaved_rtp_over_control() {
    // A player that SETUPs TCP-interleaved (RFC 2326 §10.12) receives the RTP as
    // `$`-framed binary on the control connection, no UDP port. Mirrors
    // `ffmpeg -rtsp_transport tcp`.
    const N: u8 = 8;

    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind rtsp");
    let rtsp_addr = listener.local_addr().unwrap();
    let mut sink = RtspServerSink::from_listener(listener)
        .unwrap()
        .with_rtp(96, 0x1234_5678)
        .with_rtcp_sr_interval(std::time::Duration::from_millis(50));
    sink.configure_pipeline(&h264_caps()).expect("configure");

    let client = async move {
        let mut ctrl = tokio::net::TcpStream::connect(rtsp_addr)
            .await
            .expect("connect rtsp");
        let url = "rtsp://127.0.0.1/stream";
        let mut buf: Vec<u8> = Vec::new();

        ctrl.write_all(format!("OPTIONS {url} RTSP/1.0\r\nCSeq: 1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        assert!(consume_response(&mut ctrl, &mut buf)
            .await
            .contains("200 OK"));

        ctrl.write_all(
            format!("DESCRIBE {url} RTSP/1.0\r\nCSeq: 2\r\nAccept: application/sdp\r\n\r\n")
                .as_bytes(),
        )
        .await
        .unwrap();
        consume_response(&mut ctrl, &mut buf).await;

        let setup = format!(
            "SETUP {url}/streamid=0 RTSP/1.0\r\nCSeq: 3\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n"
        );
        ctrl.write_all(setup.as_bytes()).await.unwrap();
        let setup_resp = consume_response(&mut ctrl, &mut buf).await;
        assert!(
            setup_resp.contains("RTP/AVP/TCP"),
            "server negotiates interleaved: {setup_resp}"
        );
        assert!(
            setup_resp.contains("interleaved=0-1"),
            "server echoes the channels: {setup_resp}"
        );

        ctrl.write_all(
            format!("PLAY {url} RTSP/1.0\r\nCSeq: 4\r\nSession: 12345678\r\n\r\n").as_bytes(),
        )
        .await
        .unwrap();
        assert!(consume_response(&mut ctrl, &mut buf)
            .await
            .contains("200 OK"));

        // The client's RTCP (a receiver report) rides the control connection
        // `$`-framed on channel 1; the server must consume it as keepalive, not
        // trip over the binary while parsing requests.
        let rr = rtcp::build_receiver_report(0x0BAD_CAFE, &[]);
        let mut framed = vec![0x24u8, 1];
        framed.extend_from_slice(&(rr.len() as u16).to_be_bytes());
        framed.extend_from_slice(&rr);
        ctrl.write_all(&framed).await.unwrap();

        // Read `$`-framed RTP (channel 0) and RTCP (channel 1) off the control
        // connection; depayload the RTP, collect sender reports from the RTCP.
        let mut depay = RtpH264Depayloader::new();
        let mut tags = Vec::new();
        let mut sr_seen = false;
        let mut tmp = [0u8; 2048];
        while tags.len() < N as usize {
            while buf.len() < 4 {
                let n =
                    tokio::time::timeout(std::time::Duration::from_secs(5), ctrl.read(&mut tmp))
                        .await
                        .expect("interleaved data within 5s")
                        .expect("read control");
                assert!(n > 0, "server closed before N frames");
                buf.extend_from_slice(&tmp[..n]);
            }
            assert_eq!(buf[0], 0x24, "interleaved frame starts with $");
            let channel = buf[1];
            let len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
            while buf.len() < 4 + len {
                let n = ctrl.read(&mut tmp).await.expect("read control");
                assert!(n > 0, "server closed mid-frame");
                buf.extend_from_slice(&tmp[..n]);
            }
            let payload: Vec<u8> = buf[4..4 + len].to_vec();
            buf.drain(..4 + len);
            match channel {
                0 => {
                    for au in depay.depacketize(&payload) {
                        tags.push(au.data.get(5).copied().unwrap_or(0));
                    }
                }
                1 => {
                    for p in rtcp::parse_compound(&payload) {
                        if let RtcpPacket::SenderReport { ssrc, .. } = p {
                            assert_eq!(ssrc, 0x1234_5678, "SR carries the server SSRC");
                            sr_seen = true;
                        }
                    }
                }
                other => panic!("unexpected interleaved channel {other}"),
            }
        }
        assert!(sr_seen, "a sender report arrived on the RTCP channel");
        tags
    };

    let server = async move {
        let mut null = NullOut;
        for i in 0u8..(N * 6) {
            let au = access_unit(i);
            let frame = Frame::from_system_bytes(
                au,
                FrameTiming {
                    pts_ns: i as u64 * 33_000_000,
                    ..FrameTiming::default()
                },
                i as u64,
            );
            match sink
                .process(PipelinePacket::DataFrame(frame), &mut null)
                .await
            {
                Ok(()) => {}
                Err(_) if sink.frames_sent() >= N as u64 => break,
                Err(e) => panic!("stream frame: {e:?}"),
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        sink.frames_sent()
    };

    let (tags, frames_sent) = tokio::join!(client, server);
    assert!(frames_sent >= N as u64, "server streamed frames after PLAY");
    assert_consecutive(
        &tags,
        "player received every AU in order over the interleaved channel",
    );
}

#[tokio::test]
async fn rtp_timestamps_go_on_over_a_loop() {
    const FRAMES_PER_PASS: u64 = 5;
    const FRAME_PERIOD_NS: u64 = 33_000_000;
    const TICKS_PER_FRAME: u32 = 2_970;
    const RECEIVED: usize = 3 * FRAMES_PER_PASS as usize;

    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind rtsp");
    let rtsp_addr = listener.local_addr().unwrap();
    let mut sink = RtspServerSink::from_listener(listener).unwrap();
    sink.configure_pipeline(&h264_caps()).expect("configure");
    let (rtp, _rtcp) = bind_client_pair().await;
    let client_rtp_port = rtp.local_addr().unwrap().port();

    let client = async {
        let _session = play_over_udp(rtsp_addr, client_rtp_port).await;
        let mut timestamps = Vec::new();
        let mut packet = [0u8; 2048];
        while timestamps.len() < RECEIVED {
            tokio::time::timeout(std::time::Duration::from_secs(5), rtp.recv(&mut packet))
                .await
                .expect("a packet within 5 s")
                .expect("recv rtp");
            timestamps.push(u32::from_be_bytes(packet[4..8].try_into().unwrap()));
        }
        timestamps
    };
    let server = async {
        let mut null = NullOut;
        let mut i = 0;
        loop {
            let (pass, index) = (i / FRAMES_PER_PASS, i % FRAMES_PER_PASS);
            if index == 0 {
                let segment = g2g_core::Segment {
                    base: pass * FRAMES_PER_PASS * FRAME_PERIOD_NS,
                    ..g2g_core::Segment::new()
                };
                sink.process(PipelinePacket::Segment(segment), &mut null)
                    .await
                    .expect("a new segment");
            }
            let timing = FrameTiming {
                pts_ns: index * FRAME_PERIOD_NS,
                ..FrameTiming::default()
            };
            let frame = Frame::from_system_bytes(access_unit(index as u8), timing, i);
            sink.process(PipelinePacket::DataFrame(frame), &mut null)
                .await
                .expect("stream frame");
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            i += 1;
        }
    };
    let timestamps = tokio::select! {
        timestamps = client => timestamps,
        never = server => never,
    };
    let steps: Vec<u32> = timestamps
        .windows(2)
        .map(|pair| pair[1].wrapping_sub(pair[0]))
        .collect();
    assert_eq!(steps, vec![TICKS_PER_FRAME; RECEIVED - 1]);
}
