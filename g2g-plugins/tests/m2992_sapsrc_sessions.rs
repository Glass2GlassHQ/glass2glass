// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "udp-ingress")]

use std::net::{IpAddr, SocketAddr, UdpSocket as StdUdpSocket};
use std::task::{Context, Poll};
use std::time::Duration;

use g2g_core::{
    Caps, G2gError, MultiOutputSink, MultiOutputSource, PipelinePacket, PropValue, PushOutcome,
    VideoCodec,
};
use g2g_plugins::sap::{sap_packet, SapMessageKind, SAP_PORT};
use g2g_plugins::sapsrc::SapSrc;

const SESSION_ID: &str = "2992";
const OPUS_PAYLOAD_TYPE: u8 = 111;
const H264_PAYLOAD_TYPE: u8 = 96;
const PACKET_INTERVAL: Duration = Duration::from_millis(20);
const DEADLINE: Duration = Duration::from_secs(20);

// every test takes the fixed SAP port
static SAP_PORT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Clone, Debug, PartialEq)]
enum Received {
    Caps(Caps),
    Frame { sequence: u64, bytes: Vec<u8> },
    Eos,
}

struct Recorder(tokio::sync::mpsc::UnboundedSender<Received>);

impl MultiOutputSink for Recorder {
    fn begin_push_to(&mut self, _port: usize) {}

    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        assert_eq!(port, 0);
        let received = match packet.take().expect("a packet to push") {
            PipelinePacket::DataFrame(frame) => Received::Frame {
                sequence: frame.sequence,
                bytes: frame
                    .domain
                    .as_system_slice()
                    .expect("system memory")
                    .to_vec(),
            },
            PipelinePacket::CapsChanged(caps) => Received::Caps(caps),
            PipelinePacket::Eos => Received::Eos,
            other => panic!("unexpected packet {other:?}"),
        };
        let _ = self.0.send(received);
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

struct Announcer {
    socket: StdUdpSocket,
    group: SocketAddr,
    origin: IpAddr,
}

impl Announcer {
    fn send(&self, kind: SapMessageKind, sdp: &str) {
        let packet = sap_packet(kind, self.origin, 1, sdp);
        self.socket
            .send_to(&packet, self.group)
            .expect("send a SAP message");
    }
}

fn session_sdp(version: u32, connection: &str, media: &str) -> String {
    format!(
        "v=0\r\no=- {SESSION_ID} {version} {connection}\r\ns=talk\r\nc={connection}\r\nt=0 0\r\n{media}"
    )
}

fn opus_media(port: u16) -> String {
    format!(
        "m=audio {port} RTP/AVP {OPUS_PAYLOAD_TYPE}\r\na=rtpmap:{OPUS_PAYLOAD_TYPE} opus/48000/2\r\n"
    )
}

fn h264_media(port: u16) -> String {
    format!(
        "m=video {port} RTP/AVP {H264_PAYLOAD_TYPE}\r\na=rtpmap:{H264_PAYLOAD_TYPE} H264/90000\r\n"
    )
}

fn rtp_packet(payload_type: u8, sequence: u16, payload: &[u8]) -> Vec<u8> {
    const VERSION_2: u8 = 0x80;
    const MARKER: u8 = 0x80;
    let timestamp = u32::from(sequence) * 960;
    let mut packet = vec![VERSION_2, MARKER | payload_type];
    packet.extend_from_slice(&sequence.to_be_bytes());
    packet.extend_from_slice(&timestamp.to_be_bytes());
    packet.extend_from_slice(&0x2992_u32.to_be_bytes());
    packet.extend_from_slice(payload);
    packet
}

fn free_udp_port(address: IpAddr) -> u16 {
    let socket = StdUdpSocket::bind((address, 0)).expect("bind a probe socket");
    socket.local_addr().unwrap().port()
}

// sends one payload over and over until `count` frames carrying it arrive, and returns their
// sequence numbers with the caps received before them
async fn stream_until_received(
    received: &mut tokio::sync::mpsc::UnboundedReceiver<Received>,
    socket: &StdUdpSocket,
    destination: SocketAddr,
    (payload_type, payload): (u8, &[u8]),
    count: usize,
) -> (Vec<u64>, Vec<Caps>) {
    let mut sequences = Vec::new();
    let mut caps_changes = Vec::new();
    let mut sent = 0;
    let mut ticker = tokio::time::interval(PACKET_INTERVAL);
    while sequences.len() < count {
        tokio::select! {
            _ = ticker.tick() => {
                let _ = socket.send_to(&rtp_packet(payload_type, sent, payload), destination);
                sent += 1;
            }
            item = received.recv() => match item.expect("sapsrc runs") {
                Received::Frame { sequence, bytes } if bytes.ends_with(payload) => {
                    sequences.push(sequence);
                }
                Received::Frame { .. } => {}
                Received::Caps(caps) => caps_changes.push(caps),
                Received::Eos => panic!("the session ended early"),
            },
        }
    }
    (sequences, caps_changes)
}

fn session_source() -> SapSrc {
    let mut source = SapSrc::new(1);
    source
        .set_property("session-id", PropValue::Str(SESSION_ID.into()))
        .unwrap();
    source
}

async fn announce_until_resolved(source: &mut SapSrc, announcer: &Announcer, sdp: &str) {
    let announce = async {
        loop {
            announcer.send(SapMessageKind::Announcement, sdp);
            tokio::time::sleep(PACKET_INTERVAL).await;
        }
    };
    tokio::select! {
        resolved = source.resolve_output_caps() => resolved.expect("the session resolves"),
        () = announce => unreachable!(),
        () = tokio::time::sleep(DEADLINE) => panic!("no announcement arrived"),
    }
}

// the session moves to another port and codec, and its deletion ends the pads
async fn receives_a_changed_session(
    mut source: SapSrc,
    announcer: Announcer,
    media_socket: StdUdpSocket,
    media_address: IpAddr,
    connection: &str,
) {
    const FRAMES: usize = 3;
    const OPUS_PACKET: &[u8] = &[0xfc, 1, 2, 3];
    const IDR_NAL: &[u8] = &[0x65, 0x88, 0x84, 0x21];
    let opus_port = free_udp_port(media_socket.local_addr().unwrap().ip());
    let video_port = free_udp_port(media_socket.local_addr().unwrap().ip());
    let opus_session = session_sdp(1, connection, &opus_media(opus_port));
    let video_session = session_sdp(2, connection, &h264_media(video_port));

    announce_until_resolved(&mut source, &announcer, &opus_session).await;
    let (sender, mut received) = tokio::sync::mpsc::unbounded_channel();
    let mut recorder = Recorder(sender);
    let drive = async {
        let (opus_sequences, _) = stream_until_received(
            &mut received,
            &media_socket,
            SocketAddr::new(media_address, opus_port),
            (OPUS_PAYLOAD_TYPE, OPUS_PACKET),
            FRAMES,
        )
        .await;
        announcer.send(SapMessageKind::Announcement, &opus_session);
        announcer.send(SapMessageKind::Announcement, &video_session);
        let (video_sequences, caps_changes) = stream_until_received(
            &mut received,
            &media_socket,
            SocketAddr::new(media_address, video_port),
            (H264_PAYLOAD_TYPE, IDR_NAL),
            FRAMES,
        )
        .await;
        announcer.send(SapMessageKind::Deletion, &video_session);
        (opus_sequences, video_sequences, caps_changes)
    };
    let (run, (opus_sequences, video_sequences, caps_changes)) =
        tokio::time::timeout(DEADLINE, async {
            tokio::join!(source.run(&mut recorder), drive)
        })
        .await
        .expect("the deletion ends the session");

    let frames = run.expect("sapsrc runs");
    let mut last = None;
    while let Ok(item) = received.try_recv() {
        last = Some(item);
    }
    assert_eq!(last, Some(Received::Eos));
    assert_eq!(opus_sequences, [0, 1, 2]);
    assert!(video_sequences[0] >= FRAMES as u64, "numbering continues");
    assert!(video_sequences
        .windows(2)
        .all(|pair| pair[1] == pair[0] + 1));
    assert!(frames > *video_sequences.last().unwrap());
    assert_eq!(caps_changes.len(), 1, "{caps_changes:?}");
    assert!(matches!(
        caps_changes[0],
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            ..
        }
    ));
}

#[tokio::test]
async fn a_changed_announcement_rebuilds_the_pads() {
    let _port = SAP_PORT_LOCK.lock().await;
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();
    let announcer = Announcer {
        socket: StdUdpSocket::bind((loopback, 0)).unwrap(),
        group: SocketAddr::new(loopback, SAP_PORT),
        origin: loopback,
    };
    let media_socket = StdUdpSocket::bind((loopback, 0)).unwrap();
    receives_a_changed_session(
        session_source(),
        announcer,
        media_socket,
        loopback,
        "IN IP4 127.0.0.1",
    )
    .await;
}

// both the announcement and the media go to an IPv6 group
#[tokio::test]
async fn an_ipv6_group_announces_an_ipv6_session() {
    const PROBE_PORT: u16 = 9;
    let _port = SAP_PORT_LOCK.lock().await;
    let any: IpAddr = "::".parse().unwrap();
    let site_local_group: IpAddr = "ff05::2:7ffe".parse().unwrap();
    let media_group: IpAddr = "ff05::2992".parse().unwrap();
    let multicast_socket = StdUdpSocket::bind((any, 0)).ok().filter(|socket| {
        socket
            .send_to(b"probe", (site_local_group, PROBE_PORT))
            .is_ok()
    });
    let Some(media_socket) = multicast_socket else {
        eprintln!("skipping the IPv6 SAP session without an IPv6 multicast route");
        return;
    };
    let announcer = Announcer {
        socket: StdUdpSocket::bind((any, 0)).unwrap(),
        group: SocketAddr::new(site_local_group, SAP_PORT),
        origin: "2001:db8::1".parse().unwrap(),
    };
    receives_a_changed_session(
        session_source(),
        announcer,
        media_socket,
        media_group,
        "IN IP6 ff05::2992",
    )
    .await;
}

#[tokio::test]
async fn a_session_ends_an_hour_after_its_last_announcement() {
    const JUST_UNDER_AN_HOUR: Duration = Duration::from_secs(59 * 60);
    let _port = SAP_PORT_LOCK.lock().await;
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();
    let announcer = Announcer {
        socket: StdUdpSocket::bind((loopback, 0)).unwrap(),
        group: SocketAddr::new(loopback, SAP_PORT),
        origin: loopback,
    };
    let sdp = session_sdp(1, "IN IP4 127.0.0.1", &opus_media(free_udp_port(loopback)));
    let mut source = session_source();
    announce_until_resolved(&mut source, &announcer, &sdp).await;
    let (sender, _received) = tokio::sync::mpsc::unbounded_channel();
    let mut recorder = Recorder(sender);

    tokio::time::pause();
    let started = tokio::time::Instant::now();
    let reannounce = async {
        tokio::time::sleep(JUST_UNDER_AN_HOUR).await;
        announcer.send(SapMessageKind::Announcement, &sdp);
    };
    let (run, ()) = tokio::join!(source.run(&mut recorder), reannounce);
    assert_eq!(run.expect("sapsrc runs"), 0, "no media was sent");
    assert!(
        started.elapsed() > JUST_UNDER_AN_HOUR * 2,
        "the second announcement keeps the session for another hour, it ended after {:?}",
        started.elapsed()
    );
}
