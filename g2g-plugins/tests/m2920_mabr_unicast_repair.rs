// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/route_fixture.rs"]
mod route_fixture;
use route_fixture::udp_datagrams;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, Caps, G2gError, OutputSink, PropValue, PushOutcome};
use g2g_plugins::routesrc::RouteSrc;

// tools/route-fixture.sh: 2 s of GPAC's routeout with http://127.0.0.1:18080/cdn as the repair server
const SEGMENTS_FIXTURE: &str = "mabr_gpac_repair.pcap";
// each fragment is a file of its own
const LOW_LATENCY_FIXTURE: &str = "mabr_gpac_repair_low_latency.pcap";
const FIXTURE_SERVER: &[u8] = b"127.0.0.1:18080";
const CONFIGURATION_GROUP: &str = "239.255.1.1";
const CONFIGURATION_PORT: u16 = 6000;
const MEDIA_PORT: u16 = 6001;
const VIDEO_TSI: u16 = 10;
const FILE_TABLE_TOI: u16 = 0;
const SYMBOL_LEN: usize = 1416;
const RECEIVE_DEADLINE: Duration = Duration::from_secs(10);

fn fixture(name: &str) -> Vec<u8> {
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    std::fs::read(format!("{fixtures}/{name}")).unwrap()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Symbol {
    toi: u16,
    number: u16,
}

// the symbol of an RFC 6726 packet with a 16-bit TSI and TOI, and its payload, for a packet of the video
fn video_packet(destination: SocketAddr, datagram: &[u8]) -> Option<(Symbol, &[u8])> {
    let half_word = |at: usize| u16::from_be_bytes([datagram[at], datagram[at + 1]]);
    let header_len = usize::from(datagram[2]) * 4;
    let symbol = Symbol {
        toi: half_word(10),
        number: half_word(header_len + 2),
    };
    (destination.port() == MEDIA_PORT && half_word(8) == VIDEO_TSI)
        .then_some((symbol, &datagram[header_len + 4..]))
}

// the segments the HTTP server has, by file name
type Segments = BTreeMap<String, Vec<u8>>;

fn video_segments(pcap: &[u8]) -> Segments {
    let mut segments = Segments::new();
    let mut name = String::new();
    for (destination, datagram) in udp_datagrams(pcap) {
        let Some((symbol, payload)) = video_packet(destination, datagram) else {
            continue;
        };
        if symbol.toi != FILE_TABLE_TOI {
            segments.entry(name.clone()).or_default().extend(payload);
            continue;
        }
        let table = std::str::from_utf8(payload).unwrap();
        let (_, location) = table.split_once("Content-Location=\"").unwrap();
        let path = location.split(['"', '?', '#']).next().unwrap();
        name = path.rsplit('/').next().unwrap().into();
    }
    segments
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RangeRequest {
    path: String,
    range: String,
}

type Requests = Arc<Mutex<Vec<RangeRequest>>>;

fn serve_ranges(segments: Segments) -> (SocketAddr, Requests) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let requests = Requests::default();
    let recorded = requests.clone();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                request.push(byte[0]);
            }
            let request = String::from_utf8(request).unwrap().to_ascii_lowercase();
            let path = request.split_whitespace().nth(1).unwrap().to_string();
            let range = request
                .lines()
                .find_map(|line| line.strip_prefix("range: bytes="))
                .unwrap()
                .to_string();
            let (first, last) = range.split_once('-').unwrap();
            let (first, last): (usize, usize) = (first.parse().unwrap(), last.parse().unwrap());
            let body = &segments[path.strip_prefix("/cdn/").unwrap()][first..=last];
            let head = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            recorded.lock().unwrap().push(RangeRequest { path, range });
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
        }
    });
    (address, requests)
}

#[derive(Debug, Default)]
struct ReceivedFiles(Vec<Vec<u8>>);

impl OutputSink for ReceivedFiles {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0
                .push(frame.domain.as_system_slice().unwrap().to_vec());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn replaced(datagram: &[u8], server: SocketAddr) -> Vec<u8> {
    let address = server.to_string();
    // the same length, so the FDT's Content-Length still holds
    assert_eq!(address.len(), FIXTURE_SERVER.len());
    let mut datagram = datagram.to_vec();
    let mut at = 0;
    while let Some(found) = datagram[at..]
        .windows(FIXTURE_SERVER.len())
        .position(|window| window == FIXTURE_SERVER)
    {
        at += found;
        datagram[at..at + FIXTURE_SERVER.len()].copy_from_slice(address.as_bytes());
    }
    datagram
}

// the tests bind the same multicast ports
static PORTS_IN_USE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// the init segment and the media segments, the session having lost one video packet
async fn play_with_a_lost_packet(
    pcap: &[u8],
    lost: Symbol,
    allowed_hosts: &str,
    server: SocketAddr,
    files: i64,
) -> Vec<Vec<u8>> {
    let _ports = PORTS_IN_USE.lock().await;
    let mut source = RouteSrc::default();
    for (name, value) in [
        ("protocol", PropValue::Str("dvb-mabr".into())),
        ("address", PropValue::Str(CONFIGURATION_GROUP.into())),
        ("port", PropValue::Uint(u64::from(CONFIGURATION_PORT))),
        ("num-buffers", PropValue::Int(files)),
        ("unicast-repair-hosts", PropValue::Str(allowed_hosts.into())),
    ] {
        source.set_property(name, value).unwrap();
    }
    source
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .unwrap();
    let sender = UdpSocket::bind("0.0.0.0:0").unwrap();
    // nothing leaves this host
    sender.set_multicast_ttl_v4(0).unwrap();
    let session = async {
        // the media group is joined once the configuration has arrived
        for port in [CONFIGURATION_PORT, MEDIA_PORT] {
            for (destination, datagram) in udp_datagrams(pcap) {
                let is_lost =
                    video_packet(destination, datagram).is_some_and(|(symbol, _)| symbol == lost);
                if destination.port() == port && !is_lost {
                    let datagram = replaced(datagram, server);
                    sender.send_to(&datagram, destination).unwrap();
                    tokio::task::yield_now().await;
                }
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        core::future::pending::<()>().await;
    };
    let mut received = ReceivedFiles::default();
    tokio::select! {
        played = tokio::time::timeout(RECEIVE_DEADLINE, source.run(&mut received)) => {
            played.expect("the segments arrive").unwrap();
        }
        () = session => unreachable!(),
    }
    received.0
}

// the byte range asked for, of a session that plays as if nothing was lost
async fn repaired_range(fixture_name: &str, lost: Symbol) -> String {
    let pcap = fixture(fixture_name);
    let segments = video_segments(&pcap);
    let (server, requests) = serve_ranges(segments.clone());
    let hosts = server.to_string();
    let files = 1 + segments.len() as i64;
    let received = play_with_a_lost_packet(&pcap, lost, &hosts, server, files).await;
    assert!(received[1..].iter().eq(segments.values()));
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 1, "{requests:?}");
    let first_segment = segments.keys().next().unwrap();
    assert_eq!(requests[0].path, format!("/cdn/{first_segment}"));
    requests[0].range.clone()
}

#[tokio::test]
async fn lost_bytes_are_fetched_and_the_segments_stay_in_order() {
    let lost = Symbol { toi: 1, number: 1 };
    let range = format!("{SYMBOL_LEN}-{}", 2 * SYMBOL_LEN - 1);
    assert_eq!(repaired_range(SEGMENTS_FIXTURE, lost).await, range);
}

#[tokio::test]
async fn a_lost_chunk_is_fetched_from_its_segment() {
    // small_dash1.m4s#3078, 133 bytes in one packet
    let lost = Symbol { toi: 5, number: 0 };
    assert_eq!(repaired_range(LOW_LATENCY_FIXTURE, lost).await, "3078-3210");
}

#[tokio::test]
async fn a_server_that_is_not_allowed_is_never_asked() {
    let pcap = fixture(SEGMENTS_FIXTURE);
    let segments = video_segments(&pcap);
    let (server, requests) = serve_ranges(segments.clone());
    let lost = Symbol { toi: 1, number: 1 };
    // the right host, without its port
    let received = play_with_a_lost_packet(&pcap, lost, "127.0.0.1", server, 2).await;
    assert_eq!(Some(&received[1]), segments.values().last());
    assert!(requests.lock().unwrap().is_empty());
}
