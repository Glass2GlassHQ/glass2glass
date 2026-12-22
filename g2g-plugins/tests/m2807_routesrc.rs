// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::CaptureSink;

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, PropValue};
use g2g_plugins::fmp4demux::Fmp4Demux;
use g2g_plugins::routesrc::RouteSrc;

// tools/route-fixture.sh: GPAC's routeout sending a 4 s, 25 fps clip in one-second segments
const GPAC_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/route_gpac.pcap"
);
const SEGMENTS: usize = 4;
const FRAMES: usize = 100;
// the S-TSID in the fixture names this port
const GPAC_ROUTE_PORT: u16 = 6000;
const RECEIVE_DEADLINE: Duration = Duration::from_secs(10);

const PCAP_MAGIC: u32 = 0xA1B2_C3D4;
const PCAP_HEADER_LEN: usize = 24;
const PCAP_RECORD_HEADER_LEN: usize = 16;
// GPAC's netcap writes DLT_NULL frames: a 4-byte address family, then the IPv4 packet
const DLT_NULL: u32 = 0;
const DLT_NULL_HEADER_LEN: usize = 4;
const UDP_HEADER_LEN: usize = 8;

fn udp_payloads(pcap: &[u8]) -> Vec<&[u8]> {
    let word = |at: usize, big_endian: bool| {
        let bytes: [u8; 4] = pcap[at..at + 4].try_into().unwrap();
        if big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        }
    };
    let big_endian = word(0, true) == PCAP_MAGIC;
    assert!(big_endian || word(0, false) == PCAP_MAGIC, "a pcap file");
    assert_eq!(word(20, big_endian), DLT_NULL);
    let mut payloads = Vec::new();
    let mut at = PCAP_HEADER_LEN;
    while at < pcap.len() {
        let captured = word(at + 8, big_endian) as usize;
        let frame = &pcap[at + PCAP_RECORD_HEADER_LEN..at + PCAP_RECORD_HEADER_LEN + captured];
        let ip = &frame[DLT_NULL_HEADER_LEN..];
        let ip_header_len = usize::from(ip[0] & 0x0F) * 4;
        payloads.push(&ip[ip_header_len + UDP_HEADER_LEN..]);
        at += PCAP_RECORD_HEADER_LEN + captured;
    }
    payloads
}

fn isobmff() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::IsoBmff,
    }
}

#[tokio::test]
async fn routesrc_streams_the_segments_gpac_routeout_sent() {
    let mut source = RouteSrc::default();
    for (name, value) in [
        ("address", PropValue::Str("127.0.0.1".into())),
        ("port", PropValue::Uint(u64::from(GPAC_ROUTE_PORT))),
        ("num-buffers", PropValue::Int(1 + SEGMENTS as i64)),
    ] {
        source.set_property(name, value).unwrap();
    }
    source.configure_pipeline(&isobmff()).unwrap();
    let pcap = std::fs::read(GPAC_FIXTURE).unwrap();
    let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
    for payload in udp_payloads(&pcap) {
        sender
            .send_to(payload, ("127.0.0.1", GPAC_ROUTE_PORT))
            .unwrap();
    }

    let mut received = CaptureSink::default();
    tokio::time::timeout(RECEIVE_DEADLINE, source.run(&mut received))
        .await
        .expect("every segment arrives")
        .unwrap();
    assert_eq!(received.frames.len(), 1 + SEGMENTS);
    assert_eq!(
        &received.frames[0].0[4..8],
        b"ftyp",
        "the init segment comes first"
    );

    let stream: Vec<u8> = received
        .frames
        .iter()
        .flat_map(|(bytes, _)| bytes.clone())
        .collect();
    let mut demux = Fmp4Demux::new();
    demux.configure_pipeline(&isobmff()).unwrap();
    let mut samples = CaptureSink::default();
    let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(frame), &mut samples)
        .await
        .unwrap();
    assert_eq!(samples.frames.len(), FRAMES);
}
