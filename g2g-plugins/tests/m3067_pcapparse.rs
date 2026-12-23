// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::Frame;
use g2g_core::{AsyncElement, Caps, FrameTiming, G2gError, PipelinePacket, PropValue};
use g2g_plugins::pcapparse::PcapParse;

const ETHERNET: u32 = 1;
const RAW_IP: u32 = 101;
const LINUX_COOKED: u32 = 113;
const UDP: u8 = 17;
const TCP: u8 = 6;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn parser(properties: &[(&str, PropValue)]) -> PcapParse {
    let mut parser = PcapParse::new();
    for (name, value) in properties {
        parser.set_property(name, value.clone()).unwrap();
    }
    parser
}

// the capture in pieces short enough that headers straddle them
async fn parse(mut parser: PcapParse, capture: &[u8]) -> Result<Vec<PipelinePacket>, G2gError> {
    const PIECE_LEN: usize = 37;
    let mut out = CollectSink::default();
    for piece in capture.chunks(PIECE_LEN) {
        let frame = Frame::from_system_bytes(piece.to_vec(), FrameTiming::default(), 0);
        parser
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await?;
    }
    parser.process(PipelinePacket::Eos, &mut out).await?;
    Ok(out.packets)
}

fn payloads(packets: &[PipelinePacket]) -> Vec<(u64, Vec<u8>)> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some((
                frame.timing.pts_ns,
                frame.domain.as_system_slice().unwrap().to_vec(),
            )),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn tcpdumps_captures_give_the_payloads_gst_takes_out_of_them() {
    // `tcpdump -tt`'s times of the first two packets and the last one
    for (name, times) in [
        (
            "rtp_h264_ethernet_ns.pcap",
            [
                1_797_998_526_468_238_430,
                1_797_998_526_468_294_234,
                1_797_998_526_468_801_849,
            ],
        ),
        (
            "rtp_h264_cooked2.pcap",
            [
                1_797_998_528_513_581_000,
                1_797_998_528_513_637_000,
                1_797_998_528_514_019_000,
            ],
        ),
    ] {
        let packets = parse(parser(&[]), &fixture(name)).await.unwrap();
        assert!(
            matches!(&packets[0], PipelinePacket::Segment(segment) if segment.start == times[0])
        );
        let payloads = payloads(&packets);
        let bytes: Vec<u8> = payloads
            .iter()
            .flat_map(|(_, bytes)| bytes)
            .copied()
            .collect();
        assert!(bytes == fixture("rtp_h264.payloads"), "{name}");
        let last = payloads.len() - 1;
        assert_eq!([payloads[0].0, payloads[1].0, payloads[last].0], times);
    }
}

fn ipv4(protocol: u8, addresses: [[u8; 4]; 2], fragment: u16, segment: &[u8]) -> Vec<u8> {
    let total_len = 20 + segment.len() as u16;
    let mut packet = vec![0x45, 0];
    packet.extend(total_len.to_be_bytes());
    packet.extend([0, 0]);
    packet.extend(fragment.to_be_bytes());
    packet.extend([64, protocol, 0, 0]);
    packet.extend(addresses.concat());
    packet.extend(segment);
    packet
}

fn udp(ports: [u16; 2], payload: &[u8]) -> Vec<u8> {
    let len = 8 + payload.len() as u16;
    let mut segment: Vec<u8> = ports.iter().flat_map(|port| port.to_be_bytes()).collect();
    segment.extend(len.to_be_bytes());
    segment.extend([0, 0]);
    segment.extend(payload);
    segment
}

// with four bytes of options behind the fixed header
fn tcp(ports: [u16; 2], payload: &[u8]) -> Vec<u8> {
    let mut segment: Vec<u8> = ports.iter().flat_map(|port| port.to_be_bytes()).collect();
    segment.extend([0; 8]);
    segment.extend([6 << 4, 0x18, 0, 0, 0, 0, 0, 0]);
    segment.extend([1; 4]);
    segment.extend(payload);
    segment
}

fn ethernet(ether_type: &[u8], packet: &[u8]) -> Vec<u8> {
    const SHORTEST_FRAME_LEN: usize = 60;
    let mut frame = vec![0; 12];
    frame.extend(ether_type);
    frame.extend(packet);
    frame.resize(frame.len().max(SHORTEST_FRAME_LEN), 0xEE);
    frame
}

// a big-endian file with microsecond times, one record per second
fn capture(link_type: u32, records: &[Vec<u8>]) -> Vec<u8> {
    let mut file = vec![0xA1, 0xB2, 0xC3, 0xD4, 0, 2, 0, 4];
    file.extend([0; 12]);
    file.extend(link_type.to_be_bytes());
    for (second, record) in records.iter().enumerate() {
        let len = record.len() as u32;
        for field in [second as u32 + 1, 5, len, len] {
            file.extend(field.to_be_bytes());
        }
        file.extend(record);
    }
    file
}

const A: [u8; 4] = [10, 0, 0, 1];
const B: [u8; 4] = [10, 0, 0, 2];

#[tokio::test]
async fn each_link_type_and_protocol_gives_its_payload_without_the_padding() {
    const IPV4: [u8; 2] = [0x08, 0x00];
    const IPV6: [u8; 2] = [0x86, 0xDD];
    let datagram = ipv4(UDP, [A, B], 0, &udp([1, 2], b"udp"));
    let segment = ipv4(TCP, [A, B], 0, &tcp([1, 2], b"tcp"));
    let vlan = [&[0x81, 0x00, 0, 7], IPV4.as_slice()].concat();
    let ethernet_records = [
        ethernet(&IPV4, &datagram),
        ethernet(&vlan, &segment),
        ethernet(&IPV6, &datagram),
        ethernet(&IPV4, &ipv4(TCP, [A, B], 0, &tcp([1, 2], b""))),
        ethernet(&IPV4, &ipv4(UDP, [A, B], 0x2000, &udp([1, 2], b"fragment"))),
        ethernet(&IPV4, &ipv4(1, [A, B], 0, b"\x08\0\0\0ping")),
    ];
    let cooked = [vec![0; 14], IPV4.to_vec(), datagram.clone()].concat();
    let expected = |payloads: &[&[u8]]| -> Vec<(u64, Vec<u8>)> {
        (1..)
            .zip(payloads)
            .map(|(second, payload)| (second * 1_000_000_000 + 5_000, payload.to_vec()))
            .collect()
    };
    for (link_type, records, payload) in [
        (
            ETHERNET,
            ethernet_records.as_slice(),
            &[b"udp".as_slice(), b"tcp"][..],
        ),
        (LINUX_COOKED, &[cooked], &[b"udp"]),
        (RAW_IP, &[segment], &[b"tcp"]),
    ] {
        let packets = parse(parser(&[]), &capture(link_type, records)).await;
        assert_eq!(payloads(&packets.unwrap()), expected(payload));
    }
}

#[tokio::test]
async fn filters_and_ts_offset_apply_together() {
    const OFFSET_NS: i64 = 500;
    let records: Vec<Vec<u8>> = [
        ([A, B], [1, 9], b"wrong port"),
        ([A, B], [1, 2], b"first kept"),
        ([B, A], [1, 2], b"wrong host"),
        ([A, B], [1, 2], b"other kept"),
    ]
    .into_iter()
    .map(|(addresses, ports, payload)| ipv4(UDP, addresses, 0, &udp(ports, payload)))
    .collect();
    let parser = parser(&[
        ("src-ip", PropValue::Str("10.0.0.1".into())),
        ("dst-ip", PropValue::Str("10.0.0.2".into())),
        ("src-port", PropValue::Int(1)),
        ("dst-port", PropValue::Int(2)),
        ("ts-offset", PropValue::Int(OFFSET_NS)),
    ]);
    let packets = parse(parser, &capture(RAW_IP, &records)).await.unwrap();
    assert_eq!(
        payloads(&packets),
        [
            (500, b"first kept".to_vec()),
            (2_000_000_500, b"other kept".to_vec())
        ]
    );
}

#[tokio::test]
async fn a_file_it_cannot_read_fails() {
    const BLUETOOTH: u32 = 187;
    let mut endless_record = capture(RAW_IP, &[]);
    endless_record.extend([0, 0, 0, 1, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 1]);
    for file in [
        b"RIFF....WAVEfmt .........................".to_vec(),
        capture(BLUETOOTH, &[]),
        endless_record,
        vec![0xA1, 0xB2],
    ] {
        assert!(parse(parser(&[]), &file).await.is_err());
    }
}

#[test]
fn the_caps_property_types_the_payloads() {
    let raw = Caps::ByteStream {
        encoding: g2g_core::ByteStreamEncoding::Raw,
    };
    assert_eq!(parser(&[]).intercept_caps(&raw), Ok(Caps::ANY_RTP));
    let mpeg_ts = parser(&[("caps", PropValue::Str("video/mpegts".into()))]);
    assert_eq!(
        mpeg_ts.intercept_caps(&raw),
        Ok(Caps::ByteStream {
            encoding: g2g_core::ByteStreamEncoding::MpegTs,
        })
    );
}
