// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "udp-ingress")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::Frame;
use g2g_core::runtime::parse_launch;
use g2g_core::{AsyncElement, Caps, FrameTiming, PipelinePacket, RtpPayloadFormat};
use g2g_plugins::pcapparse::PcapParse;
use g2g_plugins::registry::default_registry;
use g2g_plugins::rtpdepayloader::RtpDepayloaderElement;
use g2g_plugins::rtppay::RtpH264Packetizer;

const CAPTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/rtp_h264_ethernet_ns.pcap"
);
const PAYLOAD_TYPE: u8 = 96;
const SSRC: u32 = 7;
const MAX_PAYLOAD: usize = 100;
const CAPTURE_START_NS: u64 = 1_797_998_526_468_238_430;
const FRAME_NS: u64 = 40_000_000;
const FRAME_TICKS: u32 = 3600;
const RTP_MARKER_BIT: u8 = 0x80;

fn depayloader() -> RtpDepayloaderElement {
    let mut element = RtpDepayloaderElement::new(RtpPayloadFormat::H264);
    element.configure_pipeline(&Caps::ANY_RTP).unwrap();
    element
}

// a slice long enough to go out as several FU-A packets
fn access_unit(index: u8) -> Vec<u8> {
    [&[0, 0, 0, 1, 0x41][..], &[index; 3 * MAX_PAYLOAD]].concat()
}

// the packets of each frame, every one stamped with the capture time of its frame
fn sent_frames(ssrc: u32, first_timestamp: u32, count: u8) -> Vec<Vec<(u64, Vec<u8>)>> {
    let mut packetizer = RtpH264Packetizer::new(PAYLOAD_TYPE, ssrc).with_max_payload(MAX_PAYLOAD);
    (0..count)
        .map(|index| {
            let timestamp = first_timestamp + u32::from(index) * FRAME_TICKS;
            let capture_ns = CAPTURE_START_NS + u64::from(index) * FRAME_NS;
            packetizer
                .packetize(&access_unit(index), timestamp)
                .into_iter()
                .map(|packet| (capture_ns, packet))
                .collect()
        })
        .collect()
}

async fn depayload(packets: impl IntoIterator<Item = (u64, Vec<u8>)>) -> Vec<(u64, Vec<u8>)> {
    let mut element = depayloader();
    let mut out = CollectSink::default();
    for (capture_ns, packet) in packets {
        let timing = FrameTiming {
            pts_ns: capture_ns,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(packet, timing, 0);
        element
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    units(&out)
}

fn units(out: &CollectSink) -> Vec<(u64, Vec<u8>)> {
    out.packets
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

fn expected_units(indices: impl IntoIterator<Item = u8>) -> Vec<(u64, Vec<u8>)> {
    indices
        .into_iter()
        .map(|index| {
            let pts_ns = CAPTURE_START_NS + u64::from(index) * FRAME_NS;
            (pts_ns, access_unit(index))
        })
        .collect()
}

#[tokio::test]
async fn a_capture_plays_inside_the_segment_pcapparse_opens() {
    let capture = std::fs::read(CAPTURE).unwrap();
    let mut payloads = CollectSink::default();
    let frame = Frame::from_system_bytes(capture, FrameTiming::default(), 0);
    PcapParse::new()
        .process(PipelinePacket::DataFrame(frame), &mut payloads)
        .await
        .unwrap();
    let mut element = depayloader();
    let mut out = CollectSink::default();
    for packet in payloads.packets {
        element.process(packet, &mut out).await.unwrap();
    }
    let segment = out
        .packets
        .iter()
        .find_map(|packet| match packet {
            PipelinePacket::Segment(segment) => Some(*segment),
            _ => None,
        })
        .unwrap();
    let running_times_ns: Vec<Option<u64>> = units(&out)
        .iter()
        .map(|(pts_ns, _)| segment.to_running_time(*pts_ns))
        .collect();
    // gst sent the fixture's 12 frames with one RTP timestamp
    assert_eq!(running_times_ns, [Some(0); 12]);
}

#[tokio::test]
async fn repeated_and_late_packets_are_skipped() {
    let frames = sent_frames(SSRC, 0, 4);
    let mut duplicated = frames.clone();
    let repeated = duplicated[1][1].clone();
    duplicated[1].insert(2, repeated);
    assert_eq!(
        depayload(duplicated.concat()).await,
        expected_units(0..4),
        "a repeated packet costs nothing"
    );

    let mut packets = frames.concat();
    let last_of_second = frames[0].len() + frames[1].len() - 1;
    packets.swap(last_of_second, last_of_second + 1);
    assert_eq!(
        depayload(packets).await,
        expected_units([0, 2, 3]),
        "only the frame whose packet came late is lost"
    );
}

#[tokio::test]
async fn the_end_of_the_stream_closes_an_unmarked_frame() {
    let mut packets = sent_frames(SSRC, 0, 3).concat();
    for (_, packet) in &mut packets {
        packet[1] &= !RTP_MARKER_BIT;
    }
    assert_eq!(depayload(packets.clone()).await, expected_units(0..3));

    packets.pop();
    assert_eq!(
        depayload(packets).await,
        expected_units(0..2),
        "a frame whose last fragment is missing is not sent"
    );
}

#[tokio::test]
async fn a_second_sender_starts_its_own_timestamps() {
    let first = sent_frames(SSRC, 0, 2);
    let second = sent_frames(SSRC + 1, 3_000_000_000, 4).split_off(2);
    let packets = [first, second].concat().concat();
    assert_eq!(depayload(packets).await, expected_units(0..4));
}

#[test]
fn a_capture_reads_without_any_pcapparse_property() {
    let line = format!("filesrc location={CAPTURE} ! pcapparse ! rtph264depay ! fakesink");
    let parsed = parse_launch(&default_registry(), &line);
    assert!(parsed.is_ok(), "{:?}", parsed.err());
}
