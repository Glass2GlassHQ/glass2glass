// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "udp-ingress")]

use std::io::ErrorKind;
use std::net::UdpSocket;
use std::process::Command;
use std::time::Duration;

use g2g_core::rtp::RtpHeader;
use g2g_core::runtime::{parse_launch, run_graph, GraphNode, SourceLoop};
use g2g_core::{Graph, PipelineClock, PropValue};
use g2g_plugins::appsink::{register_appsink_pull, AppSink};
use g2g_plugins::registry::default_registry;
use g2g_plugins::rtpdepay::RtpEncoding;
use g2g_plugins::udpsrc::UdpSrc;
use g2g_plugins::ulpfec::build_fec_packet;

const RED_PT: u8 = 116;
const OPUS_PT: u8 = 111;
const FEC_PT: u8 = 117;
const OPUS_FRAME_TICKS: u32 = 960;
const FRAME_NS: u64 = 20_000_000;
const TIMEOUT: Duration = Duration::from_secs(5);

struct ZeroClock;

impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn rtp(sequence: u16, timestamp: u32, payload_type: u8, payload: &[u8]) -> Vec<u8> {
    let header = RtpHeader {
        payload_type,
        marker: false,
        sequence,
        timestamp,
        ssrc: 42,
    };
    let mut packet = header.to_bytes().to_vec();
    packet.extend_from_slice(payload);
    packet
}

async fn receive(packets: &[Vec<u8>], frames: u64, channel: &str) -> Vec<(u64, Vec<u8>)> {
    let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = receiver.local_addr().unwrap();
    let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
    for packet in packets {
        sender.send_to(packet, address).unwrap();
    }

    let source = UdpSrc::from_socket(receiver)
        .unwrap()
        .with_encoding(RtpEncoding::Opus)
        .with_red(RED_PT)
        .with_fec(FEC_PT)
        .with_rtcp(0, false)
        .with_frame_limit(frames);
    assert_eq!(
        source.get_property("red-payload-type"),
        Some(PropValue::Uint(u64::from(RED_PT)))
    );
    let pull = register_appsink_pull(channel);
    let mut graph = Graph::new();
    let src = graph.add_source(GraphNode::source(source));
    let sink = graph.add_sink(GraphNode::element(AppSink::new().with_channel(channel)));
    graph.link(src, sink).unwrap();
    let collect = async {
        let mut frames = Vec::new();
        while let Some(frame) = pull.pull().await {
            frames.push((
                frame.timing.pts_ns,
                frame.domain.as_system_slice().unwrap().to_vec(),
            ));
        }
        frames
    };
    let (stats, mut captured) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(run_graph(graph, &ZeroClock, 4), collect)
    })
    .await
    .expect("received all Opus frames");
    assert_eq!(stats.unwrap().frames_consumed, frames);
    // UdpSrc places the first RTP timestamp at its arrival on the pipeline clock.
    let origin = captured[0].0;
    for (pts, _) in &mut captured {
        *pts -= origin;
    }
    captured
}

#[test]
fn launch_accepts_a_dynamic_red_payload_type() {
    let registry = default_registry();
    parse_launch(
        &registry,
        "udpsrc encoding-name=OPUS red-payload-type=116 ! fakesink",
    )
    .unwrap();
    assert!(parse_launch(
        &registry,
        "udpsrc encoding-name=OPUS red-payload-type=72 ! fakesink"
    )
    .is_err());
}

#[tokio::test]
async fn udp_red_repairs_two_losses_across_the_rtp_wraps() {
    let first = rtp(
        u16::MAX - 1,
        u32::MAX - OPUS_FRAME_TICKS + 1,
        OPUS_PT,
        &[10],
    );
    // Each four-byte header gives F/PT, the 14-bit timestamp offset, and the 10-bit block length.
    // The blocks arrive newest first, with a different encoding in between.
    let repair = rtp(
        1,
        2 * OPUS_FRAME_TICKS,
        RED_PT,
        &[
            0xef, 0x0f, 0, 1, // Opus, -960 ticks
            0xe0, 0x1e, 0, 1, // different encoding, -1920 ticks
            0xef, 0x1e, 0, 1, // Opus, -1920 ticks
            OPUS_PT, 12, 99, 11, 13,
        ],
    );
    let late = rtp(u16::MAX, 0, OPUS_PT, &[99]);
    let malformed = rtp(
        2,
        3 * OPUS_FRAME_TICKS,
        RED_PT,
        &[0xef, 0x0f, 0, 5, OPUS_PT, 99],
    );
    let last = rtp(2, 3 * OPUS_FRAME_TICKS, RED_PT, &[OPUS_PT, 14]);
    let frames = receive(&[first, repair, late, malformed, last], 5, "m2635_repair").await;
    assert_eq!(
        frames,
        (0..5)
            .map(|i| (i * FRAME_NS, vec![10 + i as u8]))
            .collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn udp_red_skips_a_block_between_sequence_slots() {
    let first = rtp(5, 0, OPUS_PT, &[10]);
    // Sequence 6 would be at 960 ticks. This block lands at 920.
    let next = rtp(
        7,
        2 * OPUS_FRAME_TICKS,
        RED_PT,
        &[0xef, 0x0f, 0xa0, 1, OPUS_PT, 99, 12],
    );
    let frames = receive(&[first, next], 2, "m2635_off_grid").await;
    assert_eq!(frames, [(0, vec![10]), (2 * FRAME_NS, vec![12])]);
}

#[tokio::test]
async fn udp_red_wrapped_ulpfec_recovers_a_loss_without_reaching_the_output() {
    let media: Vec<Vec<u8>> = (0..2)
        .map(|i| rtp(i, u32::from(i) * OPUS_FRAME_TICKS, OPUS_PT, &[10 + i as u8]))
        .collect();
    let refs: Vec<&[u8]> = media.iter().map(Vec::as_slice).collect();
    let fec = build_fec_packet(&refs, FEC_PT, 42, 2).unwrap();
    let mut wrapped_payload = vec![FEC_PT];
    wrapped_payload.extend_from_slice(&fec[12..]);
    let wrapped_fec = rtp(2, OPUS_FRAME_TICKS, RED_PT, &wrapped_payload);
    let last = rtp(3, 3 * OPUS_FRAME_TICKS, OPUS_PT, &[13]);
    let frames = receive(
        &[media[0].clone(), wrapped_fec, last],
        3,
        "m2641_wrapped_fec",
    )
    .await;
    assert_eq!(
        frames,
        [
            (0, vec![10]),
            (FRAME_NS, vec![11]),
            (3 * FRAME_NS, vec![13])
        ]
    );
}

#[tokio::test]
#[ignore = "requires gst-launch-1.0 with opusenc, rtpopuspay and rtpredenc"]
async fn gstreamer_red_recovers_a_dropped_opus_packet() {
    let capture = UdpSocket::bind("127.0.0.1:0").unwrap();
    capture.set_nonblocking(true).unwrap();
    let port = capture.local_addr().unwrap().port();
    let output = Command::new("gst-launch-1.0")
        .args([
            "-q",
            "audiotestsrc",
            "wave=sine",
            "samplesperbuffer=960",
            "num-buffers=6",
            "!",
            "audio/x-raw,rate=48000,channels=1",
            "!",
            "opusenc",
            "!",
            "rtpopuspay",
            "pt=111",
            "!",
            "rtpredenc",
            "pt=116",
            "distance=1",
            "!",
            "udpsink",
            "host=127.0.0.1",
            &format!("port={port}"),
            "sync=false",
            "async=false",
        ])
        .output()
        .expect("GStreamer sender");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let mut packets = Vec::new();
    let mut buf = [0; 2048];
    loop {
        match capture.recv(&mut buf) {
            Ok(len) => {
                assert_eq!(
                    RtpHeader::parse(&buf[..len]).unwrap().header.payload_type,
                    RED_PT
                );
                packets.push(buf[..len].to_vec());
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => break,
            Err(error) => panic!("receiving from GStreamer: {error}"),
        }
    }
    assert!(
        packets.len() >= 5,
        "GStreamer sent {} packets",
        packets.len()
    );
    let count = packets.len() as u64;
    let intact = receive(&packets, count, "m2635_gst_intact").await;
    packets.remove(3);
    let repaired = receive(&packets, count, "m2635_gst_repaired").await;
    assert_eq!(repaired, intact);
}
