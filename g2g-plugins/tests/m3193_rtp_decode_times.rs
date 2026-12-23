// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "udp-ingress", feature = "dash"))]

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::time::ns_to_ticks;
use g2g_core::{AsyncElement, Caps, RtpPayloadFormat, VideoCodec};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::rtpdepayloader::RtpDepayloaderElement;
use g2g_plugins::rtppay::{RtpH264Packetizer, RtpH265Packetizer};
use g2g_plugins::typefind::elementary_video_caps;
use g2g_plugins::udpsrc::UdpSrc;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};
#[path = "common/fragmented_mp4.rs"]
mod fragmented_mp4;
use fragmented_mp4::fragment_samples;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{frame, h264_caps, FRAME_25FPS_NS};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{concat, mux};
mod ts_video_pts_common;
use ts_video_pts_common::{h264_stream, PictureKind};

const PAYLOAD_TYPE: u8 = 96;
const SSRC: u32 = 7;
const RTP_CLOCK_HZ: u32 = 90_000;
const DEADLINE: Duration = Duration::from_secs(20);

type Unit = (Vec<u8>, FrameTiming);

fn units(packets: Vec<PipelinePacket>) -> Vec<Unit> {
    packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some((
                frame.domain.as_system_slice().unwrap().to_vec(),
                frame.timing,
            )),
            _ => None,
        })
        .collect()
}

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path).unwrap()
}

// the access units of a raw stream with the presentation time its picture order gives each
async fn parsed(mut parser: impl AsyncElement, codec: VideoCodec, stream: &[u8]) -> Vec<Unit> {
    let mut sink = CollectSink::default();
    parser
        .configure_pipeline(&elementary_video_caps(codec))
        .unwrap();
    feed_in_chunks(&mut parser, stream, &mut sink).await;
    units(sink.packets)
}

async fn h264_with_b_frames() -> Vec<Unit> {
    let stream = fixture("h264_64x48_bframes.h264");
    parsed(H264Parse::reframing(), VideoCodec::H264, &stream).await
}

async fn h265_with_b_frames() -> Vec<Unit> {
    let stream = fixture("h265_320x180.hevc");
    parsed(H265Parse::reframing(), VideoCodec::H265, &stream).await
}

// the packets of each unit
fn rtp_packets(codec: VideoCodec, units: &[Unit]) -> Vec<Vec<Vec<u8>>> {
    let mut h264 = RtpH264Packetizer::new(PAYLOAD_TYPE, SSRC);
    let mut h265 = RtpH265Packetizer::new(PAYLOAD_TYPE, SSRC);
    units
        .iter()
        .map(|(bytes, timing)| {
            let timestamp = ns_to_ticks(timing.pts_ns, RTP_CLOCK_HZ) as u32;
            match codec {
                VideoCodec::H265 => h265.packetize(bytes, timestamp),
                _ => h264.packetize(bytes, timestamp),
            }
        })
        .collect()
}

async fn depayloaded(codec: VideoCodec, sent: &[Unit]) -> Vec<Unit> {
    let format = match codec {
        VideoCodec::H265 => RtpPayloadFormat::H265,
        _ => RtpPayloadFormat::H264,
    };
    let mut depayloader = RtpDepayloaderElement::new(format);
    depayloader.configure_pipeline(&Caps::ANY_RTP).unwrap();
    let mut received = Vec::new();
    for packets in rtp_packets(codec, sent) {
        let mut out = CollectSink::default();
        for packet in packets {
            depayloader
                .process(frame(packet, FrameTiming::default()), &mut out)
                .await
                .unwrap();
        }
        let arrived = units(out.packets);
        assert_eq!(arrived.len(), 1, "a frame leaves with its last packet");
        received.extend(arrived);
    }
    received
}

async fn received_by_udpsrc(sent: &[Unit]) -> Vec<Unit> {
    let mut source = UdpSrc::from_socket(UdpSocket::bind("127.0.0.1:0").unwrap())
        .unwrap()
        .with_frame_limit(sent.len() as u64);
    let port = source.local_port().unwrap();
    source.configure_pipeline(&h264_caps()).unwrap();
    let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
    for packet in rtp_packets(VideoCodec::H264, sent).concat() {
        sender.send_to(&packet, ("127.0.0.1", port)).unwrap();
    }
    let mut out = CollectSink::default();
    tokio::time::timeout(DEADLINE, source.run(&mut out))
        .await
        .expect("every frame arrives")
        .unwrap();
    units(out.packets)
}

fn ticks(time_ns: u64) -> i64 {
    ns_to_ticks(time_ns, RTP_CLOCK_HZ) as i64
}

fn check_decode_times(sent: &[Unit], received: &[Unit]) {
    assert_eq!(received.len(), sent.len());
    for ((_, sent), (_, received)) in sent.iter().zip(received) {
        assert!((ticks(sent.pts_ns) - ticks(received.pts_ns)).abs() <= 1);
        assert!(received.dts_ns <= received.pts_ns);
    }
    for pair in received.windows(2) {
        assert!(pair[0].1.dts_ns < pair[1].1.dts_ns, "decode times rise");
    }
}

async fn check_mp4(codec: VideoCodec, received: &[Unit]) {
    let caps = elementary_video_caps(codec);
    let file = concat(&mux(Mp4MuxN::new(1), &caps, received).await);
    let samples = fragment_samples(&file);
    assert_eq!(samples.len(), received.len());
    for (sample, (_, timing)) in samples.iter().zip(received) {
        assert!((sample.presentation - ticks(timing.pts_ns)).abs() <= 1);
    }
}

fn reorders(units: &[Unit]) -> bool {
    !units.is_sorted_by_key(|(_, timing)| timing.pts_ns)
}

#[tokio::test]
async fn b_frames_through_the_depayloaders_keep_their_times_in_mp4() {
    for (codec, sent) in [
        (VideoCodec::H264, h264_with_b_frames().await),
        (VideoCodec::H265, h265_with_b_frames().await),
    ] {
        assert!(reorders(&sent));
        let received = depayloaded(codec, &sent).await;
        check_decode_times(&sent, &received);
        check_mp4(codec, &received).await;
    }
}

#[tokio::test]
async fn b_frames_through_udpsrc_keep_their_times_in_mp4() {
    let sent = h264_with_b_frames().await;
    let received = received_by_udpsrc(&sent).await;
    check_decode_times(&sent, &received);
    check_mp4(VideoCodec::H264, &received).await;
}

// frames sent in this order, in a stream whose parameter sets declare no reorder depth
fn undeclared_depth(positions: &[u32], with_timing: bool) -> Vec<Unit> {
    let pictures: Vec<(PictureKind, u32, u32)> = positions
        .iter()
        .enumerate()
        .map(|(index, position)| match index {
            0 => (PictureKind::Idr, 0, 0),
            _ => (PictureKind::Reference, index as u32 % 16, 2 * position % 16),
        })
        .collect();
    h264_stream(&pictures, with_timing)
        .into_iter()
        .zip(positions)
        .map(|(bytes, position)| {
            let timing = FrameTiming {
                pts_ns: u64::from(*position) * FRAME_25FPS_NS,
                ..FrameTiming::default()
            };
            (bytes, timing)
        })
        .collect()
}

async fn decode_positions(sent: &[Unit]) -> Vec<u64> {
    let received = depayloaded(VideoCodec::H264, sent).await;
    check_decode_times(sent, &received);
    received
        .iter()
        .map(|(_, timing)| timing.dts_ns / FRAME_25FPS_NS)
        .collect()
}

#[tokio::test]
async fn frames_sent_in_order_decode_when_they_are_shown() {
    let positions = [0, 1, 2, 3, 4, 5];
    let timed = undeclared_depth(&positions, true);
    assert_eq!(decode_positions(&timed).await, [0, 1, 2, 3, 4, 5]);
    // without a declared frame rate the second frame could come after a missing one
    let untimed = undeclared_depth(&positions, false);
    assert_eq!(decode_positions(&untimed).await, [0, 0, 2, 3, 4, 5]);
    // the frame behind a loss waits one frame for the missing ones
    let with_loss = undeclared_depth(&[0, 1, 2, 5, 6, 7], true);
    assert_eq!(decode_positions(&with_loss).await, [0, 1, 2, 2, 6, 7]);
}

#[tokio::test]
async fn b_frames_without_a_declared_depth_get_rising_decode_times() {
    let sent = undeclared_depth(&[0, 3, 1, 2, 6, 4, 5, 9, 7, 8], true);
    assert_eq!(
        decode_positions(&sent).await,
        [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    );
    // B frames that start after frames in order
    let sent = undeclared_depth(&[0, 1, 2, 3, 6, 4, 5, 7], true);
    assert_eq!(decode_positions(&sent).await, [0, 1, 2, 3, 3, 4, 5, 7]);
    let sent = undeclared_depth(&[0, 3, 1, 2, 6, 4, 5, 9, 7, 8], false);
    decode_positions(&sent).await;
}
