// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M2729: the standalone RTP depayloaders behind `udpsrc caps=application/x-rtp,...`,
//! fed by g2g's own `rtph264pay` and by FFmpeg's RTP muxer.

#![cfg(all(feature = "udp-ingress", feature = "udp-egress"))]

use std::net::UdpSocket as StdUdpSocket;
use std::time::Duration;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_source_transform_sink, LatencyProfile, SourceLoop};
use g2g_core::{AsyncElement, Caps, PipelineClock, PropValue, RtpPayloadFormat, VideoCodec};
use g2g_plugins::registry::default_registry;
use g2g_plugins::rtpdepayloader::RtpDepayloaderElement;
use g2g_plugins::rtppay::RtpH264Packetizer;
use g2g_plugins::rtppayloader::PayloadedCodec;
use g2g_plugins::udpsink::UdpSink;
use g2g_plugins::udpsrc::UdpSrc;

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/payloaded_udp_sink.rs"]
mod payloaded_udp_sink;

use payloaded_udp_sink::collect_sink::CollectSink;
use payloaded_udp_sink::PayloadedUdpSink;

const H264_RTP_CAPS: &str =
    "application/x-rtp,media=video,encoding-name=H264,clock-rate=90000,payload=96";
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/av_h264_aac44100.ts"
);
const FFMPEG_FRAMES: u64 = 10;
// small enough that FFmpeg fragments every frame into FU-A packets
const FFMPEG_PACKET_BYTES: usize = 300;
const DEADLINE: Duration = Duration::from_secs(20);
// rtph264pay's default mtu, header included
const DEFAULT_MTU: usize = 1400;
const RTP_HEADER_LEN: usize = 12;
const RTP_MARKER_BIT: u8 = 0x80;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn h264_rtp_source(frame_limit: u64) -> (UdpSrc, u16) {
    let socket = StdUdpSocket::bind("127.0.0.1:0").expect("bind a receiver");
    let mut source = UdpSrc::from_socket(socket)
        .expect("adopt the socket")
        .with_frame_limit(frame_limit);
    source
        .set_property("caps", PropValue::Str(H264_RTP_CAPS.into()))
        .expect("udpsrc takes RTP caps");
    let port = source.local_port().expect("the bound port");
    (source, port)
}

async fn depayload(source: &mut UdpSrc, output: &mut CollectSink) {
    let mut depayloader = RtpDepayloaderElement::new(RtpPayloadFormat::H264);
    tokio::time::timeout(
        DEADLINE,
        run_source_transform_sink(
            source,
            &mut depayloader,
            output,
            &ZeroClock,
            LatencyProfile::Live.link_capacity(),
        ),
    )
    .await
    .expect("the receiver finishes")
    .expect("the receive pipeline runs");
}

fn access_units(output: &CollectSink) -> Vec<&Frame> {
    output
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

fn annexb(nals: &[&[u8]]) -> Vec<u8> {
    nals.iter()
        .flat_map(|nal| [&[0, 0, 0, 1][..], nal].concat())
        .collect()
}

#[tokio::test]
async fn rtph264pay_and_rtph264depay_round_trip_access_units() {
    let sent = [
        annexb(&[
            &[0x67, 0x42, 0x00, 0x1e, 0x95, 0xa8],
            &[0x68, 0xce, 0x38, 0x80],
            &[[0x65].as_slice(), &[0x11; 3000]].concat(),
        ]),
        annexb(&[&[[0x41].as_slice(), &[0x22; 500]].concat()]),
        annexb(&[&[[0x41].as_slice(), &[0x33; 40]].concat()]),
    ];
    // udpsrc counts datagrams, so the limit is the packets rtph264pay cuts these into
    let mut reference =
        RtpH264Packetizer::new(96, 0).with_max_payload(DEFAULT_MTU - RTP_HEADER_LEN);
    let packet_count: usize = sent
        .iter()
        .map(|access_unit| reference.packetize(access_unit, 0).len())
        .sum();
    let (mut source, port) = h264_rtp_source(packet_count as u64);
    let mut sender = PayloadedUdpSink::new(
        PayloadedCodec::H264,
        &Caps::any_compressed_video(VideoCodec::H264),
        UdpSink::new(format!("127.0.0.1:{port}").parse().unwrap()),
    );
    let mut output = CollectSink::default();
    let send = async {
        for (index, access_unit) in sent.iter().enumerate() {
            let timing = FrameTiming {
                pts_ns: index as u64 * 40_000_000,
                ..FrameTiming::default()
            };
            sender
                .process(PipelinePacket::DataFrame(Frame::from_system_bytes(
                    access_unit.clone(),
                    timing,
                    index as u64,
                )))
                .await
                .expect("send");
        }
    };
    tokio::join!(depayload(&mut source, &mut output), send);

    let received = access_units(&output);
    let bytes: Vec<&[u8]> = received
        .iter()
        .map(|frame| frame.domain.as_system_slice().unwrap())
        .collect();
    assert_eq!(bytes, sent.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let pts: Vec<u64> = received.iter().map(|frame| frame.timing.pts_ns).collect();
    assert_eq!(
        pts,
        [0, 40_000_000, 80_000_000],
        "PTS from the 90 kHz RTP clock"
    );
    assert!(received[0].timing.keyframe && !received[1].timing.keyframe);
}

#[tokio::test]
async fn ffmpeg_h264_rtp_reassembles_through_rtph264depay() {
    if !ffmpeg_tool::have_ffmpeg() {
        eprintln!("skipping RTP interop without ffmpeg");
        return;
    }
    let receiver = StdUdpSocket::bind("127.0.0.1:0").expect("bind a receiver");
    let port = receiver.local_addr().unwrap().port();
    let url = format!("rtp://127.0.0.1:{port}?pkt_size={FFMPEG_PACKET_BYTES}");
    let output = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i", FIXTURE])
        .args(["-map", "0:v:0", "-c", "copy", "-frames:v"])
        .arg(FFMPEG_FRAMES.to_string())
        .args(["-payload_type", "96", "-f", "rtp", &url])
        .output()
        .expect("FFmpeg RTP sender starts");
    assert!(
        output.status.success(),
        "FFmpeg RTP sender: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // FFmpeg has exited, so every datagram it sent waits in the socket buffer
    receiver.set_nonblocking(true).unwrap();
    let mut datagram = [0u8; FFMPEG_PACKET_BYTES * 2];
    let mut depayloader = RtpDepayloaderElement::new(RtpPayloadFormat::H264);
    depayloader.configure_pipeline(&Caps::ANY_RTP).unwrap();
    let mut depayloaded = CollectSink::default();
    let mut frames_sent = 0;
    while let Ok(length) = receiver.recv(&mut datagram) {
        // RFC 6184 sets the marker bit on the last packet of each access unit
        frames_sent += usize::from(datagram[1] & RTP_MARKER_BIT != 0);
        let frame =
            Frame::from_system_bytes(datagram[..length].to_vec(), FrameTiming::default(), 0);
        depayloader
            .process(PipelinePacket::DataFrame(frame), &mut depayloaded)
            .await
            .expect("depayload");
    }

    let received = access_units(&depayloaded);
    assert!(frames_sent > 1, "FFmpeg sent several frames");
    assert_eq!(
        received.len(),
        frames_sent,
        "one access unit per frame FFmpeg sent"
    );
    assert!(
        received[0].timing.keyframe,
        "the fixture opens on a keyframe"
    );
    let reference = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i", FIXTURE])
        .args(["-map", "0:v:0", "-c", "copy", "-frames:v"])
        .arg(FFMPEG_FRAMES.to_string())
        .args(["-f", "h264", "-"])
        .output()
        .expect("FFmpeg Annex-B copy starts");
    assert!(reference.status.success(), "FFmpeg Annex-B copy");
    let depayloaded_stream: Vec<u8> = received
        .iter()
        .flat_map(|frame| frame.domain.as_system_slice().unwrap().to_vec())
        .collect();
    assert_eq!(
        annexb::nal_payloads(&depayloaded_stream),
        annexb::nal_payloads(&reference.stdout),
        "the depayloaded NAL units match FFmpeg's own copy of the frames"
    );
}

#[test]
fn depayloader_launch_lines_build() {
    let registry = default_registry();
    for line in [
        format!("udpsrc port=0 caps=\"{H264_RTP_CAPS}\" ! rtph264depay ! fakesink"),
        "udpsrc port=0 caps=\"application/x-rtp,encoding-name=OPUS,clock-rate=48000\" \
         ! rtpopusdepay2 ! fakesink"
            .into(),
    ] {
        assert!(
            parse_launch(&registry, &line).is_ok(),
            "`{line}` builds a graph"
        );
    }
}
