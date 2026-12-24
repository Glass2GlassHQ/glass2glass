// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared helpers for crate-internal tests: collect packets from an
//! `AsyncElement` without each module reinventing a sink.

use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, FrameTiming, G2gError, OutputSink, PipelinePacket, PushOutcome,
};

#[cfg(feature = "webrtc")]
pub(crate) fn looped_frames() -> Vec<PipelinePacket> {
    loop_of(|pts_ns| {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(alloc::vec![1u8], timing, 0))
    })
}

// two frames, then the same two again behind the `Segment` of a loop
#[cfg(any(feature = "webrtc", feature = "st2110"))]
pub(crate) fn loop_of(frame_at: impl Fn(u64) -> PipelinePacket) -> Vec<PipelinePacket> {
    let segment = g2g_core::Segment {
        base: 40_000_000,
        ..g2g_core::Segment::new()
    };
    Vec::from([
        frame_at(0),
        frame_at(20_000_000),
        PipelinePacket::Segment(segment),
        frame_at(0),
        frame_at(20_000_000),
    ])
}

#[cfg(any(feature = "webrtc", feature = "st2110"))]
pub(crate) const LOOPED_RUNNING_TIMES_NS: [u64; 4] = [0, 20_000_000, 40_000_000, 60_000_000];

#[cfg(feature = "st2110")]
pub(crate) fn received_rtp_sequences(socket: &std::net::UdpSocket) -> Vec<u16> {
    const SEQUENCE_END: usize = 4;
    let mut sequences = Vec::new();
    let mut datagram = [0u8; 9000];
    while let Ok(length) = socket.recv(&mut datagram) {
        assert!(
            length >= SEQUENCE_END,
            "a datagram shorter than an RTP header"
        );
        sequences.push(u16::from_be_bytes([datagram[2], datagram[3]]));
    }
    sequences
}

#[cfg(feature = "st2110")]
pub(crate) fn rtp_receiver() -> std::net::UdpSocket {
    const QUIET_PERIOD: core::time::Duration = core::time::Duration::from_millis(300);
    let socket = std::net::UdpSocket::bind("127.0.0.1:0").expect("bind a loopback receiver");
    socket
        .set_read_timeout(Some(QUIET_PERIOD))
        .expect("read timeout");
    socket
}

// the packets of a `loop_of` frames are timed by its running times
#[cfg(feature = "st2110")]
pub(crate) fn assert_looped_rtp_times(socket: &std::net::UdpSocket, clock_rate: u32) {
    let mut timestamps = Vec::new();
    let mut datagram = [0u8; 9000];
    while let Ok(length) = socket.recv(&mut datagram) {
        assert!(length >= 8, "a datagram shorter than an RTP timestamp");
        let timestamp = [datagram[4], datagram[5], datagram[6], datagram[7]];
        timestamps.push(u32::from_be_bytes(timestamp));
    }
    timestamps.dedup();
    let ticks: Vec<u32> = timestamps
        .iter()
        .map(|timestamp| timestamp.wrapping_sub(timestamps[0]))
        .collect();
    let expected =
        LOOPED_RUNNING_TIMES_NS.map(|ns| g2g_core::time::ns_to_ticks(ns, clock_rate) as u32);
    assert_eq!(ticks, expected);
}

#[cfg(any(feature = "st2110", feature = "udp-egress"))]
pub(crate) fn assert_consecutive(sequences: &[u16]) {
    assert!(sequences.len() >= 2, "packets arrived: {sequences:?}");
    for pair in sequences.windows(2) {
        assert_eq!(pair[1], pair[0].wrapping_add(1), "sequences {sequences:?}");
    }
}

#[derive(Default)]
pub(crate) struct CollectSink {
    pub packets: Vec<PipelinePacket>,
}

impl OutputSink for CollectSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.packets
            .push(packet_slot.take().expect("poll_push without a packet"));
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

pub(crate) fn frame(bytes: Vec<u8>) -> Frame {
    frame_with_bytes(0, bytes)
}

pub(crate) fn frame_with_bytes(sequence: u64, bytes: Vec<u8>) -> Frame {
    Frame::from_system_bytes(bytes, FrameTiming::default(), sequence)
}

pub(crate) fn data_bytes(packets: &[PipelinePacket]) -> Vec<u8> {
    packets
        .iter()
        .filter_map(|p| match p {
            PipelinePacket::DataFrame(f) => {
                Some(f.domain.require_system_slice("test").unwrap().to_vec())
            }
            _ => None,
        })
        .flatten()
        .collect()
}

pub(crate) fn first_caps(packets: &[PipelinePacket]) -> Option<Caps> {
    packets.iter().find_map(|p| match p {
        PipelinePacket::CapsChanged(c) => Some(c.clone()),
        _ => None,
    })
}

/// Configure `element`, push each buffer then EOS, return collected packets.
pub(crate) fn run<E: AsyncElement>(element: &mut E, caps: &Caps, buffers: &[&[u8]]) -> CollectSink {
    let packets = buffers
        .iter()
        .map(|buf| PipelinePacket::DataFrame(frame(buf.to_vec())));
    run_packets(element, caps, packets)
}

pub(crate) fn run_packets<E: AsyncElement>(
    element: &mut E,
    caps: &Caps,
    packets: impl IntoIterator<Item = PipelinePacket>,
) -> CollectSink {
    element.configure_pipeline(caps).unwrap();
    let mut sink = CollectSink::default();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for packet in packets.into_iter().chain([PipelinePacket::Eos]) {
        runtime
            .block_on(element.process(packet, &mut sink))
            .unwrap();
    }
    sink
}

#[cfg(any(
    all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg"
    ),
    all(target_os = "windows", feature = "mf-decode"),
    all(target_os = "linux", feature = "openh264"),
))]
pub(crate) fn h264_caps(alignment: g2g_core::BitstreamAlignment) -> Caps {
    Caps::CompressedVideo {
        codec: g2g_core::VideoCodec::H264,
        width: g2g_core::Dim::Any,
        height: g2g_core::Dim::Any,
        framerate: g2g_core::Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment,
    }
}

#[cfg(any(
    all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg"
    ),
    all(target_os = "windows", feature = "mf-decode"),
    all(target_os = "linux", feature = "openh264"),
))]
pub(crate) fn decode_h264<E: AsyncElement>(decoder: &mut E, annexb: &[u8]) -> Vec<PipelinePacket> {
    let parsed = run(
        &mut crate::h264parse::H264Parse::reframing(),
        &h264_caps(g2g_core::BitstreamAlignment::Unspecified),
        &[annexb],
    );
    let access_units = parsed
        .packets
        .into_iter()
        .filter(|packet| !matches!(packet, PipelinePacket::Eos));
    run_packets(
        decoder,
        &h264_caps(g2g_core::BitstreamAlignment::AccessUnit),
        access_units,
    )
    .packets
}

/// Mux then parse: the samples that come out must equal `samples`, and the
/// parser must announce `audio`.
pub(crate) fn roundtrip<M, P>(
    mut mux: M,
    mut parse: P,
    audio: Caps,
    container: Caps,
    samples: &[u8],
) where
    M: AsyncElement,
    P: AsyncElement,
{
    let written = run(&mut mux, &audio, &[samples]);
    let file = data_bytes(&written.packets);
    let parsed = run(&mut parse, &container, &[&file]);
    assert_eq!(first_caps(&parsed.packets), Some(audio));
    assert_eq!(data_bytes(&parsed.packets), samples);
}

pub(crate) const AV2_STREAM: &[u8] = include_bytes!("../tests/fixtures/av2_66x70.obu");
#[cfg(feature = "std")]
pub(crate) const AV2_FRAME_NS: u64 = 33_333_333;

pub(crate) struct Av2Packet {
    pub(crate) last_picture: u64,
    // the display position of each unit's picture
    pub(crate) pictures: Vec<u64>,
    pub(crate) bytes: &'static [u8],
}

// AV2_STREAM cut the way SVT-AV2 and libavm do, with the units up to the next shown picture in one packet
pub(crate) fn av2_packets() -> Vec<Av2Packet> {
    const TEMPORAL_DELIMITER: [u8; 2] = [1, 2 << 2];
    let starts: Vec<usize> = (0..AV2_STREAM.len())
        .filter(|&at| AV2_STREAM[at..].starts_with(&TEMPORAL_DELIMITER))
        .chain([AV2_STREAM.len()])
        .collect();
    let packets: [&[u64]; 7] = [&[0], &[8, 4, 2, 1], &[3], &[6, 5], &[7], &[10, 9], &[11]];
    let mut first_unit = 0;
    let packets = packets.map(|pictures| {
        let next_unit = first_unit + pictures.len();
        let bytes = &AV2_STREAM[starts[first_unit]..starts[next_unit]];
        first_unit = next_unit;
        Av2Packet {
            last_picture: *pictures.last().expect("a picture"),
            pictures: pictures.to_vec(),
            bytes,
        }
    });
    assert_eq!(first_unit + 1, starts.len());
    Vec::from(packets)
}

#[cfg(feature = "std")]
pub(crate) fn av2_unit_frames() -> Vec<Frame> {
    let mut demuxer = crate::av2obu::PacketDemuxer::default();
    av2_packets()
        .iter()
        .flat_map(|packet| demuxer.demux(packet.bytes, packet.last_picture * AV2_FRAME_NS, 0))
        .map(|unit| {
            let timing = FrameTiming {
                pts_ns: unit.pts_ns,
                dts_ns: unit.dts_ns,
                ..FrameTiming::default()
            };
            Frame::from_system_bytes(unit.data, timing, 0)
        })
        .collect()
}

pub(crate) const STREAMINFO_TYPE: u8 = 0;
pub(crate) const PADDING_TYPE: u8 = 1;

pub(crate) fn flac_block(kind: u8, last: bool, body: &[u8]) -> Vec<u8> {
    use crate::flactag::FLAC_LAST_BLOCK;
    let mut out = Vec::from([if last { FLAC_LAST_BLOCK | kind } else { kind }]);
    out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(body);
    out
}

/// STREAMINFO coding 44100 Hz stereo: a 20-bit rate at byte 10, then
/// channels-1 in the 3 bits behind it.
pub(crate) fn flac_streaminfo() -> Vec<u8> {
    /// STREAMINFO's body is a fixed 34 bytes.
    const STREAMINFO_LEN: usize = 34;
    const SAMPLE_RATE: u32 = 44_100;
    const CHANNELS: u8 = 2;
    let mut body = alloc::vec![0u8; STREAMINFO_LEN];
    body[10] = (SAMPLE_RATE >> 12) as u8;
    body[11] = ((SAMPLE_RATE >> 4) & 0xFF) as u8;
    body[12] = (((SAMPLE_RATE & 0x0F) as u8) << 4) | ((CHANNELS - 1) << 1);
    body
}

// gst-launch-1.0 videotestsrc num-buffers=6 ! video/x-raw,width=64,height=64,framerate=30/1 !
// x264enc key-int-max=3 ! mp4mux fragment-duration=100 streamable=true: two fragments, each with a tfdt
#[cfg(feature = "std")]
const TWO_FRAGMENTS: &[u8] = include_bytes!("../tests/fixtures/h264_two_fragments.mp4");

// the two-fragment fixture as written, and with each tfdt box renamed to `free`, which keeps every offset
// gst-launch-1.0's stdout, which carries the tags `-t` prints
#[cfg(feature = "std")]
pub(crate) fn gst_launch(args: &[&str]) -> alloc::string::String {
    let output = std::process::Command::new("gst-launch-1.0")
        .args(args)
        .output()
        .expect("gst-launch-1.0 runs");
    assert!(output.status.success(), "gst-launch-1.0 {args:?}");
    alloc::string::String::from_utf8_lossy(&output.stdout).into_owned()
}

#[cfg(feature = "std")]
pub(crate) fn two_fragments_with_and_without_tfdt() -> (Vec<u8>, Vec<u8>) {
    let with_tfdt = TWO_FRAGMENTS.to_vec();
    let mut without_tfdt = with_tfdt.clone();
    let tfdt_types: Vec<usize> = with_tfdt
        .windows(4)
        .enumerate()
        .filter(|(_, window)| *window == b"tfdt")
        .map(|(at, _)| at)
        .collect();
    assert_eq!(tfdt_types.len(), 2, "one tfdt per fragment");
    for at in tfdt_types {
        without_tfdt[at..at + 4].copy_from_slice(b"free");
    }
    (with_tfdt, without_tfdt)
}

#[cfg(feature = "std")]
pub(crate) fn data_pts_ns(packets: &[PipelinePacket]) -> Vec<u64> {
    packets
        .iter()
        .filter_map(|p| match p {
            PipelinePacket::DataFrame(f) => Some(f.timing.pts_ns),
            _ => None,
        })
        .collect()
}

// a clock that reads whatever the test last stored
#[cfg(any(
    all(
        target_os = "linux",
        any(
            feature = "alsa-sink",
            feature = "alsa-src",
            feature = "pulse-sink",
            feature = "pulse-src",
            feature = "pipewire"
        )
    ),
    all(
        target_os = "windows",
        any(feature = "wasapi-sink", feature = "wasapi-src")
    ),
    all(target_os = "macos", feature = "coreaudio"),
    all(target_os = "android", feature = "aaudio")
))]
#[derive(Debug, Default, Clone)]
pub(crate) struct ManualClock(pub alloc::sync::Arc<core::sync::atomic::AtomicU64>);

#[cfg(any(
    all(
        target_os = "linux",
        any(
            feature = "alsa-sink",
            feature = "alsa-src",
            feature = "pulse-sink",
            feature = "pulse-src",
            feature = "pipewire"
        )
    ),
    all(
        target_os = "windows",
        any(feature = "wasapi-sink", feature = "wasapi-src")
    ),
    all(target_os = "macos", feature = "coreaudio"),
    all(target_os = "android", feature = "aaudio")
))]
impl ManualClock {
    pub(crate) fn set(&self, now_ns: u64) {
        self.0.store(now_ns, core::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(any(
    all(
        target_os = "linux",
        any(
            feature = "alsa-sink",
            feature = "alsa-src",
            feature = "pulse-sink",
            feature = "pulse-src",
            feature = "pipewire"
        )
    ),
    all(
        target_os = "windows",
        any(feature = "wasapi-sink", feature = "wasapi-src")
    ),
    all(target_os = "macos", feature = "coreaudio"),
    all(target_os = "android", feature = "aaudio")
))]
impl g2g_core::PipelineClock for ManualClock {
    fn now_ns(&self) -> u64 {
        self.0.load(core::sync::atomic::Ordering::Relaxed)
    }
}

pub(crate) struct PortCollectSink {
    pub ports: Vec<Vec<PipelinePacket>>,
}

impl PortCollectSink {
    pub(crate) fn new(ports: usize) -> Self {
        Self {
            ports: (0..ports).map(|_| Vec::new()).collect(),
        }
    }
}

impl g2g_core::MultiOutputSink for PortCollectSink {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.ports[port].push(packet_slot.take().expect("poll_push_to without a packet"));
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.ports.len()
    }
}
