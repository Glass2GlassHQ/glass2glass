// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2941: `tsparse` cuts MPEG-TS into whole packets and times them from the PCR as gst's does.
#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::sync::Arc;

use collect_sink::CollectSink;

use g2g_core::runtime::parse_launch;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, ClockSync, Frame, FrameTiming, LatencyReport,
    PipelineClock, PipelinePacket, PropError, PropValue, Segment,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::tsparse::TsParse;

const TS_PACKET_LEN: usize = 188;
// does not divide the 168 packets of the fixture
const ALIGNMENT: u32 = 5;
const ALIGNED_LEN: usize = ALIGNMENT as usize * TS_PACKET_LEN;
const NULL_PID: u16 = 0x1FFF;
const PCR_PID: u16 = 0x100;
const PCR_CYCLE: u64 = (1 << 33) * 300;
const PCR_TICKS_PER_MS: u64 = 27_000;
const NS_PER_MS: u64 = 1_000_000;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn data(bytes: Vec<u8>) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
}

fn configured(element: TsParse) -> TsParse {
    let mut element = element;
    element
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs,
        })
        .unwrap();
    element
}

struct Buffer {
    bytes: Vec<u8>,
    timing: FrameTiming,
}

fn run(element: &mut TsParse, packets: Vec<PipelinePacket>) -> Vec<Buffer> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let mut sink = CollectSink::default();
    for packet in packets {
        runtime
            .block_on(element.process(packet, &mut sink))
            .unwrap();
    }
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(Buffer {
                bytes: frame.domain.as_system_slice().unwrap().to_vec(),
                timing: frame.timing,
            }),
            _ => None,
        })
        .collect()
}

fn in_chunks(stream: &[u8], len: usize) -> Vec<PipelinePacket> {
    let mut packets: Vec<_> = stream
        .chunks(len)
        .map(|chunk| data(chunk.to_vec()))
        .collect();
    packets.push(PipelinePacket::Eos);
    packets
}

fn pid(packet: &[u8]) -> u16 {
    u16::from_be_bytes([packet[1], packet[2]]) & 0x1FFF
}

fn payload_packet(pid: u16) -> Vec<u8> {
    let mut packet = vec![0x47, (pid >> 8) as u8, pid as u8, 0x10];
    packet.resize(TS_PACKET_LEN, 0xAA);
    packet
}

fn pcr_packet(pid: u16, pcr: u64, discontinuity: bool) -> Vec<u8> {
    let (base, extension) = (pcr / 300, pcr % 300);
    let flags = 0x10 | if discontinuity { 0x80 } else { 0 };
    let mut packet = vec![0x47, (pid >> 8) as u8, pid as u8, 0x20, 183, flags];
    let field = base << 15 | 0x3F << 9 | extension;
    packet.extend_from_slice(&field.to_be_bytes()[2..]);
    packet.resize(TS_PACKET_LEN, 0xFF);
    packet
}

// each PCR followed by three payload packets, one packet per output buffer
fn paced_times(element: TsParse, pcrs: &[(u64, bool)]) -> Vec<u64> {
    let mut stream = Vec::new();
    for &(pcr, discontinuity) in pcrs {
        stream.extend(pcr_packet(PCR_PID, pcr, discontinuity));
        for _ in 0..3 {
            stream.extend(payload_packet(PCR_PID + 1));
        }
    }
    let mut element = configured(element.with_alignment(1).with_set_timestamps(true));
    let buffers = run(&mut element, in_chunks(&stream, 500));
    assert_eq!(buffers.len(), pcrs.len() * 4);
    buffers.iter().map(|buffer| buffer.timing.pts_ns).collect()
}

#[test]
fn timestamps_match_gst() {
    let listing = String::from_utf8(fixture("tsparse_gst_1_28_timestamps.txt")).unwrap();
    let mut compared = 0;
    for line in listing.lines() {
        let [file, options, buffers] = line.split('|').collect::<Vec<_>>()[..] else {
            panic!("{line}");
        };
        let expected: Vec<(usize, u64)> = buffers
            .split(' ')
            .map(|buffer| {
                let (len, pts) = buffer.split_once(':').unwrap();
                (len.parse().unwrap(), pts.parse().unwrap())
            })
            .collect();
        let mut element = configured(TsParse::new().with_set_timestamps(true));
        for option in options.split(' ') {
            let (name, value) = option.split_once('=').unwrap();
            let spec = element.properties().iter().find(|spec| spec.name == name);
            let value = spec.unwrap().parse_value(value).unwrap();
            element.set_property(name, value).unwrap();
        }
        let actual = run(&mut element, in_chunks(&fixture(file), 1000));
        // gst gives everything behind the last PCR the time of that PCR
        let last_pcr = expected.last().unwrap().1;
        for (index, &(len, pts)) in expected.iter().enumerate() {
            if pts >= last_pcr {
                break;
            }
            let buffer = &actual[index];
            assert_eq!(buffer.bytes.len(), len, "{file} {options} buffer {index}");
            let difference = buffer.timing.pts_ns.abs_diff(pts);
            assert!(
                difference <= 2,
                "{file} {options} buffer {index}: {} for {pts}",
                buffer.timing.pts_ns
            );
            compared += 1;
        }
        assert!(actual.last().unwrap().timing.pts_ns >= last_pcr);
    }
    assert!(compared > 80, "{compared} buffers compared");
}

#[test]
fn buffers_are_whole_packets_and_the_last_is_padded() {
    let stream = fixture("av_seek_h264_aac.ts");
    // the last packet is cut short, so it is no packet
    let mut damaged = b"junk".to_vec();
    damaged.extend_from_slice(&stream);
    damaged.extend_from_slice(&stream[..100]);
    let mut element = configured(TsParse::new().with_alignment(ALIGNMENT));
    let buffers = run(&mut element, in_chunks(&damaged, 333));
    assert!(buffers
        .iter()
        .all(|buffer| buffer.bytes.len() == ALIGNED_LEN));
    let written = buffers
        .iter()
        .flat_map(|buffer| buffer.bytes.clone())
        .collect::<Vec<u8>>();
    assert!(written[..stream.len()] == stream);
    let padding = &written[stream.len()..];
    assert!(!padding.is_empty());
    assert!(padding
        .chunks(TS_PACKET_LEN)
        .all(|packet| pid(packet) == NULL_PID));
}

#[test]
fn each_input_buffer_gives_its_whole_packets_with_its_own_time() {
    let stream = fixture("av_seek_h264_aac.ts");
    let mut element = configured(TsParse::new());
    let packets = stream
        .chunks(1000)
        .enumerate()
        .map(|(index, chunk)| {
            let timing = FrameTiming {
                pts_ns: index as u64,
                ..FrameTiming::default()
            };
            PipelinePacket::DataFrame(Frame::from_system_bytes(chunk.to_vec(), timing, 0))
        })
        .collect();
    let buffers = run(&mut element, packets);
    assert_eq!(buffers.len(), stream.len().div_ceil(1000));
    for (index, buffer) in buffers.iter().enumerate() {
        assert_eq!(buffer.bytes.len() % TS_PACKET_LEN, 0);
        assert_eq!(buffer.timing.pts_ns, index as u64);
    }
    let written: Vec<u8> = buffers
        .into_iter()
        .flat_map(|buffer| buffer.bytes)
        .collect();
    assert!(written == stream);
}

#[test]
fn m2ts_and_dvb_packets_keep_their_extra_bytes() {
    let stream = fixture("av_seek_h264_aac.ts");
    let packet_count = stream.len() / TS_PACKET_LEN;
    let m2ts: Vec<u8> = stream
        .chunks(TS_PACKET_LEN)
        .enumerate()
        .flat_map(|(index, packet)| [&(0x1200_0000 + index as u32).to_be_bytes(), packet].concat())
        .collect();
    let dvb: Vec<u8> = stream
        .chunks(TS_PACKET_LEN)
        .enumerate()
        .flat_map(|(index, packet)| [packet, &[index as u8; 16]].concat())
        .collect();
    for (input, stride) in [(m2ts, 192), (dvb, 204)] {
        let mut element = configured(TsParse::new().with_alignment(ALIGNMENT));
        let buffers = run(&mut element, in_chunks(&input, 777));
        let written: Vec<u8> = buffers
            .iter()
            .flat_map(|buffer| {
                assert_eq!(buffer.bytes.len(), stride * ALIGNMENT as usize);
                buffer.bytes.clone()
            })
            .collect();
        assert!(written[..input.len()] == input, "{stride}-byte packets");
        let padding = &written[input.len()..];
        assert!(!padding.is_empty());
        if stride == 192 {
            let first_timestamp = u32::from_be_bytes(padding[..4].try_into().unwrap());
            assert_eq!(first_timestamp, 0x1200_0000 + packet_count as u32);
            assert_eq!(pid(&padding[4..]), NULL_PID);
        }
    }
}

#[test]
fn a_pcr_wrap_continues_and_a_jump_follows_the_byte_rate() {
    let step = 40 * PCR_TICKS_PER_MS;
    let every_10_ms = |count: u64| (0..count).map(|n| n * 10 * NS_PER_MS).collect::<Vec<_>>();
    let steady = [0, 1, 2].map(|n| (n * step, false));
    assert_eq!(paced_times(TsParse::new(), &steady), every_10_ms(12));
    let wrapping = [0, 1, 2].map(|n| ((PCR_CYCLE - step + n * step) % PCR_CYCLE, false));
    assert_eq!(paced_times(TsParse::new(), &wrapping), every_10_ms(12));
    let far = 3600 * 1000 * PCR_TICKS_PER_MS;
    let jumping = [
        (far, false),
        (far + step, false),
        (50, false),
        (50 + step, false),
    ];
    assert_eq!(paced_times(TsParse::new(), &jumping), every_10_ms(16));
    let flagged = [
        (0, false),
        (step, false),
        (5 * step, true),
        (6 * step, false),
    ];
    assert_eq!(paced_times(TsParse::new(), &flagged), every_10_ms(16));
}

#[test]
fn pcr_pid_chooses_whose_pcrs_count() {
    const OTHER_PID: u16 = 0x200;
    let stream: Vec<u8> = (0..4u64)
        .flat_map(|index| {
            [
                pcr_packet(OTHER_PID, index * 1000 * PCR_TICKS_PER_MS, false),
                pcr_packet(PCR_PID, index * 40 * PCR_TICKS_PER_MS, false),
            ]
            .concat()
        })
        .collect();
    let times = |pcr_pid: i64| {
        let mut element = TsParse::new().with_alignment(1).with_set_timestamps(true);
        element
            .set_property("pcr-pid", PropValue::Int(pcr_pid))
            .unwrap();
        run(&mut configured(element), in_chunks(&stream, 4096))
            .iter()
            .map(|buffer| buffer.timing.pts_ns / NS_PER_MS)
            .collect::<Vec<_>>()
    };
    assert_eq!(times(-1), [0, 500, 1000, 1500, 2000, 2500, 3000, 3500]);
    assert_eq!(times(i64::from(PCR_PID)), [0, 0, 20, 40, 60, 80, 100, 120]);
    assert_eq!(
        TsParse::new().set_property("pcr-pid", PropValue::Int(0x2000)),
        Err(PropError::Value)
    );
}

#[derive(Debug)]
struct FixedClock(u64);
impl PipelineClock for FixedClock {
    fn now_ns(&self) -> u64 {
        self.0
    }
}

#[test]
fn a_live_stream_starts_at_the_time_its_first_pcr_arrives() {
    const BASE_TIME_NS: u64 = 1_000 * NS_PER_MS;
    const ARRIVAL_NS: u64 = 1_500 * NS_PER_MS;
    const SEGMENT_START_NS: u64 = 9_000 * NS_PER_MS;
    let sync = ClockSync::new(Arc::new(FixedClock(ARRIVAL_NS)), BASE_TIME_NS)
        .with_path_latency(LatencyReport::live(0, None));
    let step = 40 * PCR_TICKS_PER_MS;
    let mut element = TsParse::new();
    element.set_clock_sync(sync.clone());
    let times = paced_times(element, &[(7 * step, false), (8 * step, false)]);
    assert_eq!(times[0], ARRIVAL_NS - BASE_TIME_NS);
    assert_eq!(times[4], ARRIVAL_NS - BASE_TIME_NS + 40 * NS_PER_MS);

    // behind `mpegtslivesrc` the segment starts at the PCR and is based on its arrival
    let mut element = configured(TsParse::new().with_alignment(1).with_set_timestamps(true));
    element.set_clock_sync(sync);
    let segment = Segment {
        start: SEGMENT_START_NS,
        base: ARRIVAL_NS - BASE_TIME_NS,
        ..Segment::new()
    };
    let buffers = run(
        &mut element,
        vec![
            PipelinePacket::Segment(segment),
            data(pcr_packet(PCR_PID, step, false)),
            PipelinePacket::Eos,
        ],
    );
    assert_eq!(buffers[0].timing.pts_ns, SEGMENT_START_NS);
}

#[test]
fn a_stream_without_a_pcr_is_not_held_to_its_end() {
    const CHUNK_PACKETS: usize = 1000;
    const CHUNKS: usize = 100;
    let chunk = payload_packet(PCR_PID).repeat(CHUNK_PACKETS);
    let mut element = configured(TsParse::new().with_set_timestamps(true));
    let packets = (0..CHUNKS).map(|_| data(chunk.clone())).collect();
    let written: usize = run(&mut element, packets)
        .iter()
        .map(|buffer| buffer.bytes.len())
        .sum();
    assert!(written > 0);
}

#[test]
fn a_launch_line_builds_it() {
    let line = "filesrc location=x.ts ! tsparse alignment=7 set-timestamps=true smoothing-latency=1000 pcr-pid=256 split-on-rai=true ! filesink location=y.ts";
    parse_launch(&default_registry(), line).unwrap();
}
