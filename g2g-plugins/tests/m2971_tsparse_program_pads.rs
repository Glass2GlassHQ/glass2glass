// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use g2g_core::runtime::parse_launch;
use g2g_plugins::mpegts::TsDemuxer;
use g2g_plugins::registry::default_registry;
use launch::{fixture, launch, try_launch_sinks};

const TS_PACKET_LEN: usize = 188;
const PAT_PID: u16 = 0;
// written by tools/ts-two-programs-fixture.sh, PIDs as ffprobe lists them
const FIXTURE: &str = "two_programs_ffmpeg.ts";
const PROGRAMS: [(u16, [u16; 3]); 2] = [(1, [0x1000, 0x100, 0x101]), (7, [0x1001, 0x102, 0x103])];

fn pid(packet: &[u8]) -> u16 {
    u16::from_be_bytes([packet[1], packet[2]]) & 0x1FFF
}

fn packets(stream: &[u8]) -> Vec<&[u8]> {
    let (packets, remainder) = stream.as_chunks::<TS_PACKET_LEN>();
    assert!(remainder.is_empty());
    packets.iter().map(|packet| packet.as_slice()).collect()
}

fn assert_is_program(written: &[u8], (number, pids): (u16, [u16; 3])) {
    let input = std::fs::read(fixture(FIXTURE)).unwrap();
    let (tables, media): (Vec<_>, Vec<_>) = packets(written)
        .into_iter()
        .partition(|packet| pid(packet) == PAT_PID);
    let expected: Vec<&[u8]> = packets(&input)
        .into_iter()
        .filter(|packet| pids.contains(&pid(packet)))
        .collect();
    assert!(media == expected, "program {number}");
    let input_tables = packets(&input)
        .into_iter()
        .filter(|packet| pid(packet) == PAT_PID)
        .count();
    assert_eq!(tables.len(), input_tables);
    for (index, table) in tables.iter().enumerate() {
        assert_eq!(usize::from(table[3] & 0x0F), index % 16);
    }
    let mut demux = TsDemuxer::new();
    for packet in packets(written) {
        demux.push_packet(packet);
    }
    let programs: Vec<(u16, Vec<u16>)> = demux
        .programs()
        .map(|(number, streams)| (number, streams.iter().map(|stream| stream.pid).collect()))
        .collect();
    assert_eq!(programs, [(number, pids[1..].to_vec())]);
}

#[tokio::test]
async fn each_program_pad_gets_its_program_and_src_the_whole_stream() {
    let line = format!(
        "filesrc location={} ! tsparse name=p p.program_7 ! {{sink}} p.src ! {{sink}} p.program_1 ! {{sink}}",
        fixture(FIXTURE)
    );
    let written: Vec<Vec<u8>> = try_launch_sinks(&line)
        .await
        .unwrap()
        .into_iter()
        .map(|buffers| buffers.concat())
        .collect();
    assert_is_program(&written[0], PROGRAMS[1]);
    assert!(written[1] == std::fs::read(fixture(FIXTURE)).unwrap());
    assert_is_program(&written[2], PROGRAMS[0]);
}

#[tokio::test]
async fn one_program_pad_alone_is_cut_to_the_alignment() {
    let source = format!(
        "filesrc location={} ! tsparse name=p alignment=7 p.program_1",
        fixture(FIXTURE)
    );
    let buffers = launch(&source).await;
    assert!(buffers
        .iter()
        .all(|buffer| buffer.len() == 7 * TS_PACKET_LEN));
    let written = buffers.concat();
    let media: Vec<&[u8]> = packets(&written)
        .into_iter()
        .filter(|packet| pid(packet) != 0x1FFF)
        .collect();
    assert_is_program(&media.concat(), PROGRAMS[0]);
}

#[tokio::test]
async fn a_program_pad_is_timed_by_its_programs_pcr() {
    use g2g_core::{Frame, FrameTiming, MultiOutputElement, PipelinePacket, PropValue};
    use g2g_plugins::tsparse::TsParseN;

    let input = std::fs::read(fixture(FIXTURE)).unwrap();
    let mut element = TsParseN::new(2);
    element
        .name_output_ports(&["program_1", "program_7"])
        .unwrap();
    element
        .set_property("set-timestamps", PropValue::Bool(true))
        .unwrap();
    element
        .set_property("alignment", PropValue::Uint(1))
        .unwrap();
    let mut out = PortPackets::default();
    for packet in [
        PipelinePacket::DataFrame(Frame::from_system_bytes(input, FrameTiming::default(), 0)),
        PipelinePacket::Eos,
    ] {
        element.process(packet, &mut out).await.unwrap();
    }
    for (packets, (_, pids)) in out.packets.iter().zip(PROGRAMS) {
        let clock: Vec<(u64, u64)> = packets
            .iter()
            .filter_map(|(packet, pts_ns)| Some((pcr_ns(packet)?, *pts_ns)))
            .collect();
        assert!(clock.len() > 10, "PID {}: {} PCRs", pids[1], clock.len());
        for &(pcr_ns, pts_ns) in &clock {
            assert!(pts_ns.abs_diff(pcr_ns - clock[0].0) <= 1);
        }
    }
}

// ffmpeg writes each PCR in the adaptation field of a video packet
fn pcr_ns(packet: &[u8]) -> Option<u64> {
    let has_pcr = packet[3] & 0x20 != 0 && packet[4] > 0 && packet[5] & 0x10 != 0;
    has_pcr.then(|| {
        let field = u64::from_be_bytes(packet[4..12].try_into().unwrap()) & 0xFFFF_FFFF_FFFF;
        let ticks = (field >> 15) * 300 + (field & 0x1FF);
        ticks * 1000 / 27
    })
}

#[derive(Default)]
struct PortPackets {
    packets: [Vec<(Vec<u8>, u64)>; 2],
}

impl g2g_core::MultiOutputSink for PortPackets {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet: &mut Option<g2g_core::PipelinePacket>,
    ) -> core::task::Poll<Result<g2g_core::PushOutcome, g2g_core::G2gError>> {
        if let Some(g2g_core::PipelinePacket::DataFrame(frame)) = packet.take() {
            let bytes = frame.domain.as_system_slice().unwrap().to_vec();
            self.packets[port].push((bytes, frame.timing.pts_ns));
        }
        core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.packets.len()
    }
}

#[test]
fn a_pad_that_names_no_program_is_refused() {
    for pad in ["video_0", "program_", "program_70000"] {
        let line = format!("filesrc location=x.ts ! tsparse name=p p.{pad} ! fakesink");
        assert!(parse_launch(&default_registry(), &line).is_err(), "{pad}");
    }
}
