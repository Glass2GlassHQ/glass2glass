// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

const PACKET_BYTES: usize = 188;
const PID_PSIP: u16 = 0x1FFB;
const PID_PROGRAM_MAP: u16 = 0x1000;
// tstables of TSDuck 3.44 lists them as "EAC3" and an ATSC Enhanced AC-3 audio descriptor: full service, complete
// main, up to 3/2 and LFE channels, bsid 16
const EAC3_STREAM: [u8; 16] = [
    0x87, 0xE1, 0x00, 0xF0, 11, 0x05, 4, b'E', b'A', b'C', b'3', 0xCC, 3, 0xC0, 0xC4, 0x30,
];

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

async fn run(line: &str) {
    let graph = parse_launch(&default_registry(), line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
}

fn packets(stream: &[u8], pid: u16) -> impl Iterator<Item = &[u8]> {
    stream
        .chunks(PACKET_BYTES)
        .filter(move |packet| u16::from_be_bytes([packet[1] & 0x1F, packet[2]]) == pid)
}

#[tokio::test]
async fn eac3_has_the_atsc_descriptor_and_comes_back_whole() {
    let name = |extension: &str| {
        let file = format!("g2g-m3074-{}.{extension}", std::process::id());
        std::env::temp_dir().join(file)
    };
    let (muxed, demuxed) = (name("ts"), name("eac3"));
    let source = fixture("eac3_5_1_48000.eac3");
    run(&format!(
        "filesrc location={source} ! ac3parse ! atscmux ! filesink location={}",
        muxed.display()
    ))
    .await;
    run(&format!(
        "filesrc location={} ! tsdemux stream=eac3 ! filesink location={}",
        muxed.display(),
        demuxed.display()
    ))
    .await;
    let stream = std::fs::read(&muxed).unwrap();
    let audio = std::fs::read(&demuxed).unwrap();
    std::fs::remove_file(&muxed).unwrap();
    std::fs::remove_file(&demuxed).unwrap();

    let sends = |pid: u16, bytes: &[u8]| {
        packets(&stream, pid)
            .any(|packet| packet.windows(bytes.len()).any(|window| window == bytes))
    };
    assert!(sends(PID_PROGRAM_MAP, &EAC3_STREAM));
    // the service location descriptor of the channel table, with this one stream
    assert!(sends(PID_PSIP, &[0xA1, 9, 0xE1, 0x00, 1, 0x87, 0xE1, 0x00]));
    assert_eq!(audio, std::fs::read(source).unwrap());
}
