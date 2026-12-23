// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

const PACKET_BYTES: usize = 188;
const PID_PSIP: u16 = 0x1FFB;
const PID_SDT: u16 = 0x0011;

// tstables of TSDuck 3.44 lists this one as channel 7.2 "WG2G-DT", a digital television service with
// MPEG-2 video on PID 0x100 and AC-3 audio on 0x101
const CHANNEL_TABLE: &str = "c8f03e0001c1000000010057004700320047002d00440054f01c020400000000000100010dc20001fc11a10fe1000202e10000000081e101000000fc0036b1f722";
const MASTER_GUIDE: &str = "c7f0190000c100000000010000fffbe000000041f000f000c1f7c663";
// registration "AC-3", then 48 kHz, bsid 8, 192 kb/s, complete main, 2/0, full service
const AC3_DESCRIPTORS: [u8; 12] = [
    0x05, 4, b'A', b'C', b'-', b'3', 0x81, 4, 0x08, 0x28, 0x05, 0xFF,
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

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g-m3027-{}-{name}", std::process::id()))
}

async fn muxed(name: &str, line: &str) -> Result<Vec<u8>, String> {
    let path = temp_path(name);
    let line = format!("{line} ! filesink location={}", path.display());
    let graph = parse_launch(&default_registry(), &line).map_err(|e| e.to_string())?;
    let ran = run_graph(graph, &ZeroClock, 4).await;
    let bytes = std::fs::read(&path).unwrap_or_default();
    std::fs::remove_file(&path).ok();
    ran.map(|_| bytes).map_err(|e| format!("{e:?}"))
}

fn pid(packet: &[u8]) -> u16 {
    u16::from_be_bytes([packet[1] & 0x1F, packet[2]])
}

// the sections that start on a PID, each short enough for one packet
fn sections(stream: &[u8], wanted: u16) -> Vec<&[u8]> {
    stream
        .chunks(PACKET_BYTES)
        .filter(|packet| pid(packet) == wanted)
        .map(|packet| {
            let adaptation_field = match packet[3] & 0x20 {
                0 => 0,
                _ => 1 + usize::from(packet[4]),
            };
            let section = &packet[4 + adaptation_field + 1..];
            let length = u16::from_be_bytes([section[1] & 0x0F, section[2]]);
            &section[..3 + usize::from(length)]
        })
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

#[tokio::test]
async fn the_channel_and_time_tables_are_written() {
    let video = fixture("av_mpeg2_mp2.mpg");
    // ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=2" -ac 2 -c:a ac3 -b:a 192k
    let audio = fixture("ac3_stereo_48000_two_seconds.ac3");
    let line = format!(
        "filesrc location={video} ! mpegpsdemux ! m.  filesrc location={audio} ! ac3parse ! m.  \
         atscmux name=m major-channel=7 minor-channel=2 short-name=WG2G-DT"
    );
    let before = unix_seconds();
    let stream = muxed("channel.ts", &line).await.unwrap();
    let after = unix_seconds();

    let psip = sections(&stream, PID_PSIP);
    assert_eq!(hex(psip[0]), MASTER_GUIDE);
    assert_eq!(hex(psip[1]), CHANNEL_TABLE);

    const GPS_EPOCH_UNIX_SECONDS: u64 = 315_964_800;
    const GPS_MINUS_UTC_SECONDS: u8 = 18;
    let times: Vec<u64> = psip
        .iter()
        .filter(|section| section[0] == 0xCD)
        .map(|section| {
            assert_eq!(section[13], GPS_MINUS_UTC_SECONDS);
            u64::from(u32::from_be_bytes(section[9..13].try_into().unwrap()))
        })
        .map(|gps| gps + GPS_EPOCH_UNIX_SECONDS - u64::from(GPS_MINUS_UTC_SECONDS))
        .collect();
    assert!((before..=after).contains(&times[0]));
    // the streams run for more than one second, and the table follows them
    assert!(times.is_sorted());
    assert_eq!(times[times.len() - 1], times[0] + 1);

    let map = sections(&stream, 0x1000)[0];
    assert!(map
        .windows(AC3_DESCRIPTORS.len())
        .any(|window| window == AC3_DESCRIPTORS));
    assert!(stream
        .chunks(PACKET_BYTES)
        .all(|packet| pid(packet) != PID_SDT));
}

#[tokio::test]
async fn audio_outside_atsc_is_refused() {
    let audio = fixture("aac_stereo_44100_adts.aac");
    let source = format!("filesrc location={audio} ! aacparse");
    assert!(muxed("aac_atsc.ts", &format!("{source} ! atscmux"))
        .await
        .is_err());
    assert!(muxed("aac_mpeg.ts", &format!("{source} ! mpegtsmux"))
        .await
        .is_ok());
}

#[tokio::test]
async fn programs_that_count_past_the_last_minor_channel_are_refused() {
    let audio = fixture("ac3_stereo_48000.ac3");
    let two_programs = |minor: u16| {
        format!(
            "filesrc location={audio} ! ac3parse ! m.  filesrc location={audio} ! ac3parse ! m.  \
             atscmux name=m prog-map=1,2 minor-channel={minor}"
        )
    };
    assert!(muxed("minor_998.ts", &two_programs(998)).await.is_ok());
    assert!(muxed("minor_999.ts", &two_programs(999)).await.is_err());
}

#[test]
fn each_muxer_takes_only_its_properties() {
    let parses = |mux: &str| {
        let line = format!("videotestsrc ! {mux} ! fakesink");
        parse_launch(&default_registry(), &line).is_ok()
    };
    assert!(parses("atscmux minor-channel=999"));
    assert!(!parses("atscmux minor-channel=1000"));
    assert!(!parses("atscmux short-name=EIGHTCHR"));
    assert!(!parses("atscmux klv-sync=true"));
    assert!(!parses("mpegtsmux major-channel=7"));
}
