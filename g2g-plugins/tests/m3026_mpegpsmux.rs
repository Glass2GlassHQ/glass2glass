// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::psdemux::{PsDemuxer, PsStream};
use g2g_plugins::registry::default_registry;

const PACK_BYTES: usize = 2048;
const PACK_HEADER_BYTES: usize = 14;
const PRIVATE_STREAM_1: u8 = 0xBD;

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
    std::env::temp_dir().join(format!("g2g-m3026-{}-{name}", std::process::id()))
}

// what `sources ! mpegpsmux name=m` writes
async fn muxed(name: &str, sources: &str) -> Vec<u8> {
    let path = temp_path(name);
    let line = format!(
        "{sources} mpegpsmux name=m ! filesink location={}",
        path.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    bytes
}

struct Pack<'a> {
    scr_90khz: u64,
    // start code id and the bytes behind the length field
    packets: Vec<(u8, &'a [u8])>,
}

fn packs(stream: &[u8]) -> Vec<Pack<'_>> {
    let mut packs = Vec::new();
    let mut at = 0;
    while stream[at..] != [0, 0, 1, 0xB9] {
        let start = at;
        let header = &stream[at..at + PACK_HEADER_BYTES];
        assert_eq!(header[..4], [0, 0, 1, 0xBA]);
        let scr = header[4..10]
            .iter()
            .fold(0u64, |bits, &byte| bits << 8 | u64::from(byte));
        let bits = |low: u32, count: u32| (scr >> low) & ((1 << count) - 1);
        let scr_90khz = bits(43, 3) << 30 | bits(27, 15) << 15 | bits(11, 15);
        at += PACK_HEADER_BYTES;
        let mut packets = Vec::new();
        while !matches!(stream[at + 3], 0xBA | 0xB9) {
            assert_eq!(stream[at..at + 3], [0, 0, 1]);
            let len = usize::from(u16::from_be_bytes([stream[at + 4], stream[at + 5]]));
            packets.push((stream[at + 3], &stream[at + 6..at + 6 + len]));
            at += 6 + len;
        }
        assert!(at - start <= PACK_BYTES);
        packs.push(Pack { scr_90khz, packets });
    }
    packs
}

fn timestamp(field: &[u8]) -> u64 {
    u64::from(field[0] >> 1 & 7) << 30
        | u64::from(field[1]) << 22
        | u64::from(field[2] >> 1) << 15
        | u64::from(field[3]) << 7
        | u64::from(field[4] >> 1)
}

// a PES body's decode time and elementary stream bytes
fn pes(body: &[u8]) -> (Option<u64>, &[u8]) {
    let header_len = usize::from(body[2]);
    let decode_time = match body[1] >> 6 {
        0b10 => Some(timestamp(&body[3..8])),
        0b11 => Some(timestamp(&body[8..13])),
        _ => None,
    };
    (decode_time, &body[3 + header_len..])
}

fn elementary_stream(packs: &[Pack<'_>], stream_id: u8) -> Vec<u8> {
    packs
        .iter()
        .flat_map(|pack| &pack.packets)
        .filter(|(id, _)| *id == stream_id)
        .flat_map(|(_, body)| pes(body).1.to_vec())
        .collect()
}

#[tokio::test]
async fn h264_and_aac_are_declared_by_the_program_stream_map() {
    let video = fixture("h264_640x480_bframes.h264");
    let audio = fixture("aac_stereo_44100_adts.aac");
    let stream = muxed(
        "h264_aac.mpg",
        &format!(
            "filesrc location={video} ! h264parse ! m.  filesrc location={audio} ! aacparse ! m. "
        ),
    )
    .await;
    let packs = packs(&stream);

    let (map_id, map) = packs[0].packets[1];
    assert_eq!(map_id, 0xBC);
    assert_eq!(map[4..6], [0, 8], "two entries of four bytes");
    assert_eq!(map[6..14], [0x1B, 0xE0, 0, 0, 0x0F, 0xC0, 0, 0]);

    assert_eq!(
        elementary_stream(&packs, 0xC0),
        std::fs::read(&audio).unwrap()
    );
    assert_eq!(
        elementary_stream(&packs, 0xE0),
        std::fs::read(&video).unwrap()
    );

    assert!(packs.is_sorted_by_key(|pack| pack.scr_90khz));
    let mut decode_times = 0;
    for pack in &packs {
        for (_, body) in pack.packets.iter().filter(|(id, _)| *id >= 0xC0) {
            if let Some(decode_time) = pes(body).0 {
                decode_times += 1;
                assert!(
                    pack.scr_90khz < decode_time,
                    "data arrives before it decodes"
                );
            }
        }
    }
    assert!(decode_times > 12, "every access unit is stamped");
}

#[tokio::test]
async fn mpeg2_video_mp2_and_ac3_read_back() {
    let program = fixture("av_mpeg2_mp2.mpg");
    let surround = fixture("ac3_stereo_48000.ac3");
    let stream = muxed(
        "mpeg2_mp2_ac3.mpg",
        &format!(
            "filesrc location={program} ! mpegpsdemux name=d  d.video_0 ! queue ! m.  d.audio_0 ! queue ! m.  filesrc location={surround} ! ac3parse ! m. "
        ),
    )
    .await;

    let units = |bytes: &[u8], kind: PsStream| {
        let mut demux = PsDemuxer::new();
        demux.push_data(bytes);
        demux.flush().unwrap();
        let of_kind = |stream_id, substream_id| {
            g2g_plugins::psdemux::PsElementaryStream {
                stream_id,
                substream_id,
            }
            .kind()
                == Some(kind)
        };
        demux
            .take_units()
            .into_iter()
            .filter(|unit| of_kind(unit.stream_id, unit.substream_id))
            .collect::<Vec<_>>()
    };
    let joined = |units: &[g2g_plugins::psdemux::PsUnit]| -> Vec<u8> {
        units.iter().flat_map(|unit| unit.data.clone()).collect()
    };

    let original = std::fs::read(&program).unwrap();
    for kind in [PsStream::Mpeg2, PsStream::Mp2] {
        let expected = units(&original, kind);
        assert!(expected.len() > 1);
        assert!(
            joined(&units(&stream, kind)) == joined(&expected),
            "{kind:?} bytes differ"
        );
    }

    let ac3 = units(&stream, PsStream::Ac3);
    assert_eq!(joined(&ac3), std::fs::read(&surround).unwrap());
    const AC3_FRAME_90KHZ: u64 = 1536 * 90_000 / 48_000;
    let stamps: Vec<u64> = ac3.iter().filter_map(|unit| unit.pts_90khz).collect();
    assert_eq!(stamps.len(), 32);
    assert!(stamps
        .windows(2)
        .all(|pair| pair[1] - pair[0] == AC3_FRAME_90KHZ));

    let packs = packs(&stream);
    let first_frame_pointers: Vec<&[u8]> = packs
        .iter()
        .flat_map(|pack| &pack.packets)
        .filter(|(id, _)| *id == PRIVATE_STREAM_1)
        .map(|(_, body)| &pes(body).1[..4])
        .collect();
    assert!(first_frame_pointers
        .iter()
        .all(|header| **header == [0x80, 1, 0, 1]));
}
