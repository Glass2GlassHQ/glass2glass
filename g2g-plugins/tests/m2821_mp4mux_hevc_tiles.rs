// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

// tools/h265-tiles-fixture.sh: a non-uniform 2x2 grid, regions as GPAC's MP4Box -info reads them
const FIXTURE: &str = "h265_320x192_tiles_2x2.hevc";
const TILE_REGIONS: [[u16; 4]; 4] = [
    [0, 0, 192, 128],
    [192, 0, 128, 128],
    [0, 128, 192, 64],
    [192, 128, 128, 64],
];
const BASE_TRACK_ID: u32 = 1;
const FULL_BOX_HEADER: usize = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// the child boxes of a box payload, as (type, payload)
fn boxes(mut data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut children = Vec::new();
    while data.len() >= 8 {
        let size = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[4..8].try_into().unwrap();
        children.push((kind, &data[8..size]));
        data = &data[size..];
    }
    children
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data)
        .into_iter()
        .find(|(found, _)| found == kind)
        .map(|(_, payload)| payload)
}

fn path<'a>(data: &'a [u8], kinds: &[&[u8; 4]]) -> Option<&'a [u8]> {
    kinds.iter().try_fold(data, |data, kind| child(data, kind))
}

fn be32(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(data[at..at + 4].try_into().unwrap())
}

fn be16(data: &[u8], at: usize) -> u16 {
    u16::from_be_bytes(data[at..at + 2].try_into().unwrap())
}

#[derive(Debug, PartialEq)]
struct Track {
    id: u32,
    sample_entry: [u8; 4],
    reference: Option<([u8; 4], Vec<u32>)>,
    tile_region: Option<[u16; 4]>,
}

fn tracks(file: &[u8]) -> Vec<Track> {
    let moov = child(file, b"moov").expect("moov");
    boxes(moov)
        .into_iter()
        .filter(|(kind, _)| kind == b"trak")
        .map(|(_, trak)| {
            let tkhd = child(trak, b"tkhd").unwrap();
            let stbl = path(trak, &[b"mdia", b"minf", b"stbl"]).unwrap();
            let stsd = child(stbl, b"stsd").unwrap();
            let entry_type_at = FULL_BOX_HEADER + 4 + 4;
            let reference = child(trak, b"tref").map(|tref| {
                let (kind, ids) = boxes(tref)[0];
                (kind, ids.chunks(4).map(|id| be32(id, 0)).collect())
            });
            // sgpd version 2: grouping_type, default_length, default index, entry_count, then the 11-byte trif entry
            let tile_region = child(stbl, b"sgpd").map(|sgpd| {
                assert_eq!(&sgpd[4..8], b"trif");
                let entry = &sgpd[FULL_BOX_HEADER + 16..];
                [
                    be16(entry, 3),
                    be16(entry, 5),
                    be16(entry, 7),
                    be16(entry, 9),
                ]
            });
            Track {
                id: be32(tkhd, FULL_BOX_HEADER + 8),
                sample_entry: stsd[entry_type_at..entry_type_at + 4].try_into().unwrap(),
                reference,
                tile_region,
            }
        })
        .collect()
}

async fn mux_tiles(properties: &str) -> Vec<u8> {
    let fixture = format!("{}/tests/fixtures/{FIXTURE}", env!("CARGO_MANIFEST_DIR"));
    let out = std::env::temp_dir().join(format!(
        "g2g-m2821-{}-{}.mp4",
        std::process::id(),
        properties.replace([' ', '='], "-")
    ));
    let branches: String = (0..=TILE_REGIONS.len())
        .map(|port| format!(" s.src_{port} ! m."))
        .collect();
    let line = format!(
        "filesrc location={fixture} ! h265parse ! h265tilesplit name=s{branches} \
         mp4mux name=m {properties} ! filesink location={}",
        out.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
    let file = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    file
}

#[tokio::test]
async fn tile_tracks_reference_the_tile_base_and_state_their_regions() {
    for properties in ["fragmented=true", "fragmented=false"] {
        let file = mux_tiles(properties).await;
        let tile_ids: Vec<u32> = (2..=5).collect();
        let mut expected = vec![Track {
            id: BASE_TRACK_ID,
            sample_entry: *b"hvc2",
            reference: Some((*b"sabt", tile_ids.clone())),
            tile_region: None,
        }];
        for (id, region) in tile_ids.iter().zip(TILE_REGIONS) {
            expected.push(Track {
                id: *id,
                sample_entry: *b"hvt1",
                reference: Some((*b"tbas", vec![BASE_TRACK_ID])),
                tile_region: Some(region),
            });
        }
        assert_eq!(tracks(&file), expected, "{properties}");
    }
}
