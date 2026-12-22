// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2835: mp4mux image-sequence=true writes an H.265 or AV1 stream as a HEIF or
// AVIF image sequence, a pict track plus the first picture as the primary item.

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{G2gError, PipelineClock};
use g2g_plugins::registry::default_registry;

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/mp4_demux.rs"]
mod mp4_demux;
use annexb::nal_payloads;
use mp4_demux::demux;

const HEVC_FIXTURE: &str = "h265_320x180.hevc";
const AV1_FIXTURE: &str = "av1_321x181.ivf";
const FIXTURE_PICTURES: usize = 10;
const FULL_BOX_HEADER: usize = 4;
const PRIMARY_ITEM_ID: u16 = 1;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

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

fn path<'a>(data: &'a [u8], kinds: &[&[u8; 4]]) -> Option<&'a [u8]> {
    kinds.iter().try_fold(data, |data, kind| {
        boxes(data)
            .into_iter()
            .find(|(found, _)| found == *kind)
            .map(|(_, payload)| payload)
    })
}

fn be16(data: &[u8], at: usize) -> u16 {
    u16::from_be_bytes(data[at..at + 2].try_into().unwrap())
}

fn be32(data: &[u8], at: usize) -> usize {
    u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize
}

fn brands(file: &[u8]) -> Vec<[u8; 4]> {
    let ftyp = path(file, &[b"ftyp"]).expect("ftyp");
    // major brand, minor version, then the compatible brands
    let compatible = ftyp[8..].chunks(4);
    std::iter::once(&ftyp[..4])
        .chain(compatible)
        .map(|brand| brand.try_into().unwrap())
        .collect()
}

fn primary_item_data(file: &[u8]) -> &[u8] {
    let meta = &path(file, &[b"meta"]).expect("meta")[FULL_BOX_HEADER..];
    let pitm = path(meta, &[b"pitm"]).expect("pitm");
    assert_eq!(be16(pitm, FULL_BOX_HEADER), PRIMARY_ITEM_ID);
    // version 0 with 4-byte offsets and lengths: count, item id, data reference, extent count, one extent
    let iloc = path(meta, &[b"iloc"]).expect("iloc");
    let entry = &iloc[FULL_BOX_HEADER + 2 + 2..];
    assert_eq!(be16(entry, 0), PRIMARY_ITEM_ID);
    let (offset, length) = (be32(entry, 6), be32(entry, 10));
    &file[offset..offset + length]
}

struct TrackLayout {
    handler: [u8; 4],
    sample_entry_children: Vec<[u8; 4]>,
}

fn track_layout(file: &[u8]) -> TrackLayout {
    let hdlr = path(file, &[b"moov", b"trak", b"mdia", b"hdlr"]).expect("hdlr");
    let stsd = path(
        file,
        &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"],
    )
    .expect("stsd");
    // the stsd entry count, then the visual sample entry, whose fixed fields take 78 bytes
    const VISUAL_SAMPLE_ENTRY_FIELDS: usize = 78;
    let (_, entry) = boxes(&stsd[FULL_BOX_HEADER + 4..])[0];
    TrackLayout {
        handler: hdlr[FULL_BOX_HEADER + 4..FULL_BOX_HEADER + 8]
            .try_into()
            .unwrap(),
        sample_entry_children: boxes(&entry[VISUAL_SAMPLE_ENTRY_FIELDS..])
            .into_iter()
            .map(|(kind, _)| kind)
            .collect(),
    }
}

async fn mux(source: &str, properties: &str) -> Result<Vec<u8>, G2gError> {
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let out = std::env::temp_dir().join(format!(
        "g2g-m2835-{}-{}.mp4",
        std::process::id(),
        format!("{source}-{properties}").replace([' ', '=', '!', '.'], "-")
    ));
    let line = format!(
        "filesrc location={fixtures}/{source} ! mp4mux image-sequence=true {properties} \
         ! filesink location={}",
        out.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4).await?;
    let file = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    Ok(file)
}

fn assert_image_sequence_layout(file: &[u8]) {
    let top_level: Vec<[u8; 4]> = boxes(file).into_iter().map(|(kind, _)| kind).collect();
    assert_eq!(
        top_level,
        [*b"ftyp", *b"meta", *b"mdat", *b"mdat", *b"moov"]
    );
    let layout = track_layout(file);
    assert_eq!(&layout.handler, b"pict");
    assert!(layout.sample_entry_children.contains(b"ccst"));
}

#[tokio::test]
async fn an_hevc_stream_becomes_a_heif_image_sequence() {
    const PARAMETER_SET_TYPES: core::ops::RangeInclusive<u8> = 32..=35;
    let file = mux(&format!("{HEVC_FIXTURE} ! h265parse"), "fragmented=false")
        .await
        .expect("mux");
    assert_image_sequence_layout(&file);
    assert_eq!(
        brands(&file),
        [*b"hevc", *b"hevc", *b"heic", *b"msf1", *b"iso8", *b"mif1"]
    );
    let read = demux(&file).await;
    assert_eq!(read.frames.len(), FIXTURE_PICTURES);
    let first_slices: Vec<Vec<u8>> = nal_payloads(&read.frames[0])
        .into_iter()
        .filter(|nal| !PARAMETER_SET_TYPES.contains(&((nal[0] >> 1) & 0x3F)))
        .collect();
    let mut item = primary_item_data(&file);
    let mut item_nals = Vec::new();
    while !item.is_empty() {
        let length = be32(item, 0);
        item_nals.push(item[4..4 + length].to_vec());
        item = &item[4 + length..];
    }
    assert_eq!(item_nals, first_slices);
}

#[tokio::test]
async fn an_av1_stream_becomes_an_avif_image_sequence() {
    let file = mux(
        &format!("{AV1_FIXTURE} ! ivfdemux ! av1parse"),
        "fragmented=false",
    )
    .await
    .expect("mux");
    assert_image_sequence_layout(&file);
    assert_eq!(
        brands(&file),
        [*b"avis", *b"avis", *b"avif", *b"msf1", *b"iso8", *b"mif1", *b"miaf"]
    );
    let read = demux(&file).await;
    assert_eq!(read.frames.len(), FIXTURE_PICTURES);
    assert_eq!(primary_item_data(&file), read.frames[0]);
}

#[tokio::test]
async fn a_fragmented_image_sequence_is_refused() {
    assert!(
        mux(&format!("{HEVC_FIXTURE} ! h265parse"), "fragmented=true")
            .await
            .is_err()
    );
}
