// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::mp4dump::box_tree;

const CENC_FIXTURE: &[u8] = include_bytes!("fixtures/cenc_h264_ctr.mp4");
const CENC_FIXTURE_KID: &str = "101112131415161718191a1b1c1d1e1f";

fn box_lines<'a>(dump: &'a str, kind: &'a str) -> Vec<&'a str> {
    let label = format!("[{kind}]");
    dump.lines()
        .filter(|line| line.trim_start().starts_with(&label))
        .collect()
}

fn field(line: &str, name: &str) -> String {
    let prefix = format!("{name}=");
    line.split(' ')
        .find_map(|word| word.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("no {name} in {line:?}"))
        .to_string()
}

fn be32_at(data: &[u8], at: usize) -> usize {
    u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize
}

#[test]
fn fragments_are_listed_at_their_file_offsets() {
    let dump = box_tree(CENC_FIXTURE);
    let moof_offsets: Vec<usize> = CENC_FIXTURE
        .windows(4)
        .enumerate()
        .filter(|(_, window)| *window == b"moof")
        .map(|(at, _)| at - 4)
        .collect();
    assert_eq!(moof_offsets.len(), 2, "the fixture holds two fragments");
    let moofs = box_lines(&dump, "moof");
    let listed: Vec<usize> = moofs
        .iter()
        .map(|line| field(line, "offset").parse().unwrap())
        .collect();
    assert_eq!(listed, moof_offsets);
    for (line, offset) in moofs.iter().zip(&moof_offsets) {
        let size: usize = field(line, "size").parse().unwrap();
        assert_eq!(size, be32_at(CENC_FIXTURE, *offset));
    }
}

#[test]
fn packaging_fields_are_decoded() {
    let dump = box_tree(CENC_FIXTURE);
    let tenc = box_lines(&dump, "tenc");
    assert_eq!(tenc.len(), 1);
    assert_eq!(field(tenc[0], "kid"), CENC_FIXTURE_KID);
    assert_eq!(field(tenc[0], "per_sample_iv_size"), "8");
    assert_eq!(field(box_lines(&dump, "schm")[0], "scheme_type"), "cenc");
    assert_eq!(
        field(box_lines(&dump, "frma")[0], "original_format"),
        "avc1"
    );
    assert_eq!(field(box_lines(&dump, "tkhd")[0], "track_id"), "1");
    assert_eq!(field(box_lines(&dump, "mdhd")[0], "timescale"), "10240");
    let decode_times: Vec<String> = box_lines(&dump, "tfdt")
        .iter()
        .map(|line| field(line, "base_media_decode_time"))
        .collect();
    assert_eq!(decode_times, ["0", "3072"]);
    for kind in ["senc", "trun", "saiz"] {
        for line in box_lines(&dump, kind) {
            assert_eq!(field(line, "sample_count"), "3", "{line}");
        }
    }
    assert!(!dump.contains("malformed"), "{dump}");
}

#[test]
fn every_cut_inside_a_box_is_reported() {
    let whole = box_tree(CENC_FIXTURE);
    let top_level_ends: Vec<usize> = whole
        .lines()
        .filter(|line| line.starts_with('['))
        .map(|line| {
            field(line, "offset").parse::<usize>().unwrap()
                + field(line, "size").parse::<usize>().unwrap()
        })
        .collect();
    for cut in 1..CENC_FIXTURE.len() {
        let dump = box_tree(&CENC_FIXTURE[..cut]);
        if top_level_ends.contains(&cut) {
            continue;
        }
        let last = dump.lines().rfind(|line| !line.starts_with(' '));
        let reported = last.is_some_and(|line| {
            line.contains("truncated") || line.contains("too short for a box header")
        });
        assert!(reported, "cut at {cut} not reported:\n{dump}");
    }
}

#[test]
fn nesting_stops_at_the_depth_limit() {
    const LEVELS: usize = 200;
    let mut nested = Vec::new();
    for _ in 0..LEVELS {
        let mut outer = ((nested.len() + 8) as u32).to_be_bytes().to_vec();
        outer.extend_from_slice(b"moov");
        outer.extend_from_slice(&nested);
        nested = outer;
    }
    let dump = box_tree(&nested);
    let shown = box_lines(&dump, "moov").len();
    assert!(shown > 1 && shown < LEVELS, "{shown} levels shown");
    assert!(dump.contains("nested deeper than"), "{dump}");
}

#[test]
fn event_message_fields_are_decoded() {
    const SCHEME: &str = "urn:scte:scte35:2013:bin";
    const MESSAGE: &[u8] = b"cue";
    let mut payload = vec![1, 0, 0, 0];
    payload.extend_from_slice(&90_000u32.to_be_bytes());
    payload.extend_from_slice(&180_000u64.to_be_bytes());
    payload.extend_from_slice(&45_000u32.to_be_bytes());
    payload.extend_from_slice(&7u32.to_be_bytes());
    payload.extend_from_slice(SCHEME.as_bytes());
    payload.push(0);
    payload.extend_from_slice(b"1\0");
    payload.extend_from_slice(MESSAGE);
    let mut emsg = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    emsg.extend_from_slice(b"emsg");
    emsg.extend_from_slice(&payload);

    let dump = box_tree(&emsg);
    let line = box_lines(&dump, "emsg")[0];
    assert_eq!(field(line, "scheme_id_uri"), SCHEME);
    assert_eq!(field(line, "value"), "1");
    assert_eq!(field(line, "timescale"), "90000");
    assert_eq!(field(line, "presentation_time"), "180000");
    assert_eq!(field(line, "event_duration"), "45000");
    assert_eq!(field(line, "id"), "7");
    assert_eq!(field(line, "message_size"), MESSAGE.len().to_string());
}
