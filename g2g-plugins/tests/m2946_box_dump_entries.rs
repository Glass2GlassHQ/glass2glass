// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::mp4dump::box_tree;

// Shaka Packager output, the expected values as `MP4Box -diso` prints them
const ROTATED_KEY_SEGMENT: &[u8] = include_bytes!("fixtures/shaka_dash_key_rotation/cbcs/seg1.m4s");
const SIZES_ONLY_FILE: &[u8] = include_bytes!("fixtures/cenc_h264_ctr.mp4");

fn lines_under<'a>(dump: &'a str, kind: &str) -> Vec<&'a str> {
    let label = format!("[{kind}]");
    dump.lines()
        .map(str::trim_start)
        .skip_while(|line| !line.starts_with(&label))
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .collect()
}

#[test]
fn a_seig_group_lists_its_key() {
    let dump = box_tree(ROTATED_KEY_SEGMENT);
    assert_eq!(
        lines_under(&dump, "sgpd"),
        ["entry=1 protected=1 per_sample_iv_size=0 pattern=1:9 \
          kid=102132435465768798a9bacbdcedfe0f constant_iv=f992b495f6e93118e3890793ac6e3385"]
    );
}

#[test]
fn a_run_lists_the_fields_it_states() {
    let sizes_and_flags = box_tree(ROTATED_KEY_SEGMENT);
    let samples = lines_under(&sizes_and_flags, "trun");
    let sizes: Vec<&str> = samples
        .iter()
        .map(|line| line.split(' ').nth(1).unwrap())
        .collect();
    assert_eq!(
        sizes,
        ["size=1666", "size=81", "size=60", "size=55", "size=106"]
    );
    let non_sync = |line: &str| {
        let (_, flags) = line.split_once("flags=0x").unwrap();
        u32::from_str_radix(flags, 16).unwrap() & 0x0001_0000 != 0
    };
    let non_sync_samples: Vec<bool> = samples.iter().map(|line| non_sync(line)).collect();
    assert_eq!(non_sync_samples, [false, true, true, true, true]);

    let dump = box_tree(SIZES_ONLY_FILE);
    let samples = lines_under(&dump, "trun");
    assert!(samples[0].starts_with("sample=1 size=3346"), "{dump}");
    assert_eq!(samples[1..], ["sample=2 size=349", "sample=3 size=485"]);
}

fn trun(sample_count: u32, records: &[[u32; 4]]) -> Vec<u8> {
    // version 1 with a duration, size, flags and composition offset for each sample
    let words = [0x0100_0F00, sample_count];
    let payload: Vec<u8> = words
        .iter()
        .chain(records.as_flattened())
        .flat_map(|word| word.to_be_bytes())
        .collect();
    let size = (payload.len() + 8) as u32;
    [&size.to_be_bytes(), b"trun".as_slice(), &payload].concat()
}

#[test]
fn a_composition_offset_can_be_negative() {
    let records = [
        [512, 900, 0x0200_0000, 1024],
        [512, 80, 0x0101_0000, -512i32 as u32],
    ];
    let dump = box_tree(&trun(2, &records));
    assert_eq!(
        lines_under(&dump, "trun"),
        [
            "sample=1 size=900 duration=512 flags=0x2000000 composition_offset=1024",
            "sample=2 size=80 duration=512 flags=0x1010000 composition_offset=-512",
        ]
    );
}

#[test]
fn a_run_with_more_samples_than_records_is_malformed() {
    let dump = box_tree(&trun(u32::MAX, &[[1, 2, 3, 4]]));
    assert!(dump.contains("malformed"), "{dump}");
    assert!(lines_under(&dump, "trun").is_empty(), "{dump}");
}
