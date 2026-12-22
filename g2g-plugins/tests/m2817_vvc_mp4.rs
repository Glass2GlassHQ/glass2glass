// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// The MP4 fixture is `ffmpeg -i h266_322x182_main10.266 -c copy`: the same
// samples with every NAL unit kept, but ffmpeg's raw VVC reader leaves them
// stamped in decode order.
#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::{checksum_lines, launch, written_bytes};

const ELEMENTARY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h266_322x182_main10.266"
);
const FFMPEG_MP4: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h266_322x182_main10_ffmpeg.mp4"
);
const FRAMES: usize = 40;
// the SPS codes 322x182 inside a 328x184 picture, ten bits, six sub-layers, Main 10 at level 2
const CODED_SIZE: (u16, u16) = (328, 184);
const MAIN_10: u8 = 1;
const LEVEL_2: u8 = 32;

// returns the path and the bytes, under a name per test since tests run in parallel
fn g2g_mp4(file_name: &str) -> (String, Vec<u8>) {
    let bytes = written_bytes(
        &format!("filesrc location={ELEMENTARY} ! h266parse ! mp4mux"),
        file_name,
    );
    (
        format!("{}/{file_name}", env!("CARGO_TARGET_TMPDIR")),
        bytes,
    )
}

fn box_payload<'a>(file: &'a [u8], fourcc: &[u8; 4]) -> &'a [u8] {
    let at = file
        .windows(4)
        .position(|window| window == fourcc)
        .unwrap_or_else(|| panic!("no {} box", String::from_utf8_lossy(fourcc)));
    let size = u32::from_be_bytes(file[at - 4..at].try_into().unwrap()) as usize;
    &file[at + 4..at - 4 + size]
}

// "<pts> <md5>" per sample
fn demuxed(path: &str) -> Vec<(String, String)> {
    checksum_lines(&launch(
        &[],
        &format!("filesrc location={path} ! qtdemux ! checksumsink hash=md5"),
    ))
    .iter()
    .map(|line| {
        let (pts, digest) = line.rsplit_once(' ').expect("pts and digest");
        (pts.to_string(), digest.to_string())
    })
    .collect()
}

#[test]
fn mp4mux_describes_the_stream_in_a_vvcc() {
    let (_, mp4) = g2g_mp4("m2817_vvcc.mp4");
    let vvcc = box_payload(&mp4, b"vvcC");
    assert_eq!(vvcc[..4], [0; 4], "version 0, no flags");
    let record = &vvcc[4..];
    assert_eq!(
        record[0], 0xFF,
        "four-byte lengths, profile tier level present"
    );
    let layers_and_chroma = u16::from_be_bytes([record[1], record[2]]);
    assert_eq!((layers_and_chroma >> 4) & 0x07, 6, "num_sublayers");
    assert_eq!(layers_and_chroma & 0x03, 1, "4:2:0");
    assert_eq!(record[3] >> 5, 2, "bit_depth_minus8");
    let constraint_bytes = usize::from(record[4] & 0x3F);
    assert_eq!(record[5] >> 1, MAIN_10);
    assert_eq!(record[6], LEVEL_2);
    // five sub-layer level flags, all clear, then no sub-profiles
    let after_constraints = 7 + constraint_bytes;
    assert_eq!(record[after_constraints..after_constraints + 2], [0, 0]);
    let size_at = after_constraints + 2;
    let coded_width = u16::from_be_bytes([record[size_at], record[size_at + 1]]);
    let coded_height = u16::from_be_bytes([record[size_at + 2], record[size_at + 3]]);
    assert_eq!((coded_width, coded_height), CODED_SIZE);
    let arrays_at = size_at + 6;
    assert_eq!(record[arrays_at], 2, "an SPS and a PPS array");
    assert_eq!(record[arrays_at + 1], 0x80 | 15, "the complete SPS array");
    assert!(box_payload(&mp4, b"vvc1").len() > vvcc.len());
}

#[test]
fn qtdemux_reads_back_the_samples_ffmpeg_writes_in_display_order() {
    let (path, _) = g2g_mp4("m2817_samples.mp4");
    let ours = demuxed(&path);
    let ffmpeg = demuxed(FFMPEG_MP4);
    assert_eq!(ours.len(), FRAMES);
    let digests = |samples: &[(String, String)]| -> Vec<String> {
        samples.iter().map(|(_, digest)| digest.clone()).collect()
    };
    assert_eq!(digests(&ours), digests(&ffmpeg), "the same access units");
}

#[test]
fn qtdemux_reads_a_vvi1_entry() {
    let (_, mut mp4) = g2g_mp4("m2817_vvc1.mp4");
    let at = mp4
        .windows(4)
        .position(|window| window == b"vvc1")
        .expect("a vvc1 entry");
    mp4[at..at + 4].copy_from_slice(b"vvi1");
    let path = format!("{}/m2817_vvi1.mp4", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, mp4).unwrap();
    assert_eq!(demuxed(&path).len(), FRAMES);
}
