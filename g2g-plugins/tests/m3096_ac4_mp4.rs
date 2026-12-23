// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// ac4_stereo_gpac.mp4 is `MP4Box -add stereo.ac4 -new`, GPAC 26.07, of the stream `stream(&STEREO)` gives
#![cfg(feature = "std")]

#[path = "common/ac4_frames.rs"]
mod ac4_frames;
#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use ac4_frames::{sync_frame, unhex, Heads, FIVE_ONE, FIVE_ONE_FOUR, IMMERSIVE_STEREO, STEREO};
use g2g_launch::{launch, written_bytes};
use g2g_plugins::ac4::ac4_specific_box;
use g2g_plugins::mp4demuxn::{forwardable_streams, unsupported_sample_entries};

const FRAMES: [bool; 5] = [true, false, false, true, false];

fn stream(heads: &Heads) -> Vec<u8> {
    let raw = heads.raw_frames(&FRAMES);
    raw.iter().flat_map(|raw| sync_frame(raw)).collect()
}

fn scratch(name: &str) -> String {
    format!("{}/m3096_{name}", env!("CARGO_TARGET_TMPDIR"))
}

fn muxed(heads: &Heads, name: &str, options: &str) -> Vec<u8> {
    let source = scratch(&format!("{name}.ac4"));
    std::fs::write(&source, stream(heads)).unwrap();
    written_bytes(
        &format!("filesrc location={source} ! typefind ! ac4parse ! mp4mux {options}"),
        &format!("m3096_{name}.mp4"),
    )
}

fn demuxed(mp4: &str, name: &str) -> Vec<u8> {
    written_bytes(
        &format!("filesrc location={mp4} ! qtdemux name=d d.audio_0"),
        &format!("m3096_{name}.demuxed.ac4"),
    )
}

// the bytes from a box's fourcc to its end
fn box_at<'a>(mp4: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let at = mp4.windows(4).position(|window| window == fourcc)?;
    let size = u32::from_be_bytes(mp4[at - 4..at].try_into().unwrap()) as usize;
    Some(&mp4[at + 4..at - 4 + size])
}

fn be_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
fn dac4_is_the_one_gpac_writes() {
    for (name, heads, channels, gpac) in [
        (
            "stereo",
            &STEREO,
            2,
            "20a601400000001fffffffe0010ff88000004200000250100000030080",
        ),
        (
            "five_one",
            &FIVE_ONE,
            6,
            "20a401400000001fffffffe0010ff98000004800008e501000008f0080",
        ),
        (
            "five_one_four",
            &FIVE_ONE_FOUR,
            10,
            "20a401400000001fffffffe00113fa8000005880001dfd40400003bc42656e00c0",
        ),
        (
            "immersive_stereo",
            &IMMERSIVE_STEREO,
            2,
            "20a402400000001fffffffe0020ff880000042000002501000000308c0010ff88000004200000250100000030080",
        ),
    ] {
        let mp4 = muxed(heads, name, "fragmented=false");
        assert_eq!(box_at(&mp4, b"dac4").unwrap(), unhex(gpac), "{name}");
        let entry = box_at(&mp4, b"ac-4").unwrap();
        assert_eq!(entry[16..18], [0, channels], "{name}");
    }
}

#[test]
fn samples_are_raw_frames_timed_and_keyed_by_their_table_of_contents() {
    let mp4 = muxed(&STEREO, "tables", "fragmented=false");
    let raw = STEREO.raw_frames(&FRAMES).concat();
    assert!(box_at(&mp4, b"mdat").unwrap() == raw);
    // TS 103 190-2 table E.1 for 29.97 frames per second
    assert_eq!(be_u32(box_at(&mp4, b"mdhd").unwrap(), 12), 240_000);
    let stts = box_at(&mp4, b"stts").unwrap();
    assert_eq!((be_u32(stts, 8), be_u32(stts, 12)), (5, 8_008));
    let stss = box_at(&mp4, b"stss").unwrap();
    assert_eq!((be_u32(stss, 8), be_u32(stss, 12)), (1, 4));
}

#[test]
fn both_layouts_give_the_sync_frames_back() {
    for (name, options) in [
        ("progressive", "fragmented=false"),
        ("fragmented", "fragment-duration=100"),
    ] {
        muxed(&STEREO, name, options);
        let mp4 = scratch(&format!("{name}.mp4"));
        assert!(demuxed(&mp4, name) == stream(&STEREO), "{name}");
    }
}

const GPAC_FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/ac4_stereo_gpac.mp4"
);

#[test]
fn a_gpac_file_gives_the_sync_frames_back() {
    assert!(demuxed(GPAC_FILE, "gpac") == stream(&STEREO));
}

// the GPAC file with the leading bytes of its dac4 payload replaced
fn gpac_file_with_dac4(leading: &[u8]) -> Vec<u8> {
    let mut mp4 = std::fs::read(GPAC_FILE).unwrap();
    let dac4 = mp4.windows(4).position(|window| window == b"dac4").unwrap() + 4;
    mp4[dac4..dac4 + leading.len()].copy_from_slice(leading);
    mp4
}

#[test]
fn a_dac4_that_is_malformed_or_of_another_version_gives_no_track() {
    let intact = unhex("20a601400000001fffffffe0010f");
    assert_eq!(forwardable_streams(&gpac_file_with_dac4(&intact)).len(), 1);
    for (name, leading) in [
        ("ac4_dsi_version 0", "00a60140"),
        ("no presentations", "20a60000"),
        ("a reserved frame rate", "20be0140"),
        (
            "a presentation past the end of the box",
            "20a601400000001fffffffe00110",
        ),
        (
            "a presentation shorter than its fields",
            "20a601400000001fffffffe00103",
        ),
    ] {
        let mp4 = gpac_file_with_dac4(&unhex(leading));
        assert!(forwardable_streams(&mp4).is_empty(), "{name}");
        assert_eq!(unsupported_sample_entries(&mp4), ["ac-4"], "{name}");
    }
}

#[test]
fn corrupt_headers_do_not_panic() {
    let frame_heads = [&STEREO, &FIVE_ONE, &FIVE_ONE_FOUR, &IMMERSIVE_STEREO];
    for heads in frame_heads {
        let raw = unhex(heads.independent);
        for at in 0..raw.len() {
            for value in 0..=u8::MAX {
                let mut corrupt = raw.clone();
                corrupt[at] = value;
                ac4_specific_box(&sync_frame(&corrupt));
            }
            ac4_specific_box(&sync_frame(&raw[..at]));
        }
        assert!(ac4_specific_box(&sync_frame(&heads.raw_frames(&[true])[0])).is_some());
    }
    let mp4 = std::fs::read(GPAC_FILE).unwrap();
    let entry = mp4.windows(4).position(|window| window == b"ac-4").unwrap();
    for at in entry..entry + box_at(&mp4, b"ac-4").unwrap().len() {
        for value in 0..=u8::MAX {
            let mut corrupt = mp4.clone();
            corrupt[at] = value;
            forwardable_streams(&corrupt);
        }
    }
}

fn is_refused(raw: &[Vec<u8>], name: &str) -> bool {
    let bytes: Vec<u8> = raw.iter().flat_map(|raw| sync_frame(raw)).collect();
    let source = scratch(&format!("{name}.ac4"));
    std::fs::write(&source, bytes).unwrap();
    let target = scratch(&format!("{name}.mp4"));
    let output = launch(
        &[],
        &format!(
            "filesrc location={source} ! typefind ! ac4parse ! mp4mux ! filesink location={target}"
        ),
    );
    let errors = String::from_utf8_lossy(&output.stderr);
    !output.status.success() && !errors.contains("panicked")
}

#[test]
fn a_stream_a_dac4_cannot_describe_is_refused() {
    // bitstream_version 0, whose presentations have another syntax
    let mut version_0 = STEREO.raw_frames(&FRAMES);
    for frame in &mut version_0 {
        frame[0] &= 0x3F;
    }
    assert!(is_refused(&version_0, "version_0"));

    let mut no_presentation = unhex("8004a080");
    no_presentation.resize(100, 0);
    assert!(is_refused(&vec![no_presentation; 5], "no_presentation"));
}
