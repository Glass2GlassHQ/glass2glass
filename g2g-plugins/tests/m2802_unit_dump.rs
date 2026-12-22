// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::mp4dump::{track_units, UnitDumpError};

const VIDEO_TRACK: u32 = 1;

fn units(file: &[u8]) -> String {
    track_units(file, VIDEO_TRACK).expect("the video track dumps")
}

fn unit_lines(dump: &str) -> Vec<&str> {
    dump.lines()
        .filter(|line| line.starts_with("  nal ") || line.starts_with("  obu "))
        .collect()
}

fn slice_types(dump: &str) -> Vec<&str> {
    dump.split_whitespace()
        .filter_map(|word| word.strip_prefix("slice="))
        .collect()
}

fn assert_every_sample_parses_whole(dump: &str) {
    assert!(!dump.contains("bytes after the last whole unit"), "{dump}");
}

#[test]
fn h264_slices_are_typed_in_decode_order() {
    let dump = units(include_bytes!("fixtures/h264_64x48_bframes_frag.mp4"));
    assert!(dump.starts_with("track 1 codec=h264\n"), "{dump}");
    assert_eq!(slice_types(&dump)[..4], ["I", "P", "B", "B"]);
    assert!(dump.contains("sample 1 size=1237 sync\n"), "{dump}");
    assert_every_sample_parses_whole(&dump);
}

#[test]
fn h265_slices_are_typed_through_the_parameter_sets() {
    let dump = units(include_bytes!("fixtures/h265_3840x2160.mp4"));
    assert_eq!(slice_types(&dump), ["I", "P", "B"]);
    assert!(
        dump.contains("  nal type=20 IDR_N_LP size=1995 slice=I\n"),
        "{dump}"
    );
    assert_every_sample_parses_whole(&dump);
}

#[test]
fn av1_obus_are_listed_from_both_layouts() {
    let progressive = units(include_bytes!("fixtures/av1_321x181_24fps.mp4"));
    let fragmented = units(include_bytes!("fixtures/av1_321x181_24fps_frag.mp4"));
    assert_eq!(
        unit_lines(&progressive)[..2],
        [
            "  obu type=1 sequence_header size=13",
            "  obu type=6 frame size=2054"
        ]
    );
    assert_eq!(unit_lines(&progressive), unit_lines(&fragmented));
    assert_every_sample_parses_whole(&progressive);
}

#[test]
fn encrypted_units_keep_their_clear_twins_shape() {
    let encrypted = units(include_bytes!("fixtures/cenc_h264_ctr.mp4"));
    let clear = units(include_bytes!("fixtures/cenc_h264_clear.mp4"));
    let shape = |dump: &str| -> Vec<String> {
        unit_lines(dump)
            .iter()
            .map(|line| {
                line.split(" slice=")
                    .next()
                    .unwrap()
                    .replace(" encrypted", "")
            })
            .collect()
    };
    assert_eq!(shape(&encrypted), shape(&clear));
    let encrypted_slices = unit_lines(&encrypted)
        .into_iter()
        .filter(|line| line.contains("slice "));
    for line in encrypted_slices {
        assert!(line.ends_with(" encrypted"), "{line}");
        assert!(!line.contains("slice="), "{line}");
    }
    assert!(!clear.contains("encrypted"), "{clear}");
    assert_eq!(slice_types(&clear).len(), unit_lines(&clear).len() - 1);
}

#[test]
fn a_sample_past_the_end_of_the_file_is_reported() {
    let file = include_bytes!("fixtures/av_seek_h264_aac_faststart.mp4");
    let whole = units(file);
    let cut = units(&file[..file.len() / 2]);
    assert!(cut.lines().count() < whole.lines().count());
    assert!(
        cut.trim_end().ends_with("runs past the end of the file"),
        "{cut}"
    );
}

#[test]
fn tracks_without_nal_units_or_obus_are_refused() {
    let file = include_bytes!("fixtures/av_h264_aac.mp4");
    assert!(matches!(
        track_units(file, 2),
        Err(UnitDumpError::NotNalOrObuTrack(2))
    ));
    assert!(matches!(
        track_units(file, 9),
        Err(UnitDumpError::NoTrack(9))
    ));
    assert!(matches!(
        track_units(b"not an mp4 file", VIDEO_TRACK),
        Err(UnitDumpError::NoMovie)
    ));
}
