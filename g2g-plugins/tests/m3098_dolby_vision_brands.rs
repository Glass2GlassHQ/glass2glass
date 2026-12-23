// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::written_bytes;

fn compatible_brands(fixture: &str, properties: &str, output: &str) -> Vec<String> {
    let parser = match fixture.rsplit_once('.') {
        Some((_, "obu")) => "av1parse",
        Some((_, "h264")) => "h264parse",
        _ => "h265parse",
    };
    let file = written_bytes(
        &format!(
            "filesrc location={}/tests/fixtures/{fixture} ! {parser} ! mp4mux {properties}",
            env!("CARGO_MANIFEST_DIR")
        ),
        output,
    );
    let size = u32::from_be_bytes(file[..4].try_into().unwrap()) as usize;
    assert_eq!(&file[4..8], b"ftyp");
    // major brand and minor version lead the compatible list
    file[16..size]
        .chunks(4)
        .map(|brand| String::from_utf8_lossy(brand).into_owned())
        .collect()
}

#[test]
fn a_cmaf_track_has_the_dolby_vision_and_base_layer_profile_brands() {
    let structural = ["cmfc", "iso6", "isom", "mp41"];
    for (name, fixture, properties, expected) in [
        (
            "8_1",
            "h265_dolby_vision_8_1.hevc",
            "",
            &["dby1", "db1p", "dv58", "chd1"][..],
        ),
        (
            "8_4",
            "h265_dolby_vision_8_1.hevc",
            "dolby-vision-profile=8.4",
            &["dby1", "dv58", "clg1"],
        ),
        ("5", "h265_dolby_vision_5.hevc", "", &["dby1", "dv58"]),
        (
            "9",
            "h264_dolby_vision_9.h264",
            "",
            &["dby1", "db2g", "dv09"],
        ),
        (
            "10",
            "av1_dolby_vision_10_1.obu",
            "",
            &["dby1", "db1p", "dv10"],
        ),
        (
            "none",
            "h265_dolby_vision_8_1.hevc",
            "dolby-vision-profile=none",
            &[],
        ),
    ] {
        let brands = compatible_brands(
            fixture,
            &format!("cmaf=true {properties}"),
            &format!("m3098_{name}.mp4"),
        );
        assert_eq!(brands, [&structural[..], expected].concat(), "{name}");
    }
}

#[test]
fn a_plain_mp4_leaves_the_cmaf_brands_out() {
    let brands = compatible_brands("h265_dolby_vision_8_1.hevc", "", "m3098_plain.mp4");
    assert_eq!(brands, ["iso5", "isom", "dby1", "db1p"]);
}
