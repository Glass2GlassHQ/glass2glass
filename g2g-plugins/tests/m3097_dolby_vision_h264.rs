// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// h264_dolby_vision_9.h264 is a BT.709 x264 encode with one of dovi_tool's RPUs behind each slice, in a NAL of
// type 28, and h264_dolby_vision_9_gpac.mp4 is GPAC 26.07's `MP4Box -add` of it
#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::{launch, written_bytes};

const SOURCE: &str = "h264_dolby_vision_9.h264";
const GPAC_MP4: &str = "h264_dolby_vision_9_gpac.mp4";
// profile 9, level 1, an RPU and a base layer, compatibility id 2
const CONFIGURATION: [u8; 5] = [1, 0, 0x12, 0x0D, 0x20];

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn source() -> String {
    format!("filesrc location={} ! h264parse", fixture(SOURCE))
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

// a box's bytes, its size and fourcc included
fn whole_box<'a>(file: &'a [u8], fourcc: &[u8; 4]) -> &'a [u8] {
    let moov = file.windows(4).position(|w| w == b"moov").unwrap();
    let within = file[moov..].windows(4).position(|w| w == fourcc);
    let at = moov + within.expect("the box");
    let size = u32::from_be_bytes(file[at - 4..at].try_into().unwrap()) as usize;
    &file[at - 4..at - 4 + size]
}

#[test]
fn an_h264_stream_with_rpus_is_profile_9_as_gpac_has_it() {
    let file = written_bytes(&format!("{} ! mp4mux", source()), "m3097.mp4");
    let gpac = std::fs::read(fixture(GPAC_MP4)).unwrap();
    assert_eq!(whole_box(&file, b"dvvC"), whole_box(&gpac, b"dvvC"));
    assert!(whole_box(&file, b"dvvC")[8..].starts_with(&CONFIGURATION));
    // its base layer is plain H.264, so the entry keeps the codec's name
    assert!(contains(whole_box(&file, b"avc1"), b"dvvC"));
}

#[test]
fn matroska_and_mpeg_ts_have_the_same_configuration() {
    let mkv = written_bytes(&format!("{} ! matroskamux", source()), "m3097.mkv");
    assert!(contains(
        &mkv,
        &[b"dvvC\x41\xED\x98", &CONFIGURATION[..]].concat()
    ));
    let ts = written_bytes(&format!("{} ! mpegtsmux", source()), "m3097.ts");
    // GPAC's DOVI_video_stream_descriptor for the same stream
    assert!(contains(&ts, &[&[0xB0, 5][..], &CONFIGURATION].concat()));
}

#[test]
fn mp4_readers_take_the_dolby_vision_h264_entries() {
    let gpac = std::fs::read(fixture(GPAC_MP4)).unwrap();
    let demuxed =
        |path: &str, name: &str| written_bytes(&format!("filesrc location={path} ! qtdemux"), name);
    let direct = demuxed(&fixture(GPAC_MP4), "m3097_avc1.h264");
    for fourcc in [b"dva1", b"dvav"] {
        let name = fourcc.escape_ascii();
        let entry = whole_box(&gpac, b"avc1").as_ptr() as usize - gpac.as_ptr() as usize;
        let mut renamed = gpac.clone();
        renamed[entry + 4..entry + 8].copy_from_slice(fourcc);
        let path = format!("{}/m3097_{name}.mp4", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, renamed).unwrap();
        assert!(
            demuxed(&path, &format!("m3097_{name}.h264")) == direct,
            "{name}"
        );
    }
}

#[test]
fn hls_lists_profile_9_as_a_supplemental_codec() {
    let playlist = format!("{}/m3097.m3u8", env!("CARGO_TARGET_TMPDIR"));
    let output = launch(
        &[],
        &format!(
            "{} ! mp4mux cmaf=true ! hlsmultivariantsink multivariant-playlist-location={playlist}",
            source()
        ),
    );
    assert!(output.status.success());
    let text = std::fs::read_to_string(&playlist).unwrap();
    assert!(
        text.contains("SUPPLEMENTAL-CODECS=\"dva1.09.01/db2g\""),
        "{text}"
    );
}

#[test]
fn the_profile_property_takes_9_2_for_h264_only() {
    let line = |source: &str, properties: &str| {
        launch(&[], &format!("{source} ! mp4mux {properties} ! fakesink"))
            .status
            .success()
    };
    assert!(line(&source(), "dolby-vision-profile=9.2"));
    let h265 = format!(
        "filesrc location={} ! h265parse",
        fixture("h265_dolby_vision_8_1.hevc")
    );
    assert!(!line(&h265, "dolby-vision-profile=9.2"));
}
