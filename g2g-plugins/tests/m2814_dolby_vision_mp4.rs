// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/ffprobe_tool.rs"]
mod ffprobe_tool;
#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use std::process::Command;

use ffprobe_tool::have_ffprobe;
use g2g_launch::{launch, written_bytes};

// the dvcC / dvvC payloads GPAC 26.07's MP4Box writes for the fixtures, tools/dolby-vision-fixtures.sh
const GPAC_PROFILE_8_1: [u8; 24] = record(0x10, 0x0d, 0x10);
const GPAC_PROFILE_5: [u8; 24] = record(0x0a, 0x0d, 0x00);
const GPAC_PROFILE_10_1: [u8; 24] = record(0x14, 0x0d, 0x10);

const fn record(profile_high: u8, profile_low: u8, compatibility: u8) -> [u8; 24] {
    let mut record = [0u8; 24];
    record[0] = 1;
    record[2] = profile_high;
    record[3] = profile_low;
    record[4] = compatibility;
    record
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize;
        let kind: [u8; 4] = data.get(at + 4..at + 8)?.try_into().ok()?;
        let payload = data.get(at + 8..at + size)?;
        at += size;
        Some((kind, payload))
    })
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
    boxes(data)
        .find(|(found, _)| found == kind)
        .unwrap_or_else(|| panic!("no {} box", kind.escape_ascii()))
        .1
}

#[derive(Debug, PartialEq)]
struct VideoEntry {
    fourcc: [u8; 4],
    // the Dolby Vision box and its payload, if the entry has one
    dolby_vision: Option<([u8; 4], Vec<u8>)>,
}

fn video_entry(file: &[u8]) -> VideoEntry {
    let stbl = [b"trak", b"mdia", b"minf", b"stbl"]
        .iter()
        .fold(child(file, b"moov"), |parent, kind| child(parent, kind));
    // stsd's version, flags and entry count, then the entries
    let (fourcc, entry) = boxes(&child(stbl, b"stsd")[8..])
        .next()
        .expect("a sample entry");
    // a visual sample entry's fixed fields take 78 bytes ahead of its child boxes
    let dolby_vision = boxes(&entry[78..])
        .find(|(kind, _)| matches!(kind, b"dvcC" | b"dvvC" | b"dvwC"))
        .map(|(kind, payload)| (kind, payload.to_vec()));
    VideoEntry {
        fourcc,
        dolby_vision,
    }
}

fn compatible_brands(file: &[u8]) -> Vec<[u8; 4]> {
    // major brand and minor version lead the compatible list
    child(file, b"ftyp")[8..].as_chunks::<4>().0.to_vec()
}

fn mux(source: &str, mux_properties: &str, output: &str) -> Vec<u8> {
    written_bytes(
        &format!("{source} ! mp4mux fragmented=false {mux_properties}"),
        output,
    )
}

fn hevc(fixture_name: &str) -> String {
    format!("filesrc location={} ! h265parse", fixture(fixture_name))
}

#[test]
fn a_profile_8_1_stream_gets_the_dvvc_gpac_writes_in_an_hvc1_entry() {
    let file = mux(&hevc("h265_dolby_vision_8_1.hevc"), "", "m2814_8_1.mp4");
    assert_eq!(
        video_entry(&file),
        VideoEntry {
            fourcc: *b"hvc1",
            dolby_vision: Some((*b"dvvC", GPAC_PROFILE_8_1.to_vec())),
        }
    );
    assert!(compatible_brands(&file).contains(b"dby1"));
}

#[test]
fn a_profile_5_stream_has_no_compatible_base_layer_so_its_entry_is_dvh1() {
    let file = mux(&hevc("h265_dolby_vision_5.hevc"), "", "m2814_5.mp4");
    assert_eq!(
        video_entry(&file),
        VideoEntry {
            fourcc: *b"dvh1",
            dolby_vision: Some((*b"dvcC", GPAC_PROFILE_5.to_vec())),
        }
    );
}

#[test]
fn an_av1_stream_with_t35_rpus_is_profile_10() {
    let source = format!(
        "filesrc location={} ! av1parse",
        fixture("av1_dolby_vision_10_1.obu")
    );
    let file = mux(&source, "", "m2814_10_1.mp4");
    assert_eq!(
        video_entry(&file),
        VideoEntry {
            fourcc: *b"av01",
            dolby_vision: Some((*b"dvvC", GPAC_PROFILE_10_1.to_vec())),
        }
    );
}

#[test]
fn a_remux_of_gpacs_files_keeps_their_dolby_vision_signalling() {
    for (gpac_file, expected) in [
        (
            "h265_dolby_vision_8_1_gpac.mp4",
            (*b"hvc1", *b"dvvC", GPAC_PROFILE_8_1),
        ),
        (
            "h265_dolby_vision_5_gpac.mp4",
            (*b"dvh1", *b"dvcC", GPAC_PROFILE_5),
        ),
    ] {
        let source = format!(
            "filesrc location={} ! qtdemux ! h265parse",
            fixture(gpac_file)
        );
        let file = mux(&source, "", &format!("m2814_remux_{gpac_file}"));
        let (fourcc, box_kind, record) = expected;
        assert_eq!(
            video_entry(&file),
            VideoEntry {
                fourcc,
                dolby_vision: Some((box_kind, record.to_vec())),
            },
            "{gpac_file}"
        );
    }
    let source = format!(
        "filesrc location={} ! qtdemux ! av1parse",
        fixture("av1_dolby_vision_10_1_gpac.mp4")
    );
    let file = mux(&source, "", "m2814_remux_10_1.mp4");
    assert_eq!(
        video_entry(&file).dolby_vision,
        Some((*b"dvvC", GPAC_PROFILE_10_1.to_vec()))
    );
}

#[test]
fn the_profile_property_overrides_or_drops_the_signalling() {
    let hlg = mux(
        &hevc("h265_dolby_vision_8_1.hevc"),
        "dolby-vision-profile=8.4",
        "m2814_8_4.mp4",
    );
    let mut expected = GPAC_PROFILE_8_1;
    expected[4] = 0x40;
    assert_eq!(
        video_entry(&hlg).dolby_vision,
        Some((*b"dvvC", expected.to_vec()))
    );

    let plain = mux(
        &hevc("h265_dolby_vision_8_1.hevc"),
        "dolby-vision-profile=none",
        "m2814_none.mp4",
    );
    assert_eq!(
        video_entry(&plain),
        VideoEntry {
            fourcc: *b"hvc1",
            dolby_vision: None,
        }
    );
    assert!(!compatible_brands(&plain).contains(b"dby1"));
}

#[test]
fn a_profile_for_another_codec_is_refused() {
    let output = launch(
        &[],
        &format!(
            "{} ! mp4mux dolby-vision-profile=10.1 ! fakesink",
            hevc("h265_dolby_vision_8_1.hevc")
        ),
    );
    assert!(!output.status.success());
}

#[test]
fn ffprobe_reads_our_dolby_vision_configuration() {
    if !have_ffprobe() {
        eprintln!("skipping: needs ffprobe");
        return;
    }
    mux(&hevc("h265_dolby_vision_8_1.hevc"), "", "m2814_ffprobe.mp4");
    let path = format!("{}/m2814_ffprobe.mp4", env!("CARGO_TARGET_TMPDIR"));
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .args(["stream_side_data=dv_profile,dv_level,dv_bl_signal_compatibility_id"])
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(&path)
        .output()
        .expect("ffprobe starts");
    let report = String::from_utf8_lossy(&output.stdout);
    for line in [
        "dv_profile=8",
        "dv_level=1",
        "dv_bl_signal_compatibility_id=1",
    ] {
        assert!(report.contains(line), "{line} missing from {report}");
    }
}
