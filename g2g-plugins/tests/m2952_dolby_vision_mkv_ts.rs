// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;
use g2g_launch::{launch, written_bytes};

use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter, STREAM_TYPE_H265};

const HEVC_8_1: &str = "h265_dolby_vision_8_1.hevc";
const HEVC_5: &str = "h265_dolby_vision_5.hevc";
const AV1_10_1: &str = "av1_dolby_vision_10_1.obu";

// GPAC 26.07's DOVI_video_stream_descriptor for each fixture's MP4 remuxed to MPEG-TS
const GPAC_DESCRIPTOR_8_1: [u8; 7] = [0xB0, 5, 1, 0, 0x10, 0x0D, 0x10];
const GPAC_DESCRIPTOR_5: [u8; 7] = [0xB0, 5, 1, 0, 0x0A, 0x0D, 0x00];
const GPAC_DESCRIPTOR_10_1: [u8; 7] = [0xB0, 5, 1, 0, 0x14, 0x0D, 0x10];
const DOVI_REGISTRATION: [u8; 6] = [0x05, 4, b'D', b'O', b'V', b'I'];
const DESCRIPTOR_TAG_AND_LENGTH: [u8; 4] = [0xB0, 5, 1, 0];

fn source(name: &str) -> String {
    let parser = if name.ends_with(".obu") {
        "av1parse"
    } else {
        "h265parse"
    };
    format!(
        "filesrc location={}/tests/fixtures/{name} ! {parser}",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

// ffmpeg 8.1's BlockAdditionMapping: BlockAddIDName, BlockAddIDType and BlockAddIDExtraData
fn block_addition_mapping(fourcc: &[u8; 4], descriptor: &[u8; 7]) -> Vec<u8> {
    let name = b"Dolby Vision configuration";
    let mut mapping = vec![0x41, 0xE4, 0xBF, 0x41, 0xA4, 0x80 | name.len() as u8];
    mapping.extend(name);
    mapping.extend([0x41, 0xE7, 0x84]);
    mapping.extend(fourcc);
    mapping.extend([0x41, 0xED, 0x98]);
    let mut record = descriptor[2..].to_vec();
    record.resize(24, 0);
    mapping.extend(record);
    mapping
}

#[test]
fn matroskamux_writes_the_mapping_ffmpeg_writes() {
    for (name, fourcc, descriptor) in [
        (HEVC_8_1, b"dvvC", GPAC_DESCRIPTOR_8_1),
        (HEVC_5, b"dvcC", GPAC_DESCRIPTOR_5),
        (AV1_10_1, b"dvvC", GPAC_DESCRIPTOR_10_1),
    ] {
        let file = written_bytes(
            &format!("{} ! matroskamux", source(name)),
            &format!("m2952_{name}.mkv"),
        );
        assert!(
            contains(&file, &block_addition_mapping(fourcc, &descriptor)),
            "{name}"
        );
    }
}

#[test]
fn a_matroska_remux_to_mp4_keeps_the_configuration() {
    let mkv = format!("{}/m2952_remux.mkv", env!("CARGO_TARGET_TMPDIR"));
    written_bytes(
        &format!("{} ! matroskamux", source(HEVC_8_1)),
        "m2952_remux.mkv",
    );
    let mp4 = written_bytes(
        &format!("filesrc location={mkv} ! matroskademux stream=h265 ! h265parse ! mp4mux"),
        "m2952_remux.mp4",
    );
    let record = [b"dvvC", &GPAC_DESCRIPTOR_8_1[2..]].concat();
    assert!(contains(&mp4, &record));
}

fn transport_stream(name: &str, properties: &str, file_name: &str) -> Vec<u8> {
    written_bytes(
        &format!("{} ! mpegtsmux {properties}", source(name)),
        file_name,
    )
}

#[test]
fn mpegtsmux_writes_the_descriptor_gpac_writes() {
    let compatible = transport_stream(HEVC_8_1, "", "m2952_8_1.ts");
    assert!(contains(&compatible, &GPAC_DESCRIPTOR_8_1));
    assert!(!contains(&compatible, &DOVI_REGISTRATION));

    // a private PES keeps decoders without Dolby Vision off a base layer they would show wrongly
    let incompatible = transport_stream(HEVC_5, "", "m2952_5.ts");
    let es_info = [&DOVI_REGISTRATION[..], &GPAC_DESCRIPTOR_5].concat();
    assert!(contains(&incompatible, &es_info));

    let av1 = transport_stream(AV1_10_1, "", "m2952_10_1.ts");
    let es_info = [&DOVI_REGISTRATION[..], &GPAC_DESCRIPTOR_10_1].concat();
    assert!(contains(&av1, &es_info));
}

#[test]
fn tsdemux_reads_a_dolby_vision_private_pes_as_h265() {
    let ts = transport_stream(HEVC_5, "", "m2952_private_pes.ts");
    let mut demuxer = TsDemuxer::new();
    let mut splitter = TsPacketSplitter::new();
    splitter.push(&ts, &mut demuxer);
    splitter.finish(&mut demuxer);
    assert_eq!(demuxer.streams()[0].stream_type, STREAM_TYPE_H265);
    let demuxed = written_bytes(
        &format!(
            "filesrc location={}/m2952_private_pes.ts ! tsdemux stream=h265",
            env!("CARGO_TARGET_TMPDIR")
        ),
        "m2952_demuxed.hevc",
    );
    let direct = written_bytes(&source(HEVC_5), "m2952_direct.hevc");
    assert!(demuxed == direct);
}

#[test]
fn the_profile_property_drops_the_signalling_or_refuses_the_pad() {
    let plain = transport_stream(HEVC_8_1, "dolby-vision-profile=none", "m2952_none.ts");
    assert!(!contains(&plain, &DESCRIPTOR_TAG_AND_LENGTH));
    for muxer in ["matroskamux", "mpegtsmux"] {
        let line = format!(
            "{} ! {muxer} dolby-vision-profile=10.1 ! fakesink",
            source(HEVC_8_1)
        );
        assert!(!launch(&[], &line).status.success(), "{muxer}");
    }
}
