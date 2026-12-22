// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/flac_decode.rs"]
mod flac_decode;
#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use flac_decode::{decode_flac, pcm_digest};
use g2g_launch::written_bytes;

// ffmpeg's flac encoder and mp4 muxer: 24-bit stereo at 96 kHz, 0.15 s
const FFMPEG_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/flac_stereo_96k_ffmpeg.mp4"
);
const SCRATCH: &str = env!("CARGO_TARGET_TMPDIR");

#[test]
fn an_mp4_from_ffmpeg_gives_its_flac_stream() {
    let native = written_bytes(
        &format!("filesrc location={FFMPEG_FIXTURE} ! qtdemux stream=flac"),
        "m2945_ffmpeg.flac",
    );
    let decoded = decode_flac(&native);
    assert_eq!(decoded.info.sample_rate, 96_000);
    assert_eq!(decoded.info.channels, 2);
    assert_eq!(decoded.info.bits_per_sample, 24);
    assert_eq!(pcm_digest(&decoded.pcm), decoded.info.pcm_digest);
}

#[test]
fn mp4mux_carries_flac_in_both_layouts() {
    let source = format!("filesrc location={FFMPEG_FIXTURE} ! qtdemux stream=flac");
    let expected = decode_flac(&written_bytes(&source, "m2945_source.flac"));
    for (name, fragmented) in [("fragmented", true), ("progressive", false)] {
        let muxed = format!("m2945_{name}.mp4");
        let file = written_bytes(
            &format!("{source} ! mp4mux fragmented={fragmented}"),
            &muxed,
        );
        let entry = file.windows(4).position(|window| window == b"fLaC");
        let entry = entry.expect("a fLaC sample entry") + 4;
        let u16_at = |at: usize| u16::from_be_bytes(file[at..at + 2].try_into().unwrap());
        assert_eq!(u16_at(entry + 18), 24, "bits per sample");
        // the FLAC mapping writes 48 kHz for a 96 kHz stream, which 16 bits cannot state
        assert_eq!(u16_at(entry + 24), 48_000);

        let native = written_bytes(
            &format!("filesrc location={SCRATCH}/{muxed} ! qtdemux stream=flac"),
            &format!("m2945_{name}.flac"),
        );
        let decoded = decode_flac(&native);
        assert_eq!(decoded.info, expected.info, "{name}");
        assert_eq!(decoded.blocks.len(), 1, "the dfLa has the STREAMINFO alone");
        assert!(decoded.pcm == expected.pcm, "{name} gives other samples");
    }
}

#[test]
fn flacenc_into_mp4mux_gives_the_same_samples_back() {
    let encode = "audiotestsrc num-buffers=30 ! flacenc";
    let expected = decode_flac(&written_bytes(encode, "m2945_native.flac"));
    let file = written_bytes(&format!("{encode} ! mp4mux"), "m2945_encoded.mp4");
    assert_eq!(&file[4..8], b"ftyp", "flacenc's own header patch stays out");
    let native = written_bytes(
        &format!("filesrc location={SCRATCH}/m2945_encoded.mp4 ! qtdemux name=d d.audio_0"),
        "m2945_encoded.flac",
    );
    assert!(decode_flac(&native).pcm == expected.pcm);
}
