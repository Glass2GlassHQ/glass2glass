// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::written_bytes;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
// an `hdlr` box, past its fourcc: version, flags and pre_defined
const HANDLER_TYPE: usize = 8;
// the handler of the tags in a `meta` box
const METADATA_HANDLER: &str = "mdir";

fn track_handlers(file: &[u8]) -> Vec<String> {
    file.windows(4)
        .enumerate()
        .filter(|(_, window)| *window == b"hdlr")
        .map(|(at, _)| &file[at + 4 + HANDLER_TYPE..][..4])
        .map(|handler| String::from_utf8_lossy(handler).into_owned())
        .filter(|handler| handler != METADATA_HANDLER)
        .collect()
}

fn assert_muxed(branches: &str, name: &str, handlers: &[&str]) {
    let file = written_bytes(&format!("{branches} mp4mux name=m"), name);
    assert_eq!(track_handlers(&file), handlers, "{branches}");
}

#[test]
fn an_audio_only_file_reaches_a_muxer_by_reference() {
    for (index, source) in ["audio_aac_48000.m4a ! qtdemux", "aac_48000.ts ! tsdemux"]
        .iter()
        .enumerate()
    {
        assert_muxed(
            &format!("filesrc location={FIXTURES}/{source} ! m."),
            &format!("m3020_audio_{index}.mp4"),
            &["soun"],
        );
    }
}

#[test]
fn a_video_and_an_audio_file_share_a_muxer() {
    assert_muxed(
        &format!(
            "filesrc location={FIXTURES}/av_h264_aac.mp4 ! qtdemux ! m. \
             filesrc location={FIXTURES}/audio_aac_48000.m4a ! qtdemux ! m."
        ),
        "m3020_two_files.mp4",
        &["vide", "soun"],
    );
}

#[test]
fn a_named_muxer_pad_takes_a_stream_of_its_kind() {
    for (pad, handler) in [("video_0", "vide"), ("audio_0", "soun")] {
        assert_muxed(
            &format!("filesrc location={FIXTURES}/av_h264_aac.mp4 ! qtdemux ! m.{pad}"),
            &format!("m3020_{pad}.mp4"),
            &[handler],
        );
    }
}
