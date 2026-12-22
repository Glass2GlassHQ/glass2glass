// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use std::path::PathBuf;

use g2g_launch::launch;
use g2g_plugins::hls::{parse, Playlist};
use g2g_plugins::mpd;

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn work_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("m2882_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(pipeline: &str) {
    let output = launch(&[], pipeline);
    assert!(
        output.status.success(),
        "{pipeline} fails: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn variant_codecs(name: &str, pipeline: &str) -> Option<String> {
    let location = work_dir(name).join("multivariant.m3u8");
    run(&format!(
        "{pipeline} ! hlsmultivariantsink multivariant-playlist-location={}",
        location.display()
    ));
    let text = std::fs::read_to_string(&location).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist: {text}");
    };
    assert_eq!(master.variants[0].video_range, None, "audio has no range");
    assert_eq!(master.variants[0].frame_rate_millihertz, None);
    master.variants[0].codecs.clone()
}

// the names ffmpeg's HLS muxer writes in CODECS for the same three codecs
#[test]
fn ac3_is_named_from_a_g2g_stream() {
    let pipeline = format!(
        "filesrc location={} ! ac3parse ! mpegtsmux",
        fixture("ac3_stereo_48000.ac3")
    );
    assert_eq!(variant_codecs("ac3", &pipeline).as_deref(), Some("ac-3"));
}

#[test]
fn mp3_is_named_from_a_g2g_stream() {
    let pipeline = format!(
        "filesrc location={} ! mpegaudioparse ! mpegtsmux",
        fixture("mp3_stereo_44100_id3v2.mp3")
    );
    assert_eq!(
        variant_codecs("mp3", &pipeline).as_deref(),
        Some("mp4a.40.34")
    );
}

#[test]
fn eac3_is_named_from_an_ffmpeg_stream() {
    let pipeline = format!("filesrc location={}", fixture("eac3_48000_ffmpeg.ts"));
    assert_eq!(variant_codecs("eac3", &pipeline).as_deref(), Some("ec-3"));
}

#[test]
fn dashsink_names_ac3_and_mp3_streams_too() {
    let streams = [
        ("ac3_stereo_48000.ac3", "ac3parse", "ac-3"),
        ("mp3_stereo_44100_id3v2.mp3", "mpegaudioparse", "mp4a.40.34"),
    ];
    for (name, parser, codecs) in streams {
        let dir = work_dir(&format!("dash_{codecs}"));
        run(&format!(
            "filesrc location={} ! {parser} ! mpegtsmux ! dashsink mpd-root-path={}",
            fixture(name),
            dir.display()
        ));
        let mpd = mpd::parse(&std::fs::read_to_string(dir.join("dash.mpd")).unwrap()).unwrap();
        let representation = &mpd.periods[0].adaptation_sets[0].representations[0];
        assert_eq!(representation.codecs.as_deref(), Some(codecs));
        assert_eq!(representation.mime_type.as_deref(), Some("audio/mp2t"));
    }
}
