// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use std::path::PathBuf;

use g2g_launch::launch;
use g2g_plugins::hls::{parse, Playlist, Variant};

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn work_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("m2815_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

// the fixture parsed and muxed into a CMAF track file, ahead of the packager
fn cmaf_track(fixture_name: &str) -> String {
    let parser = if fixture_name.ends_with(".obu") {
        "av1parse"
    } else {
        "h265parse"
    };
    format!(
        "filesrc location={} ! {parser} ! mp4mux cmaf=true",
        fixture(fixture_name)
    )
}

fn run(pipeline: &str) {
    let output = launch(&[], pipeline);
    assert!(
        output.status.success(),
        "{pipeline} fails: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn hls_variant(fixture_name: &str) -> Variant {
    let dir = work_dir(fixture_name);
    let playlist = dir.join("multivariant.m3u8");
    run(&format!(
        "{} ! hlsmultivariantsink multivariant-playlist-location={}",
        cmaf_track(fixture_name),
        playlist.display()
    ));
    let text = std::fs::read_to_string(&playlist).expect("multivariant playlist");
    let Ok(Playlist::Master(master)) = parse(&text) else {
        panic!("not a multivariant playlist: {text}");
    };
    master.variants.into_iter().next().expect("one variant")
}

#[test]
fn hls_lists_dolby_vision_as_a_supplemental_codec_of_a_compatible_stream() {
    // the expected values are what GPAC 26.07's dasher writes for the same streams
    let variant = hls_variant("h265_dolby_vision_8_1.hevc");
    assert!(variant
        .codecs
        .as_deref()
        .is_some_and(|codecs| codecs.starts_with("hvc1.")));
    assert_eq!(
        variant.supplemental_codecs.as_deref(),
        Some("dvh1.08.01/db1p")
    );

    let variant = hls_variant("av1_dolby_vision_10_1.obu");
    assert_eq!(
        variant.supplemental_codecs.as_deref(),
        Some("dav1.10.01/db1p")
    );
}

#[test]
fn hls_names_a_profile_5_stream_by_its_dolby_vision_codec() {
    let variant = hls_variant("h265_dolby_vision_5.hevc");
    assert_eq!(variant.codecs.as_deref(), Some("dvh1.05.01"));
    assert_eq!(variant.supplemental_codecs, None);
}

#[cfg(feature = "dash")]
#[test]
fn dash_writes_the_scte_214_supplemental_codec() {
    use g2g_plugins::mpd::Representation;

    let representation = |fixture_name: &str| -> Representation {
        let dir = work_dir(&format!("dash_{fixture_name}"));
        run(&format!(
            "{} ! dashsink mpd-root-path={}",
            cmaf_track(fixture_name),
            dir.display()
        ));
        let xml = std::fs::read_to_string(dir.join("dash.mpd")).expect("the MPD");
        let mut mpd = g2g_plugins::mpd::parse(&xml).expect("the MPD parses");
        mpd.periods
            .remove(0)
            .adaptation_sets
            .remove(0)
            .representations
            .remove(0)
    };

    let compatible = representation("h265_dolby_vision_8_1.hevc");
    assert_eq!(
        compatible.supplemental_codecs.as_deref(),
        Some("dvh1.08.01")
    );
    assert_eq!(compatible.supplemental_profiles.as_deref(), Some("db1p"));

    let profile_5 = representation("h265_dolby_vision_5.hevc");
    assert_eq!(profile_5.codecs.as_deref(), Some("dvh1.05.01"));
    assert_eq!(profile_5.supplemental_codecs, None);
}
