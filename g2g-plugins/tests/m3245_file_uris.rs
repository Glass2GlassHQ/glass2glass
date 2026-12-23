// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use std::path::PathBuf;

use launch::{fixture, launch, launch_path};

const WAV: &str = "sine_8k_mono_s16le.wav";

fn copy_of_the_fixture(name: &str) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("m3245");
    std::fs::create_dir_all(&directory).unwrap();
    let copy = directory.join(name);
    std::fs::copy(fixture(WAV), &copy).unwrap();
    copy
}

#[tokio::test]
async fn edlsrc_plays_files_with_a_percent_sign_in_the_name() {
    let line = format!("filesrc location={} ! wavparse", fixture(WAV));
    let samples = launch(&line).await.concat();
    for name in ["50%.wav", "x%20y.wav"] {
        let path = launch_path(&copy_of_the_fixture(name));
        // the second segment has no length, so its file is probed for one
        for segment in [format!("{path},0,3600"), format!("{path},0")] {
            let line = format!("edlsrc uri=\"edl://{segment}\" media=audio");
            assert!(launch(&line).await.concat() == samples, "{segment}");
        }
    }
}

#[tokio::test]
async fn a_file_uri_may_name_localhost() {
    let path = launch_path(&copy_of_the_fixture("localhost.wav"));
    let root = if path.starts_with('/') { "" } else { "/" };
    let plain = launch(&format!("uridecodebin uri=file://{root}{path}")).await;
    assert!(!plain.is_empty());
    let named = launch(&format!("uridecodebin uri=file://localhost{root}{path}")).await;
    assert!(named == plain);
}
