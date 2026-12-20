// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/g2g_launch.rs"]
mod g2g_launch;
#[path = "common/gstreamer_tool.rs"]
mod gstreamer_tool;

use std::path::Path;
use std::process::Command;

use ffmpeg_tool::have_ffmpeg;
use g2g_launch::launch;
use gstreamer_tool::have_gstreamer_elements;

// 1.003 s at 48 kHz: libopus pads the last 960-sample frame, so the end trim is not zero
const SOURCE_SAMPLES: usize = 48_144;
const SOURCE_SECONDS: &str = "1.003";

fn gst_decoded_samples(path: &Path) -> usize {
    let pcm = path.with_extension("pcm");
    let status = Command::new("gst-launch-1.0")
        .args(["-q", "filesrc"])
        .arg(format!("location={}", path.display()))
        .args(["!", "decodebin", "!", "audioconvert", "!"])
        .args(["audio/x-raw,format=F32LE,channels=1", "!", "filesink"])
        .arg(format!("location={}", pcm.display()))
        .status()
        .expect("gst-launch starts");
    assert!(status.success(), "gst decodes {}", path.display());
    let bytes = std::fs::metadata(&pcm).expect("decoded pcm").len() as usize;
    bytes / size_of::<f32>()
}

#[test]
fn gst_decodes_a_fragmented_opus_remux_to_the_source_length() {
    if !have_ffmpeg() || !have_gstreamer_elements(&["qtdemux", "oggdemux", "opusdec"]) {
        eprintln!("skipping: needs ffmpeg and gst qtdemux, oggdemux, opusdec");
        return;
    }
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m2772");
    std::fs::create_dir_all(&directory).expect("scratch directory");
    let source = directory.join("source.opus");
    let remux = directory.join("remux.mp4");
    let status = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!(
            "sine=frequency=440:duration={SOURCE_SECONDS}:sample_rate=48000"
        ))
        .args(["-c:a", "libopus"])
        .arg(&source)
        .status()
        .expect("ffmpeg starts");
    assert!(status.success(), "ffmpeg encodes the source");
    assert_eq!(gst_decoded_samples(&source), SOURCE_SAMPLES);

    let output = launch(
        &[],
        &format!(
            "filesrc location={} ! oggdemux ! mp4mux ! filesink location={}",
            source.display(),
            remux.display()
        ),
    );
    assert!(
        output.status.success(),
        "g2g remuxes: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(gst_decoded_samples(&remux), SOURCE_SAMPLES);
}
