// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use std::process::Command;

// gst-launch pads the name of a tag to this width
const TAG_NAME_WIDTH: usize = 16;

fn is_tag_line(line: &str) -> bool {
    line.find(": ").is_some_and(|at| at >= TAG_NAME_WIDTH)
}

fn tag_blocks(output: &[u8]) -> Vec<String> {
    let text = String::from_utf8(output.to_vec()).unwrap();
    let mut blocks: Vec<String> = Vec::new();
    for line in text.lines() {
        if line.starts_with("FOUND TAG") {
            blocks.push(line.to_string());
        } else if let Some(block) = blocks.last_mut().filter(|_| is_tag_line(line)) {
            *block = format!("{block}\n{line}");
        }
    }
    blocks
}

fn printed_tags(pipeline: &str) -> Vec<String> {
    let output = Command::new(env!("CARGO_BIN_EXE_g2g-launch"))
        .arg("-t")
        .args(pipeline.split_whitespace())
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{pipeline}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    tag_blocks(&output.stdout)
}

#[test]
fn tags_are_printed_as_gst_launch_prints_them() {
    let id3 = "filesrc location=mp3_stereo_44100_id3v2.mp3 ! id3demux ! fakesink";
    // the lines gst-launch-1.0 -t prints, without its container-format tag
    let expected = "FOUND TAG\n           title: g2g sine\n          artist: glass2glass\n         encoder: Lavf62.12.102";
    assert_eq!(printed_tags(id3), [expected]);
}

#[test]
fn a_stream_tag_names_its_stream() {
    let blocks =
        printed_tags("filesrc location=multitrack_h264_aac.mkv ! matroskademux ! fakesink");
    let of_a_stream: Vec<&String> = blocks
        .iter()
        .filter(|block| block.starts_with("FOUND TAG      : in stream \""))
        .collect();
    let expected = "FOUND TAG      : in stream \"matroska-track-1\".\n   language code: und\n         encoder: Lavc libx264\n        DURATION: 00:00:00.200000000";
    assert_eq!(of_a_stream[0], expected);
}

#[test]
fn quiet_prints_no_tags() {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mp3_stereo_44100_id3v2.mp3"
    );
    let file = file.replace('\\', "/");
    let pipeline = format!("filesrc location={file} ! id3demux ! fakesink");
    let output = g2g_launch::launch(&["-t"], &pipeline);
    assert!(output.status.success());
    assert!(tag_blocks(&output.stdout).is_empty());
}
