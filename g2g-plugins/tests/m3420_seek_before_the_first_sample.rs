// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::{launch, written_bytes};

const SAMPLE_RATE: usize = 48_000;
const FRAME_LEN: usize = 4;
const SAMPLES: usize = 2 * SAMPLE_RATE;
// 58964.3 samples at 48 kHz, so the target is inside sample 58964
const TARGET_SECONDS: &str = "1.2284229";
const TARGET_SAMPLE: usize = 58_964;

fn sought_bytes(pipeline: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/m3420-{name}", env!("CARGO_TARGET_TMPDIR"));
    let output = launch(
        &["--seek", TARGET_SECONDS],
        &format!("{pipeline} ! filesink location={path}"),
    );
    assert!(
        output.status.success(),
        "{pipeline} fails: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

#[test]
fn a_file_written_after_a_seek_starts_at_the_sample_of_the_target() {
    for (muxer, parser) in [
        ("wavenc", "wavparse"),
        ("aiffmux", "aiffparse"),
        ("avmux_au", "auparse"),
    ] {
        let container = format!("m3420.{muxer}");
        written_bytes(
            &format!(
                "audiotestsrc num-buffers=200 samplesperbuffer=480 \
                 ! audio/x-raw,format=S16LE,rate={SAMPLE_RATE},channels=2 ! {muxer}"
            ),
            &container,
        );
        let file = format!("{}/{container}", env!("CARGO_TARGET_TMPDIR"));
        for read_size in ["", "blocksize=5001"] {
            let source = format!("filesrc location={file} {read_size} ! {parser}");
            let whole = written_bytes(&source, &format!("m3420-whole.{muxer}"));
            assert_eq!(whole.len(), SAMPLES * FRAME_LEN, "{source}");
            let sought = sought_bytes(&source, &format!("sought.{muxer}"));
            assert_eq!(
                sought.len(),
                (SAMPLES - TARGET_SAMPLE) * FRAME_LEN,
                "{source}"
            );
            assert!(
                sought == whole[TARGET_SAMPLE * FRAME_LEN..],
                "{source}: other samples than those from the target on"
            );
        }
    }
}
