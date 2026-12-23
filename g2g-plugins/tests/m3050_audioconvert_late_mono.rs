// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

// its samples are U8, which mulawenc does not take
const MONO_U8_WAV: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sine_11k_mono_u8.wav"
);

const SAMPLES: usize = 2205;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_late_mono_input_keeps_the_format_the_encoder_takes() {
    let output = std::env::temp_dir().join(format!("g2g-m3050-{}.ul", std::process::id()));
    let slashed = |path: &str| path.replace('\\', "/");
    let line = format!(
        "filesrc location={} ! wavparse ! audioconvert ! mulawenc ! filesink location={}",
        slashed(MONO_U8_WAV),
        slashed(output.to_str().expect("a UTF-8 path"))
    );
    let graph = parse_launch(&default_registry(), &line).expect("the line parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|error| panic!("`{line}` fails: {error:?}"));
    let encoded = std::fs::read(&output).expect("the encoded stream");
    std::fs::remove_file(&output).expect("the output is removed");
    assert_eq!(encoded.len(), SAMPLES, "one byte for each mono sample");
}
