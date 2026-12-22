// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

struct RemovedOnDrop(PathBuf);
impl Drop for RemovedOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

const PCM_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/aac_stereo_44100_adts.aac.s16le"
);

async fn filtered(name: &str, filters: &str) -> Vec<u8> {
    let output = RemovedOnDrop(
        std::env::temp_dir().join(format!("g2g_m2978_{name}_{}.pcm", std::process::id())),
    );
    let line = format!(
        "filesrc location=\"{}\" ! rawaudioparse format=pcm pcm-format=s16le sample-rate=44100 num-channels=2 ! {filters} ! filesink location=\"{}\"",
        PCM_FIXTURE.replace('\\', "/"),
        output.0.display().to_string().replace('\\', "/"),
    );
    let graph =
        parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e:?}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
    std::fs::read(&output.0).unwrap()
}

fn s16(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f64::from(i16::from_le_bytes(*b)))
        .collect()
}

#[tokio::test]
async fn scales_s16_by_the_track_gain() {
    let original = s16(&std::fs::read(PCM_FIXTURE).unwrap());
    let quieter = s16(&filtered("s16", "rgvolume tags=\"REPLAYGAIN_TRACK_GAIN=-6.5 dB\"").await);
    let scale = 10f64.powf(-6.5 / 20.0);
    assert_eq!(quieter.len(), original.len());
    for (input, output) in original.iter().zip(&quieter) {
        assert!((input * scale - output).abs() <= 0.51, "{input} {output}");
    }
}

#[tokio::test]
async fn limiter_keeps_a_boosted_track_inside_full_scale() {
    // the fixture peaks at 0.0923, so 40 dB takes it to nine times full scale
    let boost = "audioconvert ! audio/x-raw,format=F32LE ! rgvolume pre-amp=40 headroom=60";
    let peak = |bytes: Vec<u8>| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b).abs())
            .fold(0.0, f32::max)
    };
    let boosted = peak(filtered("boosted", boost).await);
    assert!(boosted > 9.0, "{boosted}");
    let limited = peak(filtered("limited", &format!("{boost} ! rglimiter")).await);
    assert!((0.99..=1.0).contains(&limited), "{limited}");
}
