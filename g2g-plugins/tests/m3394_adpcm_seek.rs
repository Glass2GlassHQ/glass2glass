// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::Seek;

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{fixture, passes_of};

// ffmpeg -f lavfi -i "aevalsrc=0.4*sin(2*PI*(200+150*t)*t):s=8000:d=3" -c:a adpcm_ima_wav, 1024-byte blocks of 0.255 s
const FIXTURE: &str = "ima_adpcm_mono_8000.wav";
const TARGET_NS: u64 = 1_700_000_000;
const SAMPLES_AFTER_TARGET: usize = 10_000;
const BYTES_PER_SAMPLE: usize = 2;

#[tokio::test]
async fn a_seek_decodes_whole_blocks() {
    // a read size that no block boundary falls on
    let line = format!(
        "filesrc location={} blocksize=1500 ! wavparse ! adpcmdec ! {{sink}}",
        fixture(FIXTURE)
    );
    let whole = passes_of(&line, &[]).await.unwrap()[0].bytes();
    let passes = passes_of(&line, &[Seek::flush_to(TARGET_NS)]).await;
    let sought = passes.unwrap().last().unwrap().bytes();
    assert!(sought.len() >= SAMPLES_AFTER_TARGET * BYTES_PER_SAMPLE);
    assert!(
        whole.ends_with(&sought),
        "the samples after the seek differ from an uninterrupted decode"
    );
}
