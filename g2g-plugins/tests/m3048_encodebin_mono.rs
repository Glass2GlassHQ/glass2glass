// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(feature = "ffmpeg", all(feature = "opus", feature = "aac-decode")))]

use std::path::Path;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

// mono, which a transport stream says only in its audio frames
const MONO_AAC: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/aac_48000.ts");

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// what `encoder` writes for the decoded mono source
async fn encoded(encoder: &str, name: &str) -> Vec<u8> {
    let output = std::env::temp_dir().join(format!("g2g-m3048-{}-{name}", std::process::id()));
    let slashed = |path: &Path| path.to_str().expect("a UTF-8 path").replace('\\', "/");
    let line = format!(
        "filesrc location={} ! decodebin ! {encoder} ! filesink location={}",
        slashed(Path::new(MONO_AAC)),
        slashed(&output)
    );
    let graph = parse_launch(&default_registry(), &line)
        .unwrap_or_else(|error| panic!("`{line}` does not parse: {error}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|error| panic!("`{line}` fails: {error:?}"));
    let bytes = std::fs::read(&output).expect("the encoded stream");
    std::fs::remove_file(&output).expect("the output is removed");
    bytes
}

async fn assert_channels(encoder: &str, profile: &str) {
    let encodebin = async |channels: &str| {
        encoded(
            &format!("encodebin profile=\"{profile}{channels}\""),
            &format!("{encoder}{channels}"),
        )
        .await
    };
    let unpinned = encodebin("").await;
    assert!(!unpinned.is_empty());
    assert!(
        unpinned == encodebin(",channels=1").await,
        "{encoder} does not encode the mono source in mono"
    );
    assert!(
        unpinned != encodebin(",channels=2").await,
        "{encoder} ignores the channel count of the profile"
    );
}

#[cfg(feature = "opus")]
#[tokio::test]
async fn opus_keeps_the_mono_the_decoder_finds() {
    assert_channels("opusenc", "audio/x-opus").await;
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn aac_keeps_the_mono_the_decoder_finds() {
    assert_channels("avenc_aac", "audio/mpeg,mpegversion=4").await;
}
