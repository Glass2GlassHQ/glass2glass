// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "mp4-cenc")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{G2gError, PipelineClock};
use g2g_plugins::registry::default_registry;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const CLEAR: &str = "h265_320x192_tiles_2x2_gpac.mp4";
// tools/h265-tiles-fixture.sh: GPAC's cecrypt encrypts each tile sample whole and the base's by subsample
const CENC: &str = "h265_320x192_tiles_2x2_cenc_gpac.mp4";
const CBCS: &str = "h265_320x192_tiles_2x2_cbcs_gpac.mp4";
const CENC_FRAGMENTED: &str = "h265_320x192_tiles_2x2_cenc_frag_gpac.mp4";
const KEYS: &str =
    "decryption-keys=279926496a7f5d25da69f2b3b2799a7f:ccc0f2b3b279926496a7f5d25da692f6";

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

async fn demuxed(name: &str, demuxer: &str) -> Result<Vec<u8>, G2gError> {
    let element = demuxer.split(' ').next().unwrap();
    let output = std::env::temp_dir().join(format!(
        "g2g-m2932-{}-{element}-{name}.hevc",
        std::process::id()
    ));
    let line = format!(
        "filesrc location={FIXTURES}/{name} ! {demuxer} ! filesink location={}",
        output.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4).await?;
    let stream = std::fs::read(&output).unwrap();
    std::fs::remove_file(&output).unwrap();
    Ok(stream)
}

#[tokio::test]
async fn an_encrypted_tile_set_decrypts_to_the_clear_one() {
    let clear = demuxed(CLEAR, "qtdemux").await.unwrap();
    for name in [CENC, CBCS, CENC_FRAGMENTED] {
        let decrypted = demuxed(name, &format!("qtdemux {KEYS}")).await.unwrap();
        assert!(decrypted == clear, "{name}");
    }
    let decrypted = demuxed(CENC_FRAGMENTED, &format!("fmp4demux {KEYS}"))
        .await
        .unwrap();
    assert!(decrypted == clear, "fmp4demux");
}

#[tokio::test]
async fn an_encrypted_tile_set_without_its_key_fails() {
    for (name, demuxer) in [(CENC, "qtdemux"), (CENC_FRAGMENTED, "fmp4demux")] {
        assert!(demuxed(name, demuxer).await.is_err(), "{demuxer}");
    }
}
