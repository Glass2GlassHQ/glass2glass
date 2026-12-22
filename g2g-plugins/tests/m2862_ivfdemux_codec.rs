// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "mp4-cenc")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

use cenc_fixture::{demux, frame_bytes, try_demux};

const KEY: &str = "00112233445566778899aabbccddeeff";
const KID: &str = "102132435465768798a9bacbdcedfe0f";
const KEY_BYTES: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
const KID_BYTES: [u8; 16] = [
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
];
const VP9: &str = "vp9_320x240.ivf";
const AV1: &str = "av1_321x181.ivf";

struct ZeroClock;

impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

// `filesrc ! ivfdemux ! mp4mux ! filesink`, the muxed file read back
async fn mux_ivf(name: &str, demux_props: &str, mux_props: &str) -> Result<Vec<u8>, String> {
    static NEXT_OUTPUT: AtomicUsize = AtomicUsize::new(0);
    let output = std::env::temp_dir().join(format!(
        "g2g-m2862-{}-{}.mp4",
        std::process::id(),
        NEXT_OUTPUT.fetch_add(1, Ordering::Relaxed)
    ));
    let line = format!(
        "filesrc location=\"{}\" ! ivfdemux {demux_props} ! mp4mux {mux_props} ! filesink location=\"{}\"",
        fixture_path(name).display(),
        output.display()
    )
    .replace('\\', "/");
    let graph = parse_launch(&default_registry(), &line).map_err(|e| format!("{line}: {e}"))?;
    let run = run_graph(graph, &ZeroClock, 4).await;
    let file = std::fs::read(&output);
    let _ = std::fs::remove_file(&output);
    run.map_err(|e| format!("{line}: {e:?}"))?;
    Ok(file.unwrap())
}

#[tokio::test]
async fn an_encrypting_mux_straight_after_ivfdemux_takes_the_file_codec() {
    for name in [VP9, AV1] {
        let clear = frame_bytes(&demux(&mux_ivf(name, "", "").await.unwrap(), &[]).await);
        assert!(!clear[0].is_empty(), "{name}");
        for scheme in ["cenc", "cbcs"] {
            let encryption =
                format!("encryption-scheme={scheme} encryption-key={KEY} encryption-kid={KID}");
            let encrypted = mux_ivf(name, "", &encryption).await.unwrap();
            let decrypted = demux(&encrypted, &[(KID_BYTES, KEY_BYTES)]).await;
            assert_eq!(frame_bytes(&decrypted), clear, "{name} {scheme}");
            assert!(try_demux(&encrypted, &[]).await.is_err(), "{name} {scheme}");
        }
    }
}

#[tokio::test]
async fn a_stream_property_naming_another_codec_fails() {
    assert!(mux_ivf(VP9, "stream=vp9", "").await.is_ok());
    assert!(mux_ivf(VP9, "stream=av1", "").await.is_err());
    assert!(mux_ivf(VP9, "stream=h264", "").await.is_err());
}
