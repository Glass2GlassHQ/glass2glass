// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M3328: the header `flacenc` patches at the end is patched in its own stream, never in what another element makes of it.
#![cfg(all(feature = "std", feature = "multi-thread"))]

#[path = "common/flac_decode.rs"]
mod flac_decode;

use std::path::PathBuf;

use flac_decode::{decode_flac, pcm_digest};
use g2g_core::runtime::{parse_launch, run_graph, run_graph_threaded};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;
use g2g_plugins::TokioThreadSpawner;

const LINK_CAPACITY: usize = 4;
const SAMPLES: usize = 30_000;
const STREAMINFO_BLOCK: u8 = 0;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[derive(Debug, Clone, Copy)]
enum Runner {
    Cooperative,
    Threaded,
}

struct Files {
    folder: PathBuf,
    pcm: Vec<u8>,
}

impl Files {
    fn new(name: &str) -> Self {
        let folder = std::env::temp_dir().join(format!("g2g-m3328-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let pcm: Vec<u8> = (0..SAMPLES)
            .flat_map(|index| {
                let turn = index as f64 / 48_000.0 * std::f64::consts::TAU;
                (((turn * 440.0).sin() * 12_000.0) as i16).to_le_bytes()
            })
            .collect();
        let files = Self { folder, pcm };
        std::fs::write(files.folder.join("input.raw"), &files.pcm).unwrap();
        files
    }

    fn path(&self, name: &str) -> String {
        self.folder.join(name).to_string_lossy().replace('\\', "/")
    }

    // the file that `line` writes behind `flacenc`
    async fn encoded(&self, runner: Runner, line: &str) -> Vec<u8> {
        let encode = format!(
            "filesrc location={} ! rawaudioparse pcm-format=S16LE sample-rate=48000 num-channels=1 ! flacenc",
            self.path("input.raw")
        );
        self.written(runner, &format!("{encode} ! {line}")).await
    }

    async fn written(&self, runner: Runner, line: &str) -> Vec<u8> {
        let output = self.path("output");
        let line = format!("{line} ! filesink location={output}");
        let graph = parse_launch(&default_registry(), &line).unwrap();
        let run = match runner {
            Runner::Cooperative => run_graph(graph, &ZeroClock, LINK_CAPACITY).await,
            Runner::Threaded => {
                run_graph_threaded(graph, &ZeroClock, LINK_CAPACITY, &TokioThreadSpawner).await
            }
        };
        run.unwrap_or_else(|error| panic!("{runner:?} {line}: {error:?}"));
        std::fs::read(output).unwrap()
    }

    fn assert_patched(&self, flac: &[u8], what: &str) {
        let decoded = decode_flac(flac);
        assert!(decoded.pcm == self.pcm, "{what}: other samples");
        assert_eq!(decoded.blocks[0].0, STREAMINFO_BLOCK, "{what}");
        assert_eq!(decoded.info.sample_count as usize, SAMPLES, "{what}");
        assert_eq!(decoded.info.pcm_digest, pcm_digest(&self.pcm), "{what}");
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

const RUNNERS: [Runner; 2] = [Runner::Cooperative, Runner::Threaded];

#[tokio::test]
async fn elements_that_pass_the_stream_on_pass_the_patch_on() {
    let files = Files::new("kept");
    for runner in RUNNERS {
        for line in [
            "identity",
            "flacparse",
            "capssetter caps=audio/x-flac",
            "tee name=t t. ! fakesink t.",
            "input-selector",
            "flactag tags=\"artist=Someone\"",
            // 64 KiB are held back until the end
            "apev2mux tags=\"artist=Someone\"",
        ] {
            let what = format!("{runner:?} {line}");
            let written = files.encoded(runner, line).await;
            let tag_start = written
                .windows(8)
                .position(|window| window == b"APETAGEX")
                .unwrap_or(written.len());
            files.assert_patched(&written[..tag_start], &what);
        }
    }
}

#[tokio::test]
async fn a_tag_in_front_moves_the_patch() {
    let files = Files::new("moved");
    for runner in RUNNERS {
        let written = files
            .encoded(runner, "id3v2mux tags=\"artist=Someone\"")
            .await;
        assert!(written.starts_with(b"ID3"));
        let payload = written
            .windows(4)
            .position(|window| window == b"fLaC")
            .unwrap();
        files.assert_patched(&written[payload..], &format!("{runner:?}"));
    }
}

#[tokio::test]
async fn another_stream_is_not_patched() {
    let files = Files::new("gdp");
    for runner in RUNNERS {
        let payloaded = files.encoded(runner, "gdppay").await;
        std::fs::write(files.folder.join("stream.gdp"), payloaded).unwrap();
        let line = format!("filesrc location={} ! gdpdepay", files.path("stream.gdp"));
        let flac = files.written(runner, &line).await;
        let decoded = decode_flac(&flac);
        assert!(decoded.pcm == files.pcm, "{runner:?}: other samples");
    }
}

#[cfg(feature = "aes")]
#[tokio::test]
async fn encrypted_bytes_are_not_patched() {
    const KEY: &str = "key=000102030405060708090a0b0c0d0e0f iv=000102030405060708090a0b0c0d0e0f per-buffer-padding=false";
    let files = Files::new("aes");
    for runner in RUNNERS {
        let encrypted = files.encoded(runner, &format!("aesenc {KEY}")).await;
        std::fs::write(files.folder.join("stream.aes"), encrypted).unwrap();
        let line = format!(
            "filesrc location={} ! aesdec {KEY}",
            files.path("stream.aes")
        );
        let flac = files.written(runner, &line).await;
        let decoded = decode_flac(&flac);
        assert!(decoded.pcm == files.pcm, "{runner:?}: other samples");
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]
#[tokio::test]
async fn decoded_sound_is_not_patched() {
    let files = Files::new("decoded");
    for runner in RUNNERS {
        let pcm = files.encoded(runner, "ffmpegaudiodec").await;
        assert!(pcm == files.pcm, "{runner:?}: other samples");
    }
}

// a muxed pad's stream is not the muxer's output
#[tokio::test]
async fn a_muxed_file_is_not_patched_by_a_track() {
    let files = Files::new("muxed");
    for runner in RUNNERS {
        for (muxer, demuxer) in [
            ("matroskamux", "matroskademux name=d d.audio_0"),
            ("oggmux", "oggdemux stream=flac"),
            ("eflvmux", "flvdemux name=d d.audio_0"),
        ] {
            let muxed = files.encoded(runner, muxer).await;
            std::fs::write(files.folder.join("muxed"), muxed).unwrap();
            let line = format!("filesrc location={} ! {demuxer}", files.path("muxed"));
            let decoded = decode_flac(&files.written(runner, &line).await);
            assert!(
                decoded.pcm == files.pcm,
                "{runner:?} {muxer}: other samples"
            );
        }
    }
}

#[tokio::test]
async fn a_stream_with_missing_bytes_is_not_patched() {
    let files = Files::new("cut");
    for runner in RUNNERS {
        let closed = files.encoded(runner, "valve drop=true").await;
        assert!(closed.is_empty(), "{runner:?}: {} bytes", closed.len());

        let whole = files.encoded(runner, "identity").await;
        let trimmed = files.encoded(runner, "trim start=200000000").await;
        assert!(!trimmed.is_empty(), "{runner:?}");
        assert!(trimmed.len() < whole.len(), "{runner:?}");
        assert!(whole.ends_with(&trimmed), "{runner:?}");
    }
}
