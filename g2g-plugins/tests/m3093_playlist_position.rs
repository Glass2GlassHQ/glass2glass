// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use std::path::{Path, PathBuf};

use g2g_core::runtime::{parse_launch, run_graph_mutable, MutationError};
use g2g_core::{PipelineClock, PropError, PropValue};
use g2g_plugins::appsink::register_appsink_pull;
use g2g_plugins::registry::default_registry;

use launch::{file_uri, fixture};

const ITEMS: usize = 2;
const LINK_CAPACITY: usize = 1;
// the fixture has a LIST chunk ahead of its samples
const WAV_SAMPLES_OFFSET: usize = 78;
// `filesrc` reads this file in more buffers than `appsink` and the links can hold
const SAMPLE_BYTES: u32 = 4 * 1024 * 1024;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn write_silent_wav() -> PathBuf {
    let mut wav = std::fs::read(fixture("sine_8k_mono_s16le.wav")).unwrap();
    wav.truncate(WAV_SAMPLES_OFFSET);
    let riff_size = WAV_SAMPLES_OFFSET as u32 - 8 + SAMPLE_BYTES;
    wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
    wav[WAV_SAMPLES_OFFSET - 4..].copy_from_slice(&SAMPLE_BYTES.to_le_bytes());
    wav.resize(WAV_SAMPLES_OFFSET + SAMPLE_BYTES as usize, 0);
    let path = std::env::temp_dir().join(format!("g2g-m3093-{}.wav", std::process::id()));
    std::fs::write(&path, wav).unwrap();
    path
}

// the distinct positions read between one frame and the next
async fn positions(file: &Path, iterations: u32, frames: usize) -> Vec<(u64, u64)> {
    let uri = file_uri(file);
    let channel = format!("m3093-{iterations}");
    let pull = register_appsink_pull(&channel);
    let line = format!(
        "uriplaylistbin name=list uris=\"{uri} {uri}\" iterations={iterations} ! appsink channel={channel}"
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    let (mutator, run) = run_graph_mutable(graph, &ZeroClock, LINK_CAPACITY);
    let reader = async {
        let refused = mutator.set_property("list", "current-uri-index", PropValue::Uint(1));
        assert_eq!(
            refused.await,
            Err(MutationError::PropertyRejected(PropError::ReadOnly))
        );
        let mut seen = Vec::new();
        for _ in 0..frames {
            if pull.pull().await.is_none() {
                break;
            }
            let mut position = Vec::new();
            for name in [
                "current-iteration",
                "current-uri-index",
                "current-iteration",
            ] {
                match mutator.get_property("list", name).await {
                    Ok(Some(PropValue::Uint(value))) => position.push(value),
                    // the last frames are pulled after the source has ended
                    Err(MutationError::GraphEnded) => return seen,
                    other => panic!("{name}: {other:?}"),
                }
            }
            // the list can move on between two reads
            if position[0] == position[2] {
                seen.push((position[0], position[1]));
            }
        }
        seen
    };
    let mut reader = std::pin::pin!(reader);
    let mut seen = tokio::select! {
        seen = &mut reader => seen,
        ended = run => {
            ended.unwrap();
            reader.await
        }
    };
    seen.dedup();
    seen
}

#[tokio::test]
async fn a_running_list_reports_its_item_and_iteration() {
    let file = write_silent_wav();
    assert_eq!(
        positions(&file, 2, usize::MAX).await,
        [(0, 0), (0, 1), (1, 0), (1, 1)]
    );
    // gst reports iteration 0 throughout an endless list
    let endless = positions(&file, 0, 300).await;
    assert!(endless.len() > ITEMS, "{endless:?}");
    assert!(endless.iter().all(|(iteration, _)| *iteration == 0));
    std::fs::remove_file(&file).unwrap();
}
