// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::time::ns_to_ticks;
use g2g_core::{Seek, SeekFlags, SeekType};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{passes_of, Pass};

const SAMPLE_RATE: u32 = 48_000;
const BUFFER_SAMPLES: u32 = 480;
const SAMPLES: u32 = 2 * SAMPLE_RATE;
const FRAME_LEN: usize = 4;
const TARGET_NS: u64 = 1_200_000_000;
const STOP_NS: u64 = 1_500_000_000;

fn sample_at(time_ns: u64) -> usize {
    ns_to_ticks(time_ns, SAMPLE_RATE) as usize
}

// the samples a sink presents, which can start inside the first buffer
fn presented(pass: &Pass) -> Vec<u8> {
    let first = sample_at(pass.segment.start) - sample_at(pass.frames[0].0);
    let mut bytes = pass.bytes().split_off(first * FRAME_LEN);
    if let Some(stop_ns) = pass.segment.stop {
        bytes.truncate(sample_at(stop_ns - pass.segment.start) * FRAME_LEN);
    }
    bytes
}

#[tokio::test]
async fn aiff_and_au_files_seek_to_the_sample() {
    for (mux, parse) in [
        ("aiffmux", "aiffparse"),
        ("avmux_au", "auparse"),
        ("wavenc", "wavparse"),
    ] {
        let path = std::env::temp_dir().join(format!("g2g-m3399-{}.{mux}", std::process::id()));
        let location = path.to_string_lossy().replace('\\', "/");
        let write = format!(
            "audiotestsrc num-buffers={} samplesperbuffer={BUFFER_SAMPLES} \
             ! audio/x-raw,format=S16LE,rate={SAMPLE_RATE},channels=2 ! {mux} ! filesink location={location}",
            SAMPLES / BUFFER_SAMPLES
        );
        let graph = parse_launch(&default_registry(), &write)
            .unwrap_or_else(|e| panic!("parses `{write}`: {e}"));
        run_graph(graph, &WallClock::new(), 4).await.unwrap();

        let line = format!("filesrc location={location} blocksize=5001 ! {parse} ! {{sink}}");
        let whole = passes_of(&line, &[]).await.unwrap()[0].bytes();
        assert_eq!(whole.len(), SAMPLES as usize * FRAME_LEN, "{parse}");
        let to_the_end = Seek::flush_to(TARGET_NS);
        let turn = |flags| Seek {
            flags: flags | SeekFlags::SEGMENT,
            stop_type: SeekType::Set,
            stop: STOP_NS,
            ..to_the_end
        };
        let from = sample_at(TARGET_NS) * FRAME_LEN;
        let until = sample_at(STOP_NS) * FRAME_LEN;
        let seeks = [turn(SeekFlags::FLUSH), turn(SeekFlags::NONE), to_the_end];
        let passes = passes_of(&line, &seeks).await.unwrap();
        let [first, second, last] = &passes[..] else {
            panic!("{parse}: {} passes", passes.len());
        };
        assert!(presented(first) == whole[from..until], "{parse}");
        assert!(presented(second) == whole[from..until], "{parse}");
        assert!(presented(last) == whole[from..], "{parse}");
        assert_eq!(second.segment.base, STOP_NS - TARGET_NS, "{parse}");
        let _ = std::fs::remove_file(&path);
    }
}
