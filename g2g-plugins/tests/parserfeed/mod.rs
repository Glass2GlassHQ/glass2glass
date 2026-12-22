// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::path::Path;

use g2g_core::frame::Frame;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{AsyncElement, AudioFormat, Caps, FrameTiming, PipelineClock, PipelinePacket};
use g2g_plugins::registry::default_registry;
use g2g_plugins::typefind::elementary_audio_caps;

#[path = "../common/collect_sink.rs"]
pub(crate) mod collect_sink;
use collect_sink::CollectSink;

#[derive(Default)]
pub(crate) struct Captured {
    pub(crate) caps: Vec<Caps>,
    pub(crate) frames: Vec<Frame>,
}

impl From<CollectSink> for Captured {
    fn from(sink: CollectSink) -> Self {
        let mut captured = Captured::default();
        for packet in sink.packets {
            match packet {
                PipelinePacket::CapsChanged(caps) => captured.caps.push(caps),
                PipelinePacket::DataFrame(frame) => captured.frames.push(frame),
                _ => {}
            }
        }
        captured
    }
}

impl Captured {
    pub(crate) fn sizes(&self) -> Vec<usize> {
        self.frames
            .iter()
            .map(|frame| frame.domain.as_system_slice().unwrap().len())
            .collect()
    }
}

// the elementary stream `bytes` through `parser`, in pieces short enough that headers straddle them
pub(crate) async fn feed(
    parser: &mut impl AsyncElement,
    format: AudioFormat,
    bytes: &[u8],
) -> Captured {
    const PIECE_LEN: usize = 397;
    parser
        .configure_pipeline(&elementary_audio_caps(format))
        .unwrap();
    let mut out = CollectSink::default();
    for piece in bytes.chunks(PIECE_LEN) {
        let frame = Frame::from_system_bytes(piece.to_vec(), FrameTiming::default(), 0);
        parser
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    parser.process(PipelinePacket::Eos, &mut out).await.unwrap();
    out.into()
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

pub(crate) async fn run_line(line: &str) {
    let graph = parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("{line}: {e:?}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
}

pub(crate) fn slashed(path: &Path) -> String {
    path.display().to_string().replace('\\', "/")
}

// `source` through `parser` into Matroska and back out as an elementary stream
pub(crate) async fn through_matroska(source: &Path, parser: &str, stream: &str) -> Vec<u8> {
    let matroska = std::env::temp_dir().join(format!("g2g_{stream}_{}.mka", std::process::id()));
    let elementary = matroska.with_extension(stream);
    run_line(&format!(
        "filesrc location=\"{}\" ! {parser} ! matroskamux ! filesink location=\"{}\"",
        slashed(source),
        slashed(&matroska)
    ))
    .await;
    run_line(&format!(
        "filesrc location=\"{}\" ! matroskademux stream={stream} ! {parser} ! filesink location=\"{}\"",
        slashed(&matroska),
        slashed(&elementary)
    ))
    .await;
    let carried = std::fs::read(&elementary).unwrap();
    for path in [matroska, elementary] {
        std::fs::remove_file(path).unwrap();
    }
    carried
}
