// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::path::Path;

use g2g_core::frame::FrameTiming;
use g2g_core::{MultiInputElement, PropValue};
use g2g_plugins::dashsink::DashSink;

use crate::dash_fixture::{dash_sink, ADTS_FRAME};
use crate::hls_mux_fixture::{frame, NullSink};

pub(crate) const TARGET_DURATION_SECS: u64 = 1;
pub(crate) const CHUNK_DURATION_MS: u64 = 200;
const LOOPBACK: &str = "127.0.0.1";

pub(crate) fn low_latency_sink(dir: &Path, inputs: usize) -> (DashSink, u16) {
    let port = std::net::TcpListener::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut sink = dash_sink(dir, inputs, TARGET_DURATION_SECS);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("low-latency", PropValue::Bool(true)),
        ("http-address", PropValue::Str(LOOPBACK.into())),
        ("http-port", PropValue::Uint(u64::from(port))),
    ] {
        sink.set_property(name, value).unwrap();
    }
    (sink, port)
}

// every input's frames in presentation order, as a live pipeline delivers them
pub(crate) async fn feed_interleaved(sink: &mut DashSink, inputs: &[Vec<(Vec<u8>, FrameTiming)>]) {
    let mut frames: Vec<(usize, &(Vec<u8>, FrameTiming))> = inputs
        .iter()
        .enumerate()
        .flat_map(|(input, frames)| frames.iter().map(move |frame| (input, frame)))
        .collect();
    frames.sort_by_key(|(_, (_, timing))| timing.pts_ns);
    for (input, (bytes, timing)) in frames {
        sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
}

pub(crate) fn aac_access_units(first_pts_ns: u64, seconds: u64) -> Vec<(Vec<u8>, FrameTiming)> {
    const SAMPLES_PER_FRAME: u64 = 1024;
    const SAMPLE_RATE: u64 = 48_000;
    let start_ns = |index: u64| index * SAMPLES_PER_FRAME * 1_000_000_000 / SAMPLE_RATE;
    (0..seconds * SAMPLE_RATE / SAMPLES_PER_FRAME)
        .map(|index| {
            let pts_ns = first_pts_ns + start_ns(index);
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: start_ns(index + 1) - start_ns(index),
                keyframe: true,
                ..FrameTiming::default()
            };
            (ADTS_FRAME.to_vec(), timing)
        })
        .collect()
}
