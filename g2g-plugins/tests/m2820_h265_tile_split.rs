// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/annexb.rs"]
mod annexb;

use std::ffi::c_void;
use std::sync::Mutex;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::appsink::set_appsink_callback;
use g2g_plugins::registry::default_registry;

use annexb::nal_payloads;

// tools/h265-tiles-fixture.sh: ten pictures of a 2x2 grid, one slice per tile
const FIXTURE: &str = "h265_320x192_tiles_2x2.hevc";
const PICTURES: usize = 10;
const TILES: usize = 4;
const LAST_VCL_TYPE: u8 = 31;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[derive(Default)]
struct Recorder {
    frames: Vec<Vec<u8>>,
}

extern "C" fn record(data: *const u8, len: usize, _pts_ns: u64, user: *mut c_void) {
    // SAFETY: `user` is the &Mutex<Recorder> registered for the channel, alive for the whole run.
    let recorder = unsafe { &*(user as *const Mutex<Recorder>) };
    if data.is_null() && len == 0 {
        return;
    }
    // SAFETY: appsink passes `len` readable bytes for the call.
    let bytes = unsafe { std::slice::from_raw_parts(data, len) }.to_vec();
    recorder.lock().unwrap().frames.push(bytes);
}

fn nal_type(nal: &[u8]) -> u8 {
    (nal[0] >> 1) & 0x3F
}

#[tokio::test]
async fn tiles_and_base_carry_every_nal_unit_of_the_stream() {
    let fixture = format!("{}/tests/fixtures/{FIXTURE}", env!("CARGO_MANIFEST_DIR"));
    let channels: Vec<String> = (0..=TILES).map(|port| format!("m2820-{port}")).collect();
    let recorders: Vec<Box<Mutex<Recorder>>> = channels
        .iter()
        .map(|_| Box::new(Mutex::new(Recorder::default())))
        .collect();
    for (channel, recorder) in channels.iter().zip(&recorders) {
        let user = (&**recorder as *const Mutex<Recorder>) as *mut c_void;
        set_appsink_callback(channel, record, user);
    }
    let branches: String = channels
        .iter()
        .enumerate()
        .map(|(port, channel)| format!(" s.src_{port} ! appsink channel={channel}"))
        .collect();
    let line = format!("filesrc location={fixture} ! h265parse ! h265tilesplit name=s{branches}");
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
    let outputs: Vec<Vec<Vec<u8>>> = recorders
        .iter()
        .map(|recorder| recorder.lock().unwrap().frames.clone())
        .collect();

    for frames in &outputs {
        assert_eq!(frames.len(), PICTURES);
    }
    let base_nals: Vec<Vec<u8>> = outputs[0].iter().flat_map(|au| nal_payloads(au)).collect();
    assert!(base_nals.iter().all(|nal| nal_type(nal) > LAST_VCL_TYPE));
    let stream = std::fs::read(&fixture).unwrap();
    let source_nals = nal_payloads(&stream);
    let first_slices = source_nals
        .iter()
        .filter(|nal| nal_type(nal) <= LAST_VCL_TYPE);
    for (tile, slice) in first_slices.take(TILES).enumerate() {
        assert_eq!(
            nal_payloads(&outputs[tile + 1][0]),
            std::slice::from_ref(slice),
            "tile {tile}"
        );
    }
    let mut routed: Vec<Vec<u8>> = outputs
        .iter()
        .flatten()
        .flat_map(|au| nal_payloads(au))
        .collect();
    let mut expected = source_nals.clone();
    routed.sort_unstable();
    expected.sort_unstable();
    assert_eq!(routed, expected);
}
