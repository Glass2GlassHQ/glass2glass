// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[path = "annexb.rs"]
pub(crate) mod annexb;
#[path = "http_routes.rs"]
mod http_routes;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use g2g_core::PipelineClock;

use annexb::nal_payloads;

// the 2x2 grid of every clip tools/h265-tiles-fixture.sh writes
pub(crate) const TILES: usize = 4;
const LAST_VCL_TYPE: u8 = 31;

pub(crate) struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

pub(crate) fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[derive(Clone, Default)]
pub(crate) struct Requests(Arc<Mutex<Vec<String>>>);

impl Requests {
    pub(crate) fn starting_with(&self, prefix: &str) -> usize {
        let paths = self.0.lock().unwrap();
        paths.iter().filter(|path| path.starts_with(prefix)).count()
    }
}

// `on_request` runs before the answer is sent
pub(crate) fn serve(
    dir: &Path,
    manifest: &str,
    on_request: impl Fn(&str) + Send + 'static,
) -> (String, Requests) {
    let requests = Requests::default();
    let (dir, seen) = (dir.to_path_buf(), requests.clone());
    let origin = http_routes::serve(move |path| {
        seen.0.lock().unwrap().push(path.to_string());
        on_request(path);
        std::fs::read(dir.join(path.trim_start_matches('/'))).ok()
    });
    (format!("{origin}/{manifest}"), requests)
}

// each picture's slices, tiles in raster order
pub(crate) fn pictures(stream: &[u8]) -> Vec<Vec<Vec<u8>>> {
    let slices: Vec<Vec<u8>> = nal_payloads(stream)
        .into_iter()
        .filter(|nal| (nal[0] >> 1) & 0x3F <= LAST_VCL_TYPE)
        .collect();
    slices.chunks(TILES).map(<[Vec<u8>]>::to_vec).collect()
}
