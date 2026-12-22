// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use g2g_core::runtime::{parse_launch, run_graph, Registry};
use g2g_core::PipelineClock;
use g2g_plugins::appsink::{register_appsink_pull, AppSinkPull};
use g2g_plugins::registry::default_registry;

use crate::drm_fixture::{KEY, KID};

const LINK_CAPACITY: usize = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[cfg(not(all(target_os = "windows", feature = "mf-decode")))]
pub(crate) fn registry() -> Registry {
    default_registry()
}

// the auto-plug search has no Media Foundation decoder of its own
#[cfg(all(target_os = "windows", feature = "mf-decode"))]
pub(crate) fn registry() -> Registry {
    use g2g_plugins::mfdecode::MfDecode;
    let mut registry = default_registry();
    registry.register(g2g_core::runtime::ElementFactory::of::<MfDecode>(
        "mfh264dec",
        |_| Box::new(MfDecode::new()),
    ));
    registry
}

async fn collect(pull: AppSinkPull) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    while let Some(frame) = pull.pull().await {
        packets.push(frame.domain.as_system_slice().unwrap().to_vec());
    }
    packets
}

pub(crate) async fn try_run(registry: &Registry, line: &str) -> Result<(), String> {
    let graph = parse_launch(registry, line).map_err(|e| format!("{line}: {e}"))?;
    run_graph(graph, &ZeroClock, LINK_CAPACITY)
        .await
        .map(|_| ())
        .map_err(|e| format!("{line}: {e:?}"))
}

// runs `line` with an `appsink` for each `{sink}` in it, and gives what each one received
pub(crate) async fn try_launch_sinks(line: &str) -> Result<Vec<Vec<Vec<u8>>>, String> {
    static NEXT_CHANNEL: AtomicUsize = AtomicUsize::new(0);
    let mut line = line.to_string();
    let mut collectors = Vec::new();
    while line.contains("{sink}") {
        let channel = format!("launch-{}", NEXT_CHANNEL.fetch_add(1, Ordering::Relaxed));
        collectors.push(tokio::spawn(collect(register_appsink_pull(&channel))));
        line = line.replacen("{sink}", &format!("appsink channel={channel}"), 1);
    }
    if let Err(error) = try_run(&registry(), &line).await {
        for collector in collectors {
            collector.abort();
        }
        return Err(error);
    }
    let mut received = Vec::new();
    for collector in collectors {
        received.push(collector.await.unwrap());
    }
    Ok(received)
}

// `source` is the launch line up to its one appsink
pub(crate) async fn try_launch(source: &str) -> Result<Vec<Vec<u8>>, String> {
    let mut received = try_launch_sinks(&format!("{source} ! {{sink}}")).await?;
    Ok(received.remove(0))
}

// decodebin builds the element after it once to read its caps, which uses up an appsink's channel registration
pub(crate) const APPSINK_SPACER: &str = "identity";

pub(crate) fn launch_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

pub(crate) fn file_uri(path: &Path) -> String {
    format!("file:///{}", launch_path(path).trim_start_matches('/'))
}

pub(crate) async fn launch(source: &str) -> Vec<Vec<u8>> {
    try_launch(source).await.unwrap()
}

pub(crate) fn fixture(name: &str) -> String {
    launch_path(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
}

// av_h264_aac.mp4 encrypted under KEY by GPAC with no senc in the stbl, from tools/gpac-cenc-progressive-fixtures.sh
pub(crate) const GPAC_FILES: [&str; 3] = [
    "gpac_cenc_uuid_psec.mp4",
    "gpac_cbcs_uuid_psec.mp4",
    "gpac_cenc_senc_in_trak.mp4",
];

// av_h264_aac.mp4's tracks muxed by mp4mux under `scheme`, "none" for clear, as the path a launch line takes
pub(crate) async fn av_file(dir: &Path, scheme: &str) -> String {
    let file = dir
        .join(format!("{scheme}.mp4"))
        .to_string_lossy()
        .replace('\\', "/");
    let encryption = match scheme {
        "none" => String::new(),
        scheme => format!("encryption-scheme={scheme} encryption-key={KEY} encryption-kid={KID}"),
    };
    try_launch_sinks(&format!(
        "filesrc location={} ! qtdemux name=d d.video_0 ! m. d.audio_0 ! m. mp4mux name=m {encryption} ! filesink location={file}",
        fixture("av_h264_aac.mp4")
    ))
    .await
    .unwrap();
    file
}
