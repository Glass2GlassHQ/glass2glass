// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use g2g_core::runtime::{parse_launch, run_graph, ParseError};
use g2g_core::{AsyncElement, PipelineClock, PropError, PropValue};
use g2g_plugins::appsink::{register_appsink_pull, AppSinkPull};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::fmp4demux::Fmp4Demux;
use g2g_plugins::mp4demux::Mp4Demux;
use g2g_plugins::registry::default_registry;
use g2g_plugins::textencoding::hex_encode;

use dash_fixture::{dash_sink, package, work_dir};
use drm_fixture::{
    cmaf_track, key_pairs, rotating_track, video_source, KEY, KID, SECOND_KEY, TARGET_DURATION_SECS,
};

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const LINK_CAPACITY: usize = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

async fn collect(pull: AppSinkPull) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    while let Some(frame) = pull.pull().await {
        packets.push(frame.domain.as_system_slice().unwrap().to_vec());
    }
    packets
}

// `source` is the launch line up to the appsink
async fn try_launch(source: &str) -> Result<Vec<Vec<u8>>, String> {
    static NEXT_CHANNEL: AtomicUsize = AtomicUsize::new(0);
    let channel = format!("m2831-{}", NEXT_CHANNEL.fetch_add(1, Ordering::Relaxed));
    let pull = register_appsink_pull(&channel);
    let line = format!("{source} ! appsink channel={channel}");
    let graph = parse_launch(&default_registry(), &line).map_err(|e| format!("{line}: {e}"))?;
    let (run, packets) = tokio::join!(run_graph(graph, &ZeroClock, LINK_CAPACITY), collect(pull));
    run.map_err(|e| format!("{line}: {e:?}"))?;
    Ok(packets)
}

async fn launch(source: &str) -> Vec<Vec<u8>> {
    try_launch(source).await.unwrap()
}

fn write_file(dir: &Path, name: &str, track: &[(Vec<u8>, g2g_core::FrameTiming)]) -> String {
    let path = dir.join(name);
    std::fs::write(&path, dash_fixture::concat(track)).unwrap();
    path.to_string_lossy().replace('\\', "/")
}

fn serve(dir: PathBuf) -> String {
    http_routes::serve(move |path| std::fs::read(dir.join(path.trim_start_matches('/'))).ok())
}

#[tokio::test]
async fn qtdemux_decrypts_mp4mux_output_from_a_launch_line() {
    let dir = work_dir("m2831", "qtdemux");
    let clear = write_file(&dir, "clear.mp4", &cmaf_track("none").await);
    let clear_packets = launch(&format!("filesrc location={clear} ! qtdemux")).await;
    assert!(!clear_packets.is_empty());
    for scheme in SCHEMES {
        let file = write_file(&dir, &format!("{scheme}.mp4"), &cmaf_track(scheme).await);
        let one_key = format!("filesrc location={file} ! qtdemux decryption-key={KEY}");
        assert_eq!(
            launch(&one_key).await,
            clear_packets,
            "{scheme} decryption-key"
        );
        let by_kid = format!("filesrc location={file} ! qtdemux decryption-keys={KID}:{KEY}");
        assert_eq!(
            launch(&by_kid).await,
            clear_packets,
            "{scheme} decryption-keys"
        );
        let no_key = format!("filesrc location={file} ! qtdemux");
        assert!(try_launch(&no_key).await.is_err(), "{scheme} without a key");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn qtdemux_decrypts_each_crypto_period_with_the_key_its_kid_names() {
    let dir = work_dir("m2831", "rotation");
    let clear_track = dash_fixture::mux(
        dash_fixture::cmaf_mux(),
        &dash_fixture::aac_caps(),
        &dash_fixture::audio_access_units(drm_fixture::ROTATION_ACCESS_UNITS),
    )
    .await;
    let clear = write_file(&dir, "clear.mp4", &clear_track);
    let clear_packets = launch(&format!("filesrc location={clear} ! qtdemux stream=aac")).await;
    assert_eq!(clear_packets.len(), drm_fixture::ROTATION_ACCESS_UNITS);
    for scheme in SCHEMES {
        let file = write_file(
            &dir,
            &format!("{scheme}.mp4"),
            &rotating_track(scheme).await,
        );
        let both = format!(
            "filesrc location={file} ! qtdemux stream=aac decryption-keys={}",
            key_pairs()
        );
        assert_eq!(launch(&both).await, clear_packets, "{scheme}");
        let first_only =
            format!("filesrc location={file} ! qtdemux stream=aac decryption-keys={KID}:{KEY}");
        assert!(
            try_launch(&first_only).await.is_err(),
            "{scheme}: the second period needs the second key"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn dashsrc_into_fmp4demux_decrypts_from_a_launch_line() {
    let dir = work_dir("m2831", "dash");
    for scheme in ["none", "cenc", "cbcs"] {
        std::fs::create_dir_all(dir.join(scheme)).unwrap();
        let mut sink = dash_sink(&dir.join(scheme), 1, TARGET_DURATION_SECS);
        package(&mut sink, &[cmaf_track(scheme).await]).await;
    }
    let url = serve(dir.clone());
    let clear_packets = launch(&format!("dashsrc location={url}/none/dash.mpd ! fmp4demux")).await;
    assert!(!clear_packets.is_empty());
    for scheme in SCHEMES {
        let line = format!(
            "dashsrc location={url}/{scheme}/dash.mpd ! fmp4demux decryption-keys={KID}:{KEY}"
        );
        assert_eq!(launch(&line).await, clear_packets, "{scheme}");
        let wrong_key = format!(
            "dashsrc location={url}/{scheme}/dash.mpd ! fmp4demux decryption-keys={KID}:{}",
            hex_encode(&SECOND_KEY)
        );
        assert_ne!(
            try_launch(&wrong_key).await.ok(),
            Some(clear_packets.clone()),
            "{scheme} under the wrong key"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn dashsrc_into_fmp4demux_plays_shaka_packager_output_back_to_the_source() {
    let source: Vec<Vec<u8>> = video_source()
        .await
        .1
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect();
    let url = serve(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shaka_dash_cenc"));
    for scheme in SCHEMES {
        let line = format!(
            "dashsrc location={url}/{scheme}/manifest.mpd ! fmp4demux decryption-key={KEY}"
        );
        assert_eq!(launch(&line).await, source, "{scheme}");
    }
}

#[test]
fn malformed_keys_fail_set_property() {
    let set =
        |name: &str, value: &str| Fmp4Demux::new().set_property(name, PropValue::Str(value.into()));
    assert_eq!(set("decryption-key", KEY), Ok(()));
    assert_eq!(set("decryption-key", &KEY[2..]), Err(PropError::Value));
    assert_eq!(set("decryption-key", "zz"), Err(PropError::Value));
    assert_eq!(set("decryption-keys", &format!("{KID}:{KEY}")), Ok(()));
    assert_eq!(set("decryption-keys", ""), Err(PropError::Value));
    assert_eq!(set("decryption-keys", KEY), Err(PropError::Value));
    assert_eq!(
        set("decryption-keys", &format!("{}:{KEY}", &KID[1..])),
        Err(PropError::Value)
    );
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/av_h264_aac.mp4");
    let line = format!(
        "filesrc location={} ! qtdemux decryption-key=00 ! fakesink",
        fixture.to_string_lossy().replace('\\', "/")
    );
    let err = parse_launch(&default_registry(), &line).unwrap_err();
    assert!(
        matches!(&err, ParseError::BadValue { key, .. } if key == "decryption-key"),
        "{err}"
    );
}

#[test]
fn content_keys_come_one_way() {
    let key = PropValue::Str(KEY.into());
    let keys = PropValue::Str(format!("{KID}:{KEY}"));

    let mut shared = Fmp4Demux::new().with_cbcs_key_handle(new_key_handle());
    assert_eq!(
        shared.set_property("decryption-keys", keys.clone()),
        Err(PropError::Value)
    );

    let mut demux = Mp4Demux::new();
    demux.set_property("decryption-key", key.clone()).unwrap();
    assert_eq!(
        demux.set_property("decryption-keys", keys.clone()),
        Err(PropError::Value)
    );
    assert_eq!(demux.set_property("decryption-key", key), Ok(()));
}
