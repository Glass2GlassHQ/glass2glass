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

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{AsyncElement, ByteStreamEncoding, G2gError};
use g2g_plugins::cenc::{new_key_handle, CencKeyHandle};
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::fmp4demux::Fmp4Demux;

use dash_fixture::{dash_sink, package, work_dir};
use drm_fixture::{
    cmaf_track, demux_first_stream, rotating_track, try_demux_first_stream, video_source,
    ByteQueue, KID_BYTES, SECOND_KEY, SECOND_KID, TARGET_DURATION_SECS,
};
use hls_mux_fixture::bytestream;

const KEY_BYTES: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
const SCHEMES: [&str; 2] = ["cenc", "cbcs"];

fn keys(pairs: &[([u8; 16], [u8; 16])]) -> CencKeyHandle {
    let handle = new_key_handle();
    for (kid, key) in pairs {
        handle.lock().unwrap().insert_kid(*kid, *key);
    }
    handle
}

async fn play(dir: &Path, manifest: &str) -> Vec<u8> {
    let served: PathBuf = dir.to_path_buf();
    let url = http_routes::serve(move |path| {
        std::fs::read(served.join(path.trim_start_matches('/'))).ok()
    });
    let mut src = DashSrc::new(format!("{url}/{manifest}"));
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut queue = ByteQueue::default();
    src.run(&mut queue).await.unwrap();
    queue.0.concat()
}

async fn play_package(name: &str, track: Vec<(Vec<u8>, FrameTiming)>) -> Vec<u8> {
    let dir = work_dir("m2799", name);
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    package(&mut sink, &[track]).await;
    let stream = play(&dir, "dash.mpd").await;
    let _ = std::fs::remove_dir_all(&dir);
    stream
}

async fn fmp4demux_access_units(
    stream: &[u8],
    keys: Option<CencKeyHandle>,
) -> Result<Vec<Vec<u8>>, G2gError> {
    let mut demux = match keys {
        Some(keys) => Fmp4Demux::new().with_cbcs_key_handle(keys),
        None => Fmp4Demux::new(),
    };
    demux.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))?;
    let mut out = ByteQueue::default();
    let bytes = Frame::from_system_bytes(stream.to_vec(), FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(bytes), &mut out)
        .await?;
    demux.process(PipelinePacket::Eos, &mut out).await?;
    Ok(out.0)
}

#[tokio::test]
async fn dashsrc_plays_an_encrypted_dashsink_stream_back_to_the_clear_access_units() {
    let clear_stream = play_package("clear", cmaf_track("none").await).await;
    let clear = demux_first_stream(&clear_stream, None).await;
    let clear_from_fmp4demux = fmp4demux_access_units(&clear_stream, None).await.unwrap();
    for scheme in SCHEMES {
        let stream = play_package(scheme, cmaf_track(scheme).await).await;
        let key = || Some(keys(&[(KID_BYTES, KEY_BYTES)]));
        assert_eq!(demux_first_stream(&stream, key()).await, clear, "{scheme}");
        assert_eq!(
            fmp4demux_access_units(&stream, key()).await.unwrap(),
            clear_from_fmp4demux,
            "{scheme} through fmp4demux"
        );
        assert!(try_demux_first_stream(&stream, None).await.is_err());
        assert!(fmp4demux_access_units(&stream, None).await.is_err());
    }
}

#[tokio::test]
async fn dashsrc_plays_each_crypto_period_with_its_own_key() {
    let clear_track = dash_fixture::mux(
        dash_fixture::cmaf_mux(),
        &dash_fixture::aac_caps(),
        &dash_fixture::audio_access_units(drm_fixture::ROTATION_ACCESS_UNITS),
    )
    .await;
    let clear = demux_first_stream(&play_package("rotation-clear", clear_track).await, None).await;
    for scheme in SCHEMES {
        let stream =
            play_package(&format!("rotation-{scheme}"), rotating_track(scheme).await).await;
        let both = keys(&[(KID_BYTES, KEY_BYTES), (SECOND_KID, SECOND_KEY)]);
        assert_eq!(
            demux_first_stream(&stream, Some(both)).await,
            clear,
            "{scheme}"
        );
        let first_only = keys(&[(KID_BYTES, KEY_BYTES)]);
        assert!(
            try_demux_first_stream(&stream, Some(first_only))
                .await
                .is_err(),
            "{scheme}: the second period needs the second key"
        );
    }
}

#[tokio::test]
async fn dashsrc_plays_a_shaka_packager_stream_back_to_the_source_access_units() {
    let source: Vec<Vec<u8>> = video_source()
        .await
        .1
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect();
    for scheme in SCHEMES {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/shaka_dash_cenc")
            .join(scheme);
        let stream = play(&dir, "manifest.mpd").await;
        let key = keys(&[(KID_BYTES, KEY_BYTES)]);
        assert_eq!(
            demux_first_stream(&stream, Some(key)).await,
            source,
            "{scheme}"
        );
        assert!(try_demux_first_stream(&stream, None).await.is_err());
    }
}
