// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, mux_ts, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, mux, ADTS_FRAME};

use g2g_core::element::AsyncElement;
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{ByteStreamEncoding, G2gError};
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::tsmuxn::TsMux;

const GOPS: usize = 3;

// returns the index of the frame that failed, with the end of the stream counted last
async fn first_failure(name: &str, frames: &[(Vec<u8>, FrameTiming)]) -> Option<usize> {
    let dir = std::env::temp_dir().join(format!("g2g-m2893-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let at = |file: &str| dir.join(file).to_string_lossy().into_owned();
    let mut sink = HlsSink::new(at("seg%05d.ts"))
        .with_playlist_location(at("index.m3u8"))
        .with_target_duration(1);
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    let packets = frames
        .iter()
        .map(|(bytes, timing)| frame(bytes.clone(), *timing))
        .chain([PipelinePacket::Eos]);
    let mut failed_at = None;
    for (index, packet) in packets.enumerate() {
        if let Err(error) = sink.process(packet, &mut NullSink).await {
            assert!(matches!(error, G2gError::CapsMismatch));
            failed_at = Some(index);
            break;
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    failed_at
}

#[tokio::test]
async fn a_later_segment_without_an_sps_fails() {
    let mut units = synthetic_aus(GOPS);
    assert_eq!(first_failure("sps", &mux_ts(&units).await).await, None);

    let without_sps = units[1].0.clone();
    units[GOP].0 = without_sps;
    assert_eq!(
        first_failure("no-sps", &mux_ts(&units).await).await,
        Some(2 * GOP),
        "the second segment closes at the third keyframe"
    );
}

#[tokio::test]
async fn an_audio_only_stream_needs_no_sps() {
    let units: Vec<_> = synthetic_aus(GOPS)
        .into_iter()
        .map(|(_, timing)| (ADTS_FRAME.to_vec(), timing))
        .collect();
    let ts = mux(TsMux::new(1), &aac_caps(), &units).await;
    assert!(!ts.is_empty());
    assert_eq!(first_failure("audio", &ts).await, None);
}
