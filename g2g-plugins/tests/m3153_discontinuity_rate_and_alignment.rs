// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "mp4-cenc",
    feature = "dash",
    feature = "hls",
    feature = "aac-decode"
))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_discontinuity.rs"]
mod hls_discontinuity;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::{SeekController, SourceLoop};
use g2g_core::{Seek, Segment};
use g2g_plugins::hlssrc::HlsSrc;

use collect_sink::CollectSink;
use dash_fixture::work_dir;
use hls_discontinuity::{
    assert_plays_segments, complete_playlist, DISCONTINUITY, MAIN, OTHER_PIDS, SEGMENT_NS, STREAMS,
};
use separate_audio::presented_frames;

#[tokio::test]
async fn a_seek_at_double_speed_keeps_its_speed_over_a_discontinuity() {
    let dir = work_dir("m3153", "rate");
    let uri = complete_playlist(&dir, &[MAIN, MAIN, DISCONTINUITY, OTHER_PIDS]);
    let controller = SeekController::new();
    let _answer = controller.seek(Seek {
        rate: 2.0,
        ..Seek::flush_to(0)
    });
    let mut source = HlsSrc::new(uri).with_seek(controller);
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    source.run(&mut sink).await.unwrap();
    let segments: Vec<Segment> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::Segment(segment) => Some(*segment),
            _ => None,
        })
        .collect();
    let paces: Vec<(f64, u64)> = segments
        .iter()
        .map(|segment| (segment.rate, segment.base))
        .collect();
    assert_eq!(paces, [(2.0, 0), (2.0, SEGMENT_NS)]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn tsparse_sends_a_short_group_ahead_of_a_discontinuity() {
    let dir = work_dir("m3153", "alignment");
    // each segment leaves packets over in groups of 7
    let uri = complete_playlist(
        &dir,
        &[MAIN, DISCONTINUITY, OTHER_PIDS, DISCONTINUITY, MAIN],
    );
    for set_timestamps in [false, true] {
        for (stream, kind, count) in STREAMS {
            let line = format!(
                "hlssrc location={uri} ! tsparse alignment=7 set-timestamps={set_timestamps} \
                 ! tsdemux stream={stream} ! {{sink}}"
            );
            let presented = presented_frames(&line).await;
            assert_plays_segments(&presented[kind], &[0, 1, 2], count);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
