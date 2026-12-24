// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "mp4-cenc",
    feature = "dash",
    feature = "hls",
    feature = "aac-decode",
    any(
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "windows", feature = "mf-decode")
    )
))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use g2g_core::runtime::{attach_seek_controller, parse_launch};

use g2g_plugins::mpd::{write_mpd, SegmentSource};

use dash_fixture::{read_mpd, work_dir};
use launch::{file_uri, fixture, registry};
use separate_audio::{
    assert_plays_in_time, first_frames, late_video_tracks, package, package_hls, playbin_line,
    CONTAINERS,
};

#[tokio::test]
async fn playbin_plays_a_separate_audio_rendition_in_time_with_the_video() {
    let tracks = late_video_tracks().await;
    for encoding in CONTAINERS {
        let dir = work_dir("m2912", &format!("playbin-{encoding:?}"));
        let uri = package_hls(&dir, encoding, &tracks, &["en"]).await;
        assert_plays_in_time(&uri, &tracks).await;
        let mut graph = parse_launch(&registry(), &format!("playbin uri={uri}")).unwrap();
        attach_seek_controller(&mut graph).expect("both sources take the seek");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ffprobe 8 reads start_time=0.200000 for the video, from tools/shaka-late-video-fixture.sh, and the first sound past the AAC priming is at 0
const SHAKA_LATENESS_NS: u64 = 200_000_000;
const ROUNDING_NS: u64 = 1_000;

#[tokio::test]
async fn playbin_applies_the_edit_lists_of_a_playlist() {
    let master = fixture("shaka_late_video/master.m3u8");
    let uri = file_uri(std::path::Path::new(&master));
    let first = first_frames(&playbin_line(&uri)).await;
    assert!(
        (first["video"].running_ns - first["audio"].running_ns).abs_diff(SHAKA_LATENESS_NS)
            <= ROUNDING_NS,
        "{first:?}"
    );
}

#[tokio::test]
async fn media_ahead_of_its_period_is_not_presented() {
    const AHEAD_NS: u64 = 100_000_000;
    let tracks = late_video_tracks().await;
    for encoding in CONTAINERS {
        let dir = work_dir("m2912", &format!("ahead-{encoding:?}"));
        let uri = package(&dir, encoding, &tracks, &["eng"]).await;
        let line = playbin_line(&uri);
        let whole = first_frames(&line).await["audio"];
        let mut mpd = read_mpd(&dir);
        let audio = &mut mpd.periods[0].adaptation_sets[1].representations[0];
        let SegmentSource::Template(template) = &mut audio.source else {
            panic!("dashsink addresses segments by template");
        };
        let ahead = AHEAD_NS * u64::from(template.timescale) / 1_000_000_000;
        template.presentation_time_offset += ahead;
        std::fs::write(dir.join("dash.mpd"), write_mpd(&mpd).unwrap()).unwrap();
        let cut = first_frames(&line).await["audio"];
        assert_eq!(
            (cut.running_ns, cut.pts_ns - whole.pts_ns),
            (0, AHEAD_NS),
            "{encoding:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
