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
#[path = "common/playlist_ports.rs"]
mod playlist_ports;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use std::path::Path;

use dash_fixture::work_dir;
use g2g_core::ByteStreamEncoding;
use launch::{file_uri, fixture, registry, try_launch_sinks};
use playlist_ports::play;
use separate_audio::{late_video_tracks, package, package_hls, CONTAINERS};

// one tick of the 90 kHz clock MPEG-TS counts time in, rounded up at both ends
const TOLERANCE_NS: i64 = 22_224;
const LONGEST_FRAME_NS: i64 = 100_000_000;

async fn playlist(dir: &Path, encoding: ByteStreamEncoding) -> [String; 3] {
    let tracks = late_video_tracks().await;
    let [dash_dir, hls_dir] = ["dash", "hls"].map(|name| dir.join(name));
    for dir in [&dash_dir, &hls_dir] {
        std::fs::create_dir_all(dir).unwrap();
    }
    [
        package(&dash_dir, encoding, &tracks, &["eng"]).await,
        file_uri(Path::new(&fixture("av_h264_aac.mp4"))),
        package_hls(&hls_dir, encoding, &tracks, &["en"]).await,
    ]
}

#[tokio::test]
async fn both_sources_of_an_item_start_where_the_item_before_ended() {
    for encoding in CONTAINERS {
        let dir = work_dir("m3092", &format!("timeline-{encoding:?}"));
        let uris = playlist(&dir, encoding).await;
        let (whole, played) = play(&registry(), &uris, 1).await;
        played.unwrap();
        let mut played_until = [0; 2];
        let mut end_ns = 0;
        for uri in &uris {
            let (alone, played) = play(&registry(), std::slice::from_ref(uri), 1).await;
            played.unwrap();
            let mut shifts = Vec::new();
            let mut latest_ns = end_ns;
            for (port, alone) in alone.0.iter().enumerate() {
                let from = played_until[port];
                played_until[port] += alone.frames.len();
                let in_whole = &whole.0[port].frames[from..played_until[port]];
                for (in_whole, alone) in in_whole.iter().zip(&alone.frames) {
                    shifts.push(in_whole.0 - alone.0);
                    latest_ns = latest_ns.max(in_whole.0);
                }
            }
            let (least, most) = (shifts.iter().min().unwrap(), shifts.iter().max().unwrap());
            assert!(most - least <= TOLERANCE_NS, "{uri}: {least} to {most}");
            assert!(
                (0..=LONGEST_FRAME_NS).contains(&(least - end_ns)),
                "{uri} starts {} ns after the frame before it",
                least - end_ns
            );
            end_ns = latest_ns;
        }
        for (port, frames) in whole.0.iter().zip(played_until) {
            assert_eq!((port.frames.len(), port.ends), (frames, 1), "{encoding:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn a_launch_line_decodes_the_separate_audio_of_every_item() {
    let dir = work_dir("m3092", "decoded");
    let uris = playlist(&dir, ByteStreamEncoding::IsoBmff).await;
    let branches = "d. ! {sink} d. ! {sink}";
    let mut alone = [Vec::new(), Vec::new()];
    for uri in &uris {
        let decoded = try_launch_sinks(&format!("uridecodebin name=d uri={uri} {branches}")).await;
        for (all, item) in alone.iter_mut().zip(decoded.unwrap()) {
            all.extend(item.concat());
        }
    }
    let line = format!(
        "uriplaylistbin name=d uris=\"{}\" {branches}",
        uris.join(" ")
    );
    let decoded = try_launch_sinks(&line).await.unwrap();
    let [video, audio] = decoded.as_slice() else {
        panic!("one sink for each branch");
    };
    assert!(video.concat() == alone[0], "video");
    // AAC noise substitution carries its random state on from one item to the next
    assert_eq!(audio.concat().len(), alone[1].len(), "audio");
    let _ = std::fs::remove_dir_all(&dir);
}
