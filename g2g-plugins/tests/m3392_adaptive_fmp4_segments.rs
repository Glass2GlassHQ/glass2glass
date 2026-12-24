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

use std::collections::BTreeMap;
use std::path::Path;

use dash_fixture::work_dir;
use g2g_core::runtime::{attach_seek, parse_launch, run_graph_with_bus, LatencyProfile};
use g2g_core::{Bus, Seek};
use g2g_plugins::clock::WallClock;
use hls_discontinuity::DISCONTINUITY;
use launch::{file_uri, fixture};
use separate_audio::{
    presented_by, presented_frames, registry_with_clock_sink, FirstFrame, CLOCK_SINK,
};

// ffmpeg -f lavfi -i testsrc2=s=64x48:r=25:d=2.4 -f lavfi -i sine=440:r=48000:d=2.4 -c:v libx264 -bf 2 -g 10 -keyint_min 10
//   -sc_threshold 0 -crf 40 -c:a aac -b:a 24k -f hls -hls_time 0.4 -hls_segment_type fmp4 -hls_flags single_file main.m3u8,
//   late_video with -itsoffset 0.2 ahead of the pictures and d=0.8
const MAIN: &str = "hls_fmp4_edits/main.m3u8";
const LATE_VIDEO: &str = "hls_fmp4_edits/late_video.m3u8";
const MS: u64 = 1_000_000;
const SEGMENT_NS: u64 = 400 * MS;
// what the edit lists cut ahead of each track, and the time ffprobe gives the first packet of the file
const VIDEO_CUT_NS: u64 = 80 * MS;
const AUDIO_CUT_NS: u64 = 0;
const FILE_START_NS: u64 = 58 * MS;
const TARGET_NS: u64 = 1_300 * MS;
// a segment opens with the first packet cut into it, which can be this far from its place in the playlist
const SEGMENT_START_SLACK_NS: u64 = 60 * MS;
const ROUNDING_NS: u64 = 100;

type Presented = BTreeMap<&'static str, Vec<FirstFrame>>;

async fn presented_after_seek(line: &str) -> Presented {
    let line = line.replace("{sink}", CLOCK_SINK);
    let mut graph = parse_launch(&registry_with_clock_sink(), &line).unwrap();
    attach_seek(&mut graph, Seek::flush_to(TARGET_NS)).unwrap();
    let (_bus, handle) = Bus::new(16);
    presented_by(async {
        run_graph_with_bus(
            graph,
            &WallClock::new(),
            LatencyProfile::Throughput,
            &handle,
        )
        .await
        .unwrap();
    })
    .await
}

fn both_tracks(uri: &str) -> String {
    format!("hlssrc location={uri} ! qtdemux name=d d.video_0 ! {{sink}} d.audio_0 ! {{sink}}")
}

fn assert_positions_from_target(frames: &[FirstFrame], cut_ns: u64) {
    assert!(!frames.is_empty());
    for frame in frames {
        let position_ns = frame.position_ns.unwrap();
        assert_eq!(position_ns, TARGET_NS + frame.running_ns, "{frame:?}");
        let in_file_ns = frame.pts_ns - cut_ns - FILE_START_NS;
        assert!(
            position_ns.abs_diff(in_file_ns) <= SEGMENT_START_SLACK_NS,
            "{frame:?} is at {in_file_ns} in the file"
        );
    }
}

#[tokio::test]
async fn a_seek_keeps_the_tracks_of_a_segment_together_and_the_position() {
    let uri = file_uri(Path::new(&fixture(MAIN)));
    let presented = presented_after_seek(&both_tracks(&uri)).await;
    let (video, audio) = (&presented["video"], &presented["audio"]);
    assert_positions_from_target(video, VIDEO_CUT_NS);
    assert_positions_from_target(audio, AUDIO_CUT_NS);
    let origin_ns = |frame: &FirstFrame, cut_ns: u64| frame.pts_ns - cut_ns - frame.running_ns;
    let video_origin_ns = origin_ns(&video[0], VIDEO_CUT_NS);
    let audio_origin_ns = origin_ns(&audio[0], AUDIO_CUT_NS);
    assert!(
        video_origin_ns.abs_diff(audio_origin_ns) <= ROUNDING_NS,
        "{:?} {:?}",
        video[0],
        audio[0]
    );
}

#[tokio::test]
async fn fmp4demux_plays_from_the_target_of_a_seek() {
    let uri = file_uri(Path::new(&fixture(MAIN)));
    let line = format!("hlssrc location={uri} ! fmp4demux ! {{sink}}");
    let presented = presented_after_seek(&line).await;
    // its timestamps leave the edit list out, where a delay as long as the cut makes up for it
    assert_positions_from_target(&presented["video"], 0);
}

// the lines that list `count` segments of a playlist, with the init segment ahead of them
fn segment_entries(name: &str, count: usize) -> String {
    let playlist = std::fs::read_to_string(fixture(name)).unwrap();
    let media = Path::new(&fixture(name)).with_extension("m4s");
    let media_name = media.file_name().unwrap().to_str().unwrap();
    let entries = &playlist[playlist.find("#EXT-X-MAP").unwrap()..];
    let entries = entries.replace(media_name, &file_uri(&media));
    let (map, segments) = entries.split_once("#EXTINF").unwrap();
    let segments = segments.trim_end_matches("#EXT-X-ENDLIST\n");
    let listed = segments.split("#EXTINF").take(count);
    listed.fold(map.to_string(), |text, entry| text + "#EXTINF" + entry)
}

#[tokio::test]
async fn a_discontinuity_plays_on_with_the_edit_lists_of_its_init_segment() {
    const SEGMENTS_AHEAD: usize = 2;
    const DISCONTINUITY_NS: u64 = SEGMENTS_AHEAD as u64 * SEGMENT_NS;
    const LATE_PICTURES: usize = 20;
    // the empty edit ahead of the pictures
    const VIDEO_DELAY_NS: u64 = 221 * MS;
    let dir = work_dir("m3392", "discontinuity");
    let text = [
        "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:1\n",
        &segment_entries(MAIN, SEGMENTS_AHEAD),
        DISCONTINUITY,
        &segment_entries(LATE_VIDEO, usize::MAX),
        "#EXT-X-ENDLIST\n",
    ];
    let path = dir.join("media.m3u8");
    std::fs::write(&path, text.concat()).unwrap();
    let presented = presented_frames(&both_tracks(&file_uri(&path))).await;
    let video = &presented["video"];
    let first_picture = video[video.len() - LATE_PICTURES];
    // timestamps start over at the discontinuity
    let audio = &presented["audio"];
    let restart = audio
        .windows(2)
        .position(|pair| pair[1].pts_ns < pair[0].pts_ns);
    let first_sound = audio[restart.unwrap() + 1];
    assert_eq!(first_sound.running_ns, DISCONTINUITY_NS);
    assert_eq!(first_picture.running_ns, DISCONTINUITY_NS + VIDEO_DELAY_NS);
    for frame in [first_picture, first_sound] {
        assert_eq!(frame.position_ns, Some(frame.running_ns), "{frame:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
