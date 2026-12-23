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
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/http_faults.rs"]
mod http_faults;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use dash_fixture::work_dir;
use http_faults::{serve_answers, Answer};
use launch::{file_uri, fixture};
use separate_audio::{presented_frames, FirstFrame};

// H.264 on PID 256 and AAC on 257, its first PTS at 1.4 s
const MAIN: &str = "av_h264_aac44100.ts";
// MAIN on PIDs 481 and 482 from PTS 0: ffmpeg -i MAIN -c copy -muxdelay 0 -muxpreload 0 -mpegts_start_pid 481
const OTHER_PIDS: &str = "hls_discontinuity/other_pids.ts";
// MAIN with the 33-bit PTS wrap inside it: ffmpeg -i MAIN -c copy -muxdelay 0 -muxpreload 0 -output_ts_offset 95443.4
const OVER_WRAP: &str = "hls_discontinuity/over_wrap.ts";
const VIDEO_FRAMES: usize = 8;
const AUDIO_FRAMES: usize = 23;
const STREAMS: [(&str, &str, usize); 2] = [
    ("h264", "video", VIDEO_FRAMES),
    ("aac", "audio", AUDIO_FRAMES),
];

const DISCONTINUITY: &str = "#EXT-X-DISCONTINUITY\n";
const GAP: &str = "#EXT-X-GAP\n";
const SEGMENT_NS: u64 = 1_000_000_000;

fn playlist(entries: &[&str]) -> String {
    let mut text = String::from(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:0\n",
    );
    for entry in entries {
        text.push_str(&if entry.starts_with('#') {
            entry.to_string()
        } else {
            format!("#EXTINF:1.0,\n{entry}\n")
        });
    }
    text
}

fn complete_playlist(dir: &Path, entries: &[&str]) -> String {
    let uris: Vec<String> = entries
        .iter()
        .map(|entry| match entry.starts_with('#') {
            true => entry.to_string(),
            false => file_uri(Path::new(&fixture(entry))),
        })
        .collect();
    let entries: Vec<&str> = uris.iter().map(String::as_str).collect();
    let path = dir.join("media.m3u8");
    std::fs::write(&path, playlist(&entries) + "#EXT-X-ENDLIST\n").unwrap();
    file_uri(&path)
}

// `starts` are the segments that play, by the number listed ahead of each
fn assert_plays_segments(frames: &[FirstFrame], starts: &[u64], frames_per_segment: usize) {
    assert_eq!(
        frames.len(),
        starts.len() * frames_per_segment,
        "{frames:?}"
    );
    for (played, start) in frames.chunks(frames_per_segment).zip(starts) {
        let segment = start * SEGMENT_NS..(start + 1) * SEGMENT_NS;
        for frame in played {
            assert!(segment.contains(&frame.running_ns), "{frame:?} {segment:?}");
        }
    }
}

async fn assert_demuxes_segments(source: &str, starts: &[u64]) {
    for (stream, kind, count) in STREAMS {
        let line = format!("{source} ! tsdemux stream={stream} ! {{sink}}");
        let presented = presented_frames(&line).await;
        assert_plays_segments(&presented[kind], starts, count);
    }
}

async fn assert_hls_demuxes(name: &str, entries: &[&str], starts: &[u64]) {
    let dir = work_dir("m3151", name);
    let uri = complete_playlist(&dir, entries);
    assert_demuxes_segments(&format!("hlssrc location={uri}"), starts).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn streams_on_new_pids_play_on() {
    let entries = [MAIN, DISCONTINUITY, OTHER_PIDS, DISCONTINUITY, MAIN];
    assert_hls_demuxes("pids", &entries, &[0, 1, 2]).await;
}

#[tokio::test]
async fn a_pinned_pid_moves_to_its_counterpart() {
    let dir = work_dir("m3151", "pinned");
    let uri = complete_playlist(&dir, &[MAIN, DISCONTINUITY, OTHER_PIDS]);
    let line = format!("hlssrc location={uri} ! tsdemux stream=aac pid=257 ! {{sink}}");
    let presented = presented_frames(&line).await;
    assert_plays_segments(&presented["audio"], &[0, 1], AUDIO_FRAMES);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn timestamps_after_a_wrap_start_over() {
    let entries = [OVER_WRAP, DISCONTINUITY, MAIN];
    assert_hls_demuxes("wrap", &entries, &[0, 1]).await;
}

#[tokio::test]
async fn a_discontinuity_ahead_of_a_gap_reaches_the_next_segment() {
    let entries = [OVER_WRAP, DISCONTINUITY, GAP, MAIN, MAIN];
    assert_hls_demuxes("gap", &entries, &[0, 2]).await;
}

#[tokio::test]
async fn a_discontinuity_ahead_of_a_failed_live_segment_reaches_the_next_one() {
    let live = playlist(&["main.ts", DISCONTINUITY, "missing.ts", "other.ts"]);
    for (stream, kind, count) in STREAMS {
        let live = live.clone();
        let loads = AtomicUsize::new(0);
        let base = serve_answers(move |path| match path {
            "/live.m3u8" => {
                let ended = loads.fetch_add(1, Ordering::SeqCst) > 1;
                let end = if ended { "#EXT-X-ENDLIST\n" } else { "" };
                Answer::Body(format!("{live}{end}").into_bytes())
            }
            "/main.ts" => Answer::Body(std::fs::read(fixture(MAIN)).unwrap()),
            "/other.ts" => Answer::Body(std::fs::read(fixture(OTHER_PIDS)).unwrap()),
            _ => Answer::Status(404),
        });
        let line = format!("hlssrc location={base}/live.m3u8 ! tsdemux stream={stream} ! {{sink}}");
        let presented = presented_frames(&line).await;
        assert_plays_segments(&presented[kind], &[0, 2], count);
    }
}

#[tokio::test]
async fn a_dash_period_on_new_pids_plays_on() {
    let dir = work_dir("m3151", "dash");
    let period = |media: &str| {
        let media = file_uri(Path::new(&fixture(media)));
        format!(
            "<Period duration=\"PT1S\"><AdaptationSet mimeType=\"video/mp2t\">\
             <Representation id=\"ts\" bandwidth=\"300000\" codecs=\"avc1.42c01e,mp4a.40.2\">\
             <SegmentList duration=\"1\"><SegmentURL media=\"{media}\"/></SegmentList>\
             </Representation></AdaptationSet></Period>"
        )
    };
    let mpd = format!(
        "<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"static\" \
         profiles=\"urn:mpeg:dash:profile:mp2t-main:2011\" minBufferTime=\"PT1S\" \
         mediaPresentationDuration=\"PT2S\">{}{}</MPD>",
        period(OVER_WRAP),
        period(OTHER_PIDS)
    );
    let path = dir.join("two.mpd");
    std::fs::write(&path, mpd).unwrap();
    let source = format!("dashsrc location={}", file_uri(&path));
    assert_demuxes_segments(&source, &[0, 1]).await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(any(
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "windows", feature = "mf-decode")
))]
#[tokio::test]
async fn playbin_plays_both_streams_over_discontinuities() {
    let dir = work_dir("m3151", "playbin");
    let entries = [
        OVER_WRAP,
        DISCONTINUITY,
        GAP,
        OTHER_PIDS,
        OTHER_PIDS,
        DISCONTINUITY,
        MAIN,
    ];
    let uri = complete_playlist(&dir, &entries);
    let presented = presented_frames(&separate_audio::playbin_line(&uri)).await;
    assert_plays_segments(&presented["video"], &[0, 2, 3], VIDEO_FRAMES);
    for segment in [0, 2, 3] {
        let range = segment * SEGMENT_NS..(segment + 1) * SEGMENT_NS;
        let heard = presented["audio"]
            .iter()
            .filter(|frame| range.contains(&frame.running_ns))
            .count();
        assert!(heard >= AUDIO_FRAMES - 1, "{segment}: {heard}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
