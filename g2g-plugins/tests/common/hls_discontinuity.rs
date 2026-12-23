// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::path::Path;

use crate::launch::{file_uri, fixture};
use crate::separate_audio::FirstFrame;

// H.264 on PID 256 and AAC on 257, its first PTS at 1.4 s: ffmpeg -f lavfi -i testsrc=size=64x48:rate=15:duration=0.533
//   -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.533 -c:v libx264 -pix_fmt yuv420p -profile:v baseline
//   -g 8 -bf 0 -c:a aac -ac 1 -b:a 48k
pub(crate) const MAIN: &str = "hls_discontinuity/main.ts";
// MAIN on PIDs 481 and 482 from PTS 10 s: ffmpeg -i MAIN -c copy -muxpreload 0 -mpegts_start_pid 481 -output_ts_offset 8.6
pub(crate) const OTHER_PIDS: &str = "hls_discontinuity/other_pids.ts";
// MAIN with the 33-bit PTS wrap inside it: ffmpeg -i MAIN -c copy -muxpreload 0 -output_ts_offset 95442
pub(crate) const OVER_WRAP: &str = "hls_discontinuity/over_wrap.ts";
pub(crate) const VIDEO_FRAMES: usize = 8;
pub(crate) const AUDIO_FRAMES: usize = 24;
// ffmpeg packs the audio frames into two PES packets
pub(crate) const AUDIO_UNITS: usize = 2;
pub(crate) const STREAMS: [(&str, &str, usize); 2] = [
    ("h264", "video", VIDEO_FRAMES),
    ("aac", "audio", AUDIO_UNITS),
];

pub(crate) const DISCONTINUITY: &str = "#EXT-X-DISCONTINUITY\n";
pub(crate) const GAP: &str = "#EXT-X-GAP\n";
pub(crate) const SEGMENT_NS: u64 = 1_000_000_000;

pub(crate) fn playlist(entries: &[&str]) -> String {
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

pub(crate) fn complete_playlist(dir: &Path, entries: &[&str]) -> String {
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
pub(crate) fn assert_plays_segments(
    frames: &[FirstFrame],
    starts: &[u64],
    frames_per_segment: usize,
) {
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
