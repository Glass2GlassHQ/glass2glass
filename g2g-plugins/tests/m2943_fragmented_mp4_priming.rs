// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::written_bytes;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
// byte offsets in a version 0 box, past its fourcc
const MVHD_DURATION: usize = 16;
const TKHD_DURATION: usize = 20;
const FIRST_EDIT_DURATION: usize = 8;
const FIRST_EDIT_MEDIA_TIME: usize = 12;
const MDHD_TIMESCALE: usize = 12;
const MOVIE_TIMESCALE: u32 = 1000;

fn fields(file: &[u8], kind: &[u8; 4], field_at: usize) -> Vec<u32> {
    file.windows(4)
        .enumerate()
        .filter(|(_, window)| *window == kind)
        .map(|(at, _)| at + 4 + field_at)
        .map(|at| u32::from_be_bytes(file[at..at + 4].try_into().unwrap()))
        .collect()
}

// gst's qtdemux drops most of a track when the movie ends ahead of the track's media
fn assert_movie_covers_its_edits(file: &[u8], track_count: usize) {
    let edits = fields(file, b"elst", FIRST_EDIT_DURATION);
    assert_eq!(edits.len(), track_count, "every track skips media");
    assert!(edits.iter().all(|&duration| duration > 0));
    assert_eq!(fields(file, b"tkhd", TKHD_DURATION), edits);
    let movie = fields(file, b"mvhd", MVHD_DURATION)[0];
    let media_times = fields(file, b"elst", FIRST_EDIT_MEDIA_TIME);
    let timescales = fields(file, b"mdhd", MDHD_TIMESCALE);
    for ((edit, media_time), timescale) in edits.iter().zip(&media_times).zip(&timescales) {
        assert!(
            movie >= edit + media_time * MOVIE_TIMESCALE / timescale,
            "a {movie} ms movie, a {edit} ms edit at {media_time}/{timescale}"
        );
    }
}

#[test]
fn an_audio_only_movie_covers_the_media_ahead_of_its_edit() {
    let file = written_bytes(
        &format!("filesrc location={FIXTURES}/audio_aac_48000.m4a ! qtdemux ! mp4mux"),
        "m2943_audio.mp4",
    );
    assert_movie_covers_its_edits(&file, 1);
}

#[test]
fn a_movie_with_b_frames_covers_the_media_ahead_of_its_edits() {
    let file = written_bytes(
        &format!(
            "filesrc location={FIXTURES}/av_h264_aac.mp4 ! qtdemux name=d \
             d.video_0 ! mp4mux name=m d.audio_0 ! m. m."
        ),
        "m2943_av.mp4",
    );
    assert_movie_covers_its_edits(&file, 2);
}
