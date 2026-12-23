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
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use launch::fixture;
use separate_audio::{presented_frames, FirstFrame};

// one second of 25 fps MPEG-2 video and MP2 audio, with the 33-bit PTS wrap half a second in:
// ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=1 -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1
//   -c:v mpeg2video -g 10 -bf 2 -b:v 100k -c:a mp2 -ac 1 -b:a 32k -output_ts_offset 95443.2 -f vob
const OVER_WRAP: &str = "mpeg2_mp2_over_wrap.mpg";
const VIDEO_FRAMES: usize = 25;
const WRAP_NS: u64 = (1 << 33) * 100_000 / 9;
const SECOND_NS: u64 = 1_000_000_000;

fn assert_goes_on_over_the_wrap(frames: &[FirstFrame]) {
    let mut stamped: Vec<FirstFrame> = frames
        .iter()
        .copied()
        .filter(|frame| frame.pts_ns != g2g_core::FrameTiming::PTS_NONE)
        .collect();
    stamped.sort_by_key(|frame| frame.pts_ns);
    let (first, last) = (stamped[0], stamped[stamped.len() - 1]);
    assert!(
        first.pts_ns < WRAP_NS && last.pts_ns > WRAP_NS,
        "{stamped:?}"
    );
    assert!(last.running_ns < 2 * SECOND_NS, "{last:?}");
    for pair in stamped.windows(2) {
        let step_ns = pair[1].running_ns - pair[0].running_ns;
        assert!(step_ns > 0 && step_ns < SECOND_NS / 2, "{pair:?}");
    }
}

#[tokio::test]
async fn a_program_stream_plays_on_over_a_pts_wrap() {
    let source = format!("filesrc location={}", fixture(OVER_WRAP));
    let video = format!("{source} ! mpegpsdemux stream=mpeg2 ! {{sink}}");
    let presented = presented_frames(&video).await;
    assert_eq!(presented["video"].len(), VIDEO_FRAMES);
    assert_goes_on_over_the_wrap(&presented["video"]);

    let both = format!("{source} ! mpegpsdemux name=d d.video_0 ! {{sink}} d.audio_0 ! {{sink}}");
    let presented = presented_frames(&both).await;
    assert_eq!(presented["video"].len(), VIDEO_FRAMES);
    assert_goes_on_over_the_wrap(&presented["video"]);
    assert!(presented["audio"][0].running_ns < SECOND_NS / 10);
}
