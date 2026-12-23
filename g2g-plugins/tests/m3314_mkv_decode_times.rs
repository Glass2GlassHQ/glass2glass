// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use dash_fixture::work_dir;
use g2g_plugins::matroska::{MatroskaDemuxer, MkvFrame};
use launch::{fixture, launch, launch_path};
use separate_audio::presented_frames;

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=1 -c:v mpeg4 -bf 2 -g 12 -q:v 20
const MPEG4: &str = "mpeg4_64x48_25fps_bframes.mkv";
// ffmpeg -f lavfi -i "testsrc2=size=64x48:rate=50:duration=1,select=not(mod(n\,2))+not(mod(n\,7))" -fps_mode passthrough
// -enc_time_base 1/1000 -c:v libx264 -crf 40 -bf 3 -x264-params b-pyramid=normal:b-adapt=0
const VARIABLE_RATE: &str = "h264_64x48_variable_rate_bframes.mkv";

const FRAME_PERIOD_MS: [(&str, u64); 2] = [(MPEG4, 40), (VARIABLE_RATE, 20)];

fn demuxed(name: &str) -> Vec<MkvFrame> {
    let mut demuxer = MatroskaDemuxer::new();
    demuxer.push_data(&std::fs::read(fixture(name)).unwrap());
    demuxer.finish();
    demuxer.take_frames()
}

#[test]
fn reordered_video_decodes_in_order_and_before_it_is_shown() {
    for (name, period_ms) in FRAME_PERIOD_MS {
        let frames = demuxed(name);
        let decode_times: Vec<u64> = frames
            .iter()
            .map(|frame| frame.dts_ns.expect("a decode time"))
            .collect();
        assert!(
            decode_times.windows(2).all(|pair| pair[0] < pair[1]),
            "{name}: {decode_times:?}"
        );
        for frame in &frames {
            assert!(frame.dts_ns.unwrap() <= frame.pts_ns, "{name}: {frame:?}");
        }
        assert_eq!(decode_times[0], 0, "{name}");
        assert_eq!(decode_times[1], period_ms * 1_000_000, "{name}");
    }
}

#[tokio::test]
async fn a_remux_to_mp4_keeps_the_times() {
    let dir = work_dir("m3314", "remux");
    for (name, _) in FRAME_PERIOD_MS {
        let frames = demuxed(name);
        let expected: Vec<u64> = frames
            .iter()
            .map(|frame| frame.pts_ns - frames[0].pts_ns)
            .collect();
        for muxer in ["mp4mux", "mp4mux fragmented=false"] {
            let source = format!("filesrc location={}", fixture(name));
            let file = launch(&format!("{source} ! parsebin ! {muxer}")).await;
            let path = dir.join("remux.mp4");
            std::fs::write(&path, file.concat()).unwrap();
            let location = launch_path(&path);
            let line = format!("filesrc location={location} ! qtdemux ! {{sink}}");
            let presented = &presented_frames(&line).await["video"];
            let times: Vec<u64> = presented.iter().map(|frame| frame.running_ns).collect();
            assert_eq!(times.len(), expected.len(), "{name} {muxer}");
            for (time, at) in times.iter().zip(&expected) {
                assert!(
                    time.abs_diff(*at) < 100_000,
                    "{name} {muxer}: {times:?}, expected {expected:?}"
                );
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
