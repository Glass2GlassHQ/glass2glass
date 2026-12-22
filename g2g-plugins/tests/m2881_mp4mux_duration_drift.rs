// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use dash_fixture::{cmaf_mux, mux};
use g2g_core::frame::FrameTiming;
use hls_mux_fixture::{h264_caps, synthetic_aus, GOP};

const GOPS: usize = 8;

fn fragment_decode_times(file: &[u8]) -> Vec<u64> {
    file.windows(4)
        .enumerate()
        .filter(|(_, window)| *window == b"tfdt")
        .map(|(at, _)| {
            // version 1: a 64-bit time behind the version and flags
            assert_eq!(file[at + 4], 1);
            u64::from_be_bytes(file[at + 8..at + 16].try_into().unwrap())
        })
        .collect()
}

#[tokio::test]
async fn fragments_of_a_fractional_frame_rate_start_where_their_frames_do() {
    // 24000/1001 fps with the durations a demuxer gives, each cut to whole nanoseconds
    const FRAME_NS: u64 = 1_001_000_000_000 / 24_000;
    let units: Vec<_> = synthetic_aus(GOPS)
        .into_iter()
        .enumerate()
        .map(|(index, (bytes, timing))| {
            let start_ns = index as u64 * 1_001_000_000_000 / 24_000;
            let timing = FrameTiming {
                pts_ns: start_ns,
                dts_ns: start_ns,
                duration_ns: FRAME_NS,
                ..timing
            };
            (bytes, timing)
        })
        .collect();
    let file: Vec<u8> = mux(cmaf_mux(), &h264_caps(), &units)
        .await
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect();
    let decode_times = fragment_decode_times(&file);
    assert_eq!(decode_times.len(), GOPS);
    for (gop, decode_time) in decode_times.into_iter().enumerate() {
        // 90 kHz ticks: 3753.75 a frame
        let exact = (gop * GOP) as u64 * 15_015 / 4;
        assert!(
            decode_time.abs_diff(exact) <= 1,
            "fragment {gop} starts at {decode_time}, its first frame at {exact}"
        );
    }
}
