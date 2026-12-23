// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-decode"))]

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
mod decode_ref;
#[path = "common/field_pictures.rs"]
mod field_pictures;
mod framemd5_common;
#[path = "common/media_foundation_decode.rs"]
mod media_foundation_decode;

use field_pictures::{field_units, first_field_times, FIELD_PERIOD_NS, FIXTURE, PICTURE};
use framemd5_common::ffmpeg_frame_md5s;
use g2g_core::{AsyncElement, Frame, FrameTiming, Rate};
use g2g_plugins::mfdecode::MfDecode;
use media_foundation_decode::decode_h264;

const FRAMES_PER_SECOND_Q16: u32 = 25 << 16;

#[test]
fn a_frame_in_two_field_units_counts_once() {
    let units = field_units();
    let frame_period_ns = 2 * FIELD_PERIOD_NS;
    let starts_a_frame: Vec<bool> = units
        .iter()
        .map(|(_, pts_ns)| pts_ns % frame_period_ns == 0)
        .collect();
    let access_units = units
        .into_iter()
        .map(|(bytes, pts_ns)| {
            let timing = FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            };
            Frame::from_system_bytes(bytes, timing, 0)
        })
        .collect();
    let mut decoder = MfDecode::new();
    let framerate = Rate::Fixed(FRAMES_PER_SECOND_Q16);
    let decoded = decode_h264(&mut decoder, access_units, PICTURE, framerate);
    let fixture = format!("{}/tests/fixtures/{FIXTURE}", env!("CARGO_MANIFEST_DIR"));
    assert_eq!(decoded.md5s, ffmpeg_frame_md5s(&fixture).md5s);
    assert_eq!(decoded.pts_ns, first_field_times());

    // the whole frames still inside the decoder each time a new one starts
    let mut frames_in = 0;
    let mut pictures_out = 0;
    let mut most_held = 0;
    for (starts, pictures_after) in starts_a_frame.into_iter().zip(decoded.pictures_out) {
        if starts {
            most_held = most_held.max(frames_in - pictures_out);
            frames_in += 1;
        }
        pictures_out = pictures_after;
    }
    assert!(most_held > 0, "the stream reorders frames");
    assert_eq!(decoder.latency().min_ns, most_held as u64 * frame_period_ns);
}
