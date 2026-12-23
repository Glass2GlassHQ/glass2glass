// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{Caps, VideoCodec};
use g2g_plugins::mp4demuxn::forwardable_streams;

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=0.6 -c:v mpeg2video -bf 2 -g 10
const MPEG2_MOV: &[u8] = include_bytes!("fixtures/mov_mpeg2.mov");
const FFMPEG_ENTRY: &[u8; 4] = b"m2v1";

fn with_sample_entry(fourcc: &[u8; 4]) -> Vec<u8> {
    let mut file = MPEG2_MOV.to_vec();
    let at = file
        .windows(4)
        .position(|window| window == FFMPEG_ENTRY)
        .expect("ffmpeg's sample entry");
    file[at..at + 4].copy_from_slice(fourcc);
    file
}

#[test]
fn quicktime_mpeg_video_entries_are_typed() {
    // Apple's camcorder entry, HDV, XDCAM, IMX and QuickTime's MPEG-1
    for fourcc in [
        b"m2v1", b"hdv3", b"xdv2", b"xd5c", b"mx5p", b"mpeg", b"m1v ",
    ] {
        let streams = forwardable_streams(&with_sample_entry(fourcc));
        assert!(
            matches!(
                streams[0].caps,
                Caps::CompressedVideo {
                    codec: VideoCodec::Mpeg2,
                    ..
                }
            ),
            "{}: {:?}",
            fourcc.escape_ascii(),
            streams[0].caps
        );
    }
}
