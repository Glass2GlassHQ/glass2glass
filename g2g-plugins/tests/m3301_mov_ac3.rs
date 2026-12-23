// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{AudioFormat, Caps, VideoCodec};
use g2g_plugins::mp4demuxn::forwardable_streams;

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=0.6 -f lavfi -i sine=440:sample_rate=48000:duration=0.6 -c:v libx264 -c:a ac3 -ac 2
#[test]
fn ac3_with_its_config_in_a_wave_box_is_read() {
    let streams = forwardable_streams(include_bytes!("fixtures/mov_h264_ac3.mov"));
    let [video, audio] = &streams[..] else {
        panic!("two tracks, not {streams:?}");
    };
    assert!(matches!(
        video.caps,
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            ..
        }
    ));
    assert!(matches!(
        audio.caps,
        Caps::Audio {
            format: AudioFormat::Ac3,
            ..
        }
    ));
}
