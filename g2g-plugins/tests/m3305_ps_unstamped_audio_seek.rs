// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::FrameTiming;
use g2g_core::{ByteStreamEncoding, Seek};
use g2g_plugins::psdemux::{PsDemuxN, PsStream};

#[path = "common/demux_ports.rs"]
mod demux_ports;

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=1.2 -f lavfi -i sine=440:sample_rate=48000:duration=1.2 -c:v mpeg2video -c:a ac3 -b:a 64k -f vob
// only the first of the eight AC-3 frames in a pack has a timestamp
const PS: &[u8] = include_bytes!("fixtures/ps_mpeg2_ac3.vob");

#[tokio::test]
async fn a_seek_restarts_the_sound_at_a_frame_with_a_timestamp() {
    for target_ms in [300, 500, 900] {
        let target_ns = target_ms * 1_000_000;
        let demux = PsDemuxN::new(vec![PsStream::Ac3]);
        let seek = Some(Seek::flush_to(target_ns));
        let ports =
            demux_ports::play(demux, ByteStreamEncoding::MpegPs, PS, seek, PS.len() / 2).await;
        let first_pts_ns = ports[0].pts_ns[0];
        assert_ne!(first_pts_ns, FrameTiming::PTS_NONE, "{target_ms} ms");
        assert!(first_pts_ns <= ports[0].segment.start, "{target_ms} ms");
    }
}
