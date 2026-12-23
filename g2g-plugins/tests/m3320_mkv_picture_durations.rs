// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::frame::PipelinePacket;
use g2g_core::{Caps, MultiInputElement, Rate};
use g2g_plugins::matroska::MatroskaDemuxer;
use g2g_plugins::mkvmuxn::MkvMuxN;
use hls_mux_fixture::{frame, h264_caps, synthetic_aus, CaptureSink, FRAME_25FPS_NS};

fn caps_with(framerate: Rate) -> Caps {
    let mut caps = h264_caps();
    if let Caps::CompressedVideo { framerate: of, .. } = &mut caps {
        *of = framerate;
    }
    caps
}

async fn muxed(caps: &Caps, duration_ns: u64) -> MatroskaDemuxer {
    let mut mux = MkvMuxN::new(1);
    mux.configure_pipeline(0, caps).unwrap();
    let mut out = CaptureSink::default();
    for (bytes, mut timing) in synthetic_aus(2) {
        timing.duration_ns = duration_ns;
        mux.process(0, frame(bytes, timing), &mut out)
            .await
            .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut out).await.unwrap();
    let mut demuxer = MatroskaDemuxer::new();
    for (bytes, _) in &out.frames {
        demuxer.push_data(bytes);
    }
    demuxer.finish();
    demuxer
}

#[tokio::test]
async fn a_known_frame_rate_is_the_default_duration() {
    let mut demuxer = muxed(&caps_with(Rate::Fixed(25 << 16)), FRAME_25FPS_NS).await;
    assert_eq!(demuxer.tracks()[0].default_duration_ns, FRAME_25FPS_NS);
    let frames = demuxer.take_frames();
    assert!(frames.iter().all(|frame| frame.duration_ns == 0));
}

#[tokio::test]
async fn a_rate_that_was_never_read_is_no_default_duration() {
    let demuxer = muxed(&caps_with(Rate::Fixed(1 << 16)), 0).await;
    assert_eq!(demuxer.tracks()[0].default_duration_ns, 0);
}

#[tokio::test]
async fn pictures_off_the_frame_rate_have_their_own_duration() {
    for framerate in [Rate::Any, Rate::Fixed(50 << 16)] {
        let frames = muxed(&caps_with(framerate), FRAME_25FPS_NS)
            .await
            .take_frames();
        let expected = synthetic_aus(2);
        assert_eq!(frames.len(), expected.len());
        for (frame, (_, timing)) in frames.iter().zip(expected) {
            assert_eq!(frame.duration_ns, FRAME_25FPS_NS);
            assert_eq!(frame.keyframe, timing.keyframe);
        }
    }
}
