// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(
    feature = "av1-encode",
    feature = "vpx",
    all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg"
    )
))]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, Rate, RawVideoFormat,
};

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const SMALL: (u32, u32) = (64, 48);
const LARGE: (u32, u32) = (128, 96);
const FRAME_PERIOD_NS: u64 = 40_000_000;

fn i420_caps((width, height): (u32, u32)) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

// the size in effect at each encoded picture, after the input grows from SMALL to LARGE
async fn sizes_of_encoded_pictures(
    mut encoder: impl AsyncElement,
    frames_per_size: u64,
) -> Vec<(Dim, Dim)> {
    let mut sink = CollectSink::default();
    let mut index = 0;
    for size in [SMALL, LARGE] {
        let caps = i420_caps(size);
        // the runner configures an element with new caps ahead of handing it the packet
        encoder.configure_pipeline(&caps).expect("configure");
        encoder
            .process(PipelinePacket::CapsChanged(caps), &mut sink)
            .await
            .expect("caps");
        for _ in 0..frames_per_size {
            let picture = vec![(index * 4) as u8; (size.0 * size.1 * 3 / 2) as usize];
            let timing = FrameTiming {
                pts_ns: index * FRAME_PERIOD_NS,
                ..FrameTiming::default()
            };
            let frame = Frame::from_system_bytes(picture, timing, index);
            encoder
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .expect("encode");
            index += 1;
        }
    }
    encoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("Eos");
    let mut announced = None;
    let mut sizes = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::CompressedVideo { width, height, .. }) => {
                announced = Some((width.clone(), height.clone()));
            }
            PipelinePacket::DataFrame(_) => {
                sizes.push(announced.clone().expect("caps go out ahead of a picture"));
            }
            _ => {}
        }
    }
    sizes
}

fn fixed((width, height): (u32, u32)) -> (Dim, Dim) {
    (Dim::Fixed(width), Dim::Fixed(height))
}

#[cfg(feature = "av1-encode")]
#[tokio::test]
async fn av1enc_announces_the_new_size() {
    // rav1e holds pictures back, so the first size needs more than it holds
    const FRAMES: u64 = 60;
    let encoder = g2g_plugins::av1enc::Av1Enc::new();
    let sizes = sizes_of_encoded_pictures(encoder, FRAMES).await;
    assert_eq!(sizes.first(), Some(&fixed(SMALL)));
    assert_eq!(sizes.last(), Some(&fixed(LARGE)));
}

#[cfg(feature = "vpx")]
#[tokio::test]
async fn vpxenc_announces_the_new_size() {
    const FRAMES: u64 = 3;
    let encoder = g2g_plugins::vpxenc::VpxEnc::new().with_codec(g2g_core::VideoCodec::Vp8);
    let sizes = sizes_of_encoded_pictures(encoder, FRAMES).await;
    let (before, after) = sizes.split_at(FRAMES as usize);
    assert_eq!(before, vec![fixed(SMALL); FRAMES as usize]);
    assert_eq!(after, vec![fixed(LARGE); FRAMES as usize]);
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]
#[tokio::test]
async fn ffmpegenc_announces_the_new_size() {
    use g2g_plugins::ffmpegenc::{Backend, FfmpegVideoEnc};
    const FRAMES: u64 = 3;
    let sizes = sizes_of_encoded_pictures(
        FfmpegVideoEnc::new().with_backend(Backend::Software),
        FRAMES,
    )
    .await;
    let (before, after) = sizes.split_at(FRAMES as usize);
    assert_eq!(before, vec![fixed(SMALL); FRAMES as usize]);
    assert_eq!(after, vec![fixed(LARGE); FRAMES as usize]);
}

// whether each picture encoded after a seek to the start is a keyframe
#[cfg(any(feature = "av1-encode", feature = "vpx"))]
async fn keyframes_after_a_flush(mut encoder: impl AsyncElement, frames: u64) -> Vec<bool> {
    const FIRST_PASS_START_NS: u64 = 10_000_000_000;
    let caps = i420_caps(SMALL);
    encoder.configure_pipeline(&caps).expect("configure");
    let mut sink = CollectSink::default();
    for start_ns in [FIRST_PASS_START_NS, 0] {
        for index in 0..frames {
            let picture = vec![(index * 4) as u8; (SMALL.0 * SMALL.1 * 3 / 2) as usize];
            let timing = FrameTiming {
                pts_ns: start_ns + index * FRAME_PERIOD_NS,
                ..FrameTiming::default()
            };
            let frame = Frame::from_system_bytes(picture, timing, index);
            encoder
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .expect("encode");
        }
        let end = match start_ns {
            0 => PipelinePacket::Eos,
            _ => PipelinePacket::Flush,
        };
        encoder.process(end, &mut sink).await.expect("end of pass");
    }
    let flush = sink
        .packets
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Flush))
        .expect("the flush goes through");
    let after: Vec<FrameTiming> = sink.packets[flush..]
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect();
    assert_eq!(after.len() as u64, frames);
    assert_eq!(after[0].pts_ns, 0);
    after.iter().map(|timing| timing.keyframe).collect()
}

#[cfg(feature = "av1-encode")]
#[tokio::test]
async fn av1enc_starts_on_a_keyframe_after_a_flush() {
    let keyframes = keyframes_after_a_flush(g2g_plugins::av1enc::Av1Enc::new(), 5).await;
    assert!(keyframes[0]);
}

#[cfg(feature = "vpx")]
#[tokio::test]
async fn vpxenc_starts_on_a_keyframe_after_a_flush() {
    let encoder = g2g_plugins::vpxenc::VpxEnc::new().with_codec(g2g_core::VideoCodec::Vp8);
    let keyframes = keyframes_after_a_flush(encoder, 5).await;
    assert_eq!(keyframes, [true, false, false, false, false]);
}
