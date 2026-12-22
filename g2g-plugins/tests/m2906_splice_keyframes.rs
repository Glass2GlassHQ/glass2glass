// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "dash",
    any(
        feature = "av1-encode",
        all(target_os = "windows", feature = "mf-encode"),
        all(target_os = "linux", feature = "openh264")
    )
))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::frame;
#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use collect_sink::CollectSink;
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_packet, time_signal};

use g2g_core::{AsyncElement, Caps, Dim, FrameTiming, PipelinePacket, Rate, RawVideoFormat};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;
const FRAME_NS: u64 = 40_000_000;
const FRAMES: usize = 30;

fn secs(frame: usize) -> f64 {
    frame as f64 * 0.04
}

// an I420 or NV12 picture that changes from frame to frame
fn picture(index: usize) -> Vec<u8> {
    let luma = (0..HEIGHT).flat_map(|y| (0..WIDTH).map(move |x| (x + y + 2 * index as u32) as u8));
    let chroma = vec![128; (WIDTH * HEIGHT / 2) as usize];
    luma.chain(chroma).collect()
}

// the encoder's output for the pictures, with each cue sent ahead of the frame it is listed with
async fn encode(
    mut encoder: impl AsyncElement,
    format: RawVideoFormat,
    cues: &[(usize, Vec<u8>)],
) -> CollectSink {
    let caps = Caps::RawVideo {
        format,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(25 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::SQUARE,
        interlace: g2g_core::Interlace::Progressive,
    };
    encoder.configure_pipeline(&caps).unwrap();
    let mut out = CollectSink::default();
    for index in 0..FRAMES {
        let pts_ns = index as u64 * FRAME_NS;
        for (_, section) in cues.iter().filter(|(at, _)| *at == index) {
            let cue = splice_packet(section.clone(), pts_ns);
            encoder.process(cue, &mut out).await.unwrap();
        }
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns: FRAME_NS,
            ..FrameTiming::default()
        };
        encoder
            .process(frame(picture(index), timing), &mut out)
            .await
            .unwrap();
    }
    encoder
        .process(PipelinePacket::Eos, &mut out)
        .await
        .unwrap();
    out
}

fn keyframes(out: &CollectSink) -> Vec<usize> {
    out.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) if frame.timing.keyframe => {
                Some((frame.timing.pts_ns / FRAME_NS) as usize)
            }
            _ => None,
        })
        .collect()
}

#[cfg(any(
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264")
))]
async fn check_keyframes<E: AsyncElement>(encoder: impl Fn() -> E, format: RawVideoFormat) {
    use splice_cue::{immediate_time_signal, splice_cancel, splice_insert, Break};

    assert_eq!(keyframes(&encode(encoder(), format, &[]).await), [0]);
    let ad_break = Break {
        secs: secs(10),
        auto_return: true,
    };
    let immediate_at_12 = immediate_time_signal();
    let signal = time_signal(secs(15));
    for (cues, expected) in [
        (
            vec![(5, splice_insert(1, secs(15), Some(ad_break)))],
            vec![0, 15, 25],
        ),
        // the splice time falls between two frames
        (vec![(5, time_signal(secs(15) - 0.01))], vec![0, 15]),
        (vec![(12, immediate_at_12)], vec![0, 12]),
        (
            vec![(5, splice_insert(1, secs(15), None)), (8, splice_cancel(1))],
            vec![0],
        ),
        // a second cue for one event moves its splice
        (
            vec![
                (5, splice_insert(1, secs(15), None)),
                (8, splice_insert(1, secs(20), None)),
            ],
            vec![0, 20],
        ),
        // repeats before and after the splice
        (
            vec![
                (5, signal.clone()),
                (8, signal.clone()),
                (18, signal.clone()),
            ],
            vec![0, 15],
        ),
    ] {
        let out = encode(encoder(), format, &cues).await;
        assert_eq!(keyframes(&out), expected, "{cues:?}");
        let forwarded = out
            .packets
            .iter()
            .filter(|packet| matches!(packet, PipelinePacket::SpliceInfo(_)))
            .count();
        assert_eq!(forwarded, cues.len(), "the cues go on downstream");
    }
}

#[cfg(feature = "av1-encode")]
#[tokio::test]
async fn av1enc_opens_the_period_on_the_splice_frame() {
    use dash_fixture::{cmaf_mux, dash_sink, end_inputs, read_mpd, work_dir};
    use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
    use g2g_plugins::av1enc::Av1Enc;
    use hls_mux_fixture::{bytestream, NullSink};

    let encoded = encode(
        Av1Enc::new().with_speed(10),
        RawVideoFormat::I420,
        &[(5, time_signal(secs(15)))],
    )
    .await;
    assert_eq!(keyframes(&encoded), [0, 15]);

    let dir = work_dir("m2906", "av1");
    let mut mux = cmaf_mux();
    let mut muxed = CollectSink::default();
    let mut configured = false;
    for packet in encoded.packets {
        if let PipelinePacket::CapsChanged(caps) = &packet {
            mux.configure_pipeline(0, caps).unwrap();
            configured = true;
        }
        assert!(configured || matches!(packet, PipelinePacket::SpliceInfo(_)));
        mux.process(0, packet, &mut muxed).await.unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut muxed)
        .await
        .unwrap();

    let mut sink = dash_sink(&dir, 1, 10);
    sink.set_property("splice-periods", PropValue::Bool(true))
        .unwrap();
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    for packet in muxed.packets {
        if !matches!(packet, PipelinePacket::CapsChanged(_)) {
            sink.process(0, packet, &mut NullSink).await.unwrap();
        }
    }
    end_inputs(&mut sink, 1).await;
    let starts: Vec<f64> = read_mpd(&dir)
        .periods
        .iter()
        .map(|period| period.start_secs)
        .collect();
    assert_eq!(starts, [0.0, secs(15)]);
}

#[cfg(all(target_os = "windows", feature = "mf-encode"))]
#[tokio::test]
async fn mfenc_starts_a_keyframe_at_a_splice() {
    check_keyframes(g2g_plugins::mfencode::MfEncode::new, RawVideoFormat::Nv12).await;
}

#[cfg(all(target_os = "linux", feature = "openh264"))]
#[tokio::test]
async fn openh264enc_starts_a_keyframe_at_a_splice() {
    check_keyframes(
        g2g_plugins::openh264enc::OpenH264Enc::new,
        RawVideoFormat::I420,
    )
    .await;
}
