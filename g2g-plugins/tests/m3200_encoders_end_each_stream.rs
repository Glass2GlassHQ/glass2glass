// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/element_in_a_graph.rs"]
mod element_in_a_graph;
#[path = "common/pcm_ramp.rs"]
mod pcm_ramp;
#[path = "common/scripted_source.rs"]
mod scripted_source;
#[path = "common/timeline_ends.rs"]
mod timeline_ends;

#[cfg(feature = "ffmpeg")]
#[path = "common/runner_order.rs"]
mod runner_order;

#[cfg(feature = "ffmpeg")]
use collect_sink::CollectSink;
#[cfg(feature = "mp3-encode")]
use element_in_a_graph::sent_in_a_graph;
use g2g_core::AsyncElement;
#[cfg(feature = "ffmpeg")]
use g2g_core::G2gError;
#[cfg(any(feature = "ffmpeg", feature = "mp3-encode"))]
use g2g_core::{PipelinePacket, Segment};
use g2g_plugins::adpcm::AdpcmEnc;
use g2g_plugins::flacenc::FlacEnc;
use pcm_ramp::{pcm_ramp, s16_caps};
#[cfg(feature = "ffmpeg")]
use runner_order::RunnerOrder;
use timeline_ends::{assert_ends_before_a_segment, assert_ends_before_new_caps, assert_runs_on};

async fn assert_encodes_each_stream_alone<E: AsyncElement>(new_encoder: impl Fn() -> E) {
    let caps = s16_caps(1, 48_000);
    let input = || pcm_ramp(1, 48_000);
    assert_ends_before_a_segment(&new_encoder, &caps, input).await;
    assert_runs_on(&new_encoder, &caps, input).await;
    for (channels, sample_rate) in [(1, 32_000), (2, 48_000)] {
        let changed = s16_caps(channels, sample_rate);
        let after = || pcm_ramp(channels, sample_rate);
        assert_ends_before_new_caps(&new_encoder, [(&caps, &input), (&changed, &after)]).await;
    }
}

#[tokio::test]
async fn flacenc() {
    assert_encodes_each_stream_alone(FlacEnc::new).await;
}

#[tokio::test]
async fn adpcmenc() {
    assert_encodes_each_stream_alone(AdpcmEnc::new).await;
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn avenc_aac() {
    let new_encoder = g2g_plugins::ffmpegaacenc::FfmpegAacEnc::new;
    let caps = s16_caps(1, 48_000);
    let input = || pcm_ramp(1, 48_000);
    assert_ends_before_a_segment(new_encoder, &caps, input).await;
    assert_runs_on(new_encoder, &caps, input).await;
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn avenc_aac_changes_its_shape_only_between_streams() {
    let mut encoder = RunnerOrder::new(g2g_plugins::ffmpegaacenc::FfmpegAacEnc::new());
    let mut sink = CollectSink::default();
    encoder.configure_pipeline(&s16_caps(1, 48_000)).unwrap();
    let new_shape = || PipelinePacket::CapsChanged(s16_caps(1, 32_000));
    for packet in pcm_ramp(1, 48_000) {
        encoder.process(packet, &mut sink).await.unwrap();
    }
    assert_eq!(
        encoder.process(new_shape(), &mut sink).await,
        Err(G2gError::CapsMismatch)
    );
    let segment = PipelinePacket::Segment(Segment::new());
    encoder.process(segment, &mut sink).await.unwrap();
    encoder.process(new_shape(), &mut sink).await.unwrap();
}

#[cfg(all(target_os = "windows", feature = "mf-aac"))]
#[tokio::test]
async fn mfaacenc() {
    assert_encodes_each_stream_alone(g2g_plugins::mfaacencode::MfAacEncode::new).await;
}

#[cfg(all(target_os = "macos", feature = "audiotoolbox-aac"))]
#[tokio::test]
async fn atenc() {
    assert_encodes_each_stream_alone(g2g_plugins::atenc::AtEnc::new).await;
}

#[cfg(feature = "opus")]
#[tokio::test]
async fn opusenc() {
    let new_encoder = g2g_plugins::opusenc::OpusEnc::new;
    let caps = s16_caps(1, 48_000);
    let input = || pcm_ramp(1, 48_000);
    assert_ends_before_a_segment(new_encoder, &caps, input).await;
    assert_runs_on(new_encoder, &caps, input).await;
}

#[cfg(feature = "mp3-encode")]
fn lame_is_missing() -> bool {
    let missing = g2g_plugins::lamemp3enc::missing_library();
    if let Some(library) = missing {
        eprintln!("skipping: {library} is not installed");
    }
    missing.is_some()
}

#[cfg(feature = "mp3-encode")]
#[tokio::test]
async fn lamemp3enc() {
    if lame_is_missing() {
        return;
    }
    let new_encoder = g2g_plugins::lamemp3enc::LameMp3Enc::new;
    let caps = s16_caps(1, 48_000);
    let input = || pcm_ramp(1, 48_000);
    assert_runs_on(new_encoder, &caps, input).await;
    let changed = s16_caps(2, 32_000);
    let after = || pcm_ramp(2, 32_000);
    assert_ends_before_new_caps(new_encoder, [(&caps, &input), (&changed, &after)]).await;
}

#[cfg(feature = "mp3-encode")]
#[tokio::test]
async fn lamemp3enc_lowers_the_start_it_sent() {
    if lame_is_missing() {
        return;
    }
    const LOWERED_BY_NS: u64 = 10_000_000;
    let mut packets = pcm_ramp(1, 48_000);
    packets.insert(2, PipelinePacket::Segment(Segment::new()));
    let opening = Segment {
        start: LOWERED_BY_NS,
        ..Segment::new()
    };
    packets.insert(0, PipelinePacket::Segment(opening));
    packets.push(PipelinePacket::Eos);
    let encoder = g2g_plugins::lamemp3enc::LameMp3Enc::new();
    let sent: Vec<Segment> = sent_in_a_graph(encoder, &s16_caps(1, 48_000), packets)
        .await
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::Segment(segment) => Some(segment),
            _ => None,
        })
        .collect();
    let [opened, lowered] = sent[..] else {
        panic!("one segment for each that came in: {sent:?}");
    };
    assert_eq!(opened.start - lowered.start, LOWERED_BY_NS);
    assert_eq!(opened.base, lowered.base);
}

#[cfg(feature = "mp3-encode")]
#[tokio::test]
async fn lamemp3enc_sends_its_last_frames_before_a_gap() {
    if lame_is_missing() {
        return;
    }
    let mut packets = pcm_ramp(1, 48_000);
    packets.push(PipelinePacket::Gap {
        pts_ns: 1_000_000_000,
        duration_ns: 1_000_000_000,
    });
    packets.push(PipelinePacket::Eos);
    let encoder = g2g_plugins::lamemp3enc::LameMp3Enc::new();
    let sent = sent_in_a_graph(encoder, &s16_caps(1, 48_000), packets).await;
    let is_frame = |packet: &PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
    let gap = sent
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Gap { .. }))
        .expect("the gap is passed on");
    assert!(sent[..gap].iter().any(is_frame));
    assert!(!sent[gap..].iter().any(is_frame));
}
