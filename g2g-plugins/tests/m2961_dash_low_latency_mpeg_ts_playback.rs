// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "dash", feature = "http-server"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, synthetic_aus, NullSink, FRAME_25FPS_NS, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{audio_access_units, end_inputs};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};
#[path = "common/low_latency_dash.rs"]
mod low_latency_dash;
use low_latency_dash::low_latency_sink;
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{segmentation_descriptor, splice_packet, time_signal_with};

use core::time::Duration;
use std::sync::{Arc, Mutex};

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    ByteStreamEncoding, G2gError, MultiInputElement, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::dashsrc::DashSrc;

const SECONDS: usize = 4;
// a video frame, then an audio frame of the same length
const FRAMES_PER_SECOND: usize = 2 * GOP;
const FRAME_INTERVAL: Duration = Duration::from_nanos(FRAME_25FPS_NS / 2);
// longer than the live part of the run, so only the first MPD addresses the segments
const RELOAD_INTERVAL_MS: u64 = 5_000;
const FRAME_WAIT: Duration = Duration::from_secs(2);
// in the middle of the third segment
const CUE_AT_FRAME: usize = 2 * FRAMES_PER_SECOND + GOP;
const SPLICE_SECS: f64 = 3.5;
// longer than one transport stream packet
const DESCRIPTORS: usize = 12;

#[derive(Default)]
struct Played {
    bytes: Vec<u8>,
    // how much had been played when each cue arrived
    cues_at: Vec<usize>,
}

#[derive(Clone, Default)]
struct Received(Arc<Mutex<Played>>);

impl OutputSink for Received {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let mut played = self.0.lock().unwrap();
        match packet_slot.take() {
            Some(PipelinePacket::DataFrame(frame)) => {
                let bytes = frame.domain.as_system_slice().unwrap();
                played.bytes.extend_from_slice(bytes);
            }
            Some(PipelinePacket::SpliceInfo(_)) => {
                let at = played.bytes.len();
                played.cues_at.push(at);
            }
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn each_frame_is_played_before_the_encoder_has_the_next_one() {
    let dir = dash_fixture::work_dir("m2961", "playback");
    let video = with_parameter_sets(synthetic_aus(SECONDS));
    let ts = mux_av_ts(&video, &audio_access_units(SECONDS * GOP)).await;
    let (mut sink, port) = low_latency_sink(&dir, 1);
    for (name, value) in [
        ("suggested-presentation-delay", PropValue::Uint(1000)),
        ("scte-35", PropValue::Str("inband".into())),
    ] {
        sink.set_property(name, value).unwrap();
    }
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();

    let start = tokio::time::Instant::now();
    let (joined, live) = ts.split_at(FRAMES_PER_SECOND + 1);
    for (index, (bytes, timing)) in joined.iter().enumerate() {
        tokio::time::sleep_until(start + FRAME_INTERVAL * index as u32).await;
        sink.process(0, frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }

    let received = Received::default();
    let mut out = received.clone();
    let player = async {
        let mut source = DashSrc::new(format!("http://127.0.0.1:{port}/dash.mpd"))
            .with_low_latency()
            .with_reload_interval_ms(RELOAD_INTERVAL_MS);
        source
            .configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
            .unwrap();
        source.run(&mut out).await.unwrap();
    };
    let encoder = async {
        for (index, (bytes, timing)) in live.iter().enumerate() {
            let at = joined.len() + index;
            tokio::time::sleep_until(start + FRAME_INTERVAL * at as u32).await;
            if at == CUE_AT_FRAME {
                let descriptors = vec![segmentation_descriptor(Some(1.0), 0); DESCRIPTORS];
                let section = time_signal_with(SPLICE_SECS, &descriptors);
                let cue = splice_packet(section, timing.pts_ns);
                sink.process(0, cue, &mut NullSink).await.unwrap();
            }
            sink.process(0, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
            let arrives = async {
                while !received.0.lock().unwrap().bytes.ends_with(bytes) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            };
            let arrived = tokio::time::timeout(FRAME_WAIT, arrives).await;
            assert!(arrived.is_ok(), "live frame {index}");
        }
        end_inputs(&mut sink, 1).await;
    };
    tokio::time::timeout(Duration::from_secs(20), async {
        tokio::join!(player, encoder)
    })
    .await
    .unwrap();

    let played = received.0.lock().unwrap();
    let segments: Vec<Vec<u8>> = (1..=SECONDS)
        .map(|number| std::fs::read(dir.join(format!("video_0_{number:05}.ts"))).unwrap())
        .collect();
    // the presentation delay reaches back to the first segment or the second
    let started_at = segments[..2]
        .iter()
        .position(|segment| played.bytes.starts_with(segment))
        .unwrap();
    assert_eq!(played.bytes, segments[started_at..].concat());
    // ahead of the frame it arrived with, and only once though the next segment repeats it
    let before_cue: usize = segments[started_at..2].iter().map(Vec::len).sum();
    let frames_before_cue: usize = ts[2 * FRAMES_PER_SECOND..CUE_AT_FRAME]
        .iter()
        .map(|(bytes, _)| bytes.len())
        .sum();
    assert_eq!(played.cues_at, [before_cue + frames_before_cue]);
}
