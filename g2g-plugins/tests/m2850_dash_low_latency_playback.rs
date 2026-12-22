// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "dash", feature = "http-server"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, concat, dash_sink, end_inputs, feed, mux};

use core::time::Duration;
use std::sync::{Arc, Mutex};

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    ByteStreamEncoding, G2gError, MultiInputElement, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::dashsrc::DashSrc;

const SEGMENTS: usize = 5;
const CHUNK_DURATION: Duration = Duration::from_millis(200);
const CHUNKS_PER_SEGMENT: usize = 5;
// longer than the live part of the run, so only the first MPD addresses the segments
const RELOAD_INTERVAL_MS: u64 = 5_000;
const CHUNK_WAIT: Duration = Duration::from_secs(2);

#[derive(Clone, Default)]
struct Received(Arc<Mutex<Vec<Vec<u8>>>>);

impl OutputSink for Received {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            let bytes = frame.domain.as_system_slice().unwrap().to_vec();
            self.0.lock().unwrap().push(bytes);
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn dashsrc_follows_the_live_edge_chunk_by_chunk_without_reloading_the_mpd() {
    let dir = dash_fixture::work_dir("m2850", "playback");
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION.as_millis() as u64);
    let track = mux(muxer, &h264_caps(), &synthetic_aus(SEGMENTS)).await;
    let mut sink = dash_sink(&dir, 1, 1);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("low-latency", PropValue::Bool(true)),
        ("suggested-presentation-delay", PropValue::Uint(1000)),
        ("http-address", PropValue::Str("127.0.0.1".into())),
        ("http-port", PropValue::Uint(u64::from(port))),
    ] {
        sink.set_property(name, value).unwrap();
    }

    // the chunks of a live encoder, one every chunk duration
    let start = tokio::time::Instant::now();
    let (joined, live) = track.split_at(CHUNKS_PER_SEGMENT + 1);
    for (index, chunk) in joined.iter().enumerate() {
        tokio::time::sleep_until(start + CHUNK_DURATION * index as u32).await;
        feed(&mut sink, &[vec![chunk.clone()]]).await;
    }

    let received = Received::default();
    let mut out = received.clone();
    let player = async {
        let mut src = DashSrc::new(format!("http://127.0.0.1:{port}/dash.mpd"))
            .with_low_latency()
            .with_reload_interval_ms(RELOAD_INTERVAL_MS);
        src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        src.run(&mut out).await.unwrap();
    };
    let encoder = async {
        for (index, (bytes, timing)) in live.iter().enumerate() {
            tokio::time::sleep_until(start + CHUNK_DURATION * (joined.len() + index) as u32).await;
            sink.process(0, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
            // the encoder has no later chunk until this one is out of the player
            let arrives = async {
                while received.0.lock().unwrap().last() != Some(bytes) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            };
            let arrived = tokio::time::timeout(CHUNK_WAIT, arrives).await;
            assert!(arrived.is_ok(), "live chunk {index}");
        }
        end_inputs(&mut sink, 1).await;
    };
    tokio::time::timeout(Duration::from_secs(20), async {
        tokio::join!(player, encoder)
    })
    .await
    .unwrap();

    let received = received.0.lock().unwrap();
    let init = std::fs::read(dir.join("video_0_init.mp4")).unwrap();
    assert_eq!(received[0], init);
    let played = received[1..].concat();
    // the presentation delay reaches back to the boundary between the first two segments
    let from_first_segment = &concat(&track)[init.len()..];
    let from_second_segment = concat(&track[CHUNKS_PER_SEGMENT..]);
    assert!(played == from_first_segment || played == from_second_segment);
}
