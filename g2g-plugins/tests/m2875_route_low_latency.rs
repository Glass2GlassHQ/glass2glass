// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, h264_caps, synthetic_aus};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, end_inputs, feed, listed_bytes, mux, read_mpd};

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    ByteStreamEncoding, G2gError, MultiInputElement, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::routesrc::RouteSrc;

const CHUNK_MS: u64 = 200;
const LOOPBACK: &str = "127.0.0.1";
const RECEIVE_DEADLINE: Duration = Duration::from_secs(10);

#[derive(Debug)]
struct ChunkSink {
    chunks: Vec<Vec<u8>>,
    media_arrived: std::sync::Arc<tokio::sync::Notify>,
}

impl OutputSink for ChunkSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            if !self.chunks.is_empty() {
                self.media_arrived.notify_one();
            }
            self.chunks
                .push(frame.domain.as_system_slice().unwrap().to_vec());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn chunks_arrive_before_the_segment_they_belong_to_is_closed() {
    let dir = dash_fixture::work_dir("m2875", "chunks");
    let port = UdpSocket::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let video = mux(
        cmaf_mux().with_chunk_duration_ms(CHUNK_MS),
        &h264_caps(),
        &synthetic_aus(1),
    )
    .await;
    let chunk_count = video
        .iter()
        .flat_map(|(bytes, _)| bytes.windows(4))
        .filter(|window| window == b"moof")
        .count();
    assert!(chunk_count > 1);

    let mut source = RouteSrc::default();
    for (name, value) in [
        ("address", PropValue::Str(LOOPBACK.into())),
        ("port", PropValue::Uint(u64::from(port))),
        ("low-latency", PropValue::Bool(true)),
        ("num-buffers", PropValue::Int(1 + chunk_count as i64)),
    ] {
        source.set_property(name, value).unwrap();
    }
    source
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut sink = dash_sink(&dir, 1, 1);
    for (name, value) in [
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-port", PropValue::Uint(u64::from(port))),
        ("route-low-latency", PropValue::Bool(true)),
    ] {
        sink.set_property(name, value).unwrap();
    }

    let media_arrived = std::sync::Arc::new(tokio::sync::Notify::new());
    let mut received = ChunkSink {
        chunks: Vec::new(),
        media_arrived: media_arrived.clone(),
    };
    let send = async {
        feed(&mut sink, &[video]).await;
        media_arrived.notified().await;
        assert!(
            !dir.join("video_0_00001.m4s").exists(),
            "the segment is still open"
        );
        end_inputs(&mut sink, 1).await;
    };
    let (outcome, ()) = tokio::time::timeout(RECEIVE_DEADLINE, async {
        tokio::join!(source.run(&mut received), send)
    })
    .await
    .expect("every chunk arrives");
    outcome.unwrap();

    let mpd = read_mpd(&dir);
    let representation = &mpd.periods[0].adaptation_sets[0].representations[0];
    assert_eq!(received.chunks.len(), 1 + chunk_count);
    assert_eq!(
        received.chunks.concat(),
        listed_bytes(&dir, &mpd, representation)
    );
}

#[cfg(feature = "http-server")]
#[tokio::test]
async fn low_latency_http_and_route_send_the_same_segments() {
    const GOPS: usize = 3;
    let dir = dash_fixture::work_dir("m2875", "http");
    let port = UdpSocket::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let http_port = std::net::TcpListener::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut source = RouteSrc::default();
    for (name, value) in [
        ("address", PropValue::Str(LOOPBACK.into())),
        ("port", PropValue::Uint(u64::from(port))),
        ("num-buffers", PropValue::Int(1 + GOPS as i64)),
    ] {
        source.set_property(name, value).unwrap();
    }
    source
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut sink = dash_sink(&dir, 1, 1);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("low-latency", PropValue::Bool(true)),
        ("http-address", PropValue::Str(LOOPBACK.into())),
        ("http-port", PropValue::Uint(u64::from(http_port))),
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-port", PropValue::Uint(u64::from(port))),
        ("route-low-latency", PropValue::Bool(true)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_MS);
    let inputs = [mux(muxer, &h264_caps(), &synthetic_aus(GOPS)).await];
    let mut received = hls_mux_fixture::CaptureSink::default();
    let (outcome, ()) = tokio::time::timeout(RECEIVE_DEADLINE, async {
        tokio::join!(
            source.run(&mut received),
            dash_fixture::package(&mut sink, &inputs)
        )
    })
    .await
    .expect("every segment arrives");
    outcome.unwrap();
    let mpd = read_mpd(&dir);
    let representation = &mpd.periods[0].adaptation_sets[0].representations[0];
    assert_eq!(
        dash_fixture::concat(&received.frames),
        listed_bytes(&dir, &mpd, representation)
    );
}

#[test]
fn what_route_cannot_send_early_is_refused() {
    let isobmff = bytestream(ByteStreamEncoding::IsoBmff);
    let configure = |name: &str, properties: &[(&str, PropValue)]| {
        let mut sink = dash_sink(&dash_fixture::work_dir("m2875", name), 1, 1);
        sink.set_property("route-address", PropValue::Str(LOOPBACK.into()))
            .unwrap();
        for (name, value) in properties {
            sink.set_property(name, value.clone()).unwrap();
        }
        sink.configure_pipeline(0, &isobmff)
    };
    let early = ("route-low-latency", PropValue::Bool(true));
    let inband = ("scte-35", PropValue::Str("inband".into()));
    assert!(configure("inband", &[early.clone(), inband]).is_err());
    let in_mpd = ("scte-35", PropValue::Str("xmlbin".into()));
    assert!(configure("mpd", &[early, in_mpd]).is_ok());
}
