// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "dash", feature = "http-server"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{audio_access_units, concat, dash_sink, end_inputs, read_mpd};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};

use std::path::Path;

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    ByteStreamEncoding, G2gError, MultiInputElement, OutputSink, PropValue, PushOutcome, Segment,
};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::mpd::write_mpd;

const GOPS: usize = 4;
// what tsmux adds to every timestamp it writes at a variable bit rate
const DECODER_DELAY_NS: u64 = 100_000_000;

#[derive(Default)]
struct Received {
    bytes: Vec<u8>,
    segments: Vec<Segment>,
}

impl OutputSink for Received {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take() {
            Some(PipelinePacket::DataFrame(frame)) => self
                .bytes
                .extend_from_slice(frame.domain.as_system_slice().unwrap()),
            Some(PipelinePacket::Segment(segment)) => self.segments.push(segment),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

struct ServedPackage {
    // serves the files until it is dropped
    _sink: DashSink,
    url: String,
    stream: Vec<u8>,
}

async fn serve_ts_package(dir: &Path) -> ServedPackage {
    let video = with_parameter_sets(synthetic_aus(GOPS));
    let ts = mux_av_ts(&video, &audio_access_units(GOPS * GOP)).await;
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut sink = dash_sink(dir, 1, 1);
    sink.set_property("http-address", PropValue::Str("127.0.0.1".into()))
        .unwrap();
    sink.set_property("http-port", PropValue::Uint(u64::from(port)))
        .unwrap();
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    for (bytes, timing) in &ts {
        sink.process(0, frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(&mut sink, 1).await;
    ServedPackage {
        _sink: sink,
        url: format!("http://127.0.0.1:{port}/dash.mpd"),
        stream: concat(&ts),
    }
}

async fn play(mut source: DashSrc) -> Received {
    let caps = source.intercept_caps().await.unwrap();
    assert_eq!(caps, bytestream(ByteStreamEncoding::MpegTs));
    source.configure_pipeline(&caps).unwrap();
    let mut received = Received::default();
    source.run(&mut received).await.unwrap();
    received
}

#[tokio::test]
async fn a_ts_representation_plays_back_byte_for_byte() {
    let dir = dash_fixture::work_dir("m2852", "static");
    let package = serve_ts_package(&dir).await;
    assert_eq!(play(DashSrc::new(&package.url)).await.bytes, package.stream);
    let low_latency = DashSrc::new(&package.url).with_low_latency();
    assert_eq!(play(low_latency).await.bytes, package.stream);
}

#[tokio::test]
async fn a_second_ts_period_starts_at_its_first_pes_timestamp() {
    let dir = dash_fixture::work_dir("m2852", "periods");
    let package = serve_ts_package(&dir).await;
    let mut mpd = read_mpd(&dir);
    let mut second = mpd.periods[0].clone();
    second.start_secs = mpd.duration_secs;
    mpd.duration_secs *= 2.0;
    mpd.periods.push(second);
    std::fs::write(dir.join("dash.mpd"), write_mpd(&mpd).unwrap()).unwrap();

    let low_latency = DashSrc::new(&package.url).with_low_latency();
    for source in [DashSrc::new(&package.url), low_latency] {
        let received = play(source).await;
        assert_eq!(received.bytes, package.stream.repeat(2));
        assert_eq!(received.segments.len(), 1);
        let segment = &received.segments[0];
        assert_eq!(segment.base, GOPS as u64 * 1_000_000_000);
        assert_eq!(segment.start, DECODER_DELAY_NS);
    }
}
