// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// received frames are stamped by arrival in g2g's WebRTC sources, so a bare str0m peer reads the RTP timestamps
#![cfg(all(target_os = "linux", feature = "webrtc"))]

mod webrtc_duplex_common;
mod webrtc_http_common;
mod webrtc_streams_common;

use core::future::{ready, Future, Ready};
use core::pin::Pin;
use core::task::{Context, Poll};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use g2g_core::element::DynAsyncElement;
use g2g_core::frame::Frame;
use g2g_core::runtime::{run_duplex_session, DynSourceLoop, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, FrameTiming, G2gError, OutputSink, PipelinePacket,
    PushOutcome, Segment,
};
use g2g_plugins::webrtc_codec::WebRtcVideoCodec;
use g2g_plugins::webrtcduplex::{SdpChannel, SignalRole, WebRtcDuplexSession};
use g2g_plugins::webrtcsink::WebRtcSink;
use str0m::net::{Protocol, Receive};
use str0m::{Event, Input, Output, Rtc};
use tokio::net::{TcpListener, UdpSocket};
use tokio::sync::mpsc;

use webrtc_duplex_common::{Received, RecordingSink, ZeroClock, FRAME_INTERVAL};
use webrtc_http_common::{answer_offer, answering_peer};
use webrtc_streams_common::{fixed_caps, synthetic_stream};

const CODEC: WebRtcVideoCodec = WebRtcVideoCodec::H264;
const VIDEO_CLOCK_HZ: u64 = 90_000;
const FRAMES_PER_PASS: usize = 45;
const RUN_TIMEOUT: Duration = Duration::from_secs(20);
const DRAIN: Duration = Duration::from_millis(500);

// a file played twice: the frame times start at zero again behind the second `Segment`
fn looped_stream() -> Vec<PipelinePacket> {
    let interval_ns = FRAME_INTERVAL.as_nanos() as u64;
    let units = synthetic_stream(CODEC, FRAMES_PER_PASS);
    (0..2)
        .flat_map(|pass| {
            let segment = Segment {
                base: pass * FRAMES_PER_PASS as u64 * interval_ns,
                ..Segment::new()
            };
            let frames = units.iter().enumerate().map(move |(index, unit)| {
                let timing = FrameTiming {
                    pts_ns: index as u64 * interval_ns,
                    ..FrameTiming::default()
                };
                PipelinePacket::DataFrame(Frame::from_system_bytes(
                    unit.clone(),
                    timing,
                    index as u64,
                ))
            });
            core::iter::once(PipelinePacket::Segment(segment)).chain(frames)
        })
        .collect()
}

// records the RTP timestamp of every received frame until the peer is dropped
async fn record_timestamps(mut rtc: Rtc, socket: UdpSocket, timestamps: Arc<Mutex<Vec<u64>>>) {
    let local = socket.local_addr().unwrap();
    let mut datagram = [0u8; 2000];
    loop {
        let deadline = loop {
            match rtc.poll_output().expect("the peer runs") {
                Output::Timeout(deadline) => break deadline,
                Output::Transmit(transmit) => {
                    let _ = socket
                        .send_to(&transmit.contents, transmit.destination)
                        .await;
                }
                Output::Event(Event::MediaData(data)) => {
                    timestamps.lock().unwrap().push(data.time.numer());
                }
                Output::Event(_) => {}
            }
        };
        let timeout = deadline.saturating_duration_since(Instant::now());
        tokio::select! {
            received = socket.recv_from(&mut datagram) => {
                let (length, source) = received.unwrap();
                if let Ok(contents) = datagram[..length].try_into() {
                    let receive = Receive { proto: Protocol::Udp, source, destination: local, contents };
                    rtc.handle_input(Input::Receive(Instant::now(), receive)).unwrap();
                }
            }
            _ = tokio::time::sleep(timeout) => {
                rtc.handle_input(Input::Timeout(Instant::now())).unwrap();
            }
        }
    }
}

fn assert_one_timeline(timestamps: &[u64]) {
    assert!(
        timestamps.len() > FRAMES_PER_PASS * 3 / 2,
        "{} frames arrived, too few to reach into the second pass",
        timestamps.len()
    );
    let interval_ticks = FRAME_INTERVAL.as_nanos() as u64 * VIDEO_CLOCK_HZ / 1_000_000_000;
    for pair in timestamps.windows(2) {
        let step = pair[1].wrapping_sub(pair[0]) as i64;
        assert!(
            step > 0 && step <= 5 * interval_ticks as i64,
            "timestamps {} and {} follow each other",
            pair[0],
            pair[1]
        );
    }
}

struct Discard;

impl OutputSink for Discard {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        packet.take();
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn webrtcsink_timestamps_go_on_over_a_loop() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/whip", listener.local_addr().unwrap());
    let timestamps = Arc::new(Mutex::new(Vec::new()));
    let peer = async {
        let (rtc, socket) = answer_offer(&listener).await;
        record_timestamps(rtc, socket, timestamps.clone()).await;
    };
    let publish = async {
        let mut sink = WebRtcSink::new(url);
        AsyncElement::configure_pipeline(&mut sink, &fixed_caps(CODEC)).unwrap();
        for packet in looped_stream() {
            AsyncElement::process(&mut sink, packet, &mut Discard)
                .await
                .unwrap();
            tokio::time::sleep(FRAME_INTERVAL).await;
        }
        tokio::time::sleep(DRAIN).await;
    };
    tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::select! { _ = peer => {}, _ = publish => {} }
    })
    .await
    .expect("the run ends");
    assert_one_timeline(&timestamps.lock().unwrap());
}

struct LoopedSource;

impl SourceLoop for LoopedSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(fixed_caps(CODEC)))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for packet in looped_stream() {
                out.push(packet).await?;
                tokio::time::sleep(FRAME_INTERVAL).await;
            }
            tokio::time::sleep(DRAIN).await;
            out.push(PipelinePacket::Eos).await?;
            Ok(2 * FRAMES_PER_PASS as u64)
        })
    }
}

#[tokio::test]
async fn duplex_timestamps_go_on_over_a_loop() {
    let (offer_tx, mut offer_rx) = mpsc::channel(4);
    let (answer_tx, answer_rx) = mpsc::channel(4);
    let mut session = WebRtcDuplexSession::new(
        SignalRole::Offerer,
        SdpChannel::from_halves(offer_tx, answer_rx),
        1,
    )
    .with_linger(Duration::ZERO);
    let timestamps = Arc::new(Mutex::new(Vec::new()));
    let peer = async {
        let offer: String = offer_rx.recv().await.expect("an offer");
        let (rtc, socket, answer) = answering_peer(&offer).await;
        answer_tx.send(answer).await.expect("the session reads");
        record_timestamps(rtc, socket, timestamps.clone()).await;
    };
    let run = async {
        let mut source = LoopedSource;
        let mut sink = RecordingSink {
            received: Arc::new(Mutex::new(Received::default())),
        };
        let sources: Vec<&mut dyn DynSourceLoop> = vec![&mut source];
        let sinks: Vec<&mut dyn DynAsyncElement> = vec![&mut sink];
        run_duplex_session(sources, &mut session, sinks, &ZeroClock, 8)
            .await
            .expect("the session runs");
    };
    tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::select! { _ = peer => {}, _ = run => {} }
    })
    .await
    .expect("the run ends");
    assert_one_timeline(&timestamps.lock().unwrap());
}
