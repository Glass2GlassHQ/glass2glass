// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "webrtc"))]

mod webrtc_http_common;
mod webrtc_streams_common;

use core::task::{Context, Poll};
use std::time::{Duration, Instant};

use str0m::net::{Protocol, Receive};
use str0m::{Event, Input, Output, Rtc};
use tokio::net::{TcpListener, UdpSocket};

use g2g_core::frame::Frame;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, AudioFormat, Caps, FrameTiming, G2gError, MultiInputElement, MultiOutputSink,
    MultiOutputSource, OutputSink, PipelinePacket, PushOutcome,
};
use g2g_plugins::datachannel::{DataChannelEnds, MAX_MESSAGE_SIZE};
use g2g_plugins::webrtc_codec::WebRtcVideoCodec;
use g2g_plugins::webrtcsession::WebRtcSessionSink;
use g2g_plugins::webrtcsink::WebRtcSink;
use g2g_plugins::webrtcwhepsession::WebRtcWhepSessionSrc;
use g2g_plugins::webrtcwhepsrc::WebRtcWhepSrc;
use g2g_plugins::whipserversrc::WhipServerSrc;
use webrtc_http_common::answer_offer;
use webrtc_streams_common::{fixed_caps, synthetic_stream};

const LABEL: &str = "control";
const RUN_TIMEOUT: Duration = Duration::from_secs(20);
const UNIT_INTERVAL: Duration = Duration::from_millis(33);
const VIDEO_PAD: usize = 0;
const AUDIO_PAD: usize = 1;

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

impl MultiOutputSink for Discard {
    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        packet.take();
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        2
    }
}

fn opus_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::Opus,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

async fn free_address() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    listener.local_addr().unwrap().to_string()
}

fn video_unit(sequence: u64, data: &[u8]) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: sequence * UNIT_INTERVAL.as_nanos() as u64,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(data.to_vec(), timing, sequence))
}

// a message past the size limit is dropped, and the ones around it arrive both ways in order
async fn exchange_messages(mut client: DataChannelEnds, mut server: DataChannelEnds) {
    let largest = vec![7u8; MAX_MESSAGE_SIZE];
    client.outgoing.send(b"hello".to_vec()).unwrap();
    client.outgoing.send(vec![0; MAX_MESSAGE_SIZE + 1]).unwrap();
    client.outgoing.send(largest.clone()).unwrap();
    assert_eq!(server.incoming.recv().await.unwrap(), b"hello");
    assert!(server.incoming.recv().await.unwrap() == largest);
    server.outgoing.send(b"welcome".to_vec()).unwrap();
    server.outgoing.send(largest.clone()).unwrap();
    server.outgoing.send(b"zoom in".to_vec()).unwrap();
    assert_eq!(client.incoming.recv().await.unwrap(), b"welcome");
    assert!(client.incoming.recv().await.unwrap() == largest);
    assert_eq!(client.incoming.recv().await.unwrap(), b"zoom in");
}

async fn publish_with_data_channel(
    server_address: String,
    client: DataChannelEnds,
    publish: impl core::future::Future<Output = ()>,
) {
    let mut server = WhipServerSrc::new(format!("http://{server_address}"));
    let server_channel = server.open_data_channel(0, LABEL);
    let mut discard = Discard;
    tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::select! {
            result = server.run(&mut discard) => panic!("the server ended early: {result:?}"),
            () = publish => unreachable!("the publisher never ends"),
            () = exchange_messages(client, server_channel) => {}
        }
    })
    .await
    .expect("the messages arrive");
}

#[tokio::test]
async fn whip_sink_and_server_exchange_messages() {
    let address = free_address().await;
    let mut sink = WebRtcSink::new(format!("http://{address}/whip"));
    let client = sink.open_data_channel(LABEL);
    let codec = WebRtcVideoCodec::H264;
    sink.configure_pipeline(&fixed_caps(codec)).unwrap();
    let publish = async {
        let unit = synthetic_stream(codec, 1).remove(0);
        for sequence in 0..u64::MAX {
            tokio::time::sleep(UNIT_INTERVAL).await;
            sink.process(video_unit(sequence, &unit), &mut Discard)
                .await
                .unwrap();
        }
    };
    publish_with_data_channel(address, client, publish).await;
}

#[tokio::test]
async fn whip_session_sink_and_server_exchange_messages() {
    let address = free_address().await;
    let mut sink = WebRtcSessionSink::new(format!("http://{address}/whip"));
    let client = sink.open_data_channel(LABEL);
    let codec = WebRtcVideoCodec::H264;
    MultiInputElement::configure_pipeline(&mut sink, VIDEO_PAD, &fixed_caps(codec)).unwrap();
    MultiInputElement::configure_pipeline(&mut sink, AUDIO_PAD, &opus_caps()).unwrap();
    let publish = async {
        let unit = synthetic_stream(codec, 1).remove(0);
        for sequence in 0..u64::MAX {
            tokio::time::sleep(UNIT_INTERVAL).await;
            sink.process(VIDEO_PAD, video_unit(sequence, &unit), &mut Discard)
                .await
                .unwrap();
        }
    };
    publish_with_data_channel(address, client, publish).await;
}

// a WHEP server's peer connection that sends back every message it receives
async fn echo_messages(mut rtc: Rtc, socket: UdpSocket) {
    let local = socket.local_addr().unwrap();
    let mut buf = vec![0u8; 2048];
    loop {
        let deadline = loop {
            match rtc.poll_output().unwrap() {
                Output::Timeout(t) => break t,
                Output::Transmit(t) => {
                    socket.send_to(&t.contents, t.destination).await.unwrap();
                }
                Output::Event(Event::ChannelOpen(_, label)) => assert_eq!(label, LABEL),
                Output::Event(Event::ChannelData(message)) => {
                    let mut channel = rtc.channel(message.id).expect("an open channel");
                    assert!(channel.write(message.binary, &message.data).unwrap());
                }
                Output::Event(_) => {}
            }
        };
        let timeout = deadline.saturating_duration_since(Instant::now());
        let input = tokio::select! {
            received = socket.recv_from(&mut buf) => {
                let (n, source) = received.unwrap();
                Input::Receive(Instant::now(), Receive {
                    proto: Protocol::Udp,
                    source,
                    destination: local,
                    contents: buf[..n].try_into().unwrap(),
                })
            }
            () = tokio::time::sleep(timeout) => Input::Timeout(Instant::now()),
        };
        rtc.handle_input(input).unwrap();
    }
}

async fn echo_over_whep(
    listener: TcpListener,
    mut client: DataChannelEnds,
    subscribe: impl core::future::Future<Output = Result<u64, G2gError>>,
) {
    let serve = async {
        let (rtc, socket) = answer_offer(&listener).await;
        echo_messages(rtc, socket).await;
    };
    let exchange = async {
        for message in [b"pan left".to_vec(), vec![9; 20_000]] {
            client.outgoing.send(message.clone()).unwrap();
            assert!(client.incoming.recv().await.unwrap() == message);
        }
    };
    tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::select! {
            result = subscribe => panic!("the source ended early: {result:?}"),
            () = serve => unreachable!("the server never ends"),
            () = exchange => {}
        }
    })
    .await
    .expect("the messages come back");
}

#[tokio::test]
async fn whep_sources_exchange_messages_with_the_server() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut source = WebRtcWhepSrc::new(format!("http://{}/whep", listener.local_addr().unwrap()));
    let client = source.open_data_channel(LABEL);
    source
        .configure_pipeline(&fixed_caps(WebRtcVideoCodec::default()))
        .unwrap();
    echo_over_whep(listener, client, source.run(&mut Discard)).await;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut source =
        WebRtcWhepSessionSrc::new(format!("http://{}/whep", listener.local_addr().unwrap()));
    let client = source.open_data_channel(LABEL);
    echo_over_whep(listener, client, source.run(&mut Discard)).await;
}
