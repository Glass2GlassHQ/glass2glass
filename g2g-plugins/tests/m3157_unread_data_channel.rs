// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(feature = "webrtc", feature = "webtransport"))]

#[cfg(feature = "webrtc")]
mod webrtc_duplex_common;
#[cfg(feature = "webrtc")]
mod webrtc_streams_common;
#[cfg(feature = "webtransport")]
mod webtransport_common;

use std::time::Duration;

use g2g_plugins::datachannel::MAX_UNREAD_MESSAGES;

const SENT: usize = 3 * MAX_UNREAD_MESSAGES;

fn message(index: usize) -> Vec<u8> {
    index.to_be_bytes().to_vec()
}

#[cfg(feature = "webrtc")]
#[tokio::test]
async fn a_webrtc_channel_closes_when_its_messages_are_left_unread() {
    use std::sync::{Arc, Mutex};

    use g2g_plugins::webrtc_codec::WebRtcVideoCodec;
    use g2g_plugins::webrtcduplex::{SdpChannel, SignalRole, WebRtcDuplexSession};
    use webrtc_duplex_common::{run_peer, Received, ZeroClock};
    use webrtc_streams_common::synthetic_stream;

    const FRAMES: usize = 60;
    const LABEL: &str = "input";
    let codec = WebRtcVideoCodec::default();
    let units = Arc::new(synthetic_stream(codec, FRAMES));
    let (client_signal, host_signal) = SdpChannel::pair();
    let mut client = WebRtcDuplexSession::new(SignalRole::Offerer, client_signal, 1);
    let mut host = WebRtcDuplexSession::new(SignalRole::Answerer, host_signal, 1);
    let client_channel = client.open_data_channel(LABEL);
    let mut host_channel = host.open_data_channel(LABEL);
    for index in 0..SENT {
        client_channel.outgoing.send(message(index)).unwrap();
    }

    let video = Arc::new(Mutex::new(Received::default()));
    let ignored = Arc::new(Mutex::new(Received::default()));
    let (client_result, host_result) = tokio::time::timeout(Duration::from_secs(40), async {
        tokio::join!(
            run_peer(codec, units.clone(), &mut client, ignored, &ZeroClock),
            run_peer(codec, units.clone(), &mut host, video.clone(), &ZeroClock)
        )
    })
    .await
    .expect("the session ends in time");
    client_result.expect("client session");
    host_result.expect("host session");

    let queued: Vec<Vec<u8>> =
        core::iter::from_fn(|| host_channel.incoming.try_recv().ok()).collect();
    let first: Vec<Vec<u8>> = (0..MAX_UNREAD_MESSAGES).map(message).collect();
    assert_eq!(queued, first);
    // the handshake drops the first units
    let units = video.lock().unwrap().units.len();
    assert!(units >= FRAMES / 2, "{units} video units");
}

#[cfg(feature = "webtransport")]
#[tokio::test]
async fn a_quic_channel_holds_its_peer_back_and_loses_nothing() {
    use g2g_core::runtime::{run_simple_pipeline, LatencyProfile};
    use g2g_core::{AsyncElement, PipelinePacket};
    use g2g_plugins::remotewtsink::RemoteWtSink;
    use g2g_plugins::remotewtsrc::RemoteWtSrc;
    use webtransport_common::{
        test_caps, test_frame, CollectSink, NullOut, TestCert, ZeroClock, FRAME_LEN,
    };

    let tls = TestCert::generate("m3157");
    let mut remote = RemoteWtSink::new("quic://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let mut host_channel = remote.open_data_channel();
    let port = remote.listen().unwrap().port();
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(format!("quic://127.0.0.1:{port}"), tls.hash_hex.clone())
        .with_frame_limit(2);
    let mut client_channel = source.open_data_channel();
    for index in 0..SENT {
        client_channel.outgoing.send(message(index)).unwrap();
    }
    let host = async {
        remote.configure_pipeline(&test_caps()).unwrap();
        let mut null = NullOut;
        // the first frame makes the sink accept the client
        let first = PipelinePacket::DataFrame(test_frame(0, FRAME_LEN));
        remote.process(first, &mut null).await.unwrap();
        while host_channel.incoming.len() < MAX_UNREAD_MESSAGES {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // a full queue does not hold up the other direction
        host_channel.outgoing.send(b"cursor".to_vec()).unwrap();
        assert_eq!(client_channel.incoming.recv().await.unwrap(), b"cursor");
        for index in 0..SENT {
            assert_eq!(host_channel.incoming.recv().await, Some(message(index)));
        }
        let last = PipelinePacket::DataFrame(test_frame(1, FRAME_LEN));
        remote.process(last, &mut null).await.unwrap();
        remote
            .process(PipelinePacket::Eos, &mut null)
            .await
            .unwrap();
    };
    let mut sink = CollectSink::default();
    let capacity = LatencyProfile::Live.link_capacity();
    let receive = run_simple_pipeline(&mut source, &mut sink, &ZeroClock, capacity);
    let ((), received) = tokio::time::timeout(Duration::from_secs(20), async {
        tokio::join!(host, receive)
    })
    .await
    .expect("the session ends in time");
    received.unwrap();
}

#[cfg(feature = "webtransport")]
#[tokio::test]
async fn video_goes_on_over_a_websocket_whose_messages_are_left_unread() {
    use g2g_core::runtime::{run_simple_pipeline, LatencyProfile};
    use g2g_core::{AsyncElement, PipelinePacket};
    use g2g_plugins::remotewtsink::RemoteWtSink;
    use g2g_plugins::remotewtsrc::RemoteWtSrc;
    use webtransport_common::{
        test_caps, test_frame, CollectSink, NullOut, TestCert, ZeroClock, FRAME_LEN,
    };

    // long enough for the message past the full queue to arrive
    const SETTLE: Duration = Duration::from_millis(200);
    let tls = TestCert::generate("m3157-wss");
    let mut remote = RemoteWtSink::new("wss://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let host_channel = remote.open_data_channel();
    let port = remote.listen().unwrap().port();
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(format!("wss://127.0.0.1:{port}"), tls.hash_hex.clone())
        .with_frame_limit(2);
    let mut client_channel = source.open_data_channel();
    for index in 0..SENT {
        host_channel.outgoing.send(message(index)).unwrap();
    }
    let host = async {
        remote.configure_pipeline(&test_caps()).unwrap();
        let mut null = NullOut;
        let first = PipelinePacket::DataFrame(test_frame(0, FRAME_LEN));
        remote.process(first, &mut null).await.unwrap();
        while client_channel.incoming.len() < MAX_UNREAD_MESSAGES {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::sleep(SETTLE).await;
        let last = PipelinePacket::DataFrame(test_frame(1, FRAME_LEN));
        remote.process(last, &mut null).await.unwrap();
        remote
            .process(PipelinePacket::Eos, &mut null)
            .await
            .unwrap();
    };
    let mut sink = CollectSink::default();
    let capacity = LatencyProfile::Live.link_capacity();
    let receive = run_simple_pipeline(&mut source, &mut sink, &ZeroClock, capacity);
    let ((), received) = tokio::time::timeout(Duration::from_secs(20), async {
        tokio::join!(host, receive)
    })
    .await
    .expect("the video is not held up");
    received.unwrap();
    for index in 0..MAX_UNREAD_MESSAGES {
        assert_eq!(client_channel.incoming.recv().await, Some(message(index)));
    }
    assert!(client_channel.incoming.try_recv().is_err());
}
