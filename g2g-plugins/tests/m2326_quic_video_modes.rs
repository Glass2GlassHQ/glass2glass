// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "webtransport")]

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use g2g_core::caps::framerate_q16_period_ns;
use g2g_core::metrics::monotonic_ns;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, G2gError, OutputSink, PipelinePacket, PropValue, PushOutcome, Reconfigure,
};
use g2g_plugins::remotewtio::generate_certificate;
use g2g_plugins::remotewtsink::RemoteWtSink;
use g2g_plugins::remotewtsrc::RemoteWtSrc;
use g2g_plugins::remotewtvideo::VideoMode;
use tokio::net::UdpSocket;

mod webtransport_common;

use webtransport_common::{test_caps, test_frame, NullOut, FRAME_LEN};

const SESSION_TIMEOUT: Duration = Duration::from_secs(30);
const RELAY_SEED: u64 = 0x2326;

// forwards QUIC packets between one client and the listening host, dropping host-to-client packets on request
struct UdpRelay {
    address: SocketAddr,
    blackhole: Arc<AtomicBool>,
    host_to_client_bytes: Arc<AtomicU64>,
    // 0 forwards everything, otherwise host-to-client packets past this rate are dropped
    host_to_client_bytes_per_second: Arc<AtomicU64>,
    // 0 forwards at once, otherwise client-to-host packets wait this many milliseconds
    client_to_host_delay_ms: Arc<AtomicU64>,
}

// a router's tail drop on a slow link, with this much burst
const RATE_LIMIT_BURST_BYTES: f64 = 64.0 * 1024.0;

impl UdpRelay {
    async fn start(host: SocketAddr, host_to_client_loss_percent: u64) -> Self {
        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.expect("bind relay"));
        let address = socket.local_addr().expect("relay address");
        let blackhole = Arc::new(AtomicBool::new(false));
        let dropping = blackhole.clone();
        let host_to_client_bytes = Arc::new(AtomicU64::new(0));
        let forwarded = host_to_client_bytes.clone();
        let host_to_client_bytes_per_second = Arc::new(AtomicU64::new(0));
        let rate_limit = host_to_client_bytes_per_second.clone();
        let client_to_host_delay_ms = Arc::new(AtomicU64::new(0));
        let delay_ms = client_to_host_delay_ms.clone();
        tokio::spawn(async move {
            let mut random = RELAY_SEED;
            let mut tokens = RATE_LIMIT_BURST_BYTES;
            let mut refilled_at = Instant::now();
            let mut client = None;
            let mut buffer = vec![0u8; 65536];
            loop {
                let Ok((length, from)) = socket.recv_from(&mut buffer).await else {
                    return;
                };
                if dropping.load(Ordering::Relaxed) {
                    continue;
                }
                let to = if from == host {
                    // xorshift64, so a run drops the same packets each time
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    if random % 100 < host_to_client_loss_percent {
                        continue;
                    }
                    let bytes_per_second = rate_limit.load(Ordering::Relaxed);
                    if bytes_per_second != 0 {
                        let now = Instant::now();
                        tokens = (tokens
                            + (now - refilled_at).as_secs_f64() * bytes_per_second as f64)
                            .min(RATE_LIMIT_BURST_BYTES);
                        refilled_at = now;
                        if tokens < length as f64 {
                            continue;
                        }
                        tokens -= length as f64;
                    }
                    let Some(client) = client else {
                        continue;
                    };
                    forwarded.fetch_add(length as u64, Ordering::Relaxed);
                    client
                } else {
                    client = Some(from);
                    let delay = Duration::from_millis(delay_ms.load(Ordering::Relaxed));
                    if !delay.is_zero() {
                        let socket = socket.clone();
                        let packet = buffer[..length].to_vec();
                        tokio::spawn(async move {
                            tokio::time::sleep(delay).await;
                            let _ = socket.send_to(&packet, host).await;
                        });
                        continue;
                    }
                    host
                };
                let _ = socket.send_to(&buffer[..length], to).await;
            }
        });
        Self {
            address,
            blackhole,
            host_to_client_bytes,
            host_to_client_bytes_per_second,
            client_to_host_delay_ms,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Received {
    sequence: u64,
    keyframe: bool,
}

// records what the source emits and answers one data frame with a keyframe request when asked
#[derive(Default)]
struct RecordingOut {
    frames: Vec<Received>,
    arrivals: Vec<Instant>,
    // how old each stamped frame reads on arrival, after the source's path shift
    ages_ns: Vec<u64>,
    controls: Vec<&'static str>,
    ask_for_keyframe_at: Option<u64>,
    latency: Option<LatencyReport>,
}

impl OutputSink for RecordingOut {
    fn latency_changed(&mut self, latency: LatencyReport) {
        self.latency = Some(latency);
    }

    fn poll_push(
        &mut self,
        _context: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let outcome = match packet_slot.take() {
            Some(PipelinePacket::DataFrame(frame)) => {
                self.frames.push(Received {
                    sequence: frame.sequence,
                    keyframe: frame.timing.keyframe,
                });
                self.arrivals.push(Instant::now());
                if frame.timing.arrival_ns != 0 {
                    self.ages_ns
                        .push(monotonic_ns().saturating_sub(frame.timing.arrival_ns));
                }
                if self.ask_for_keyframe_at == Some(frame.sequence) {
                    PushOutcome::Reconfigure(Reconfigure::ForceKeyframe)
                } else {
                    PushOutcome::Accepted
                }
            }
            Some(PipelinePacket::CapsChanged(_)) => {
                self.controls.push("caps");
                PushOutcome::Accepted
            }
            Some(PipelinePacket::Eos) => {
                self.controls.push("eos");
                PushOutcome::Accepted
            }
            _ => PushOutcome::Accepted,
        };
        core::task::Poll::Ready(Ok(outcome))
    }
}

struct Host {
    sink: RemoteWtSink,
    port: u16,
    hash: String,
}

fn host(mode: VideoMode) -> Host {
    let certificate = generate_certificate().expect("generate the host certificate");
    let hash = certificate.sha256_hex.clone();
    let mut sink = RemoteWtSink::new("quic://127.0.0.1:0")
        .with_self_signed_listener(certificate)
        .with_video_mode(mode);
    let port = sink.listen().expect("bind the listening sink").port();
    Host { sink, port, hash }
}

fn client(location: String, hash: String) -> RemoteWtSrc {
    RemoteWtSrc::new("127.0.0.1:0".parse().unwrap()).with_caller(location, hash)
}

async fn receive(source: &mut RemoteWtSrc, out: &mut RecordingOut) -> u64 {
    let caps = source
        .intercept_caps()
        .await
        .expect("connect and read caps");
    source
        .configure_pipeline(&caps)
        .expect("configure the source");
    source.run(out).await.expect("receive until eos")
}

// the encoder's side of a keyframe request: the next frame after one is a keyframe
struct FakeEncoder {
    next: u64,
    frame_len: usize,
    keyframe_pending: bool,
    keyframe_requests: u64,
}

impl FakeEncoder {
    fn new() -> Self {
        Self::with_frame_len(FRAME_LEN)
    }

    fn with_frame_len(frame_len: usize) -> Self {
        Self {
            next: 0,
            frame_len,
            keyframe_pending: true,
            keyframe_requests: 0,
        }
    }

    async fn send_next(&mut self, sink: &mut RemoteWtSink) {
        let mut frame = test_frame(self.next as u8, self.frame_len);
        frame.sequence = self.next;
        frame.timing.arrival_ns = monotonic_ns();
        frame.timing.keyframe = core::mem::take(&mut self.keyframe_pending);
        sink.process(PipelinePacket::DataFrame(frame), &mut NullOut)
            .await
            .expect("send a frame");
        self.next += 1;
        if sink.take_reconfigure() == Some(Reconfigure::ForceKeyframe) {
            self.keyframe_requests += 1;
            self.keyframe_pending = true;
        }
    }
}

// every delivered delta frame needs the frame before it, or the decoder shows garbage
fn assert_decodable(frames: &[Received]) {
    assert!(frames.first().is_some_and(|first| first.keyframe));
    for pair in frames.windows(2) {
        assert!(
            pair[1].sequence > pair[0].sequence,
            "frames arrive in send order: {pair:?}"
        );
        assert!(
            pair[1].keyframe || pair[1].sequence == pair[0].sequence + 1,
            "a delta frame follows its reference: {pair:?}"
        );
    }
}

#[tokio::test]
async fn stream_per_frame_keeps_frames_and_caps_changes_in_send_order() {
    const FRAMES: u8 = 40;
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::StreamPerFrame);
    let mut source = client(format!("quic://127.0.0.1:{port}"), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::new();
        for index in 0..FRAMES {
            if index == FRAMES / 2 {
                sink.process(PipelinePacket::CapsChanged(test_caps()), &mut NullOut)
                    .await
                    .expect("caps change");
                let mut changed = test_caps();
                if let g2g_core::Caps::RawVideo { width, .. } = &mut changed {
                    *width = g2g_core::Dim::Fixed(4);
                }
                sink.process(PipelinePacket::CapsChanged(changed), &mut NullOut)
                    .await
                    .expect("caps change");
            }
            encoder.send_next(&mut sink).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
    };
    let (_, emitted) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    assert_eq!(emitted, u64::from(FRAMES));
    let sequences: Vec<u64> = out.frames.iter().map(|frame| frame.sequence).collect();
    assert_eq!(sequences, (0..u64::from(FRAMES)).collect::<Vec<_>>());
    // the leading caps, the changed caps (the unchanged resend is deduplicated), then eos
    assert_eq!(out.controls, ["caps", "caps", "eos"]);
}

#[tokio::test]
async fn a_downstream_keyframe_request_reaches_the_sending_encoder() {
    const ASK_AT: u64 = 3;
    const FRAMES: u8 = 60;
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Stream);
    let mut source = client(format!("quic://127.0.0.1:{port}"), hash);
    let mut out = RecordingOut {
        ask_for_keyframe_at: Some(ASK_AT),
        ..RecordingOut::default()
    };

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::new();
        for _ in 0..FRAMES {
            encoder.send_next(&mut sink).await;
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        encoder.keyframe_requests
    };
    let (keyframe_requests, _) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    assert_eq!(keyframe_requests, 1);
    let keyframes: Vec<u64> = out
        .frames
        .iter()
        .filter(|frame| frame.keyframe)
        .map(|frame| frame.sequence)
        .collect();
    assert_eq!(keyframes.len(), 2, "the first frame and the requested one");
    assert!(keyframes[1] > ASK_AT);
}

#[tokio::test]
async fn lost_datagrams_skip_to_a_requested_keyframe() {
    const FRAMES: u16 = 400;
    const LOSS_PERCENT: u64 = 5;
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Datagrams);
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), LOSS_PERCENT).await;
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::new();
        for _ in 0..FRAMES {
            encoder.send_next(&mut sink).await;
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        encoder.keyframe_requests
    };
    let (keyframe_requests, _) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    assert_decodable(&out.frames);
    assert!(
        out.frames.len() < usize::from(FRAMES),
        "the relay dropped some frames"
    );
    assert!(keyframe_requests > 0, "the client asked for a keyframe");
    assert!(
        out.frames.iter().skip(1).any(|frame| frame.keyframe),
        "a requested keyframe arrived"
    );
    assert_eq!(out.controls.last(), Some(&"eos"));
    let g2g_core::Rate::Fixed(framerate_q16) = test_caps().framerate() else {
        panic!("the test caps have a fixed framerate");
    };
    let frame_period_ns =
        framerate_q16_period_ns(framerate_q16).expect("the test caps have a framerate");
    assert_eq!(
        out.latency,
        Some(LatencyReport::live(frame_period_ns, None)),
        "datagram video reports the wait for a missing frame"
    );
}

#[tokio::test]
async fn repair_shards_rebuild_frames_the_path_loses_pieces_of() {
    const FRAMES: u16 = 300;
    const LOSS_PERCENT: u64 = 5;
    // without repair about a quarter of six-datagram frames lose a piece at 5% loss
    const MULTI_SHARD_FRAME_LEN: usize = 6_000;
    const DELIVERED_AT_LEAST_PERCENT: usize = 97;
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Datagrams);
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), LOSS_PERCENT).await;
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        for sequence in 0..u64::from(FRAMES) {
            // keyframes depend on no earlier frame
            let mut frame = test_frame(sequence as u8, MULTI_SHARD_FRAME_LEN);
            frame.sequence = sequence;
            frame.timing.keyframe = true;
            sink.process(PipelinePacket::DataFrame(frame), &mut NullOut)
                .await
                .expect("send a frame");
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
    };
    tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    assert_decodable(&out.frames);
    assert!(
        out.frames.len() * 100 >= usize::from(FRAMES) * DELIVERED_AT_LEAST_PERCENT,
        "{} of {FRAMES} frames arrived",
        out.frames.len()
    );
    assert_eq!(out.controls.last(), Some(&"eos"));
}

#[tokio::test]
async fn blocked_udp_falls_back_to_websocket() {
    const FRAMES: u8 = 40;
    const ASK_AT: u64 = 10;
    const TO_HOST: &[u8] = b"input for the host";
    const TO_CLIENT: &[u8] = b"cursor for the client";
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Stream);
    let mut host_messages = sink.open_data_channel();
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), 0).await;
    relay.blackhole.store(true, Ordering::Relaxed);
    let mut source = client(format!("quic://{}", relay.address), hash);
    SourceLoop::set_property(
        &mut source,
        "fallback-location",
        PropValue::Str(format!("wss://127.0.0.1:{port}")),
    )
    .expect("fallback-location");
    let mut client_messages = source.open_data_channel();
    client_messages
        .outgoing
        .send(TO_HOST.to_vec())
        .expect("queue a message for the host");
    let mut out = RecordingOut {
        ask_for_keyframe_at: Some(ASK_AT),
        ..RecordingOut::default()
    };

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        host_messages
            .outgoing
            .send(TO_CLIENT.to_vec())
            .expect("queue a message for the client");
        let mut encoder = FakeEncoder::new();
        for _ in 0..FRAMES {
            encoder.send_next(&mut sink).await;
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        let from_client = host_messages.incoming.recv().await;
        (encoder.keyframe_requests, from_client)
    };
    let ((keyframe_requests, from_client), _) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    let sequences: Vec<u64> = out.frames.iter().map(|frame| frame.sequence).collect();
    assert_eq!(sequences, (0..u64::from(FRAMES)).collect::<Vec<_>>());
    assert_eq!(out.controls.last(), Some(&"eos"));
    assert_eq!(
        keyframe_requests, 1,
        "the keyframe request crossed the websocket"
    );
    assert_eq!(from_client.as_deref(), Some(TO_HOST));
    assert_eq!(
        client_messages.incoming.recv().await.as_deref(),
        Some(TO_CLIENT)
    );
    assert_eq!(
        relay.host_to_client_bytes.load(Ordering::Relaxed),
        0,
        "nothing crossed the blocked UDP path"
    );
}

#[tokio::test]
async fn a_slow_websocket_reader_drops_delta_frames_until_a_keyframe() {
    const FRAMES: u16 = 200;
    // big enough that a paused reader fills the loopback TCP buffers within the pause
    const LARGE_FRAME_LEN: usize = 64_000;
    const READER_PAUSE: Duration = Duration::from_secs(1);
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Stream);
    let mut source = client(format!("wss://127.0.0.1:{port}"), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::with_frame_len(LARGE_FRAME_LEN);
        for _ in 0..FRAMES {
            encoder.send_next(&mut sink).await;
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        encoder.keyframe_requests
    };
    let receive_late = async {
        let caps = source
            .intercept_caps()
            .await
            .expect("connect and read caps");
        source
            .configure_pipeline(&caps)
            .expect("configure the source");
        tokio::time::sleep(READER_PAUSE).await;
        source.run(&mut out).await.expect("receive until eos")
    };
    let (keyframe_requests, _) =
        tokio::time::timeout(SESSION_TIMEOUT, async { tokio::join!(send, receive_late) })
            .await
            .expect("the session finishes in time");

    assert!(
        keyframe_requests > 0,
        "a dropped frame asked for a keyframe"
    );
    assert!(
        out.frames.len() < usize::from(FRAMES),
        "frames that found the queue full were dropped"
    );
    assert_decodable(&out.frames);
    assert_eq!(out.controls.last(), Some(&"eos"));
}

#[tokio::test]
async fn a_stalled_link_resets_old_frames_behind_a_new_keyframe() {
    const FRAMES: u8 = 120;
    const STALL_AT: u8 = 20;
    const STALL: Duration = Duration::from_millis(300);
    const FRAME_TIMEOUT_MS: u64 = 50;
    const STALL_FRAME_LEN: usize = 20_000;
    // the stall lasts about sixty frames, and only the ones after the last keyframe in it still need sending
    const FRAMES_RESET_AT_LEAST: usize = 20;
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::StreamPerFrame);
    AsyncElement::set_property(
        &mut sink,
        "frame-timeout",
        PropValue::Uint(FRAME_TIMEOUT_MS),
    )
    .expect("frame-timeout");
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), 0).await;
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();
    let stall_ended = Arc::new(AtomicU64::new(0));

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::with_frame_len(STALL_FRAME_LEN);
        let mut stall_started = None;
        for index in 0..FRAMES {
            if index == STALL_AT {
                relay.blackhole.store(true, Ordering::Relaxed);
                stall_started = Some(tokio::time::Instant::now());
            }
            if stall_started.is_some_and(|started| started.elapsed() >= STALL) {
                relay.blackhole.store(false, Ordering::Relaxed);
                stall_started = None;
                stall_ended.store(u64::from(index), Ordering::Relaxed);
            }
            encoder.send_next(&mut sink).await;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        encoder.keyframe_requests
    };
    let (keyframe_requests, _) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    assert_decodable(&out.frames);
    assert!(
        keyframe_requests > 0,
        "the stall asked the encoder for a keyframe"
    );
    let stall_ended = stall_ended.load(Ordering::Relaxed);
    assert!(stall_ended > 0, "the stall ended before the last frame");
    assert!(
        out.frames.len() < usize::from(FRAMES),
        "frames reset during the stall never showed"
    );
    assert!(out
        .frames
        .iter()
        .any(|frame| frame.keyframe && frame.sequence > u64::from(STALL_AT)));
    assert_eq!(
        out.frames.last().map(|frame| frame.sequence),
        Some(u64::from(FRAMES) - 1)
    );
    let sent_bytes = usize::from(FRAMES) * STALL_FRAME_LEN;
    let forwarded = relay.host_to_client_bytes.load(Ordering::Relaxed);
    assert!(
        forwarded < (sent_bytes - FRAMES_RESET_AT_LEAST * STALL_FRAME_LEN) as u64,
        "reset frames are not retransmitted: {forwarded} of {sent_bytes} bytes crossed the link"
    );
}

#[tokio::test]
async fn a_client_that_goes_silent_ends_the_host_session_within_the_idle_timeout() {
    // quinn's default idle timeout is 30 s
    const DETECTED_WITHIN: Duration = Duration::from_secs(15);
    const SEND_INTERVAL: Duration = Duration::from_millis(50);
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Stream);
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), 0).await;
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();
    let (client_connected, connected) = tokio::sync::oneshot::channel();
    let client_run = async {
        let caps = source
            .intercept_caps()
            .await
            .expect("connect and read caps");
        source
            .configure_pipeline(&caps)
            .expect("configure the source");
        client_connected
            .send(())
            .expect("the host waits for the client");
        // the client loses the host as well once the relay drops everything
        let _ = source.run(&mut out).await;
    };
    let host_run = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        FakeEncoder::new().send_next(&mut sink).await;
        connected.await.expect("the client connects");
        relay.blackhole.store(true, Ordering::Relaxed);
        let silent_since = Instant::now();
        loop {
            let frame = test_frame(0, FRAME_LEN);
            if sink
                .process(PipelinePacket::DataFrame(frame), &mut NullOut)
                .await
                .is_err()
            {
                break;
            }
            tokio::time::sleep(SEND_INTERVAL).await;
        }
        silent_since.elapsed()
    };
    let (silent_for, ()) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(host_run, client_run)
    })
    .await
    .expect("the host notices the silent client before the session timeout");
    assert!(
        silent_for < DETECTED_WITHIN,
        "the host noticed the silent client after {silent_for:?}"
    );
}

#[tokio::test]
async fn datagram_video_on_a_slow_link_drops_frames_instead_of_aging_them() {
    const FRAMES: u16 = 300;
    const FRAME_TIMEOUT_MS: u64 = 20;
    // 20 kB every 5 ms is 4 MB/s, four times what the link carries
    const FRAME_LEN: usize = 20_000;
    const LINK_BYTES_PER_SECOND: u64 = 1_000_000;
    // frames queued behind quinn's datagram backlog arrive about 250 ms old
    const OLDEST_FRAME_AT_MOST: Duration = Duration::from_millis(150);
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Datagrams);
    AsyncElement::set_property(
        &mut sink,
        "frame-timeout",
        PropValue::Uint(FRAME_TIMEOUT_MS),
    )
    .expect("frame-timeout");
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), 0).await;
    relay
        .host_to_client_bytes_per_second
        .store(LINK_BYTES_PER_SECOND, Ordering::Relaxed);
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::with_frame_len(FRAME_LEN);
        let mut sent_at = Vec::new();
        for _ in 0..FRAMES {
            sent_at.push(Instant::now());
            encoder.send_next(&mut sink).await;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        (encoder.keyframe_requests, sent_at)
    };
    let ((keyframe_requests, sent_at), _) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    assert_decodable(&out.frames);
    assert!(
        keyframe_requests > 0,
        "the drained backlog asked the encoder for a keyframe"
    );
    let oldest = out
        .frames
        .iter()
        .zip(&out.arrivals)
        .map(|(frame, arrived)| *arrived - sent_at[frame.sequence as usize])
        .max()
        .expect("frames arrived");
    assert!(
        oldest < OLDEST_FRAME_AT_MOST,
        "a frame arrived {oldest:?} after it was sent"
    );
}

#[tokio::test]
async fn a_slow_link_retargets_the_encoder_below_the_link_rate() {
    const FRAMES: u16 = 300;
    // 20 kB every 5 ms is 32 Mbit/s, four times the link
    const FRAME_LEN: usize = 20_000;
    const LINK_BYTES_PER_SECOND: u64 = 1_000_000;
    const MAX_BITRATE: u64 = 32_000_000;
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Datagrams);
    AsyncElement::set_property(&mut sink, "max-bitrate", PropValue::Uint(MAX_BITRATE))
        .expect("max-bitrate");
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), 0).await;
    relay
        .host_to_client_bytes_per_second
        .store(LINK_BYTES_PER_SECOND, Ordering::Relaxed);
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::with_frame_len(FRAME_LEN);
        let mut targets = Vec::new();
        for _ in 0..FRAMES {
            encoder.send_next(&mut sink).await;
            targets.extend(AsyncElement::take_bitrate(&mut sink));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        targets
    };
    let (targets, _) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    let last = targets.last().copied().expect("the sink reported a target");
    assert!(
        u64::from(last) < LINK_BYTES_PER_SECOND * 8,
        "the last target {last} bit/s is not under the link's {} bit/s: {targets:?}",
        LINK_BYTES_PER_SECOND * 8
    );
}

#[tokio::test]
async fn a_link_with_room_to_spare_raises_the_target_to_the_ceiling() {
    const FRAMES: u16 = 300;
    // 2 kB every 5 ms is 3.2 Mbit/s, and the relay forwards without a rate limit
    const FRAME_LEN: usize = 2_000;
    const MAX_BITRATE: u64 = 4_000_000;
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Datagrams);
    AsyncElement::set_property(&mut sink, "max-bitrate", PropValue::Uint(MAX_BITRATE))
        .expect("max-bitrate");
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), 0).await;
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::with_frame_len(FRAME_LEN);
        let mut targets = Vec::new();
        for _ in 0..FRAMES {
            encoder.send_next(&mut sink).await;
            targets.extend(AsyncElement::take_bitrate(&mut sink));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
        targets
    };
    let (targets, _) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    assert_eq!(targets.last().copied().map(u64::from), Some(MAX_BITRATE));
    assert!(
        targets.windows(2).all(|pair| pair[1] > pair[0]),
        "the sink lowered the target on a clear link: {targets:?}"
    );
}

#[tokio::test]
async fn the_receiver_drops_a_round_trip_it_measured_during_a_slow_start() {
    const STARTUP_DELAY_MS: u64 = 100;
    const STARTUP_FRAMES: u64 = 40;
    const FRAMES: u64 = 400;
    const LAST_FRAMES: usize = 50;
    // half the startup round trip is 50 ms, and loopback adds well under a millisecond
    const MOST_AGE: Duration = Duration::from_millis(20);
    let Host {
        mut sink,
        port,
        hash,
    } = host(VideoMode::Stream);
    let relay = UdpRelay::start(([127, 0, 0, 1], port).into(), 0).await;
    relay
        .client_to_host_delay_ms
        .store(STARTUP_DELAY_MS, Ordering::Relaxed);
    let mut source = client(format!("quic://{}", relay.address), hash);
    let mut out = RecordingOut::default();

    let send = async {
        sink.connect().await.expect("accept the client");
        sink.configure_pipeline(&test_caps()).expect("configure");
        let mut encoder = FakeEncoder::new();
        for _ in 0..FRAMES {
            if encoder.next == STARTUP_FRAMES {
                relay.client_to_host_delay_ms.store(0, Ordering::Relaxed);
            }
            encoder.send_next(&mut sink).await;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullOut)
            .await
            .expect("eos");
    };
    tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send, receive(&mut source, &mut out))
    })
    .await
    .expect("the session finishes in time");

    let mut last_ages = out.ages_ns[out.ages_ns.len() - LAST_FRAMES..].to_vec();
    last_ages.sort_unstable();
    let median_age = Duration::from_nanos(last_ages[LAST_FRAMES / 2]);
    assert!(
        median_age < MOST_AGE,
        "frames read {median_age:?} old on a loopback path"
    );
}
