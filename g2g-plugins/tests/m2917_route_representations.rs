// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/route_fixture.rs"]
mod route_fixture;
use route_fixture::udp_payloads;

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::PipelinePacket;
use g2g_core::{Caps, Dim, G2gError, MultiOutputSink, MultiOutputSource, PropValue, PushOutcome};
use g2g_plugins::routesrc::RouteSrcN;

// tools/route-fixture.sh, each a 2 s session of GPAC's routeout in one-second segments
const SMALL_SESSION: &str = "route_gpac_av.pcap";
const LARGE_SESSION: &str = "route_gpac_av_large.pcap";
const LADDER_SESSION: &str = "route_gpac_ladder.pcap";
const SMALL: Dim = Dim::Fixed(160);
const LARGE: Dim = Dim::Fixed(320);
const LARGE_REPRESENTATION: &str = "2";
const AUDIO_REPRESENTATION: &str = "3";
const LOOPBACK: &str = "127.0.0.1";
// what the segments of one session hold
const SEGMENTS: i64 = 4;
const VIDEO_FRAMES: usize = 50;
const AUDIO_FRAMES: usize = 95;
const RESEND_PERIOD: Duration = Duration::from_millis(500);
const RECEIVE_DEADLINE: Duration = Duration::from_secs(10);
const VIDEO_PORT: usize = 0;

#[derive(Debug, Default)]
struct PortRecord {
    caps: Vec<Caps>,
    // the frames received since the last caps
    frames: usize,
}

#[derive(Debug, Default)]
struct RecordingSink {
    ports: [PortRecord; 2],
}

impl MultiOutputSink for RecordingSink {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let record = &mut self.ports[port];
        match packet.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => {
                record.caps.push(caps);
                record.frames = 0;
            }
            PipelinePacket::DataFrame(_) => record.frames += 1,
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.ports.len()
    }
}

impl RecordingSink {
    fn picture_widths(&self) -> Vec<Dim> {
        self.ports[VIDEO_PORT]
            .caps
            .iter()
            .map(|caps| match caps {
                Caps::CompressedVideo { width, .. } => width.clone(),
                other => panic!("the video pad has {other:?}"),
            })
            .collect()
    }
}

fn session(name: &str) -> Vec<u8> {
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    std::fs::read(format!("{fixtures}/{name}")).unwrap()
}

fn send(sender: &UdpSocket, pcap: &[u8]) {
    for payload in udp_payloads(pcap) {
        sender
            .send_to(payload, (LOOPBACK, GPAC_ROUTE_PORT))
            .unwrap();
    }
}

// the S-TSID of every session names this port
const GPAC_ROUTE_PORT: u16 = 6000;
static PORT_IN_USE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn source(properties: &[(&str, PropValue)]) -> RouteSrcN {
    let mut source = RouteSrcN::default();
    let tuning = [
        ("address", PropValue::Str(LOOPBACK.into())),
        ("port", PropValue::Uint(u64::from(GPAC_ROUTE_PORT))),
    ];
    for (name, value) in tuning.iter().chain(properties) {
        source.set_property(name, value.clone()).unwrap();
    }
    source
}

#[tokio::test]
async fn the_pads_play_the_representations_asked_for() {
    let _port = PORT_IN_USE.lock().await;
    let mut source = source(&[
        (
            "video-representation",
            PropValue::Str(LARGE_REPRESENTATION.into()),
        ),
        (
            "audio-representation",
            PropValue::Str(AUDIO_REPRESENTATION.into()),
        ),
        ("num-buffers", PropValue::Int(1 + SEGMENTS)),
    ]);
    let ladder = session(LADDER_SESSION);
    let sender = UdpSocket::bind((LOOPBACK, 0)).unwrap();
    let resend = async {
        loop {
            tokio::time::sleep(RESEND_PERIOD).await;
            send(&sender, &ladder);
        }
    };
    let mut received = RecordingSink::default();
    let receive = async {
        source.resolve_output_caps().await.unwrap();
        source.run(&mut received).await.unwrap();
    };
    tokio::select! {
        finished = tokio::time::timeout(RECEIVE_DEADLINE, receive) => {
            finished.expect("every segment arrives");
        }
        () = resend => unreachable!("the session repeats until it is received"),
    }
    assert_eq!(received.picture_widths(), [LARGE]);
    let frames = received.ports.map(|port| port.frames);
    assert_eq!(frames, [VIDEO_FRAMES, AUDIO_FRAMES]);
}

#[tokio::test]
async fn a_restarted_sender_with_another_picture_size_plays_on() {
    let _port = PORT_IN_USE.lock().await;
    // GPAC writes the time into init segments, so the restart changes both of them
    let files = 1 + SEGMENTS + 2 + SEGMENTS;
    let mut source = source(&[("num-buffers", PropValue::Int(files))]);
    let sender = UdpSocket::bind((LOOPBACK, 0)).unwrap();
    let (tuned, ()) = tokio::join!(
        tokio::time::timeout(RECEIVE_DEADLINE, source.resolve_output_caps()),
        async { send(&sender, &session(SMALL_SESSION)) }
    );
    tuned.expect("the init segments arrive").unwrap();
    let mut received = RecordingSink::default();
    let (played, ()) = tokio::join!(
        tokio::time::timeout(RECEIVE_DEADLINE, source.run(&mut received)),
        async { send(&sender, &session(LARGE_SESSION)) }
    );
    played.expect("both sessions arrive").unwrap();
    assert_eq!(received.picture_widths(), [SMALL, LARGE]);
    let [video, audio] = received.ports;
    assert_eq!(video.frames, VIDEO_FRAMES);
    assert_eq!(audio.caps.len(), 1);
    assert_eq!(audio.frames, 2 * AUDIO_FRAMES);
}
