// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/route_fixture.rs"]
mod route_fixture;
use route_fixture::udp_datagrams;

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::PipelinePacket;
use g2g_core::{Caps, G2gError, MultiOutputSink, MultiOutputSource, PropValue, PushOutcome};
use g2g_plugins::routesrc::RouteSrcN;

// tools/route-fixture.sh: GPAC's routeout sending a 2 s H.264 and AAC clip as DVB-MABR
const GPAC_MABR_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/mabr_gpac_av.pcap"
);
const CONFIGURATION_GROUP: &str = "239.255.1.1";
const CONFIGURATION_PORT: u64 = 6000;
const INITS_AND_SEGMENTS: i64 = 5;
const VIDEO_FRAMES: usize = 50;
const AUDIO_FRAMES: usize = 95;
const RESEND_PERIOD: Duration = Duration::from_millis(500);
const RECEIVE_DEADLINE: Duration = Duration::from_secs(15);

#[derive(Debug, Default)]
struct FrameCounts {
    caps: [Option<Caps>; 2],
    frames: [usize; 2],
}

impl MultiOutputSink for FrameCounts {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => self.caps[port] = Some(caps),
            PipelinePacket::DataFrame(_) => self.frames[port] += 1,
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.frames.len()
    }
}

#[tokio::test]
async fn routesrc_plays_the_mabr_session_gpac_sends() {
    let pcap = std::fs::read(GPAC_MABR_FIXTURE).unwrap();
    let sender = UdpSocket::bind("0.0.0.0:0").unwrap();
    // nothing leaves this host
    sender.set_multicast_ttl_v4(0).unwrap();
    // the media group is joined once the configuration names it, so the session repeats
    let resend = async {
        loop {
            for (destination, payload) in udp_datagrams(&pcap) {
                sender.send_to(payload, destination).unwrap();
                tokio::task::yield_now().await;
            }
            tokio::time::sleep(RESEND_PERIOD).await;
        }
    };

    let mut source = RouteSrcN::default();
    for (name, value) in [
        ("protocol", PropValue::Str("dvb-mabr".into())),
        ("address", PropValue::Str(CONFIGURATION_GROUP.into())),
        ("port", PropValue::Uint(CONFIGURATION_PORT)),
        ("num-buffers", PropValue::Int(INITS_AND_SEGMENTS)),
    ] {
        source.set_property(name, value).unwrap();
    }
    let mut received = FrameCounts::default();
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
    assert!(matches!(
        received.caps,
        [Some(Caps::CompressedVideo { .. }), Some(Caps::Audio { .. })]
    ));
    assert_eq!(received.frames, [VIDEO_FRAMES, AUDIO_FRAMES]);
}
