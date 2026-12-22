// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/route_fixture.rs"]
mod route_fixture;
use route_fixture::udp_datagrams;

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::{Caps, Dim, MultiOutputSource, PropValue};
use g2g_plugins::routesrc::RouteSrcN;

// tools/route-fixture.sh: GPAC's routeout sending two services with one gateway configuration
const GPAC_TWO_SERVICES_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/mabr_gpac_two_services.pcap"
);
const CONFIGURATION_GROUP: &str = "239.255.1.1";
const CONFIGURATION_PORT: u64 = 6000;
const SECOND_SERVICE: &str = "gpac.io:dvb-mabr:service:2";
const FIRST_SERVICE_WIDTH: Dim = Dim::Fixed(160);
const SECOND_SERVICE_WIDTH: Dim = Dim::Fixed(320);
const RESEND_PERIOD: Duration = Duration::from_millis(500);
const RECEIVE_DEADLINE: Duration = Duration::from_secs(15);

// each service has a representation 1, so only its MPD and sessions tell its picture apart
async fn picture_width(service_id: &str) -> Dim {
    let pcap = std::fs::read(GPAC_TWO_SERVICES_FIXTURE).unwrap();
    let sender = UdpSocket::bind("0.0.0.0:0").unwrap();
    // nothing leaves this host
    sender.set_multicast_ttl_v4(0).unwrap();
    // the media groups are joined once the configuration names them, so the session repeats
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
        ("streams", PropValue::Str("video".into())),
        ("mabr-service-id", PropValue::Str(service_id.into())),
    ] {
        source.set_property(name, value).unwrap();
    }
    tokio::select! {
        tuned = tokio::time::timeout(RECEIVE_DEADLINE, source.resolve_output_caps()) => {
            tuned.expect("the service is found").unwrap();
        }
        () = resend => unreachable!("the session repeats until it is received"),
    }
    match source.output_caps(0).unwrap() {
        Caps::CompressedVideo { width, .. } => width,
        other => panic!("the video pad has {other:?}"),
    }
}

#[tokio::test]
async fn routesrc_plays_the_service_asked_for_or_the_first() {
    assert_eq!(picture_width("").await, FIRST_SERVICE_WIDTH);
    assert_eq!(picture_width(SECOND_SERVICE).await, SECOND_SERVICE_WIDTH);
}
