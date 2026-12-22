// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, h264_caps, synthetic_aus, CaptureSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, listed_bytes, mux, package, read_mpd};

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::routesrc::RouteSrc;

const GOPS: usize = 3;
const SERVICE_ID: u64 = 1001;
const LOOPBACK: &str = "127.0.0.1";
const RECEIVE_DEADLINE: Duration = Duration::from_secs(15);

// both ends use the ATSC multicast address, at a time to live that keeps it on this host
#[tokio::test]
async fn routesrc_finds_the_session_dashsink_announces() {
    let dir = dash_fixture::work_dir("m2876", "announced");
    let port = UdpSocket::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut source = RouteSrc::default();
    for (name, value) in [
        ("atsc-service-id", PropValue::Uint(SERVICE_ID)),
        ("num-buffers", PropValue::Int(GOPS as i64)),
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
        ("route-ttl-mc", PropValue::Uint(0)),
        ("atsc-service-id", PropValue::Uint(SERVICE_ID)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let inputs = [mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await];
    let mut received = CaptureSink::default();
    let (outcome, ()) = tokio::time::timeout(RECEIVE_DEADLINE, async {
        tokio::join!(source.run(&mut received), package(&mut sink, &inputs))
    })
    .await
    .expect("the session is found and received");
    outcome.unwrap();

    // tuning in takes a moment, so the first segment can be missed
    let mpd = read_mpd(&dir);
    let representation = &mpd.periods[0].adaptation_sets[0].representations[0];
    let written = listed_bytes(&dir, &mpd, representation);
    let init = &received.frames[0].0;
    assert!(written.starts_with(init));
    let segments: Vec<u8> = received.frames[1..]
        .iter()
        .flat_map(|(bytes, _)| bytes.clone())
        .collect();
    assert!(written
        .windows(segments.len())
        .any(|window| window == segments));
}
