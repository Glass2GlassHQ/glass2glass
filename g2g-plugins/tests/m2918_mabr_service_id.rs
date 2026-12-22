// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, h264_caps, synthetic_aus};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, mux, package};

use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::{ByteStreamEncoding, MultiInputElement, PropError, PropValue};

const GOPS: usize = 2;
const SERVICE_ID: &str = "tag:example.com,2026:service?a&b";
const REPAIR_URLS: [&str; 2] = ["http://one.example.com/a/", "https://two.example.com/"];
const LOOPBACK: &str = "127.0.0.1";
const RECEIVE_TIMEOUT: Duration = Duration::from_secs(3);

#[tokio::test]
async fn the_gateway_configuration_has_the_service_id_and_repair_servers() {
    let dir = dash_fixture::work_dir("m2918", "configured");
    let socket = UdpSocket::bind((LOOPBACK, 0)).unwrap();
    let port = socket.local_addr().unwrap().port();
    socket.set_read_timeout(Some(RECEIVE_TIMEOUT)).unwrap();
    let recorder = std::thread::spawn(move || {
        let mut datagram = [0u8; 65_536];
        let mut text = String::new();
        while let Ok(length) = socket.recv(&mut datagram) {
            text.push_str(&String::from_utf8_lossy(&datagram[..length]));
        }
        text
    });
    let mut sink = dash_sink(&dir, 1, 1);
    for (name, value) in [
        ("route-protocol", PropValue::Str("dvb-mabr".into())),
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-port", PropValue::Uint(u64::from(port))),
        ("mabr-service-id", PropValue::Str(SERVICE_ID.into())),
        ("mabr-repair-urls", PropValue::Str(REPAIR_URLS.join(","))),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let inputs = [mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await];
    package(&mut sink, &inputs).await;

    let sent = recorder.join().unwrap();
    for url in REPAIR_URLS {
        assert!(sent.contains(&format!("<BaseURL>{url}</BaseURL>")));
    }
    let escaped = SERVICE_ID.replace('&', "&amp;");
    for attribute in ["serviceIdentifier", "serviceIdRef"] {
        let ids: Vec<&str> = sent
            .split(&format!("{attribute}=\""))
            .skip(1)
            .map(|rest| rest.split('"').next().unwrap())
            .collect();
        assert!(!ids.is_empty(), "{attribute}");
        assert!(ids.iter().all(|id| *id == escaped), "{ids:?}");
    }
}

#[test]
fn a_service_id_without_a_mabr_session_or_a_value_is_refused() {
    let dir = dash_fixture::work_dir("m2918", "refused");
    let mut sink = dash_sink(&dir, 1, 1);
    let empty = PropValue::Str(String::new());
    let refused = sink.set_property("mabr-service-id", empty);
    assert!(matches!(refused, Err(PropError::Value)));
    for (name, value) in [("route-address", LOOPBACK), ("mabr-service-id", SERVICE_ID)] {
        sink.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    let caps = bytestream(ByteStreamEncoding::IsoBmff);
    assert!(sink.configure_pipeline(0, &caps).is_err());
}
