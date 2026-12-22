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

use std::net::{Ipv4Addr, UdpSocket};
use std::time::Duration;

use g2g_core::{ByteStreamEncoding, MultiInputElement, PropError, PropValue};

const GOPS: usize = 2;
const SERVICE_ID: u64 = 2921;
const TABLES_GROUP: Ipv4Addr = Ipv4Addr::new(224, 0, 23, 60);
const TABLES_PORT: u16 = 4937;
const SERVICE_LIST_TABLE: u8 = 1;
const SYSTEM_TIME_TABLE: u8 = 3;
const TABLE_HEADER_LEN: usize = 4;
const GZIP_HEADER_LEN: usize = 10;
const GZIP_TRAILER_LEN: usize = 8;
const LOOPBACK: &str = "127.0.0.1";
const RECEIVE_TIMEOUT: Duration = Duration::from_secs(3);

fn table_xml(datagram: &[u8]) -> String {
    let gzipped = &datagram[TABLE_HEADER_LEN..];
    let deflated = &gzipped[GZIP_HEADER_LEN..gzipped.len() - GZIP_TRAILER_LEN];
    let xml = miniz_oxide::inflate::decompress_to_vec(deflated).unwrap();
    String::from_utf8(xml).unwrap()
}

// the tables sent on the ATSC multicast address while a session runs, by table id
fn record_tables() -> std::thread::JoinHandle<Vec<(u8, String)>> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, TABLES_PORT)).unwrap();
    socket
        .join_multicast_v4(&TABLES_GROUP, &Ipv4Addr::UNSPECIFIED)
        .unwrap();
    socket.set_read_timeout(Some(RECEIVE_TIMEOUT)).unwrap();
    std::thread::spawn(move || {
        let mut datagram = [0u8; 65_536];
        let mut tables = Vec::new();
        while let Ok(length) = socket.recv(&mut datagram) {
            tables.push((datagram[0], table_xml(&datagram[..length])));
        }
        tables
    })
}

#[tokio::test]
async fn the_tables_have_the_service_and_the_station_time() {
    let dir = dash_fixture::work_dir("m2921", "announced");
    let recorder = record_tables();
    let mut sink = dash_sink(&dir, 1, 1);
    for (name, value) in [
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-ttl-mc", PropValue::Uint(0)),
        ("atsc-service-id", PropValue::Uint(SERVICE_ID)),
        (
            "atsc-global-service-id",
            PropValue::Str("urn:example:a&b".into()),
        ),
        ("atsc-service-category", PropValue::Uint(2)),
        ("atsc-major-channel", PropValue::Uint(28)),
        ("atsc-minor-channel", PropValue::Uint(3)),
        ("atsc-utc-offset", PropValue::Int(-270)),
        ("atsc-daylight-saving", PropValue::Bool(true)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let inputs = [mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await];
    package(&mut sink, &inputs).await;

    let tables = recorder.join().unwrap();
    let table = |id| {
        &tables
            .iter()
            .find(|(table_id, _)| *table_id == id)
            .unwrap()
            .1
    };
    let service_list = table(SERVICE_LIST_TABLE);
    for attribute in [
        "serviceId=\"2921\"",
        "globalServiceID=\"urn:example:a&amp;b\"",
        "serviceCategory=\"2\"",
        "majorChannelNo=\"28\"",
        "minorChannelNo=\"3\"",
    ] {
        assert!(service_list.contains(attribute), "{service_list}");
    }
    let system_time = table(SYSTEM_TIME_TABLE);
    for attribute in [
        "currentUtcOffset=\"37\"",
        "utcLocalOffset=\"-PT4H30M\"",
        "dsStatus=\"true\"",
    ] {
        assert!(system_time.contains(attribute), "{system_time}");
    }
}

#[test]
fn numbers_a_receiver_cannot_use_are_refused() {
    let dir = dash_fixture::work_dir("m2921", "refused");
    let mut sink = dash_sink(&dir, 1, 1);
    for (name, value) in [
        ("atsc-major-channel", PropValue::Uint(1000)),
        ("atsc-service-category", PropValue::Uint(4)),
        ("atsc-utc-offset", PropValue::Int(i64::MIN)),
    ] {
        let refused = sink.set_property(name, value);
        assert!(matches!(refused, Err(PropError::Value)), "{name}");
    }
    // half a channel number
    for (name, value) in [
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("atsc-service-id", PropValue::Uint(SERVICE_ID)),
        ("atsc-major-channel", PropValue::Uint(28)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let caps = bytestream(ByteStreamEncoding::IsoBmff);
    assert!(sink.configure_pipeline(0, &caps).is_err());
}
