// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{h264_caps, synthetic_aus};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, mux, package};

use std::net::{Ipv4Addr, UdpSocket};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{MultiInputElement, PipelineClock, PropValue};
use g2g_plugins::registry::default_registry;

const DAY_SECONDS: u64 = 86_400;
const DAYS_AHEAD: u64 = 10;
const LOOPBACK: &str = "127.0.0.1";
const TABLES_GROUP: Ipv4Addr = Ipv4Addr::new(224, 0, 23, 60);
const TABLES_PORT: u16 = 4937;
const SYSTEM_TIME_TABLE: u8 = 3;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

struct Change {
    // summer time from this day to the day four weeks later, at 04:00 UTC+1
    zone: String,
    day_of_month: u64,
}

fn date(mut days: u64) -> (u64, u64) {
    let mut year = 1970;
    loop {
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        let february = if leap { 29 } else { 28 };
        let months = [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        for (month, length) in (1..).zip(months) {
            if days < length {
                return (month, days + 1);
            }
            days -= length;
        }
        year += 1;
    }
}

fn change_ahead() -> Change {
    let today = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        / DAY_SECONDS;
    let rule = |days: u64| {
        let (month, day) = date(days);
        // 1970-01-01 was a Thursday
        format!("M{month}.{}.{}/4", (day - 1) / 7 + 1, (days + 4) % 7)
    };
    let start = today + DAYS_AHEAD;
    Change {
        zone: format!("AAA-1BBB,{},{}", rule(start), rule(start + 28)),
        day_of_month: date(start).1,
    }
}

#[tokio::test]
async fn atscmux_announces_the_change() {
    let change = change_ahead();
    let audio = format!(
        "{}/tests/fixtures/ac3_stereo_48000.ac3",
        env!("CARGO_MANIFEST_DIR")
    );
    let path = std::env::temp_dir().join(format!("g2g-m3075-{}.ts", std::process::id()));
    let line = format!(
        "filesrc location={audio} ! ac3parse ! atscmux time-zone={} ! filesink location={}",
        change.zone,
        path.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let stream = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();

    // table id 0xCD, its length, then the protocol version, eight bytes before the daylight saving fields
    let table = stream
        .windows(16)
        .find(|bytes| bytes.starts_with(&[0xCD, 0xF0, 17, 0, 0]))
        .unwrap();
    const NOT_YET_RESERVED: u8 = 0x60;
    assert_eq!(
        table[14..16],
        [NOT_YET_RESERVED | change.day_of_month as u8, 4]
    );
}

#[tokio::test]
async fn dashsink_announces_the_change() {
    let change = change_ahead();
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, TABLES_PORT)).unwrap();
    socket
        .join_multicast_v4(&TABLES_GROUP, &Ipv4Addr::UNSPECIFIED)
        .unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let dir = dash_fixture::work_dir("m3075", "announced");
    let mut sink = dash_sink(&dir, 1, 1);
    for (name, value) in [
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-ttl-mc", PropValue::Uint(0)),
        ("atsc-service-id", PropValue::Uint(3075)),
        ("atsc-time-zone", PropValue::Str(change.zone)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let inputs = [mux(cmaf_mux(), &h264_caps(), &synthetic_aus(2)).await];
    package(&mut sink, &inputs).await;

    const HEADERS_LEN: usize = 4 + 10;
    let mut datagram = [0; 65_536];
    let length = loop {
        let length = socket.recv(&mut datagram).unwrap();
        if datagram[0] == SYSTEM_TIME_TABLE {
            break length;
        }
    };
    let xml = miniz_oxide::inflate::decompress_to_vec(&datagram[HEADERS_LEN..length - 8]).unwrap();
    let xml = String::from_utf8(xml).unwrap();
    let expected = format!(
        "utcLocalOffset=\"PT1H0M\" dsStatus=\"false\" dsDayOfMonth=\"{}\" dsHour=\"4\"/>",
        change.day_of_month
    );
    assert!(xml.contains(&expected), "{xml}");
}

#[test]
fn a_time_zone_without_a_rule_is_refused() {
    let parses = |zone: &str| {
        let line = format!("videotestsrc ! atscmux time-zone={zone} ! fakesink");
        parse_launch(&default_registry(), &line).is_ok()
    };
    assert!(parses("EST5EDT,M3.2.0,M11.1.0"));
    assert!(!parses("America/New_York"));
}
