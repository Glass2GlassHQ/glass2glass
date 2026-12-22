// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{h264_caps, synthetic_aus, FRAME_25FPS_NS, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, audio_access_units, cmaf_mux, dash_sink, end_inputs, feed, mux};

use std::net::UdpSocket;
use std::time::{Duration, Instant};

use g2g_core::{MultiInputElement, PropValue};

const GOPS: usize = 2;
const SEGMENT_DURATION: Duration = Duration::from_nanos(GOP as u64 * FRAME_25FPS_NS);
const LOOPBACK: &str = "127.0.0.1";
// makes a video segment a few dozen packets long
const EXTRA_BYTES_PER_FRAME: usize = 3000;
const VIDEO_TSI: u32 = 1;
const SIGNALLING_TSI: u32 = 0;
const INIT_TOI: u32 = u32::MAX;
// the signalling TOI has bit 18 set when its package has an MPD
const HAS_MPD: u32 = 1 << 18;
const RECEIVE_BUFFER: usize = 65_536;
const LCT_TSI_AT: usize = 8;

#[derive(Debug, Clone, Copy)]
struct Arrival {
    tsi: u32,
    toi: u32,
    at: Instant,
}

fn be_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes(bytes[..4].try_into().unwrap())
}

// every packet up to the first silence longer than two segments
fn record(socket: UdpSocket) -> std::thread::JoinHandle<Vec<Arrival>> {
    socket.set_read_timeout(Some(2 * SEGMENT_DURATION)).unwrap();
    std::thread::spawn(move || {
        let mut datagram = [0u8; RECEIVE_BUFFER];
        let mut arrivals = Vec::new();
        while let Ok(length) = socket.recv(&mut datagram) {
            let ids = &datagram[LCT_TSI_AT..length];
            arrivals.push(Arrival {
                tsi: be_u32(ids),
                toi: be_u32(&ids[4..]),
                at: Instant::now(),
            });
        }
        arrivals
    })
}

fn segment(arrivals: &[Arrival], number: u32) -> (Instant, Instant) {
    let packets: Vec<Instant> = arrivals
        .iter()
        .filter(|arrival| (arrival.tsi, arrival.toi) == (VIDEO_TSI, number))
        .map(|arrival| arrival.at)
        .collect();
    assert!(packets.len() > GOP, "a segment of many packets");
    (packets[0], *packets.last().unwrap())
}

#[tokio::test]
async fn segments_go_out_at_the_stream_bitrate_without_holding_up_the_sink() {
    let dir = dash_fixture::work_dir("m2872", "paced");
    let socket = UdpSocket::bind((LOOPBACK, 0)).unwrap();
    let port = socket.local_addr().unwrap().port();
    let mut access_units = synthetic_aus(GOPS);
    for (bytes, _) in &mut access_units {
        bytes.extend(std::iter::repeat_n(0x55, EXTRA_BYTES_PER_FRAME));
    }
    let video = mux(cmaf_mux(), &h264_caps(), &access_units).await;
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_access_units(GOPS * GOP)).await;
    let mut sink = dash_sink(&dir, 2, 1);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-port", PropValue::Uint(u64::from(port))),
    ] {
        sink.set_property(name, value).unwrap();
    }

    let receiver = record(socket);
    let started = Instant::now();
    feed(&mut sink, &[video, audio]).await;
    assert!(
        started.elapsed() < SEGMENT_DURATION / 2,
        "both inputs are taken while the video is still going out"
    );
    end_inputs(&mut sink, 2).await;
    assert!(
        started.elapsed() > SEGMENT_DURATION * GOPS as u32 * 3 / 4,
        "the end of the stream waits for the packets still to be sent"
    );

    let arrivals = receiver.join().unwrap();
    let (first_start, first_end) = segment(&arrivals, 1);
    let (second_start, second_end) = segment(&arrivals, 2);
    assert!(first_end - first_start > SEGMENT_DURATION * 3 / 4);
    assert!(second_end - second_start > SEGMENT_DURATION * 3 / 4);
    assert!(second_start - first_start > SEGMENT_DURATION * 3 / 4);

    let with_mpd = arrivals
        .iter()
        .find(|arrival| arrival.tsi == SIGNALLING_TSI && arrival.toi & HAS_MPD != 0)
        .unwrap();
    assert!(
        with_mpd.at >= first_end,
        "an MPD follows the segments it lists"
    );
    let first_init = arrivals
        .iter()
        .find(|arrival| (arrival.tsi, arrival.toi) == (VIDEO_TSI, INIT_TOI))
        .unwrap();
    assert!(first_init.at <= first_start);
}
