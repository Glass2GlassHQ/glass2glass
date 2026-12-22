// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, CaptureSink, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, dash_sink, end_inputs, listed_bytes, mux, package,
    read_mpd,
};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_insert, splice_packet};

use std::collections::BTreeSet;
use std::net::UdpSocket;
use std::path::Path;
use std::time::Duration;

use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::routesrc::RouteSrc;

const GOPS: usize = 3;
const CHUNK_MS: u64 = 200;
const LOOPBACK: &str = "127.0.0.1";
const RECEIVE_DEADLINE: Duration = Duration::from_secs(15);

// what routesrc streams of audio_1, and the file dashsink wrote for it
async fn sent_and_received(name: &str, low_latency: bool, files: i64) -> (Vec<Vec<u8>>, Vec<u8>) {
    let dir = dash_fixture::work_dir("m2878", name);
    let port = UdpSocket::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut source = RouteSrc::default();
    for (name, value) in [
        ("protocol", PropValue::Str("dvb-mabr".into())),
        ("address", PropValue::Str(LOOPBACK.into())),
        ("port", PropValue::Uint(u64::from(port))),
        ("representation", PropValue::Str("audio_1".into())),
        ("low-latency", PropValue::Bool(low_latency)),
        ("num-buffers", PropValue::Int(files)),
    ] {
        source.set_property(name, value).unwrap();
    }
    source
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut sink = dash_sink(&dir, 2, 1);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("route-protocol", PropValue::Str("dvb-mabr".into())),
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-port", PropValue::Uint(u64::from(port))),
        ("route-low-latency", PropValue::Bool(low_latency)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let muxer = || cmaf_mux().with_chunk_duration_ms(if low_latency { CHUNK_MS } else { 0 });
    let inputs = [
        mux(muxer(), &h264_caps(), &synthetic_aus(GOPS)).await,
        mux(muxer(), &aac_caps(), &audio_access_units(GOPS * GOP)).await,
    ];
    let mut received = CaptureSink::default();
    let (outcome, ()) = tokio::time::timeout(RECEIVE_DEADLINE, async {
        tokio::join!(source.run(&mut received), package(&mut sink, &inputs))
    })
    .await
    .expect("the session is received");
    outcome.unwrap();
    let mpd = read_mpd(&dir);
    let representation = mpd.periods[0]
        .adaptation_sets
        .iter()
        .flat_map(|set| &set.representations)
        .find(|listed| listed.id == "audio_1")
        .unwrap();
    let written = listed_bytes(&dir, &mpd, representation);
    let received = received
        .frames
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect();
    (received, written)
}

fn assert_init_then_media(received: &[Vec<u8>], written: &[u8]) {
    let (init, media) = received.split_first().unwrap();
    assert!(written.starts_with(init));
    // the MPD that names the flows follows the first segment, so playback starts at a later one
    let media = media.concat();
    assert!(written.windows(media.len()).any(|window| window == media));
}

#[tokio::test]
async fn routesrc_receives_what_dashsink_sends_as_mabr() {
    let (received, written) = sent_and_received("segments", false, 2).await;
    assert_init_then_media(&received, &written);
}

#[tokio::test]
async fn low_latency_mabr_sends_each_chunk_as_a_file() {
    let (received, written) = sent_and_received("chunks", true, 4).await;
    assert_init_then_media(&received, &written);
    let whole_segment = written.len() / GOPS;
    assert!(received[1..]
        .iter()
        .all(|chunk| chunk.len() < whole_segment));
}

const SPLICED_GOPS: usize = 4;

fn free_socket() -> (UdpSocket, u16) {
    let socket = UdpSocket::bind((LOOPBACK, 0)).unwrap();
    let port = socket.local_addr().unwrap().port();
    (socket, port)
}

// video whose second Period starts at two seconds, with the cue in the MPD and in the segments
async fn send_spliced(dir: &Path, protocol: &str, port: u16) {
    let mut sink = dash_sink(dir, 1, 1);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("splice-periods", PropValue::Bool(true)),
        ("scte-35", PropValue::Str("all".into())),
        ("route-protocol", PropValue::Str(protocol.into())),
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-port", PropValue::Uint(u64::from(port))),
    ] {
        sink.set_property(name, value).unwrap();
    }
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let fragments = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(SPLICED_GOPS)).await;
    for (second, (bytes, timing)) in fragments.into_iter().enumerate() {
        if second == 1 {
            let cue = splice_packet(splice_insert(7, 2.0, None), timing.pts_ns);
            sink.process(0, cue, &mut NullSink).await.unwrap();
        }
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(&mut sink, 1).await;
}

#[tokio::test]
async fn periods_and_inband_events_go_out_over_route() {
    let dir = dash_fixture::work_dir("m2878", "route-periods");
    let (_, port) = free_socket();
    let mut source = RouteSrc::default();
    for (name, value) in [
        ("address", PropValue::Str(LOOPBACK.into())),
        ("port", PropValue::Uint(u64::from(port))),
        ("num-buffers", PropValue::Int(1 + SPLICED_GOPS as i64)),
    ] {
        source.set_property(name, value).unwrap();
    }
    source
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut received = CaptureSink::default();
    let (outcome, ()) = tokio::time::timeout(RECEIVE_DEADLINE, async {
        tokio::join!(source.run(&mut received), send_spliced(&dir, "route", port))
    })
    .await
    .expect("every segment arrives");
    outcome.unwrap();

    assert_eq!(read_mpd(&dir).periods.len(), 2);
    let written: Vec<u8> = (1..=SPLICED_GOPS)
        .flat_map(|number| std::fs::read(dir.join(format!("video_0_{number:05}.m4s"))).unwrap())
        .collect();
    let segments = dash_fixture::concat(&received.frames[1..]);
    assert_eq!(segments, written);
    assert!(segments.windows(4).any(|window| window == b"emsg"));
}

fn attribute(element: &str, name: &str) -> String {
    let (_, rest) = element.split_once(&format!("{name}=\"")).unwrap();
    rest.split('"').next().unwrap().into()
}

#[tokio::test]
async fn the_gateway_configuration_names_each_period_of_the_mpd() {
    let dir = dash_fixture::work_dir("m2878", "mabr-periods");
    let (socket, port) = free_socket();
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let recorder = std::thread::spawn(move || {
        let mut datagram = [0u8; 65_536];
        let mut text = String::new();
        while let Ok(length) = socket.recv(&mut datagram) {
            text.push_str(&String::from_utf8_lossy(&datagram[..length]));
        }
        text
    });
    send_spliced(&dir, "dvb-mabr", port).await;
    let sent = recorder.join().unwrap();
    // the ids of a Period, an AdaptationSet and a Representation
    let named: BTreeSet<[String; 3]> = sent
        .split("<ServiceComponentIdentifier")
        .skip(1)
        // an element split between two packets has a header in it
        .filter_map(|rest| rest.split_once("/>"))
        .filter(|(element, _)| !element.contains('\0'))
        .map(|(element, _)| {
            [
                "periodIdentifier",
                "adaptationSetIdentifier",
                "representationIdentifier",
            ]
            .map(|name| attribute(element, name))
        })
        .collect();
    let mpd = read_mpd(&dir);
    assert_eq!(mpd.periods.len(), 2);
    let listed: BTreeSet<[String; 3]> = mpd
        .periods
        .iter()
        .map(|period| {
            let set = &period.adaptation_sets[0];
            [
                period.id.clone().unwrap(),
                set.id.unwrap().to_string(),
                set.representations[0].id.clone(),
            ]
        })
        .collect();
    assert_eq!(named, listed);
}
