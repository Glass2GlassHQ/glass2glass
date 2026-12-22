// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{h264_caps, synthetic_aus, CaptureSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, dash_sink, listed_bytes, mux, package, read_mpd,
};

use std::net::UdpSocket;
use std::path::Path;
use std::time::Duration;

use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, Caps, MultiInputElement, PropValue};
use g2g_plugins::routesrc::RouteSrc;

const GOPS: usize = 3;
const RECEIVE_DEADLINE: Duration = Duration::from_secs(10);
const LOOPBACK: &str = "127.0.0.1";

fn free_port() -> u16 {
    UdpSocket::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn route_source(port: u16, representation: &str) -> RouteSrc {
    let mut source = RouteSrc::default();
    for (name, value) in [
        ("address", PropValue::Str(LOOPBACK.into())),
        ("port", PropValue::Uint(u64::from(port))),
        ("representation", PropValue::Str(representation.into())),
        ("num-buffers", PropValue::Int(1 + GOPS as i64)),
    ] {
        source.set_property(name, value).unwrap();
    }
    // bound here, before the sink sends anything
    source
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .unwrap();
    source
}

// video on input 0 and audio on input 1, sent over ROUTE while dashsink writes them
async fn send_video_and_audio(dir: &Path, port: u16) {
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_access_units(GOPS * GOP)).await;
    let mut sink = dash_sink(dir, 2, 1);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("route-address", PropValue::Str(LOOPBACK.into())),
        ("route-port", PropValue::Uint(u64::from(port))),
    ] {
        sink.set_property(name, value).unwrap();
    }
    package(&mut sink, &[video, audio]).await;
}

async fn received_stream(mut source: RouteSrc) -> Vec<u8> {
    let mut received = CaptureSink::default();
    tokio::time::timeout(RECEIVE_DEADLINE, source.run(&mut received))
        .await
        .expect("every segment arrives")
        .unwrap();
    received
        .frames
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect()
}

fn written_stream(dir: &Path, representation: &str) -> Vec<u8> {
    let mpd = read_mpd(dir);
    let listed = mpd.periods[0]
        .adaptation_sets
        .iter()
        .flat_map(|set| &set.representations)
        .find(|listed| listed.id == representation)
        .unwrap();
    listed_bytes(dir, &mpd, listed)
}

#[tokio::test]
async fn routesrc_receives_the_files_dashsink_writes() {
    let dir = dash_fixture::work_dir("m2808", "video");
    let port = free_port();
    let source = route_source(port, "");
    send_video_and_audio(&dir, port).await;
    assert_eq!(
        received_stream(source).await,
        written_stream(&dir, "video_0")
    );
}

#[tokio::test]
async fn representation_picks_the_flow_routesrc_streams() {
    let dir = dash_fixture::work_dir("m2808", "audio");
    let port = free_port();
    let source = route_source(port, "audio_1");
    send_video_and_audio(&dir, port).await;
    assert_eq!(
        received_stream(source).await,
        written_stream(&dir, "audio_1")
    );
}

#[test]
fn on_demand_profile_cannot_send_route() {
    let dir = dash_fixture::work_dir("m2808", "on-demand");
    let mut sink = dash_sink(&dir, 1, 1);
    for (name, value) in [
        ("profile", PropValue::Str("on-demand".into())),
        ("route-address", PropValue::Str(LOOPBACK.into())),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let caps = Caps::ByteStream {
        encoding: ByteStreamEncoding::IsoBmff,
    };
    assert!(sink.configure_pipeline(0, &caps).is_err());
}
