// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/dash_live_server.rs"]
mod dash_live_server;
#[path = "common/http_routes.rs"]
mod http_routes;
use collect_sink::CollectSink;
use dash_live_server::{now_unix, xs_datetime};
use http_routes::serve;

use core::time::Duration;
use std::sync::Arc;

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, Caps, ClockSync, MonotonicClock, PipelineClock, Segment};
use g2g_plugins::dashsrc::DashSrc;

const NANOS_PER_SECOND: f64 = 1e9;
const SEGMENT_NS: u64 = 500_000_000;
const TARGET_LATENCY_MS: u64 = 1_500;
const LATENCY_TOLERANCE_SECS: f64 = 0.05;
// the encoder had the media this long before the MPD's timeline says
const ENCODER_LEAD_SECS: f64 = 0.2;
const MIN_RATE: f64 = 0.8;
const MAX_RATE: f64 = 1.25;
const PLAYED: Duration = Duration::from_secs(6);
// puts the first segment played 0.45 s further back than the target
const PRESENTATION_AGE_SECS: f64 = 10.45;

fn live_mpd(availability_start_unix: f64) -> String {
    format!(
        r#"<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="dynamic" availabilityStartTime="{}" minimumUpdatePeriod="PT60S">
        <ServiceDescription id="0"><Latency target="{TARGET_LATENCY_MS}" referenceId="7"/><PlaybackRate min="{MIN_RATE}" max="{MAX_RATE}"/></ServiceDescription>
        <Period start="PT0S"><AdaptationSet mimeType="video/mp2t">
        <ProducerReferenceTime id="7" type="encoder" wallClockTime="{}" presentationTime="0"/>
        <SegmentTemplate media="$Number$.ts" timescale="1000" duration="500" startNumber="0"/>
        <Representation id="v" bandwidth="1000"/></AdaptationSet></Period></MPD>"#,
        xs_datetime(availability_start_unix),
        xs_datetime(availability_start_unix - ENCODER_LEAD_SECS),
    )
}

struct Played {
    // seconds from the encoder to the presentation, one per media segment
    latencies: Vec<f64>,
    rates: Vec<f64>,
}

async fn play(source: impl FnOnce(String) -> DashSrc) -> Played {
    let availability_start_unix = now_unix() - PRESENTATION_AGE_SECS;
    let mpd = live_mpd(availability_start_unix);
    // a segment's body is its path
    let origin = serve(move |path| {
        Some(match path {
            "/live.mpd" => mpd.clone().into_bytes(),
            path => path.as_bytes().to_vec(),
        })
    });
    let mut source = source(format!("{origin}/live.mpd"));
    source
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs,
        })
        .unwrap();
    let base_time_ns = MonotonicClock.now_ns();
    let base_unix = now_unix();
    source.set_clock_sync(ClockSync::new(Arc::new(MonotonicClock), base_time_ns));
    let mut out = CollectSink::default();
    let _ = tokio::time::timeout(PLAYED, source.run(&mut out)).await;

    let encoder_zero_unix = availability_start_unix - ENCODER_LEAD_SECS;
    let mut played = Played {
        latencies: Vec::new(),
        rates: Vec::new(),
    };
    let mut segment: Option<Segment> = None;
    let mut first_start_ns = None;
    for packet in &out.packets {
        match packet {
            PipelinePacket::Segment(sent) => {
                segment = Some(*sent);
            }
            PipelinePacket::DataFrame(frame) => {
                let path = String::from_utf8(frame.domain.as_system_slice().unwrap().to_vec());
                let number: u64 = path
                    .unwrap()
                    .trim_start_matches('/')
                    .trim_end_matches(".ts")
                    .parse()
                    .unwrap();
                let start_ns = number * SEGMENT_NS;
                let first_start_ns = *first_start_ns.get_or_insert(start_ns);
                let running_ns = segment.map_or(start_ns - first_start_ns, |segment| {
                    segment.to_running_time(start_ns).unwrap()
                });
                let presented_unix = base_unix + running_ns as f64 / NANOS_PER_SECOND;
                let produced_unix = encoder_zero_unix + start_ns as f64 / NANOS_PER_SECOND;
                played.latencies.push(presented_unix - produced_unix);
                played
                    .rates
                    .push(segment.map_or(1.0, |segment| segment.rate));
            }
            _ => {}
        }
    }
    played
}

#[tokio::test]
async fn a_source_behind_its_target_catches_up_and_settles_on_the_target() {
    let played = play(|url| DashSrc::new(url).with_keep_target_latency()).await;
    let target = TARGET_LATENCY_MS as f64 / 1000.0;
    let last = *played.latencies.last().unwrap();
    assert!(
        (last - target).abs() < LATENCY_TOLERANCE_SECS,
        "{:?} at {:?}",
        played.latencies,
        played.rates
    );
    assert!(played.rates.iter().any(|&rate| rate != 1.0));
    assert!(played
        .rates
        .iter()
        .all(|rate| (MIN_RATE..=MAX_RATE).contains(rate)));
    assert_eq!(played.rates.last(), Some(&1.0));
}

#[tokio::test]
async fn the_rate_stays_at_one_unless_asked() {
    let played = play(DashSrc::new).await;
    assert!(played.latencies.len() > 2);
    assert!(played.rates.iter().all(|&rate| rate == 1.0));
}
