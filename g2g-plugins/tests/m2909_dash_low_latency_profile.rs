// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "dash", feature = "http-server"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, h264_caps, mux_ts, synthetic_aus};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, cmaf_mux, end_inputs, mux, read_mpd, template};
#[path = "common/low_latency_dash.rs"]
mod low_latency_dash;
use low_latency_dash::{aac_access_units, feed_interleaved, low_latency_sink, CHUNK_DURATION_MS};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_packet, time_signal};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};

use std::path::{Path, PathBuf};

use g2g_core::frame::FrameTiming;
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::mpd::{ResyncPoint, ServiceLatency};

const LOW_LATENCY_PROFILE: &str = "http://www.dashif.org/guidelines/low-latency-live-v5";
const UTC_TIMING_URL: &str = "https://time.example/?iso&ms";
const TARGET_LATENCY_MS: u32 = 1500;
const SPLICE_SECS: f64 = 2.0;

type Frames = Vec<(Vec<u8>, FrameTiming)>;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2909", name)
}

fn profile_sink(dir: &Path, encodings: &[ByteStreamEncoding]) -> DashSink {
    let (mut sink, _) = low_latency_sink(dir, encodings.len());
    for (name, value) in [
        ("target-latency", PropValue::Uint(TARGET_LATENCY_MS.into())),
        ("utc-timing-url", PropValue::Str(UTC_TIMING_URL.into())),
        ("minimum-update-period", PropValue::Uint(500)),
        ("splice-periods", PropValue::Bool(true)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    for (input, encoding) in encodings.iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(*encoding))
            .unwrap();
    }
    sink
}

async fn chunked_video() -> Frames {
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION_MS);
    mux(muxer, &h264_caps(), &synthetic_aus(4)).await
}

fn manifest(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("dash.mpd")).unwrap()
}

#[tokio::test]
async fn every_period_states_when_its_media_was_encoded() {
    let dir = work_dir("cmaf");
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION_MS);
    let audio = mux(muxer, &aac_caps(), &aac_access_units(0, 4)).await;
    let mut sink = profile_sink(&dir, &[ByteStreamEncoding::IsoBmff; 2]);
    let cue = splice_packet(time_signal(SPLICE_SECS), 0);
    sink.process(0, cue, &mut hls_mux_fixture::NullSink)
        .await
        .unwrap();
    feed_interleaved(&mut sink, &[chunked_video().await, audio]).await;

    let xml = manifest(&dir);
    assert!(xml.contains(LOW_LATENCY_PROFILE), "{xml}");
    let live = read_mpd(&dir);
    assert_eq!(live.periods.len(), 2);
    let video_id = live.periods[0].adaptation_sets[0].id;
    assert_eq!(
        live.service_latency,
        Some(ServiceLatency {
            target_ms: TARGET_LATENCY_MS,
            reference_id: video_id,
        })
    );
    for set in 0..2 {
        let references = [0, 1].map(|period: usize| {
            let set = &live.periods[period].adaptation_sets[set];
            let addressing = template(&set.representations[0]);
            assert!(!addressing.availability_time_complete);
            let reference = &set.producer_reference_times[0];
            assert_eq!(Some(reference.id), set.id);
            assert_eq!(reference.utc_timing.as_ref(), live.utc_timings.first());
            assert_eq!(
                reference.presentation_time,
                addressing.presentation_time_offset
            );
            reference.wall_clock_unix
        });
        assert!((references[1] - references[0] - SPLICE_SECS).abs() < 0.001);
        // the track that arrives last sets availabilityStartTime
        assert!(references[0] <= live.availability_start_unix.unwrap() + 0.001);
    }
    let video = &live.periods[1].adaptation_sets[0];
    assert_eq!(
        video.resync_points,
        [ResyncPoint {
            sap_type: 0,
            max_distance_ticks: 18_000,
        }]
    );

    end_inputs(&mut sink, 2).await;
    let xml = manifest(&dir);
    for live_only in [
        LOW_LATENCY_PROFILE,
        "ServiceDescription",
        "ProducerReferenceTime",
        "Resync",
    ] {
        assert!(!xml.contains(live_only), "{live_only} in {xml}");
    }
}

#[tokio::test]
async fn a_transport_stream_is_outside_the_profile() {
    let dir = work_dir("ts");
    let video = with_parameter_sets(synthetic_aus(3));
    let mut sink = profile_sink(&dir, &[ByteStreamEncoding::MpegTs]);
    feed_interleaved(&mut sink, &[mux_ts(&video).await]).await;
    let xml = manifest(&dir);
    assert!(!xml.contains(LOW_LATENCY_PROFILE) && !xml.contains("Resync"));
    let set = &read_mpd(&dir).periods[0].adaptation_sets[0];
    let reference = &set.producer_reference_times[0];
    assert_eq!(
        reference.presentation_time,
        template(&set.representations[0]).presentation_time_offset
    );
    end_inputs(&mut sink, 1).await;

    let dir = work_dir("ts-muxed");
    let audio = dash_fixture::audio_access_units(video.len());
    let mut sink = profile_sink(&dir, &[ByteStreamEncoding::MpegTs]);
    feed_interleaved(&mut sink, &[mux_av_ts(&video, &audio).await]).await;
    let latency = read_mpd(&dir).service_latency.unwrap();
    assert_eq!(latency.reference_id, Some(1), "a set without a contentType");
    end_inputs(&mut sink, 1).await;
}

#[test]
fn a_target_latency_needs_a_clock_and_low_latency() {
    let caps = bytestream(ByteStreamEncoding::IsoBmff);
    let target = PropValue::Uint(TARGET_LATENCY_MS.into());
    let (mut unclocked, _) = low_latency_sink(&work_dir("unclocked"), 1);
    unclocked
        .set_property("target-latency", target.clone())
        .unwrap();
    assert!(unclocked.configure_pipeline(0, &caps).is_err());
    let mut ordinary = dash_fixture::dash_sink(&work_dir("ordinary"), 1, 1);
    ordinary.set_property("target-latency", target).unwrap();
    assert!(ordinary.configure_pipeline(0, &caps).is_err());
}
