// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, mux_ts, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    audio_access_units, cmaf_mux, concat, dash_sink, end_inputs, feed, mux, read_mpd, template,
};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};

use std::path::{Path, PathBuf};

use g2g_core::frame::FrameTiming;
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::mpd::{Mpd, Representation, TimelineEntry, TimelineRepeat};

const TARGET_DURATION_SECS: u64 = 2;
const GOPS: usize = 6;
// the SPS of the keyframes: High profile, level 1.3, 320x192
const FIXTURE_CODECS: &str = "avc1.64000D";
const TS_CLOCK_HZ: u64 = 90_000;
// what tsmux adds to every timestamp it writes at a variable bit rate
const DECODER_DELAY_TICKS: u64 = 9_000;

type Frames = Vec<(Vec<u8>, FrameTiming)>;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2851", name)
}

async fn feed_ts(sink: &mut DashSink, input: usize, frames: &Frames) {
    sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    for (bytes, timing) in frames {
        sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
}

fn listed_media(dir: &Path, mpd: &Mpd, representation: &Representation) -> Vec<Vec<u8>> {
    let template = template(representation);
    template
        .segments(mpd.duration_secs)
        .into_iter()
        .map(|segment| {
            std::fs::read(dir.join(template.media_url(&representation.id, segment))).unwrap()
        })
        .collect()
}

#[tokio::test]
async fn a_muxed_transport_stream_becomes_one_representation_without_an_init_segment() {
    let dir = work_dir("muxed");
    let video = with_parameter_sets(synthetic_aus(GOPS));
    let ts = mux_av_ts(&video, &audio_access_units(GOPS * GOP)).await;
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    feed_ts(&mut sink, 0, &ts).await;
    end_inputs(&mut sink, 1).await;

    let xml = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
    assert!(xml.contains("profiles=\"urn:mpeg:dash:profile:mp2t-simple:2011\""));
    let mpd = read_mpd(&dir);
    assert_eq!(mpd.duration_secs, GOPS as f64);
    let sets = &mpd.periods[0].adaptation_sets;
    assert_eq!(sets.len(), 1);
    assert!(sets[0].bitstream_switching && sets[0].segment_alignment);
    assert_eq!(sets[0].content_components, ["video", "audio"]);
    let representation = &sets[0].representations[0];
    assert_eq!(representation.id, "video_0");
    assert_eq!(representation.mime_type.as_deref(), Some("video/mp2t"));
    assert_eq!(
        representation.codecs.as_deref(),
        Some(&*format!("{FIXTURE_CODECS},mp4a.40.2"))
    );
    assert_eq!(
        (representation.width, representation.height),
        (Some(320), Some(192))
    );

    let addressing = template(representation);
    assert_eq!(addressing.initialization, None);
    assert_eq!(u64::from(addressing.timescale), TS_CLOCK_HZ);
    assert_eq!(addressing.presentation_time_offset, DECODER_DELAY_TICKS);
    assert_eq!(
        addressing.timeline,
        [TimelineEntry {
            t: Some(DECODER_DELAY_TICKS),
            d: TARGET_DURATION_SECS * TS_CLOCK_HZ,
            r: TimelineRepeat::Times(GOPS as u64 / TARGET_DURATION_SECS - 1),
        }]
    );
    let segments = listed_media(&dir, &mpd, representation);
    for segment in &segments {
        let pid = u16::from_be_bytes([segment[1], segment[2]]) & 0x1FFF;
        assert_eq!((segment[0], pid), (0x47, 0), "each segment opens on a PAT");
    }
    assert_eq!(segments.concat(), concat(&ts));
}

#[tokio::test]
async fn a_live_mpd_lists_only_the_ts_segments_still_on_disk() {
    let dir = work_dir("live");
    let ts = mux_ts(&with_parameter_sets(synthetic_aus(GOPS))).await;
    let mut sink = dash_sink(&dir, 1, 1);
    sink.set_property("dynamic", PropValue::Bool(true)).unwrap();
    sink.set_property("max-files", PropValue::Uint(2)).unwrap();
    feed_ts(&mut sink, 0, &ts).await;

    let mpd = read_mpd(&dir);
    assert!(mpd.dynamic);
    assert_eq!(mpd.time_shift_buffer_depth_secs, Some(2.0));
    let set = &mpd.periods[0].adaptation_sets[0];
    assert_eq!(set.content_type.as_deref(), Some("video"));
    assert!(set.content_components.is_empty());
    let addressing = template(&set.representations[0]);
    assert_eq!(addressing.start_number, 4);
    assert_eq!(
        addressing.timeline[0].t,
        Some(3 * TS_CLOCK_HZ + DECODER_DELAY_TICKS)
    );
    assert!(!dir.join("video_0_00003.ts").exists());
    assert!(dir.join("video_0_00005.ts").exists());

    end_inputs(&mut sink, 1).await;
    let mpd = read_mpd(&dir);
    assert!(!mpd.dynamic);
    assert_eq!(mpd.duration_secs, GOPS as f64);
}

#[tokio::test]
async fn a_ts_ladder_shares_a_set_that_a_cmaf_rendition_stays_out_of() {
    let dir = work_dir("ladder");
    let units = with_parameter_sets(synthetic_aus(GOPS));
    let ts = mux_ts(&units).await;
    let cmaf = mux(cmaf_mux(), &h264_caps(), &units).await;
    let mut sink = dash_sink(&dir, 3, TARGET_DURATION_SECS);
    feed(&mut sink, &[cmaf]).await;
    feed_ts(&mut sink, 1, &ts).await;
    feed_ts(&mut sink, 2, &ts).await;
    end_inputs(&mut sink, 3).await;

    let mpd = read_mpd(&dir);
    let ids: Vec<Vec<&str>> = mpd.periods[0]
        .adaptation_sets
        .iter()
        .map(|set| set.representations.iter().map(|r| r.id.as_str()).collect())
        .collect();
    assert_eq!(ids, [vec!["video_0"], vec!["video_1", "video_2"]]);
    let xml = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
    assert!(xml.contains(
        "profiles=\"urn:mpeg:dash:profile:isoff-live:2011,urn:mpeg:dash:profile:mp2t-simple:2011\""
    ));
}

#[tokio::test]
async fn on_demand_refuses_a_transport_stream() {
    let mut sink = dash_sink(&work_dir("on-demand"), 1, TARGET_DURATION_SECS);
    sink.set_property("profile", PropValue::Str("on-demand".into()))
        .unwrap();
    assert!(sink
        .configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .is_err());
}

#[tokio::test]
async fn a_segment_without_parameter_sets_fails() {
    let mut units = with_parameter_sets(synthetic_aus(GOPS));
    let without_sps = synthetic_aus(1)[1].0.clone();
    for (bytes, _) in units.iter_mut().skip(GOP).step_by(GOP) {
        *bytes = without_sps.clone();
    }
    let ts = mux_ts(&units).await;
    let mut sink = dash_sink(&work_dir("no-sps"), 1, 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    let mut failed_at = None;
    for (index, (bytes, timing)) in ts.iter().enumerate() {
        let packet = frame(bytes.clone(), *timing);
        if sink.process(0, packet, &mut NullSink).await.is_err() {
            failed_at = Some(index);
            break;
        }
    }
    assert_eq!(failed_at, Some(2 * GOP), "the second segment has no SPS");
}
