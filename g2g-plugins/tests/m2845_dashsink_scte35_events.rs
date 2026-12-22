// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{audio_access_units, cmaf_mux, dash_sink, end_inputs, mux, read_mpd};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_insert, splice_packet, time_signal, Break};

use std::path::Path;

use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::mpd::{EventStream, PresentationEvent};
use g2g_plugins::textencoding::base64_encode;

const INBAND_SCHEME: &str = "urn:scte:scte35:2013:bin";
const MPD_SCHEME: &str = "urn:scte:scte35:2014:xml+bin";
const GOPS: usize = 6;
const SECOND_NS: u64 = 1_000_000_000;

fn signalling_sink(dir: &Path, properties: &[(&str, PropValue)]) -> DashSink {
    let mut sink = dash_sink(dir, 1, 1);
    for (name, value) in properties {
        sink.set_property(name, value.clone()).unwrap();
    }
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    sink
}

fn ad_break() -> Vec<u8> {
    splice_insert(
        7,
        3.0,
        Some(Break {
            secs: 2.0,
            auto_return: true,
        }),
    )
}

// one fragment a second, with each cue sent ahead of the fragment of its second
async fn package_with_cues(sink: &mut DashSink, cues: &[(u64, Vec<u8>)]) {
    let fragments = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    for (second, (bytes, timing)) in fragments.into_iter().enumerate() {
        for (_, section) in cues.iter().filter(|(at, _)| *at == second as u64) {
            let cue = splice_packet(section.clone(), second as u64 * SECOND_NS);
            sink.process(0, cue, &mut NullSink).await.unwrap();
        }
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(sink, 1).await;
}

// the emsg boxes ahead of a segment's first moof, each as its payload
fn event_boxes(dir: &Path, number: usize) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(dir.join(format!("video_0_{number:05}.m4s"))).unwrap();
    let mut boxes = Vec::new();
    let mut at = 0;
    while &bytes[at + 4..at + 8] != b"moof" {
        let size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        if &bytes[at + 4..at + 8] == b"emsg" {
            boxes.push(bytes[at + 8..at + size].to_vec());
        }
        at += size;
    }
    boxes
}

fn version_1_emsg(presentation_time: u64, duration: u32, id: u32, message: &[u8]) -> Vec<u8> {
    let mut payload = vec![1, 0, 0, 0];
    payload.extend_from_slice(&90_000u32.to_be_bytes());
    payload.extend_from_slice(&presentation_time.to_be_bytes());
    payload.extend_from_slice(&duration.to_be_bytes());
    payload.extend_from_slice(&id.to_be_bytes());
    payload.extend_from_slice(INBAND_SCHEME.as_bytes());
    payload.extend_from_slice(b"\0\0");
    payload.extend_from_slice(message);
    payload
}

fn mpd_events(events: Vec<PresentationEvent>) -> Vec<EventStream> {
    vec![EventStream {
        scheme_id_uri: MPD_SCHEME.into(),
        timescale: 90_000,
        events,
    }]
}

#[tokio::test]
async fn events_go_to_the_mpd_and_to_the_segment_after_the_cue() {
    let dir = dash_fixture::work_dir("m2845", "all");
    let mut sink = signalling_sink(&dir, &[("scte-35", PropValue::Str("all".into()))]);
    let (first, second) = (ad_break(), time_signal(4.5));
    let cues = [
        (1, first.clone()),
        // a repeat of the first cue is one event
        (2, first.clone()),
        (2, second.clone()),
    ];
    package_with_cues(&mut sink, &cues).await;

    let mpd = read_mpd(&dir);
    assert_eq!(mpd.periods.len(), 1);
    assert_eq!(
        mpd.periods[0].event_streams,
        mpd_events(vec![
            PresentationEvent {
                id: 1,
                presentation_time: 270_000,
                duration: Some(180_000),
                scte35_section: Some(base64_encode(&first)),
            },
            PresentationEvent {
                id: 2,
                presentation_time: 405_000,
                duration: None,
                scte35_section: Some(base64_encode(&second)),
            },
        ])
    );
    let video = &mpd.periods[0].adaptation_sets[0];
    assert_eq!(video.inband_event_streams[0].scheme_id_uri, INBAND_SCHEME);

    // the first cue arrives while segment 1 is open
    assert_eq!(
        event_boxes(&dir, 1),
        [version_1_emsg(270_000, 180_000, 1, &first)]
    );
    assert_eq!(
        event_boxes(&dir, 2),
        [version_1_emsg(405_000, u32::MAX, 2, &second)]
    );
    for number in 3..=GOPS {
        assert!(event_boxes(&dir, number).is_empty());
    }
}

#[tokio::test]
async fn an_event_moves_to_the_period_its_splice_starts() {
    let dir = dash_fixture::work_dir("m2845", "periods");
    let mut sink = signalling_sink(
        &dir,
        &[
            ("scte-35", PropValue::Str("xmlbin".into())),
            ("splice-periods", PropValue::Bool(true)),
        ],
    );
    // no keyframe at 2.4 s, so the Period and the event wait until 3 s
    let section = time_signal(2.4);
    package_with_cues(&mut sink, &[(1, section.clone())]).await;
    let mpd = read_mpd(&dir);
    assert_eq!(mpd.periods.len(), 2);
    assert!(mpd.periods[0].event_streams.is_empty());
    assert_eq!(
        mpd.periods[1].event_streams,
        mpd_events(vec![PresentationEvent {
            id: 1,
            presentation_time: 0,
            duration: None,
            scte35_section: Some(base64_encode(&section)),
        }])
    );
    assert!(mpd.periods[1].adaptation_sets[0]
        .inband_event_streams
        .is_empty());
    assert!((1..=GOPS).all(|number| event_boxes(&dir, number).is_empty()));
}

#[tokio::test]
async fn a_live_window_forgets_the_events_it_has_left() {
    let dir = dash_fixture::work_dir("m2845", "window");
    let mut sink = signalling_sink(
        &dir,
        &[
            ("scte-35", PropValue::Str("xmlbin".into())),
            ("dynamic", PropValue::Bool(true)),
            ("max-files", PropValue::Uint(2)),
        ],
    );
    let cues = [(0, time_signal(1.0)), (0, time_signal(5.0))];
    package_with_cues(&mut sink, &cues).await;
    let mpd = read_mpd(&dir);
    let ids: Vec<u32> = mpd.periods[0].event_streams[0]
        .events
        .iter()
        .map(|event| event.id)
        .collect();
    assert_eq!(ids, [2]);
}

#[tokio::test]
async fn a_transport_stream_takes_mpd_events_and_refuses_inband_ones() {
    for (signalling, accepted) in [("xmlbin", true), ("inband", false), ("all", false)] {
        let dir = dash_fixture::work_dir("m2845", &format!("ts-{signalling}"));
        let mut sink = dash_sink(&dir, 1, 2);
        sink.set_property("scte-35", PropValue::Str(signalling.into()))
            .unwrap();
        let configured = sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs));
        assert_eq!(configured.is_ok(), accepted, "{signalling}");
        if !accepted {
            continue;
        }
        let section = ad_break();
        let cue = splice_packet(section.clone(), 0);
        sink.process(0, cue, &mut NullSink).await.unwrap();
        let units = with_parameter_sets(synthetic_aus(GOPS));
        for (bytes, timing) in mux_av_ts(&units, &audio_access_units(GOPS * GOP)).await {
            sink.process(0, frame(bytes, timing), &mut NullSink)
                .await
                .unwrap();
        }
        end_inputs(&mut sink, 1).await;
        assert_eq!(
            read_mpd(&dir).periods[0].event_streams,
            mpd_events(vec![PresentationEvent {
                id: 1,
                presentation_time: 270_000,
                duration: Some(180_000),
                scte35_section: Some(base64_encode(&section)),
            }])
        );
    }
}
