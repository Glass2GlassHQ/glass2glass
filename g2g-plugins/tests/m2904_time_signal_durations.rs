// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, end_inputs, mux, read_mpd, work_dir};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{segmentation_descriptor, splice_packet, time_signal_with};

use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};

const GOPS: usize = 6;
// past 2^32 ticks of 90 kHz, which needs the fifth byte of the field
const LONG_SECS: f64 = 50_000.0;

// the durations of the MPD's events and how many Periods it has
async fn package(name: &str, section: &[u8]) -> (Vec<Option<u64>>, usize) {
    let dir = work_dir("m2904", name);
    let mut sink = dash_sink(&dir, 1, 1);
    sink.set_property("scte-35", PropValue::Str("xmlbin".into()))
        .unwrap();
    sink.set_property("splice-periods", PropValue::Bool(true))
        .unwrap();
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    sink.process(0, splice_packet(section.to_vec(), 0), &mut NullSink)
        .await
        .unwrap();
    for (bytes, timing) in mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await {
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(&mut sink, 1).await;
    let periods = read_mpd(&dir).periods;
    let durations = periods
        .iter()
        .flat_map(|period| &period.event_streams)
        .flat_map(|stream| &stream.events)
        .map(|event| event.duration)
        .collect();
    (durations, periods.len())
}

#[tokio::test]
async fn a_time_signal_lasts_as_long_as_its_segmentation_descriptor() {
    let descriptors = [
        vec![segmentation_descriptor(Some(2.0), 0)],
        vec![segmentation_descriptor(Some(LONG_SECS), 0)],
        vec![segmentation_descriptor(Some(2.0), 3)],
        vec![
            segmentation_descriptor(Some(1.0), 0),
            segmentation_descriptor(Some(2.0), 0),
            segmentation_descriptor(None, 0),
        ],
        vec![segmentation_descriptor(None, 0)],
        // a descriptor cut off inside its duration, whose length says so
        vec![vec![
            0x02, 12, b'C', b'U', b'E', b'I', 0, 0, 0, 77, 0x7F, 0xFF, 0, 0,
        ]],
    ];
    let sections = descriptors.map(|descriptors| time_signal_with(3.0, &descriptors));
    for (index, (section, expected)) in sections
        .iter()
        .zip([
            Some(180_000),
            Some((LONG_SECS * 90_000.0) as u64),
            Some(180_000),
            Some(180_000),
            None,
            None,
        ])
        .enumerate()
    {
        let (durations, periods) = package(&index.to_string(), section).await;
        assert_eq!(durations, [expected], "case {index}");
        // the end of the segment is not a splice
        assert_eq!(periods, 2, "case {index}");
    }
}
