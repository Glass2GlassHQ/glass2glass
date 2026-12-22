// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, CaptureSink, NullSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, mux, template};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_packet, time_signal};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::segment::Segment;
use g2g_core::{ByteStreamEncoding, Caps, MultiInputElement, PropValue, TextFormat};
use g2g_plugins::mpd::{parse, Mpd};

const SECOND_NS: u64 = 1_000_000_000;
const VIDEO: usize = 0;
const TEXT: usize = 1;
const SPLICE_SECOND: usize = 3;
// where the text stream starts, which is media time 0
const OPENING_NS: u64 = SECOND_NS;
const CUE_NS: u64 = 5 * SECOND_NS;

fn header_is_ahead_of_media(bytes: &[u8]) -> bool {
    let has = |kind: &[u8]| bytes.windows(4).any(|window| window == kind);
    has(b"moov") && !has(b"moof")
}

#[tokio::test]
async fn a_live_mpd_lists_the_text_track_before_its_first_cue() {
    let dir = dash_fixture::work_dir("m2963", "live");
    let mut text_mux = cmaf_mux();
    let cues = Caps::Text {
        format: TextFormat::Utf8,
    };
    text_mux.configure_pipeline(0, &cues).unwrap();
    let mut text = CaptureSink::default();
    // the runner opens every stream with a Segment
    let opening = PipelinePacket::Segment(Segment {
        start: OPENING_NS,
        ..Segment::new()
    });
    text_mux.process(0, opening, &mut text).await.unwrap();
    assert_eq!(text.frames.len(), 1);
    assert!(header_is_ahead_of_media(&text.frames[0].0));

    let mut sink = dash_sink(&dir, 2, 1);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("splice-periods", PropValue::Bool(true)),
    ] {
        sink.set_property(name, value).unwrap();
    }
    for input in [VIDEO, TEXT] {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
    }
    let (header, timing) = text.frames.remove(0);
    sink.process(TEXT, frame(header, timing), &mut NullSink)
        .await
        .unwrap();

    let read_live = || -> Mpd {
        let mpd = parse(&std::fs::read_to_string(dir.join("dash.mpd")).unwrap()).unwrap();
        assert!(mpd.dynamic);
        mpd
    };
    let text_sets = || {
        let xml = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
        xml.matches("contentType=\"text\"").count()
    };
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(6)).await;
    for (second, (bytes, timing)) in video.into_iter().enumerate() {
        if second == 1 {
            let cue = splice_packet(time_signal(SPLICE_SECOND as f64), timing.pts_ns);
            sink.process(VIDEO, cue, &mut NullSink).await.unwrap();
        }
        sink.process(VIDEO, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
        if second == 1 {
            assert_eq!(read_live().periods.len(), 1);
            assert_eq!(text_sets(), 1, "one whole video segment and no cue");
        }
    }
    assert_eq!(read_live().periods.len(), 2);
    assert_eq!(text_sets(), 2, "in the Period without a cue too");

    let cue = FrameTiming {
        pts_ns: CUE_NS,
        dts_ns: CUE_NS,
        duration_ns: SECOND_NS,
        ..FrameTiming::default()
    };
    let cue = frame(b"first".to_vec(), cue);
    text_mux.process(0, cue, &mut text).await.unwrap();
    text_mux
        .process(0, PipelinePacket::Eos, &mut text)
        .await
        .unwrap();
    for (bytes, timing) in text.frames {
        assert!(!bytes.windows(4).any(|window| window == b"moov"));
        sink.process(TEXT, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(TEXT, PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    let live = read_live();
    let listed = live
        .periods
        .iter()
        .flat_map(|period| &period.adaptation_sets)
        .filter(|set| set.content_type.as_deref() == Some("text"))
        .flat_map(|set| {
            let addressing = template(&set.representations[0]);
            let timescale = f64::from(addressing.timescale);
            let ends = addressing
                .segments(0.0)
                .into_iter()
                .map(move |segment| (segment.time + segment.duration) as f64 / timescale);
            ends.collect::<Vec<_>>()
        });
    let cue_end_ns = CUE_NS - OPENING_NS + SECOND_NS;
    assert_eq!(listed.last(), Some(cue_end_ns as f64 / 1e9));
}
