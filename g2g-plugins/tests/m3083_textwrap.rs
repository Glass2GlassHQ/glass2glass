// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "text-wrap")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{block_on, parse_launch, run_graph};
use g2g_core::{AsyncElement, Caps, PipelineClock, PropError, PropValue, Segment, TextFormat};
use g2g_plugins::registry::default_registry;
use g2g_plugins::textwrap::TextWrap;

const SECOND: u64 = 1_000_000_000;

fn textwrap(properties: &[(&str, u64)]) -> TextWrap {
    let mut element = TextWrap::new();
    for (name, value) in properties {
        element.set_property(name, PropValue::Uint(*value)).unwrap();
    }
    element
        .configure_pipeline(&Caps::Text {
            format: TextFormat::Utf8,
        })
        .unwrap();
    element
}

fn cue(text: &str, pts_ns: u64, duration_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        duration_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(text.into(), timing, 0))
}

fn gap(pts_ns: u64, duration_ns: u64) -> PipelinePacket {
    PipelinePacket::Gap {
        pts_ns,
        duration_ns,
    }
}

// the text, start and duration of each cue sent for that input, with `None` for any other packet
fn sent(
    element: &mut TextWrap,
    packets: impl IntoIterator<Item = PipelinePacket>,
) -> Vec<Option<(String, u64, u64)>> {
    let mut sink = CollectSink::default();
    for packet in packets {
        block_on(element.process(packet, &mut sink)).unwrap();
    }
    sink.packets
        .into_iter()
        .map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let text = frame.domain.as_system_slice().unwrap().to_vec();
                let text = String::from_utf8(text).unwrap();
                Some((text, frame.timing.pts_ns, frame.timing.duration_ns))
            }
            _ => None,
        })
        .collect()
}

fn text(text: &str, pts_ns: u64, duration_ns: u64) -> Option<(String, u64, u64)> {
    Some((text.into(), pts_ns, duration_ns))
}

// the inputs and outputs of the tests of gst's `textwrap`
#[test]
fn a_cue_is_wrapped_at_the_column_limit() {
    let input = || [cue("Split this text up", 0, 2 * SECOND)];
    let mut element = textwrap(&[("columns", 5)]);
    assert_eq!(
        sent(&mut element, input()),
        [text("Split\nthis\ntext\nup", 0, 2 * SECOND)]
    );
    let mut element = textwrap(&[("columns", 5), ("lines", 2)]);
    assert_eq!(
        sent(&mut element, input()),
        [
            text("Split\nthis", 0, SECOND),
            text("text\nup", SECOND, SECOND)
        ]
    );
}

#[test]
fn accumulated_text_goes_out_once_its_time_is_over() {
    let limits = [
        ("accumulate-time", 2 * SECOND),
        ("columns", u64::from(u32::MAX)),
    ];
    let first = || cue("First buffer content", 0, SECOND);

    let mut element = textwrap(&limits);
    assert_eq!(sent(&mut element, [first()]), []);
    assert_eq!(
        sent(&mut element, [gap(SECOND, SECOND)]),
        [text("First buffer content", 0, 2 * SECOND)]
    );
    // no text waits, so the next gap goes on
    assert_eq!(sent(&mut element, [gap(2 * SECOND, SECOND)]), [None]);

    let mut element = textwrap(&limits);
    let second = cue("Second buffer content", SECOND, 2 * SECOND);
    assert_eq!(
        sent(&mut element, [first(), second]),
        [text(
            "First buffer content Second buffer content",
            0,
            3 * SECOND
        )]
    );
}

#[test]
fn full_lines_leave_before_the_time_is_over() {
    let mut element = textwrap(&[("accumulate-time", 60 * SECOND), ("columns", 10)]);
    let words = ["one", "two", "three", ",", "four"];
    let input = words
        .iter()
        .enumerate()
        .map(|(index, word)| cue(word, index as u64 * SECOND, SECOND));
    let mut packets: Vec<_> = input.collect();
    packets.push(PipelinePacket::Eos);
    assert_eq!(
        sent(&mut element, packets),
        [
            text("one two", 0, 2 * SECOND),
            text("three,", 2 * SECOND, 2 * SECOND),
            text("four", 4 * SECOND, SECOND),
        ]
    );
}

#[test]
fn a_new_segment_sends_the_waiting_text_and_a_flush_drops_it() {
    let mut element = textwrap(&[("accumulate-time", 60 * SECOND)]);
    let waiting = || cue("waiting", 0, SECOND);
    let segment = PipelinePacket::Segment(Segment::default());
    assert_eq!(
        sent(&mut element, [waiting(), segment]),
        [text("waiting", 0, SECOND), None]
    );
    assert_eq!(
        sent(
            &mut element,
            [waiting(), PipelinePacket::Flush, PipelinePacket::Eos]
        ),
        [None]
    );
}

#[test]
fn a_cue_without_text_or_duration_is_not_divided() {
    let mut element = textwrap(&[("columns", 5), ("lines", 1)]);
    assert_eq!(sent(&mut element, [cue("", 7, 9)]), [text("", 7, 9)]);
    assert_eq!(
        sent(&mut element, [cue("Split this", 7, 0)]),
        [text("Split\nthis", 7, 0)]
    );
}

#[test]
fn zero_columns_are_refused() {
    let mut element = TextWrap::new();
    let zero = PropValue::Uint(0);
    assert_eq!(element.set_property("columns", zero), Err(PropError::Value));
    assert_eq!(element.get_property("columns"), Some(PropValue::Uint(32)));
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_wraps_a_subtitle_file() {
    let directory = std::env::temp_dir();
    let input = directory.join(format!("g2g-m3083-{}.srt", std::process::id()));
    let output = input.with_extension("out.srt");
    std::fs::write(
        &input,
        "1\n00:00:01,000 --> 00:00:03,000\nthe line of this cue is too long\n",
    )
    .unwrap();
    let line = format!(
        "subtitlesrc location={} ! subparse ! textwrap columns=16 lines=1 ! srtenc ! \
         filesink location={}",
        input.display(),
        output.display()
    )
    .replace('\\', "/");
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let written = std::fs::read_to_string(&output).unwrap();
    std::fs::remove_file(&input).ok();
    std::fs::remove_file(&output).ok();
    assert_eq!(
        written,
        "1\n00:00:01,000 --> 00:00:02,000\nthe line of this\n\n\
         2\n00:00:02,000 --> 00:00:03,000\ncue is too long\n\n"
    );
}
