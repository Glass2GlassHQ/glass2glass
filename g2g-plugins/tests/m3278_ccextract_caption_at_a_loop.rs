// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// the timed cues over a loop are checked by `m3147`
#![cfg(feature = "std")]

use g2g_core::{PropValue, Segment};
use g2g_plugins::registry::default_registry;

#[path = "common/raw_convert.rs"]
mod raw_convert;
#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use stream_events::jobs::block_on;
use stream_events::media::all_media;
use stream_events::run::{run_transform, Event, Step};
use stream_events::scenario::{port_frames, whole};

#[test]
fn an_open_ended_caption_is_erased_ahead_of_a_loop() {
    let registry = default_registry();
    let media = block_on(all_media(&registry));
    let captioned = media
        .iter()
        .find(|media| media.name == "h264-captions")
        .expect("a captioned stream");
    let mut extractor = registry
        .make_element("ccextract")
        .expect("a registered element");
    extractor
        .set_property("open-ended", PropValue::Bool(true))
        .expect("a switch");
    let mut steps: Vec<Step> = captioned.units.iter().cloned().map(Step::Unit).collect();
    let loop_step = steps.len();
    steps.push(Step::Segment(Segment {
        base: captioned.end_ns(),
        ..Segment::new()
    }));
    steps.extend(whole(captioned));
    let mut events =
        block_on(run_transform(extractor, &captioned.caps, &steps)).expect("the extractor runs");
    let second_pass = events.split_off(loop_step + 1);
    let first_cues: Vec<(u64, bool)> = cues(&events);
    let (last, shown) = first_cues.split_last().expect("cues of the first pass");
    assert!(
        last.1,
        "the last cue before the loop has text: {first_cues:?}"
    );
    assert!(!shown.is_empty() && !shown[shown.len() - 1].1);
    assert_eq!(cues(&second_pass), shown);
}

// where each cue starts, and whether it has no text
fn cues(events: &Vec<Vec<Event>>) -> Vec<(u64, bool)> {
    port_frames(events)
        .iter()
        .map(|frame| {
            let is_empty = frame.bytes.as_ref().is_none_or(Vec::is_empty);
            (frame.timing.pts_ns, is_empty)
        })
        .collect()
}
