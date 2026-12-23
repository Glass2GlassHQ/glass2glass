// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{DynMultiOutputElement, PadKind, PadRequest, Registry};
use g2g_core::Caps;
use g2g_plugins::registry::default_registry;

#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use registered_elements::{needs_a_gpu, needs_a_peer};
use stream_events::jobs::{block_on, block_on_caught, on_every_core};
use stream_events::media::{all_media, fixture_path, Media};
use stream_events::run::{run_in_graph, Step, Subject};
use stream_events::scenario::ANY_STREAM;
use stream_events::scenario::{check, port_frames, whole, Compare, Scenario, SCENARIOS};
use stream_events::verdict::Difference::{ContinuesTimeline, KeepsHistory};
use stream_events::verdict::On::{Every, Only};
use stream_events::verdict::Reason::{CoreReview, Deliberate};
use stream_events::verdict::{known, Known, Verdicts};

const OUTPUTS: usize = 2;

const TAKES_ANY: &[&str] = &["framesplit", "output-selector", "roundrobin"];

const KNOWN: &[Known<Scenario>] = &[
    known("avidemux", Scenario::RestartedFile, Every, CoreReview(1)),
    known(
        "roundrobin",
        Scenario::SegmentBack,
        Only(&["h264-bframes", "rgba", "s16"]),
        Deliberate(KeepsHistory),
    ),
    known(
        "roundrobin",
        Scenario::PlayAgainAfterEos,
        Only(&["h264-bframes", "mpegts-file", "rgba", "s16"]),
        Deliberate(KeepsHistory),
    ),
    known(
        "roundrobin",
        Scenario::RestartedFile,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "tsdemux",
        Scenario::RestartedFile,
        Every,
        Deliberate(ContinuesTimeline),
    ),
];

// the demuxer a launch line with `d.video_0` and `d.audio_0` builds for the file
fn demuxer_of_file(
    registry: &Registry,
    name: &str,
    media: &Media,
) -> Option<Box<dyn DynMultiOutputElement>> {
    let location = fixture_path(media.fixture?);
    let pads = [PadKind::Video, PadKind::Audio].map(|kind| PadRequest { kind, index: 0 });
    registry
        .demux_select_hooks()
        .iter()
        .find_map(|select| select(name, location.to_str()?, &pads))
}

#[test]
fn fan_outs_keep_to_the_stream_events() {
    let registry = default_registry();
    let media = block_on(all_media(&registry));
    let names: Vec<&str> = registry
        .element_names()
        .into_iter()
        .filter(|name| !needs_a_peer(name) && !needs_a_gpu(name))
        .collect();
    let verdicts = on_every_core(&names, |registry, name| {
        let mut verdicts = Verdicts::default();
        for media in &media {
            let build = || {
                demuxer_of_file(registry, name, media)
                    .or_else(|| registry.make_demux(name, OUTPUTS))
            };
            if build().is_none() || TAKES_ANY.contains(name) && !ANY_STREAM.contains(&media.name) {
                continue;
            }
            let run = async |caps: &Caps, steps: &[Step]| {
                let subject = Subject::FanOut(build().expect("built before"), OUTPUTS);
                let script = steps.iter().map(|step| (0, step.clone())).collect();
                run_in_graph(subject, std::slice::from_ref(caps), script).await
            };
            let plain = match block_on_caught(run(&media.caps, &whole(media))) {
                Ok(plain) if plain.iter().any(|port| !port_frames(port).is_empty()) => plain,
                _ => continue,
            };
            for scenario in SCENARIOS {
                let outcome = block_on_caught(async {
                    Ok(check(scenario, media, &plain, Compare::Everything, run).await)
                });
                match outcome {
                    Ok(Some(outcome)) => verdicts.add(name, scenario, media.name, outcome),
                    Ok(None) => {}
                    Err(panic) => verdicts.add(name, scenario, media.name, Err(panic)),
                }
            }
        }
        verdicts
    });
    let covered = verdicts.elements();
    println!("{} fan-outs checked: {covered:?}", covered.len());
    verdicts.assert_only_known_failures(KNOWN);
    assert!(covered.len() > 11, "{} checked", covered.len());
}
