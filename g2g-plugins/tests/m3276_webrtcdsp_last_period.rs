// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "webrtcdsp"))]

use g2g_core::{AudioFormat, Caps, FrameTiming, PropValue};
use g2g_plugins::registry::default_registry;

#[path = "common/raw_convert.rs"]
mod raw_convert;
#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use registered_elements::audio_caps;
use stream_events::jobs::block_on;
use stream_events::media::{Carriage, Media, Unit};
use stream_events::run::{run_transform, PortEvents, Step};
use stream_events::scenario::{check, port_frames, whole, Compare, SCENARIOS};

const SAMPLE_RATE: u32 = 48_000;
// a period and a third, so the last one is not full
const SAMPLES_PER_UNIT: usize = 640;
const UNITS: usize = 5;

fn tone(sample_rate: u32) -> (Caps, Vec<Unit>) {
    let unit = |index: usize| {
        let samples = index * SAMPLES_PER_UNIT..(index + 1) * SAMPLES_PER_UNIT;
        let ns_of = |samples: usize| samples as u64 * 1_000_000_000 / u64::from(sample_rate);
        Unit {
            timing: FrameTiming {
                pts_ns: ns_of(samples.start),
                dts_ns: ns_of(samples.start),
                duration_ns: ns_of(samples.end) - ns_of(samples.start),
                keyframe: true,
                ..FrameTiming::default()
            },
            bytes: samples
                .flat_map(|sample| ((sample % 100) as i16 * 100).to_le_bytes())
                .collect(),
        }
    };
    let caps = audio_caps(AudioFormat::PcmS16Le, 1, sample_rate);
    (caps, (0..UNITS).map(unit).collect())
}

async fn run(caps: &Caps, steps: &[Step]) -> Result<Vec<PortEvents>, String> {
    let mut dsp = default_registry()
        .make_element("webrtcdsp")
        .expect("a registered element");
    // the levels these adapt to are kept over a new position, as in gst
    for processing in [
        "echo-cancel",
        "noise-suppression",
        "gain-control",
        "high-pass-filter",
    ] {
        dsp.set_property(processing, PropValue::Bool(false))
            .expect("a switch");
    }
    Ok(vec![run_transform(dsp, caps, steps).await?])
}

#[test]
fn the_last_period_goes_out_ahead_of_the_event_behind_it() {
    let (caps, units) = tone(SAMPLE_RATE);
    let media = Media {
        name: "tone",
        carriage: Carriage::Frames,
        fixture: None,
        caps,
        units,
        changed: Some(tone(16_000)),
    };
    let plain = block_on(run(&media.caps, &whole(&media))).expect("the plain run");
    let samples: usize = port_frames(&plain[0])
        .iter()
        .map(|frame| frame.bytes.as_ref().map_or(0, Vec::len) / 2)
        .sum();
    assert_eq!(samples, UNITS * SAMPLES_PER_UNIT);
    let failures: Vec<String> = SCENARIOS
        .into_iter()
        .filter_map(|scenario| {
            let outcome = block_on(check(scenario, &media, &plain, Compare::Everything, run))?;
            Some(format!("{scenario:?}: {}", outcome.err()?))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
