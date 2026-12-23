// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::Caps;
use g2g_plugins::registry::default_registry;

#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use registered_elements::{needs_a_gpu, needs_a_peer};
use stream_events::fan_in::{check_fan_in, whole, Script};
use stream_events::jobs::{block_on, block_on_caught, on_every_core};
use stream_events::media::{all_media, Media};
use stream_events::run::{run_in_graph, Subject};
use stream_events::scenario::{port_frames, Compare, Scenario, SCENARIOS};
use stream_events::verdict::Difference::{
    ForwardsEveryInput, OwnTimeline, PlaysInputsInTurn, RefusesNewCaps, WritesOneFile,
};
use stream_events::verdict::On::{Every, Only};
use stream_events::verdict::Reason::{CaptionsReview, Deliberate, NewBug, VideoReview};
use stream_events::verdict::{known, Known, Verdicts};

// the streams on the two inputs
const PAIRS: &[[&str; 2]] = &[
    ["rgba", "rgba"],
    ["i420", "i420"],
    ["i420", "gray8"],
    ["rgba", "text"],
    ["i420", "cea608"],
    ["s16", "s16"],
    ["s16-mono", "s16-mono"],
    ["f32", "f32"],
    ["h264", "aac"],
    ["h264-bframes", "mp3"],
    ["h264", "text"],
    ["h265", "ac3"],
    ["mpeg2", "mp3"],
    ["mpeg2", "ac3"],
    ["mpeg2", "s16"],
    ["mjpeg", "s16"],
    ["vp8", "vorbis"],
    ["vp9", "opus"],
    ["av1", "flac"],
    ["vorbis", "vorbis"],
    ["cea608-raw", "cea608-raw"],
];

const PAIR_ORDER: [&str; 2] = ["the first", "the second"];

// elements that send on whatever their inputs carry, and what they are checked with
const TAKES_ANY: &[&str] = &["concat", "fallbackswitch", "funnel", "input-selector"];
const ANY_PAIR: &[&str] = &["rgba+rgba", "s16+s16", "h264+aac"];

// `atscmux` and `mxfmux` write the time of day
const TIMING_ONLY: &[&str] = &["atscmux", "mxfmux"];

const KNOWN: &[Known<Scenario>] = &[
    known(
        "3gppmux",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "3gppmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "alphacombine",
        Scenario::FlushingSeek,
        Only(&["i420+gray8 led by the first", "i420+i420 led by the first"]),
        NewBug,
    ),
    known("alphacombine", Scenario::SegmentBack, Every, VideoReview(9)),
    known(
        "atscmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known("audiomixer", Scenario::FlushingSeek, Every, NewBug),
    known(
        "audiomixer",
        Scenario::SegmentBack,
        Every,
        Deliberate(OwnTimeline),
    ),
    known("audiomixer", Scenario::Gap, Every, Deliberate(OwnTimeline)),
    known(
        "audiomixer",
        Scenario::LoweredSegment,
        Every,
        Deliberate(OwnTimeline),
    ),
    known("avimux", Scenario::CapsChange, Every, NewBug),
    known(
        "avimux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known("ccinsert", Scenario::FlushingSeek, Every, CaptionsReview(5)),
    known("ccinsert", Scenario::SegmentBack, Every, NewBug),
    known(
        "cea608mux",
        Scenario::FlushingSeek,
        Every,
        CaptionsReview(11),
    ),
    known("cea608mux", Scenario::SegmentBack, Every, NewBug),
    known("cea608mux", Scenario::Gap, Every, Deliberate(OwnTimeline)),
    known(
        "compositor",
        Scenario::CapsChange,
        Only(&["rgba+rgba led by the second"]),
        NewBug,
    ),
    known("compositor", Scenario::FlushingSeek, Every, NewBug),
    known("compositor", Scenario::SegmentBack, Every, NewBug),
    known("compositor", Scenario::Gap, Every, Deliberate(OwnTimeline)),
    known(
        "concat",
        Scenario::CapsChange,
        Every,
        Deliberate(PlaysInputsInTurn),
    ),
    known("concat", Scenario::FlushingSeek, Every, NewBug),
    known(
        "concat",
        Scenario::SegmentBack,
        Every,
        Deliberate(PlaysInputsInTurn),
    ),
    known(
        "concat",
        Scenario::Gap,
        Every,
        Deliberate(PlaysInputsInTurn),
    ),
    known(
        "eflvmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "flvmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "funnel",
        Scenario::FlushingSeek,
        Every,
        Deliberate(ForwardsEveryInput),
    ),
    known(
        "funnel",
        Scenario::SegmentBack,
        Every,
        Deliberate(ForwardsEveryInput),
    ),
    known("interleave", Scenario::FlushingSeek, Every, NewBug),
    known(
        "interleave",
        Scenario::SegmentBack,
        Every,
        Deliberate(OwnTimeline),
    ),
    known("interleave", Scenario::Gap, Every, Deliberate(OwnTimeline)),
    known(
        "interleave",
        Scenario::LoweredSegment,
        Every,
        Deliberate(OwnTimeline),
    ),
    known(
        "matroskamux",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "matroskamux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "mp4mux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "mpegpsmux",
        Scenario::CapsChange,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "mpegpsmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "mpegtsmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "mxfmux",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "mxfmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "oggmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "smpte",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known("smpte", Scenario::FlushingSeek, Every, NewBug),
    known("smpte", Scenario::SegmentBack, Every, VideoReview(10)),
    known("smpte", Scenario::Gap, Every, Deliberate(OwnTimeline)),
    known("streammux", Scenario::CapsChange, Every, NewBug),
    known(
        "streammux",
        Scenario::FlushingSeek,
        Only(&[
            "i420+gray8 led by the first",
            "i420+i420 led by the first",
            "rgba+rgba led by the first",
        ]),
        NewBug,
    ),
    known(
        "streammux",
        Scenario::SegmentBack,
        Only(&[
            "i420+gray8 led by the first",
            "i420+i420 led by the first",
            "rgba+rgba led by the first",
        ]),
        NewBug,
    ),
    known("streammux", Scenario::Gap, Every, Deliberate(OwnTimeline)),
    known("subpictureoverlay", Scenario::CapsChange, Every, NewBug),
    known(
        "subpictureoverlay",
        Scenario::FlushingSeek,
        Only(&["rgba+rgba led by the first"]),
        NewBug,
    ),
    known("textoverlay", Scenario::SegmentBack, Every, NewBug),
    known(
        "videocompare",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "videocompare",
        Scenario::Gap,
        Every,
        Deliberate(OwnTimeline),
    ),
];

#[test]
fn fan_ins_keep_to_the_stream_events() {
    let registry = default_registry();
    let media = block_on(all_media(&registry));
    let named = |name: &str| -> Media {
        media
            .iter()
            .find(|media| media.name == name)
            .expect(name)
            .clone()
    };
    let pairs: Vec<(String, [Media; 2])> = PAIRS
        .iter()
        .map(|pair| (pair.join("+"), pair.map(named)))
        .collect();
    let names: Vec<&str> = registry
        .element_names()
        .into_iter()
        .filter(|name| registry.is_muxer(name) && !needs_a_peer(name) && !needs_a_gpu(name))
        .collect();
    let verdicts = on_every_core(&names, |registry, name| {
        let mut verdicts = Verdicts::default();
        let compare = if TIMING_ONLY.contains(name) {
            Compare::Timing
        } else {
            Compare::Everything
        };
        let writes_file = registry
            .make_muxer(name, 2)
            .and_then(|muxer| muxer.output_caps().ok())
            .is_some_and(|caps| matches!(caps, Caps::ByteStream { .. }));
        for (pair, media) in &pairs {
            if TAKES_ANY.contains(name) && !ANY_PAIR.contains(&pair.as_str()) {
                continue;
            }
            let run = async |caps: &[Caps], script: Script| {
                let muxer = registry
                    .make_muxer(name, media.len())
                    .expect("a registered fan-in");
                let mut ports = run_in_graph(Subject::FanIn(muxer), caps, script).await?;
                Ok(ports.remove(0))
            };
            let caps = [media[0].caps.clone(), media[1].caps.clone()];
            let plain = match block_on_caught(run(&caps, whole(media))) {
                Ok(plain) if !port_frames(&plain).is_empty() => plain,
                _ => continue,
            };
            for scenario in SCENARIOS {
                for leading in [0, 1] {
                    let stream = format!("{pair} led by {}", PAIR_ORDER[leading]);
                    let outcome = block_on_caught(async {
                        Ok(check_fan_in(
                            scenario,
                            leading,
                            media,
                            &plain,
                            writes_file,
                            compare,
                            run,
                        )
                        .await)
                    });
                    match outcome {
                        Ok(Some(outcome)) => verdicts.add(name, scenario, &stream, outcome),
                        Ok(None) => {}
                        Err(panic) => verdicts.add(name, scenario, &stream, Err(panic)),
                    }
                }
            }
        }
        verdicts
    });
    let covered = verdicts.elements();
    let uncovered: Vec<_> = names
        .iter()
        .filter(|name| !covered.contains(*name))
        .collect();
    println!(
        "{} fan-ins checked, not checked: {uncovered:?}",
        covered.len()
    );
    verdicts.assert_only_known_failures(KNOWN);
    assert!(covered.len() > 20, "{} checked", covered.len());
}
