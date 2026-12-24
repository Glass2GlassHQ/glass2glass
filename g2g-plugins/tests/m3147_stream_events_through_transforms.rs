// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::element::DynAsyncElement;
use g2g_core::runtime::Registry;
use g2g_core::{Caps, PropValue, PropertySpec};
use g2g_plugins::registry::default_registry;

#[path = "common/raw_convert.rs"]
mod raw_convert;
#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use registered_elements::{needs_a_gpu, needs_a_peer, registered_transforms, takes};
use stream_events::jobs::{block_on, block_on_caught, on_every_core};
use stream_events::media::{all_media, Carriage, Media};
use stream_events::run::{run_in_graph, run_transform, Step, Subject};
use stream_events::scenario::{
    check, port_frames, whole, Compare, Scenario, ANY_STREAM, SCENARIOS,
};
use stream_events::verdict::Difference::{
    ContinuesTimeline, CountsTimestamps, FillsTheGap, IncludesCodingDelay, KeepsHistory,
    OwnTimeline, RandomSizes, RefusesNewCaps, ReordersAfterTheGap, RestartsAfterTheGap,
    SendsHeldFrameEarly, WaitsForEos, WaitsForNextPicture, WritesEvents, WritesOneFile,
};
use stream_events::verdict::On::{Every, Only};
use stream_events::verdict::Reason::Deliberate;
use stream_events::verdict::{known, Known, Verdicts};

// settings that give an element something to do, each checked beside its defaults
const VARIANTS: &[&str] = &[
    "audiochebband lower-frequency=300 upper-frequency=600",
    "audiocheblimit cutoff=1000",
    "audioconvert channels=1",
    "audioiirfilter a=1,-0.9 b=0.1",
    "audioresample samplerate=32000",
    "deinterleave channel=0",
    "equalizer-3bands band1=12",
    "interlace field-pattern=2:3",
    "rawaudioparse sample-rate=48000 num-channels=2",
    "rawvideoparse format=nv12 width=64 height=48",
    "removesilence remove=true",
    "speed speed=2",
    "togglerecord record=true",
    "videoconvert format=NV12",
    "videorate framerate=10/1",
    "videorate framerate=10/1 drop-only=true",
    "videoscale width=32 height=24",
];

// `clocksync` plays in real time, `imagefreeze` repeats its picture without end
const NOT_CHECKED: &[&str] = &["clocksync", "imagefreeze"];

// elements that take any caps and work on one kind of stream
const TAKES: &[(&str, &[&str])] = &[
    ("apedemux", &["mp3-file"]),
    ("apev2mux", &["mp3", "mp3-file"]),
    ("gopbuffer", &["h264", "h264-bframes"]),
    ("id3demux", &["mp3-file"]),
    ("id3v2mux", &["mp3", "mp3-file"]),
];

// AAC decoders fill noise bands from a generator that a reset does not restart, RTP payloaders choose a random SSRC, `clockoverlay` draws the time of day
const TIMING_ONLY_PREFIXES: &[&str] = &["aacdec", "clockoverlay", "ffmpegaudiodec", "rtp"];

const KNOWN: &[Known<Scenario>] = &[
    known(
        "aacparse",
        Scenario::LoweredSegment,
        Every,
        Deliberate(SendsHeldFrameEarly),
    ),
    known(
        "ac3parse",
        Scenario::LoweredSegment,
        Every,
        Deliberate(SendsHeldFrameEarly),
    ),
    known(
        "adpcmenc",
        Scenario::Gap,
        Only(&["s16"]),
        Deliberate(RestartsAfterTheGap),
    ),
    known(
        "aiffmux",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "aiffmux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "aiffmux",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "aiffmux",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "apev2mux",
        Scenario::CapsChange,
        Every,
        Deliberate(WaitsForEos),
    ),
    known(
        "apev2mux",
        Scenario::SegmentBack,
        Every,
        Deliberate(WaitsForEos),
    ),
    known(
        "audiochebband lower-frequency=300 upper-frequency=600",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "audiocheblimit cutoff=1000",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "audioecho",
        Scenario::FlushingSeek,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "audioecho",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "audioecho",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "audioiirfilter a=1,-0.9 b=0.1",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "audiokaraoke",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known("audiorate", Scenario::Gap, Every, Deliberate(FillsTheGap)),
    known(
        "avenc_aac",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "avimux",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "avimux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "avimux",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "avimux",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "avimux",
        Scenario::LoweredSegment,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "avmux_au",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "avmux_au",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "avmux_au",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "avmux_au",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "ccconverter",
        Scenario::FlushingSeek,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "ccconverter",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "ccconverter",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "chopmydata",
        Scenario::RepeatedCaps,
        Every,
        Deliberate(RandomSizes),
    ),
    known(
        "chopmydata",
        Scenario::FlushingSeek,
        Every,
        Deliberate(RandomSizes),
    ),
    known(
        "chopmydata",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(RandomSizes),
    ),
    known(
        "chopmydata",
        Scenario::RestartedFile,
        Every,
        Deliberate(RandomSizes),
    ),
    known(
        "combdetect",
        Scenario::FlushingSeek,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "combdetect",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "combdetect",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "equalizer-3bands band1=12",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known("flacenc", Scenario::Gap, Every, Deliberate(WritesOneFile)),
    known(
        "flacparse",
        Scenario::LoweredSegment,
        Every,
        Deliberate(SendsHeldFrameEarly),
    ),
    known(
        "flactag",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "flactag",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "flactag",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "gdppay",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesEvents),
    ),
    known(
        "gdppay",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesEvents),
    ),
    known(
        "gdppay",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesEvents),
    ),
    known("gdppay", Scenario::Gap, Every, Deliberate(WritesEvents)),
    known(
        "gdppay",
        Scenario::LoweredSegment,
        Every,
        Deliberate(WritesEvents),
    ),
    known(
        "gdppay",
        Scenario::RestartedFile,
        Every,
        Deliberate(WritesEvents),
    ),
    known(
        "gifenc",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "gifenc",
        Scenario::Gap,
        Every,
        Deliberate(WaitsForNextPicture),
    ),
    known(
        "id3demux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "id3demux",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "id3v2mux",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "id3v2mux",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "id3v2mux",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "ivtc",
        Scenario::Gap,
        Every,
        Deliberate(RestartsAfterTheGap),
    ),
    known(
        "mpegaudiodec",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "mpegaudioparse",
        Scenario::LoweredSegment,
        Every,
        Deliberate(SendsHeldFrameEarly),
    ),
    known(
        "multipartmux",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "rndbuffersize",
        Scenario::RepeatedCaps,
        Every,
        Deliberate(RandomSizes),
    ),
    known(
        "rndbuffersize",
        Scenario::FlushingSeek,
        Every,
        Deliberate(RandomSizes),
    ),
    known(
        "rndbuffersize",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(RandomSizes),
    ),
    known(
        "rndbuffersize",
        Scenario::RestartedFile,
        Every,
        Deliberate(RandomSizes),
    ),
    known("speed", Scenario::Gap, Every, Deliberate(CountsTimestamps)),
    known(
        "speed speed=2",
        Scenario::Gap,
        Every,
        Deliberate(CountsTimestamps),
    ),
    known(
        "srtenc",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "srtenc",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "srtenc",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "textdigest",
        Scenario::SegmentBack,
        Every,
        Deliberate(WaitsForEos),
    ),
    known(
        "togglerecord record=true",
        Scenario::FlushingSeek,
        Only(&["h264-bframes", "rgba", "s16", "text"]),
        Deliberate(OwnTimeline),
    ),
    known(
        "togglerecord record=true",
        Scenario::PlayAgainAfterEos,
        Only(&["h264-bframes", "rgba", "s16", "text"]),
        Deliberate(OwnTimeline),
    ),
    known(
        "togglerecord record=true",
        Scenario::SegmentBack,
        Every,
        Deliberate(OwnTimeline),
    ),
    known(
        "togglerecord record=true",
        Scenario::LoweredSegment,
        Every,
        Deliberate(OwnTimeline),
    ),
    known(
        "togglerecord record=true",
        Scenario::Gap,
        Only(&["h264-bframes"]),
        Deliberate(OwnTimeline),
    ),
    known(
        "tsdemux",
        Scenario::RestartedFile,
        Every,
        Deliberate(ContinuesTimeline),
    ),
    known(
        "videodiff",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known("videorate", Scenario::Gap, Every, Deliberate(FillsTheGap)),
    known(
        "videorate framerate=10/1",
        Scenario::Gap,
        Every,
        Deliberate(FillsTheGap),
    ),
    known(
        "wavenc",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known(
        "wavenc",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "wavenc",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "wavenc",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "webvttenc",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "webvttenc",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "webvttenc",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "xingmux",
        Scenario::CapsChange,
        Every,
        Deliberate(WaitsForEos),
    ),
    known(
        "xingmux",
        Scenario::SegmentBack,
        Every,
        Deliberate(WaitsForEos),
    ),
    known(
        "y4menc",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "y4menc",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "y4menc",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "zebrastripe",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "lamemp3enc",
        Scenario::Gap,
        Every,
        Deliberate(IncludesCodingDelay),
    ),
    known(
        "svtav2enc",
        Scenario::Gap,
        Every,
        Deliberate(ReordersAfterTheGap),
    ),
    known(
        "mfaacenc",
        Scenario::Gap,
        Every,
        Deliberate(RestartsAfterTheGap),
    ),
    known(
        "mfh264enc",
        Scenario::FlushingSeek,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "mfh264enc",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "mfh264enc",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(KeepsHistory),
    ),
];

fn name_of(line: &str) -> &str {
    line.split(' ').next().expect("an element name")
}

fn settings_of<'l>(line: &'l str, properties: &[PropertySpec]) -> Vec<(&'l str, PropValue)> {
    line.split(' ')
        .skip(1)
        .map(|word| {
            let (property, value) = word.split_once('=').expect("name=value");
            let spec = properties
                .iter()
                .find(|spec| spec.name == property)
                .unwrap_or_else(|| panic!("no property {property} for {line}"));
            let value = spec
                .parse_value(value)
                .expect("a value of the property's kind");
            (property, value)
        })
        .collect()
}

fn build(registry: &Registry, line: &str) -> Box<dyn DynAsyncElement> {
    let name = name_of(line);
    let mut element = registry.make_element(name).expect(name);
    for (property, value) in settings_of(line, element.properties()) {
        element.set_property(property, value).expect(line);
    }
    element
}

// elements that declare no pads take any stream
fn undeclared_transforms(registry: &Registry) -> Vec<&'static str> {
    registry
        .element_names()
        .into_iter()
        .filter(|name| {
            let doc = registry.describe(name).expect("a registered name");
            doc.role == "element" && doc.pads.is_empty() && !name.ends_with("sink")
        })
        .filter(|name| !needs_a_peer(name))
        .collect()
}

fn takes_stream(registry: &Registry, line: &str, media: &Media) -> bool {
    let name = name_of(line);
    let listed = TAKES
        .iter()
        .find(|(taker, _)| *taker == name)
        .map(|(_, streams)| *streams);
    let takes_any = registry
        .describe(name)
        .is_some_and(|doc| doc.pads.is_empty() || doc.pads.iter().any(|pad| pad == "SINK: ANY"));
    if let Some(streams) = listed.or(takes_any.then_some(ANY_STREAM)) {
        return streams.contains(&media.name);
    }
    let cuts_frames = name.ends_with("parse");
    (cuts_frames || media.carriage != Carriage::ElementaryFile)
        && takes(build(registry, line).as_mut(), &media.caps)
}

fn check_stream(registry: &Registry, line: &str, media: &Media) -> Verdicts<Scenario> {
    let mut verdicts = Verdicts::default();
    if !takes_stream(registry, line, media) {
        return verdicts;
    }
    let run = async |caps: &Caps, steps: &[Step]| {
        let events = run_transform(build(registry, line), caps, steps).await?;
        Ok(vec![events])
    };
    let plain = match block_on_caught(run(&media.caps, &whole(media))) {
        Ok(plain) if !port_frames(&plain[0]).is_empty() => plain,
        _ => return verdicts,
    };
    let compare = if TIMING_ONLY_PREFIXES
        .iter()
        .any(|prefix| line.starts_with(prefix))
    {
        Compare::Timing
    } else {
        Compare::Everything
    };
    for scenario in SCENARIOS {
        if scenario == Scenario::PlayAgainAfterEos && build(registry, line).finalizes_on_eos() {
            continue;
        }
        let outcome =
            block_on_caught(async { Ok(check(scenario, media, &plain, compare, run).await) });
        match outcome {
            Ok(Some(outcome)) => verdicts.add(line, scenario, media.name, outcome),
            Ok(None) => {}
            Err(panic) => verdicts.add(line, scenario, media.name, Err(panic)),
        }
    }
    verdicts
}

#[test]
fn transforms_keep_to_the_stream_events() {
    let registry = default_registry();
    let media = block_on(all_media(&registry));
    let mut lines = registered_transforms(&registry);
    lines.extend(undeclared_transforms(&registry));
    lines.extend(VARIANTS);
    lines.retain(|line| !NOT_CHECKED.contains(line) && !needs_a_gpu(line));
    let verdicts = on_every_core(&lines, |registry, line| {
        let mut verdicts = Verdicts::default();
        for media in &media {
            verdicts.merge(check_stream(registry, line, media));
        }
        verdicts
    });
    let covered = verdicts.elements();
    let uncovered: Vec<_> = lines
        .iter()
        .filter(|line| !covered.contains(*line))
        .collect();
    println!(
        "{} transforms checked, not checked: {uncovered:?}",
        covered.len()
    );
    verdicts.assert_only_known_failures(KNOWN);
    assert!(covered.len() > 150, "{} checked", covered.len());
}

// fan-ins for the tick the runner sends them. `livesync` fills in frames when the machine is slower than its latency
const ONE_INPUT_FAN_INS: &[(&str, &[&str])] = &[
    ("livesync latency=600000000000", &["rgba", "s16"]),
    ("netsim", &["rgba", "mpegts-file"]),
];

#[test]
fn fan_ins_with_one_input_keep_to_the_stream_events() {
    let registry = default_registry();
    let media = block_on(all_media(&registry));
    let mut verdicts = Verdicts::default();
    for (line, streams) in ONE_INPUT_FAN_INS {
        for name in *streams {
            let media = media.iter().find(|media| media.name == *name).expect(name);
            let run = async |caps: &Caps, steps: &[Step]| {
                let mut element = registry.make_muxer(name_of(line), 1).expect(line);
                for (property, value) in settings_of(line, element.properties()) {
                    element.set_property(property, value).expect(line);
                }
                let script = steps.iter().map(|step| (0, step.clone())).collect();
                let caps = std::slice::from_ref(caps);
                run_in_graph(Subject::FanIn(element), caps, script).await
            };
            let plain = block_on(run(&media.caps, &whole(media))).expect(line);
            for scenario in SCENARIOS {
                // a graph with a fan-in ends at Eos
                if scenario == Scenario::PlayAgainAfterEos {
                    continue;
                }
                let outcome = block_on(check(scenario, media, &plain, Compare::Everything, run));
                if let Some(outcome) = outcome {
                    verdicts.add(line, scenario, name, outcome);
                }
            }
        }
    }
    assert_eq!(verdicts.elements().len(), ONE_INPUT_FAN_INS.len());
    verdicts.assert_only_known_failures(&[]);
}
