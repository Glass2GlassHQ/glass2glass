// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::element::DynAsyncElement;
use g2g_core::runtime::Registry;
use g2g_core::Caps;
use g2g_plugins::registry::default_registry;

#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use registered_elements::{needs_a_gpu, needs_a_peer, registered_transforms, takes};
use stream_events::jobs::{block_on, block_on_caught, on_every_core};
use stream_events::media::{all_media, Carriage, Media};
use stream_events::run::{run_transform, Step};
use stream_events::scenario::{
    check, port_frames, whole, Compare, Scenario, ANY_STREAM, SCENARIOS,
};
use stream_events::verdict::Difference::{
    ContinuesTimeline, CountsTimestamps, FillsTheGap, KeepsHistory, RandomSizes, RefusesNewCaps,
    SendsHeldFrameEarly, WaitsForEos, WritesEvents, WritesOneFile,
};
use stream_events::verdict::On::{Every, Only};
use stream_events::verdict::Reason::{
    AudioReview, CoreReview, Deliberate, NewBug, SecondAudioReview, SecondVideoReview, VideoReview,
};
use stream_events::verdict::{known, Known, Verdicts};

// settings that give an element something to do, each checked beside its defaults
const VARIANTS: &[&str] = &[
    "audioconvert channels=1",
    "audioresample samplerate=32000",
    "deinterleave channel=0",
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

// `clocksync` plays in real time, `imagefreeze` repeats its picture without end, `rav1e` takes minutes in a debug build
const NOT_CHECKED: &[&str] = &["av1enc", "clocksync", "imagefreeze"];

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
    known("aacparse", Scenario::SegmentBack, Every, AudioReview(10)),
    known("aacparse", Scenario::Gap, Every, NewBug),
    known(
        "aacparse",
        Scenario::LoweredSegment,
        Every,
        Deliberate(SendsHeldFrameEarly),
    ),
    known("ac3parse", Scenario::SegmentBack, Every, AudioReview(10)),
    known("ac3parse", Scenario::Gap, Every, NewBug),
    known(
        "ac3parse",
        Scenario::LoweredSegment,
        Every,
        Deliberate(SendsHeldFrameEarly),
    ),
    known("adpcmenc", Scenario::CapsChange, Every, NewBug),
    known("adpcmenc", Scenario::SegmentBack, Every, NewBug),
    known("adpcmenc", Scenario::Gap, Every, NewBug),
    known("aiffmux", Scenario::CapsChange, Every, NewBug),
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
    known("aiffparse", Scenario::FlushingSeek, Every, CoreReview(1)),
    known(
        "aiffparse",
        Scenario::PlayAgainAfterEos,
        Every,
        CoreReview(1),
    ),
    known("aiffparse", Scenario::RestartedFile, Every, CoreReview(1)),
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
        "audiobuffersplit",
        Scenario::CapsChange,
        Every,
        AudioReview(4),
    ),
    known("audiobuffersplit", Scenario::Gap, Every, NewBug),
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
    known("audiofirfilter", Scenario::SegmentBack, Every, NewBug),
    known("audiofirfilter", Scenario::Gap, Every, NewBug),
    known(
        "audiokaraoke",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "audiorate",
        Scenario::SegmentBack,
        Every,
        SecondAudioReview(6),
    ),
    known("audiorate", Scenario::Gap, Every, Deliberate(FillsTheGap)),
    known(
        "audioresample samplerate=32000",
        Scenario::CapsChange,
        Every,
        SecondAudioReview(17),
    ),
    known(
        "audioresample samplerate=32000",
        Scenario::SegmentBack,
        Every,
        NewBug,
    ),
    known("audioreverse", Scenario::CapsChange, Every, NewBug),
    known("audioreverse", Scenario::SegmentBack, Every, NewBug),
    known("audiowsincband", Scenario::CapsChange, Every, NewBug),
    known("audiowsincband", Scenario::SegmentBack, Every, NewBug),
    known("audiowsincband", Scenario::Gap, Every, NewBug),
    known("audiowsinclimit", Scenario::CapsChange, Every, NewBug),
    known("audiowsinclimit", Scenario::SegmentBack, Every, NewBug),
    known("audiowsinclimit", Scenario::Gap, Every, NewBug),
    known("auparse", Scenario::FlushingSeek, Every, CoreReview(1)),
    known("auparse", Scenario::PlayAgainAfterEos, Every, CoreReview(1)),
    known("auparse", Scenario::RestartedFile, Every, CoreReview(1)),
    known(
        "avenc_aac",
        Scenario::CapsChange,
        Every,
        Deliberate(RefusesNewCaps),
    ),
    known("avenc_aac", Scenario::SegmentBack, Every, NewBug),
    known("avenc_aac", Scenario::Gap, Every, AudioReview(8)),
    known("avidemux", Scenario::RestartedFile, Every, CoreReview(1)),
    known("avimux", Scenario::CapsChange, Every, NewBug),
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
        "ccextract",
        Scenario::SegmentBack,
        Only(&["h264-captions", "h265-captions"]),
        Deliberate(KeepsHistory),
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
    known("deinterlace", Scenario::CapsChange, Every, NewBug),
    known("deinterlace", Scenario::Gap, Every, NewBug),
    known(
        "deinterleave",
        Scenario::AnnouncedCaps,
        Only(&["f32", "s16"]),
        SecondAudioReview(3),
    ),
    known(
        "deinterleave channel=0",
        Scenario::AnnouncedCaps,
        Only(&["f32", "s16"]),
        SecondAudioReview(3),
    ),
    known(
        "flacenc",
        Scenario::FlushingSeek,
        Every,
        Deliberate(WritesOneFile),
    ),
    known("ffmpegdec", Scenario::Gap, Every, NewBug),
    known("flacenc", Scenario::SegmentBack, Every, NewBug),
    known("flacenc", Scenario::Gap, Every, NewBug),
    known("flacparse", Scenario::SegmentBack, Every, AudioReview(10)),
    known("flacparse", Scenario::Gap, Every, NewBug),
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
    known("h264ccextractor", Scenario::Gap, Every, NewBug),
    known(
        "h264parse",
        Scenario::SegmentBack,
        Only(&["h264", "h264-captions"]),
        SecondVideoReview(2),
    ),
    known("h265ccextractor", Scenario::Gap, Every, NewBug),
    known(
        "h265parse",
        Scenario::SegmentBack,
        Every,
        SecondVideoReview(2),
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
    known("interlace", Scenario::SegmentBack, Every, VideoReview(8)),
    known(
        "interlace field-pattern=2:3",
        Scenario::SegmentBack,
        Every,
        VideoReview(8),
    ),
    known("ivfdemux", Scenario::FlushingSeek, Every, NewBug),
    known("ivfdemux", Scenario::PlayAgainAfterEos, Every, NewBug),
    known("ivfdemux", Scenario::RestartedFile, Every, NewBug),
    known("jpegparse", Scenario::FlushingSeek, Every, NewBug),
    known("jpegparse", Scenario::SegmentBack, Every, NewBug),
    known("jpegparse", Scenario::PlayAgainAfterEos, Every, NewBug),
    known("mpegaudiodec", Scenario::CapsChange, Every, NewBug),
    known(
        "mpegaudiodec",
        Scenario::SegmentBack,
        Every,
        Deliberate(KeepsHistory),
    ),
    known(
        "mpegaudioparse",
        Scenario::FlushingSeek,
        Only(&["mp3-file"]),
        NewBug,
    ),
    known(
        "mpegaudioparse",
        Scenario::SegmentBack,
        Every,
        AudioReview(10),
    ),
    known(
        "mpegaudioparse",
        Scenario::PlayAgainAfterEos,
        Only(&["mp3-file"]),
        NewBug,
    ),
    known("mpegaudioparse", Scenario::Gap, Every, NewBug),
    known(
        "mpegaudioparse",
        Scenario::LoweredSegment,
        Every,
        Deliberate(SendsHeldFrameEarly),
    ),
    known("mpegpsdemux", Scenario::RestartedFile, Every, NewBug),
    known(
        "mpegvideoparse",
        Scenario::SegmentBack,
        Every,
        SecondVideoReview(2),
    ),
    known("multipartdemux", Scenario::FlushingSeek, Every, NewBug),
    known(
        "multipartmux",
        Scenario::SegmentBack,
        Every,
        Deliberate(WritesOneFile),
    ),
    known(
        "opusenc",
        Scenario::FlushingSeek,
        Every,
        Deliberate(KeepsHistory),
    ),
    known("opusenc", Scenario::SegmentBack, Every, NewBug),
    known(
        "opusenc",
        Scenario::PlayAgainAfterEos,
        Every,
        Deliberate(KeepsHistory),
    ),
    known("opusenc", Scenario::Gap, Every, AudioReview(8)),
    known("pngparse", Scenario::PlayAgainAfterEos, Every, NewBug),
    known("rawaudioparse", Scenario::FlushingSeek, Every, NewBug),
    known("rawaudioparse", Scenario::PlayAgainAfterEos, Every, NewBug),
    known("rawaudioparse", Scenario::RestartedFile, Every, NewBug),
    known(
        "rawaudioparse sample-rate=48000 num-channels=2",
        Scenario::FlushingSeek,
        Every,
        NewBug,
    ),
    known(
        "rawaudioparse sample-rate=48000 num-channels=2",
        Scenario::PlayAgainAfterEos,
        Every,
        NewBug,
    ),
    known(
        "rawaudioparse sample-rate=48000 num-channels=2",
        Scenario::RestartedFile,
        Every,
        NewBug,
    ),
    known(
        "rawvideoparse format=nv12 width=64 height=48",
        Scenario::PlayAgainAfterEos,
        Every,
        NewBug,
    ),
    known(
        "rawvideoparse format=nv12 width=64 height=48",
        Scenario::RestartedFile,
        Every,
        NewBug,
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
    known("speed", Scenario::LoweredSegment, Every, NewBug),
    known(
        "speed speed=2",
        Scenario::Gap,
        Every,
        Deliberate(CountsTimestamps),
    ),
    known("speed speed=2", Scenario::LoweredSegment, Every, NewBug),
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
    known("videorate", Scenario::CapsChange, Every, NewBug),
    known("videorate", Scenario::Gap, Every, Deliberate(FillsTheGap)),
    known(
        "videorate framerate=10/1",
        Scenario::CapsChange,
        Every,
        NewBug,
    ),
    known(
        "videorate framerate=10/1",
        Scenario::Gap,
        Every,
        Deliberate(FillsTheGap),
    ),
    known(
        "videorate framerate=10/1 drop-only=true",
        Scenario::SegmentBack,
        Every,
        VideoReview(2),
    ),
    known("vorbisparse", Scenario::SegmentBack, Every, AudioReview(10)),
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
    known("wavparse", Scenario::RestartedFile, Every, CoreReview(1)),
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
    known("y4mdec", Scenario::FlushingSeek, Every, CoreReview(1)),
    known("y4mdec", Scenario::PlayAgainAfterEos, Every, CoreReview(1)),
    known("y4mdec", Scenario::RestartedFile, Every, CoreReview(1)),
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
];

fn build(registry: &Registry, line: &str) -> Box<dyn DynAsyncElement> {
    let mut words = line.split(' ');
    let name = words.next().expect("an element name");
    let mut element = registry.make_element(name).expect(name);
    for (property, value) in words.map(|word| word.split_once('=').expect("name=value")) {
        let spec = element
            .properties()
            .iter()
            .find(|spec| spec.name == property)
            .unwrap_or_else(|| panic!("{name} has no property {property}"));
        let value = spec
            .parse_value(value)
            .expect("a value of the property's kind");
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
    let name = line.split(' ').next().expect("an element name");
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
