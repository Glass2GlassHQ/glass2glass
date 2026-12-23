// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, audio_access_units, cmaf_mux, concat, mux, text_cues, Body};
#[path = "common/ffprobe_tool.rs"]
mod ffprobe_tool;
#[path = "common/http_routes.rs"]
mod http_routes;
use ffprobe_tool::have_ffprobe;

use std::path::{Path, PathBuf};
use std::process::Command;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::graph::NodeKind;
use g2g_core::runtime::{parse_launch, SourceLoop};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, MultiInputElement, PropValue, Segment, TextFormat,
};
use g2g_plugins::hls::{parse, MediaType, Playlist};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::registry::default_registry;
use g2g_plugins::subparse::parse_webvtt;

const GOPS: usize = 6;
const SUBTITLE_INPUT: usize = 3;

fn text_caps() -> Caps {
    Caps::Text {
        format: TextFormat::Utf8,
    }
}
const HIGH_PADDING_BYTES: usize = 4000;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2788", name)
}

fn padded(access_units: &[(Vec<u8>, FrameTiming)]) -> Vec<(Vec<u8>, FrameTiming)> {
    access_units
        .iter()
        .map(|(bytes, timing)| {
            let mut bytes = bytes.clone();
            bytes.extend(core::iter::repeat_n(0xAB, HIGH_PADDING_BYTES));
            (bytes, *timing)
        })
        .collect()
}

fn set(sink: &mut HlsMultivariantSink, name: &str, value: PropValue) {
    sink.set_property(name, value).unwrap();
}

fn text(value: &str) -> PropValue {
    PropValue::Str(String::from(value))
}

// inputs 0 and 1 are variants, 2 is an audio rendition and 3 a subtitle rendition
fn ladder_sink(dir: &Path) -> HlsMultivariantSink {
    let mut sink = HlsMultivariantSink::new(4);
    let location = dir.join("multivariant.m3u8");
    set(
        &mut sink,
        "multivariant-playlist-location",
        text(location.to_str().unwrap()),
    );
    set(&mut sink, "target-duration", PropValue::Uint(2));
    set(&mut sink, "playlist-length", PropValue::Uint(0));
    set(&mut sink, "max-files", PropValue::Uint(0));
    for (input, uri) in [(0, "high.m3u8"), (1, "low.m3u8")] {
        set(&mut sink, &format!("sink{input}-uri"), text(uri));
        set(&mut sink, &format!("sink{input}-audio-group"), text("aud"));
        set(
            &mut sink,
            &format!("sink{input}-subtitles-group"),
            text("subs"),
        );
    }
    for (input, kind, group) in [(2, "audio", "aud"), (3, "subtitles", "subs")] {
        set(&mut sink, &format!("sink{input}-rendition"), text(kind));
        set(&mut sink, &format!("sink{input}-group-id"), text(group));
        set(&mut sink, &format!("sink{input}-name"), text("English"));
        set(&mut sink, &format!("sink{input}-language"), text("en"));
        set(
            &mut sink,
            &format!("sink{input}-default"),
            PropValue::Bool(true),
        );
        set(
            &mut sink,
            &format!("sink{input}-autoselect"),
            PropValue::Bool(true),
        );
    }
    sink
}

async fn package(sink: &mut HlsMultivariantSink, inputs: &[Vec<(Vec<u8>, FrameTiming)>]) {
    for (input, frames) in inputs.iter().enumerate() {
        let caps = match input {
            SUBTITLE_INPUT => text_caps(),
            _ => bytestream(ByteStreamEncoding::IsoBmff),
        };
        sink.configure_pipeline(input, &caps).unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    for input in 0..inputs.len() {
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }
}

struct Ladder {
    high: Vec<(Vec<u8>, FrameTiming)>,
    low: Vec<(Vec<u8>, FrameTiming)>,
    audio: Vec<(Vec<u8>, FrameTiming)>,
    subtitles: Vec<(Vec<u8>, FrameTiming)>,
}

async fn ladder() -> Ladder {
    let units = synthetic_aus(GOPS);
    Ladder {
        high: mux(cmaf_mux(), &h264_caps(), &padded(&units)).await,
        low: mux(cmaf_mux(), &h264_caps(), &units).await,
        audio: mux(cmaf_mux(), &aac_caps(), &audio_access_units(GOPS * GOP)).await,
        subtitles: text_cues(GOPS),
    }
}

async fn packaged_ladder(dir: &Path) -> Ladder {
    let ladder = ladder().await;
    let mut sink = ladder_sink(dir);
    let inputs = [
        ladder.high.clone(),
        ladder.low.clone(),
        ladder.audio.clone(),
        ladder.subtitles.clone(),
    ];
    package(&mut sink, &inputs).await;
    ladder
}

#[tokio::test]
async fn the_multivariant_playlist_names_every_variant_and_rendition() {
    let dir = work_dir("ladder");
    packaged_ladder(&dir).await;

    let text = std::fs::read_to_string(dir.join("multivariant.m3u8")).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist: {text}");
    };
    let uris: Vec<&str> = master.variants.iter().map(|v| v.uri.as_str()).collect();
    assert_eq!(uris, ["high.m3u8", "low.m3u8"]);
    let (high, low) = (&master.variants[0], &master.variants[1]);
    assert!(high.bandwidth > low.bandwidth, "{text}");
    for variant in &master.variants {
        let codecs = variant.codecs.as_deref().unwrap();
        assert!(
            codecs.starts_with("avc1.") && codecs.ends_with(",mp4a.40.2"),
            "{codecs}"
        );
        assert!(variant.resolution.is_some());
        assert_eq!(variant.audio_group.as_deref(), Some("aud"));
        assert_eq!(variant.subtitles_group.as_deref(), Some("subs"));
    }
    let audio = master.renditions_in(MediaType::Audio, "aud");
    assert_eq!(audio.len(), 1);
    assert_eq!(audio[0].uri.as_deref(), Some("stream_2.m3u8"));
    assert_eq!(audio[0].language.as_deref(), Some("en"));
    assert!(audio[0].default && audio[0].autoselect);
    assert_eq!(master.renditions_in(MediaType::Subtitles, "subs").len(), 1);

    for name in ["high.m3u8", "low.m3u8", "stream_2.m3u8", "stream_3.m3u8"] {
        let media = std::fs::read_to_string(dir.join(name)).unwrap();
        let Playlist::Media(media) = parse(&media).unwrap() else {
            panic!("{name} is a media playlist");
        };
        assert!(media.end_list && !media.segments.is_empty(), "{name}");
    }
    let subtitles = std::fs::read_to_string(dir.join("stream_3_00000.vtt")).unwrap();
    assert!(
        subtitles.starts_with("WEBVTT\nX-TIMESTAMP-MAP="),
        "{subtitles}"
    );
}

// two-second windows cut on time, so the cues land in the window they start in
#[tokio::test]
async fn hlssink_writes_cues_as_webvtt_segments() {
    let dir = work_dir("webvtt");
    let mut sink = HlsSink::new(dir.join("sub%05d.vtt").to_string_lossy())
        .with_playlist_location(dir.join("sub.m3u8").to_string_lossy())
        .with_target_duration(2)
        .with_playlist_length(0)
        .with_max_files(0);
    sink.configure_pipeline(&text_caps()).unwrap();
    for (bytes, timing) in text_cues(GOPS) {
        sink.process(frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    let Playlist::Media(playlist) =
        parse(&std::fs::read_to_string(dir.join("sub.m3u8")).unwrap()).unwrap()
    else {
        panic!("a media playlist");
    };
    let durations: Vec<u32> = playlist.segments.iter().map(|s| s.duration_ms).collect();
    assert_eq!(durations, [2000, 2000, 1500]);
    for (index, cues) in [["cue 0", "cue 1"], ["cue 2", "cue 3"], ["cue 4", "cue 5"]]
        .iter()
        .enumerate()
    {
        let segment = std::fs::read_to_string(dir.join(format!("sub{index:05}.vtt"))).unwrap();
        assert!(cues.iter().all(|cue| segment.contains(cue)), "{segment}");
    }
}

// `mpegtsmux` counts the media playlist from its segment start
#[tokio::test]
async fn hlssink_counts_cues_from_their_segment_start() {
    const SEGMENT_START_NS: u64 = 3600 * 1_000_000_000;
    let dir = work_dir("webvtt-segment");
    let mut sink = HlsSink::new(dir.join("sub%05d.vtt").to_string_lossy())
        .with_playlist_location(dir.join("sub.m3u8").to_string_lossy());
    sink.configure_pipeline(&text_caps()).unwrap();
    let segment = Segment {
        start: SEGMENT_START_NS,
        ..Segment::new()
    };
    let (text, timing) = text_cues(2).remove(1);
    let timing = FrameTiming {
        pts_ns: timing.pts_ns + SEGMENT_START_NS,
        ..timing
    };
    for packet in [
        PipelinePacket::Segment(segment),
        frame(text, timing),
        PipelinePacket::Eos,
    ] {
        sink.process(packet, &mut NullSink).await.unwrap();
    }
    let segment = std::fs::read_to_string(dir.join("sub00000.vtt")).unwrap();
    let start_ns = timing.pts_ns - SEGMENT_START_NS;
    let cue = parse_webvtt(&segment).remove(0);
    assert_eq!(cue.start_ns, start_ns, "{segment}");
    assert_eq!(cue.end_ns, start_ns + timing.duration_ns, "{segment}");
}

#[tokio::test]
async fn hlssrc_plays_the_variant_its_bandwidth_cap_allows() {
    let dir = work_dir("hlssrc");
    let ladder = packaged_ladder(&dir).await;
    let text = std::fs::read_to_string(dir.join("multivariant.m3u8")).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist");
    };
    let cap = (master.variants[0].bandwidth + master.variants[1].bandwidth) / 2;

    let served = dir.clone();
    let url = http_routes::serve(move |path| {
        std::fs::read(served.join(path.trim_start_matches('/'))).ok()
    });
    let mut src = HlsSrc::new(format!("{url}/multivariant.m3u8")).with_max_bandwidth(cap);
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut body = Body::default();
    src.run(&mut body).await.unwrap();
    assert_eq!(body.0, concat(&ladder.low));
}

#[test]
fn a_variant_naming_a_group_without_renditions_fails() {
    let dir = work_dir("no-group");
    let mut sink = HlsMultivariantSink::new(1);
    let location = dir.join("multivariant.m3u8");
    set(
        &mut sink,
        "multivariant-playlist-location",
        text(location.to_str().unwrap()),
    );
    set(&mut sink, "sink0-audio-group", text("aud"));
    assert!(sink
        .configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .is_err());
}

// CI runners have no ffprobe, so this skips there
#[tokio::test]
async fn ffprobe_reads_the_multivariant_playlist() {
    if !have_ffprobe() {
        eprintln!("skipping: no ffprobe");
        return;
    }
    let dir = work_dir("ffprobe");
    packaged_ladder(&dir).await;
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-show_entries", "stream=codec_name"])
        .args(["-of", "csv=p=0"])
        .arg(dir.join("multivariant.m3u8"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.lines().any(|line| line == "h264"), "{report}");
    assert!(report.lines().any(|line| line == "aac"), "{report}");
}

const README_LAUNCH_LINE: &str = "filesrc location=clip.mp4 ! qtdemux name=d \
    d.video_0 ! h264parse ! mp4mux cmaf=true fragment-duration=2000 ! h. \
    d.audio_0 ! aacparse ! mp4mux cmaf=true ! h. \
    filesrc location=clip.srt ! subparse ! h. \
    hlsmultivariantsink name=h multivariant-playlist-location=out/clip.m3u8 target-duration=4 \
    sink0-audio-group=aud sink0-subtitles-group=subs \
    sink1-rendition=audio sink1-group-id=aud sink1-name=English sink1-default=true \
    sink2-rendition=subtitles sink2-group-id=subs sink2-name=English";

#[test]
fn the_readme_launch_line_builds_one_terminal_fan_in() {
    let graph = parse_launch(&default_registry(), README_LAUNCH_LINE)
        .unwrap()
        .finish()
        .unwrap();
    let fan_ins: Vec<NodeKind> = graph
        .topo()
        .iter()
        .map(|&node| graph.kind(node))
        .filter(|kind| matches!(kind, NodeKind::FaninSink(_)))
        .collect();
    assert_eq!(fan_ins, [NodeKind::FaninSink(3)]);
}
