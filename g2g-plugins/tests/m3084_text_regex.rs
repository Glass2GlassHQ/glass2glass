// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "text-regex")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::caps_parse::GstStructure;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{block_on, parse_launch, run_graph};
use g2g_core::{AsyncElement, Caps, PipelineClock, PropError, PropValue, TextFormat};
use g2g_plugins::registry::default_registry;
use g2g_plugins::textregex::TextRegex;

const SECOND: u64 = 1_000_000_000;

fn regex(commands: &str, mode: &str) -> TextRegex {
    let mut element = TextRegex::new();
    for (name, value) in [("commands", commands), ("multi-buffer-mode", mode)] {
        element
            .set_property(name, PropValue::Str(value.into()))
            .unwrap_or_else(|error| panic!("{name}={value}: {error:?}"));
    }
    element
        .configure_pipeline(&Caps::Text {
            format: TextFormat::Utf8,
        })
        .unwrap();
    element
}

fn cue(text: &str, second: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: second * SECOND,
        duration_ns: SECOND,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(text.into(), timing, 0))
}

// the text of each cue sent and the second it starts at
fn sent(
    element: &mut TextRegex,
    packets: impl IntoIterator<Item = PipelinePacket>,
) -> Vec<(String, u64)> {
    let mut sink = CollectSink::default();
    for packet in packets {
        block_on(element.process(packet, &mut sink)).unwrap();
    }
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                assert_eq!(frame.timing.duration_ns, SECOND);
                let text = frame.domain.as_system_slice().unwrap().to_vec();
                Some((
                    String::from_utf8(text).unwrap(),
                    frame.timing.pts_ns / SECOND,
                ))
            }
            _ => None,
        })
        .collect()
}

fn replaced(commands: &str, text: &str) -> String {
    let mut cues = sent(&mut regex(commands, "disabled"), [cue(text, 0)]);
    assert_eq!(cues.len(), 1);
    cues.remove(0).0
}

fn cues(expected: &[(&str, u64)]) -> Vec<(String, u64)> {
    let owned = expected.iter();
    owned.map(|(text, at)| (String::from(*text), *at)).collect()
}

#[test]
fn commands_replace_what_they_match_in_order() {
    assert_eq!(
        replaced(
            "<[replace-all, pattern=crap, replacement=trap]>",
            "crap that mothertrapper"
        ),
        "trap that mothertrapper"
    );
    assert_eq!(
        replaced(
            r#"<[replace-all, pattern="(\\w+), (\\w+)", replacement="$2 $1"],
                (structure)[replace-all, pattern=(string)B, replacement=(string)"", case-insensitive=(boolean)true]>"#,
            "abc, bcd"
        ),
        "cd ac"
    );
    assert_eq!(replaced("<>", "as it was"), "as it was");
}

// the input and output of the test of gst's `regex`
#[test]
fn compress_joins_the_words_a_pattern_needs() {
    let commands = r#"<[replace-all, pattern="Saint Paul", replacement="St. Paul"],
        [replace-all, pattern="St. Paul, Minnesota", replacement="our city"]>"#;
    let mut element = regex(commands, "compress");
    let words = "Here in Saint Paul, Minnesota we love Saint".split(' ');
    let mut packets: Vec<_> = words.zip(0..).map(|(word, at)| cue(word, at)).collect();
    packets.push(PipelinePacket::Eos);
    assert_eq!(
        sent(&mut element, packets),
        cues(&[
            ("Here", 0),
            ("in", 1),
            ("our city we", 5),
            ("love", 6),
            ("Saint", 7)
        ])
    );
}

#[test]
fn a_match_over_the_space_between_cues_keeps_its_replacement() {
    let commands = r#"<[replace-all, pattern="c\\s", replacement=X]>"#;
    let mut element = regex(commands, "compress");
    assert_eq!(sent(&mut element, [cue("a b c", 0)]), cues(&[("a b X", 0)]));
}

#[test]
fn held_words_are_replaced_at_the_end_and_dropped_by_a_flush() {
    let commands = r#"<[replace-all, pattern="Saint Paul", replacement="our city"]>"#;
    let words = || [cue("Saint", 0), cue("Paul", 1)];
    let mut element = regex(commands, "compress");
    let end = [PipelinePacket::Eos];
    assert_eq!(
        sent(&mut element, words().into_iter().chain(end)),
        cues(&[("our city", 1)])
    );
    let end = [PipelinePacket::Flush, PipelinePacket::Eos];
    assert_eq!(sent(&mut element, words().into_iter().chain(end)), []);
}

#[test]
fn a_bad_command_is_refused() {
    let mut element = TextRegex::new();
    for commands in [
        "replace-all",
        "<[remove, pattern=a, replacement=b]>",
        "<[replace-all, pattern=a]>",
        "<[replace-all, pattern=\"(\", replacement=b]>",
        "<[replace-all, pattern=a, replacement=b, greedy=true]>",
        "<[replace-all, pattern=a, replacement=b, unicode=maybe]>",
    ] {
        assert_eq!(
            element.set_property("commands", PropValue::Str(commands.into())),
            Err(PropError::Value),
            "{commands}"
        );
    }
}

// forms `gst_structure_from_string` reads
#[test]
fn an_array_of_structures_is_read_as_gst_writes_it() {
    let structure = |name: &str, fields: &[(&str, &str)]| GstStructure {
        name: name.into(),
        fields: fields
            .iter()
            .map(|(name, value)| (String::from(*name), String::from(*value)))
            .collect(),
    };
    let quoted = r#"< (structure)"replace-all\,\ pattern\=\(string\)\"c\\\"d\"\;" >"#;
    assert_eq!(
        GstStructure::parse_array(quoted),
        Some(vec![structure("replace-all", &[("pattern", "c\"d")])])
    );
    assert_eq!(
        GstStructure::parse_array(r#"<[a, b="x, y]", c=\ z], [d]>"#),
        Some(vec![
            structure("a", &[("b", "x, y]"), ("c", " z")]),
            structure("d", &[])
        ])
    );
    for text in ["", "<[a]", "<[a, b]>", "<[]>", "<{a}>", "<[a, b=\"c]>"] {
        assert_eq!(GstStructure::parse_array(text), None, "{text}");
    }
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_edits_a_subtitle_file() {
    let directory = std::env::temp_dir();
    let input = directory.join(format!("g2g-m3084-{}.srt", std::process::id()));
    let output = input.with_extension("out.srt");
    std::fs::write(&input, "1\n00:00:01,000 --> 00:00:03,000\nroom 101\n").unwrap();
    let path = |path: &std::path::Path| path.display().to_string().replace('\\', "/");
    let line = format!(
        r#"subtitlesrc location={} ! subparse ! regex commands='<[replace-all, pattern="room \\d+", replacement="the room"]>' ! srtenc ! filesink location={}"#,
        path(&input),
        path(&output)
    );
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let written = std::fs::read_to_string(&output).unwrap();
    std::fs::remove_file(&input).ok();
    std::fs::remove_file(&output).ok();
    assert_eq!(written, "1\n00:00:01,000 --> 00:00:03,000\nthe room\n\n");
}
