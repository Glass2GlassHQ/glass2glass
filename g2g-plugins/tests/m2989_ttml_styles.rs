// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, TextFormat};
use g2g_plugins::subparse::{
    parse_ttml, Cue, CueFontSize, CueSettings, SpanStyle, SubParse, TextAlign,
};

const YELLOW: [u8; 4] = [255, 255, 0, 255];
const CYAN: [u8; 4] = [0, 255, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];
const MILLISECOND: u64 = 1_000_000;

fn span_of<'a>(cue: &'a Cue, text: &str) -> &'a SpanStyle {
    let start = cue.text.find(text).expect(text);
    let spans = &cue.settings.spans;
    spans
        .iter()
        .find(|span| (span.start, span.end) == (start, start + text.len()))
        .unwrap_or_else(|| panic!("a span over {text:?} in {spans:?}"))
}

fn timed_text(cues: &[Cue]) -> Vec<(u64, u64, &str)> {
    cues.iter()
        .map(|cue| {
            let milliseconds = |ns: u64| ns / MILLISECOND;
            (
                milliseconds(cue.start_ns),
                milliseconds(cue.end_ns),
                &*cue.text,
            )
        })
        .collect()
}

#[test]
fn referenced_styles_and_regions_reach_the_cues() {
    let cues = parse_ttml(include_str!("fixtures/ebu_tt_d.ttml"));
    assert_eq!(
        timed_text(&cues),
        [
            (200, 1000, "First speaker\nSecond speaker"),
            (600, 1600, "AT THE TOP")
        ]
    );

    let dialogue = &cues[0];
    let span = span_of(dialogue, "First speaker");
    assert_eq!((span.color, span.background), (Some(YELLOW), Some(BLACK)));
    assert_eq!(span.font_size, None);
    let span = span_of(dialogue, "Second speaker");
    assert_eq!((span.color, span.background), (Some(CYAN), Some(BLACK)));
    let settings = &dialogue.settings;
    assert_eq!(settings.align, TextAlign::Center);
    assert_eq!(settings.position, Some(50));
    // 200% of a cell, a thirtieth of the frame, where the renderer draws a twentieth
    assert_eq!(settings.font_size, Some(CueFontSize::Percent(133)));
    // two lines that end at 90% of the frame
    assert_eq!(settings.line, Some(73));
    assert_eq!(settings.font_family.as_deref(), Some("monospace"));

    let top = &cues[1].settings;
    assert_eq!(
        (top.position, top.line, top.align),
        (Some(10), Some(10), TextAlign::Start)
    );
}

// one SRT file converted by each tool
#[test]
fn documents_ffmpeg_and_gpac_wrote_are_read() {
    let expected = [(1000, 2500, "Slanted and red"), (4000, 5000, "Two\nlines")];

    let ffmpeg = parse_ttml(include_str!("fixtures/ttml_ffmpeg.ttml"));
    assert_eq!(timed_text(&ffmpeg), expected);
    // ffmpeg names the region on the span, 3% to 100% across with 97% as its lower edge
    assert_eq!(
        ffmpeg[0].settings,
        CueSettings {
            position: Some(51),
            line: Some(90),
            align: TextAlign::Center,
            // 16 cells of 288 where the renderer draws a twentieth of the frame
            font_size: Some(CueFontSize::Percent(111)),
            font_family: Some("Arial".into()),
            ..CueSettings::default()
        }
    );

    let gpac = parse_ttml(include_str!("fixtures/ttml_gpac.ttml"));
    assert_eq!(timed_text(&gpac), expected);
    assert_eq!(span_of(&gpac[0], "Slanted").italic, Some(true));
    assert_eq!(gpac[0].settings.spans.len(), 1);
    assert_eq!(gpac[0].settings.font_size, Some(CueFontSize::Pixels(18)));
}

#[test]
fn frames_ticks_durations_and_nested_times_are_read() {
    let document = r#"<tt ttp:frameRate="24" ttp:frameRateMultiplier="1000 1001" ttp:tickRate="10000000">
        <body begin="10s"><div begin="1s">
          <p begin="00:00:01:12" dur="1s">frames</p>
          <p begin="25000000t" end="30000000t">ticks</p>
          <p begin="3s" dur="24f">a second of frames</p>
          <p begin="4s">no end</p>
        </div>
        <div begin="20s" end="25s"><p begin="1s">to the end of its div</p></div>
        </body></tt>"#;
    assert_eq!(
        timed_text(&parse_ttml(document)),
        [
            (12_500, 13_500, "frames"),
            (13_500, 14_000, "ticks"),
            (14_000, 15_001, "a second of frames"),
            (31_000, 35_000, "to the end of its div"),
        ]
    );
}

#[test]
fn timed_spans_build_a_paragraph_up() {
    let document = r#"<p begin="1s" end="4s"><span>one</span>
        <span begin="1s">two</span> <span begin="2s" end="2.5s">three</span></p>"#;
    assert_eq!(
        timed_text(&parse_ttml(document)),
        [
            (1000, 2000, "one"),
            (2000, 3000, "one two"),
            (3000, 3500, "one two three"),
            (3500, 4000, "one two"),
        ]
    );
}

#[test]
fn a_style_inherits_scales_and_yields_to_inline_attributes() {
    let document = r##"<tt ttp:cellResolution="40 20"><head><styling>
          <style xml:id="base" tts:color="red" tts:fontSize="1c"/>
          <style xml:id="big" style="base" tts:fontSize="2c"/>
        </styling><layout><region xml:id="r" tts:fontWeight="bold"/></layout></head>
        <body style="big" region="r"><div tts:fontSize="50%">
          <p begin="0s" end="1s" tts:color="#ffff0080">scaled<span tts:fontSize="150%">up</span></p>
          <p begin="1s" end="2s" tts:visibility="hidden">hidden</p>
        </div></body></tt>"##;
    let cues = parse_ttml(document);
    assert_eq!(timed_text(&cues), [(0, 1000, "scaledup")]);
    let span = span_of(&cues[0], "up").clone();
    assert_eq!(span.font_size, Some(CueFontSize::Percent(150)));
    assert_eq!(
        cues[0].settings,
        CueSettings {
            spans: Vec::from([span]),
            color: Some([255, 255, 0, 0x80]),
            font_size: Some(CueFontSize::Percent(100)),
            font_weight: Some(700),
            ..CueSettings::default()
        }
    );
}

#[test]
fn hostile_documents_stay_bounded() {
    // comments, CDATA and `>` in an attribute are not markup
    let tricky = r#"<!-- <p begin="0s" end="9s">no</p> --><p begin="0s" end="1s" ttm:role="a>b"><![CDATA[1 < 2 &amp;]]></p>"#;
    assert_eq!(timed_text(&parse_ttml(tricky)), [(0, 1000, "1 < 2 &amp;")]);

    // entities a document type declares are never expanded
    let bomb = r#"<!DOCTYPE tt [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><tt><p begin="0s" end="1s">&b;</p></tt>"#;
    assert!(parse_ttml(bomb)
        .iter()
        .all(|cue| !cue.text.contains("aaaa")));

    let deep = "<div begin=\"1s\">".repeat(200_000) + "<p end=\"1s\">x</p>";
    assert!(parse_ttml(&deep).len() <= 1);

    // each timed span would split the paragraph again
    let spans: String = (0..5_000)
        .map(|n| format!("<span begin=\"{n}ms\">word </span>"))
        .collect();
    let split = format!("<p begin=\"0s\" end=\"9s\">{spans}</p>");
    assert!(parse_ttml(&split).len() < 100);

    for end in 0..tricky.len() {
        if let Some(cut) = tricky.get(..end) {
            parse_ttml(cut);
        }
    }
}

// feeds each document as an MP4 sample of that window and gives the cues sent before the end of the stream
async fn sent_before_eos(samples: &[(u64, u64, &str)]) -> Vec<(u64, u64, String)> {
    let mut parser = SubParse::new();
    parser
        .configure_pipeline(&Caps::Text {
            format: TextFormat::Ttml,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    for (start, end, document) in samples {
        let timing = FrameTiming {
            pts_ns: start * MILLISECOND,
            duration_ns: (end - start) * MILLISECOND,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(document.as_bytes().to_vec(), timing, 0);
        parser
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
    }
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let text = String::from_utf8(frame.domain.as_system_slice()?.to_vec()).unwrap();
                let start = frame.timing.pts_ns / MILLISECOND;
                Some((start, start + frame.timing.duration_ns / MILLISECOND, text))
            }
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn each_sample_of_an_mp4_track_becomes_cues_as_it_arrives() {
    let lasting = "<tt><body><p begin=\"1s\" end=\"3s\">over the boundary</p></body></tt>";
    let untimed = "<tt><body><p>as long as its sample</p></body></tt>\n";
    let sent = sent_before_eos(&[
        (0, 2000, lasting),
        (2000, 4000, lasting),
        (4000, 6000, "<tt xml:lang=\"en\"/>"),
        (6000, 8000, untimed),
    ])
    .await;
    assert_eq!(
        sent,
        [
            (1000, 3000, String::from("over the boundary")),
            (6000, 8000, String::from("as long as its sample")),
        ]
    );
}

#[tokio::test]
async fn a_closing_tag_split_between_two_buffers_ends_the_document() {
    let sent = sent_before_eos(&[
        (0, 0, "<tt:tt><tt:p begin=\"0s\" end=\"1s\">x</tt:p><"),
        (0, 0, "/tt"),
        (0, 0, ":tt >"),
    ])
    .await;
    assert_eq!(sent, [(0, 1000, String::from("x"))]);
}

#[test]
fn a_span_ends_with_the_text_a_line_break_trims() {
    let cues = parse_ttml(
        "<tt><body><div><p begin=\"0s\" end=\"1s\" xml:space=\"preserve\">\
         <span tts:color=\"yellow\">one   </span><br/>éé</p></div></body></tt>",
    );
    assert_eq!(cues[0].text, "one\néé");
    assert_eq!(span_of(&cues[0], "one").color, Some(YELLOW));
}
