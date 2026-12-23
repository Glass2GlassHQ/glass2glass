// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::subparse::{
    parse_ttml, Cue, CueFontSize, StrokeWidth, TextStroke, LINE_PADDING_WHOLE_FRAME,
};
use g2g_plugins::textoverlay::TextOverlay;

const MILLISECOND: u64 = 1_000_000;
const RED: [u8; 4] = [255, 0, 0, 255];
const LIME: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

fn timed_text(cues: &[Cue]) -> Vec<(u64, u64, &str)> {
    cues.iter()
        .map(|cue| {
            (
                cue.start_ns / MILLISECOND,
                cue.end_ns / MILLISECOND,
                &*cue.text,
            )
        })
        .collect()
}

fn only_cue(document: &str) -> Cue {
    let mut cues = parse_ttml(document);
    assert_eq!(cues.len(), 1, "{document}");
    cues.remove(0)
}

#[test]
fn the_children_of_a_sequence_follow_each_other() {
    let document = r#"<tt><body>
        <div begin="10s" timeContainer="seq">
          <p begin="1s" dur="2s">first</p>
          <p end="3s">second</p>
          <p dur="1s"/>
          <p begin="1s" end="2s">third</p>
          <div><p begin="0s" end="2s">both a</p><p begin="1s" end="4s">both b</p></div>
          <p dur="1s">last</p>
        </div></body></tt>"#;
    assert_eq!(
        timed_text(&parse_ttml(document)),
        [
            (11_000, 13_000, "first"),
            (13_000, 16_000, "second"),
            (18_000, 19_000, "third"),
            (19_000, 21_000, "both a"),
            (20_000, 23_000, "both b"),
            (23_000, 24_000, "last"),
        ]
    );
}

#[test]
fn a_sequence_of_spans_shows_one_at_a_time() {
    let document = r#"<div begin="40s" end="60s"><p timeContainer="seq"><span dur="1s">one</span>
        <span dur="2s">two</span>loose<span begin="1s" dur="1s">three</span></p></div>"#;
    assert_eq!(
        timed_text(&parse_ttml(document)),
        [
            (40_000, 41_000, "one"),
            (41_000, 43_000, "two"),
            (44_000, 45_000, "three"),
        ]
    );
}

#[test]
fn nothing_follows_an_element_without_an_end() {
    let document = r#"<div begin="1s" end="9s" timeContainer="seq">
        <p>until the end</p><p dur="1s">never</p></div>
        <div begin="20s" timeContainer="seq">
        <p timeContainer="seq"><span dur="1s">inner</span></p><p dur="1s">after</p></div>"#;
    assert_eq!(
        timed_text(&parse_ttml(document)),
        [
            (1_000, 9_000, "until the end"),
            (20_000, 21_000, "inner"),
            (21_000, 22_000, "after"),
        ]
    );
}

#[test]
fn a_set_element_changes_the_style_while_it_is_active() {
    let document = r##"<tt><head><layout><region xml:id="r">
          <set begin="4s" tts:fontWeight="bold"/></region></layout></head>
        <body region="r" tts:color="lime"><div>
        <p begin="0s" end="6s"><set begin="1s" end="2s" tts:color="red"/>
          <set begin="5s" tts:visibility="hidden"/>base <span tts:color="blue">blue</span></p>
        </div></body></tt>"##;
    let cues = parse_ttml(document);
    let shown: Vec<_> = cues
        .iter()
        .map(|cue| {
            let settings = &cue.settings;
            (
                cue.start_ns / MILLISECOND,
                cue.end_ns / MILLISECOND,
                settings.color,
                settings.font_weight,
            )
        })
        .collect();
    assert_eq!(
        shown,
        [
            (0, 1_000, Some(LIME), None),
            (1_000, 2_000, Some(RED), None),
            (2_000, 4_000, Some(LIME), None),
            (4_000, 5_000, Some(LIME), Some(700)),
        ]
    );
    for cue in &cues {
        assert_eq!(cue.text, "base blue");
        let blue = cue.settings.color_at(cue.text.find("blue").unwrap());
        assert_eq!(blue, Some(BLUE));
    }
}

#[test]
fn a_set_font_size_is_relative_to_the_parent() {
    let document = r#"<div tts:fontSize="2c"><p begin="0s" end="2s" tts:fontSize="50%">
        <set begin="1s" tts:fontSize="150%"/>text</p></div>"#;
    let sizes: Vec<_> = parse_ttml(document)
        .iter()
        .map(|cue| cue.settings.font_size)
        .collect();
    // a cell is a fifteenth of the frame, and the renderer draws a twentieth
    assert_eq!(
        sizes,
        [
            Some(CueFontSize::Percent(133)),
            Some(CueFontSize::Percent(400))
        ]
    );
}

#[test]
fn an_outline_has_a_colour_and_a_width() {
    let outline = |attributes: &str| {
        only_cue(&format!(
            r#"<p begin="0s" end="1s" tts:color="lime" {attributes}>text</p>"#
        ))
        .settings
        .stroke
    };
    let stroke = |width, color| Some(TextStroke { width, color });
    assert_eq!(outline(""), None);
    assert_eq!(
        outline(r#"tts:textOutline="red 10% 5%""#),
        stroke(StrokeWidth::FontPercent(10), RED)
    );
    assert_eq!(
        outline(r#"tts:textOutline="2px""#),
        stroke(StrokeWidth::Pixels(2), LIME)
    );
    // a tenth of a cell, around text a cell high
    assert_eq!(
        outline(r#"tts:fontSize="1c" tts:textOutline="blue 0.1c""#),
        stroke(StrokeWidth::FontPercent(10), BLUE)
    );
    assert_eq!(
        outline(r#"tts:textOutline="none""#).map(|stroke| stroke.width.resolve(40.0)),
        Some(0)
    );
    assert_eq!(StrokeWidth::FontPercent(10).resolve(40.0), 4);
    assert_eq!(StrokeWidth::FontPercent(1).resolve(40.0), 1);
}

#[test]
fn padding_moves_the_text_into_its_region() {
    let placed = |attributes: &str| {
        let settings = only_cue(&format!(
            r#"<tt ttp:cellResolution="40 20"><head><layout><region xml:id="r"
              tts:origin="10% 20%" tts:extent="80% 50%" {attributes}/></layout></head>
            <body region="r"><p begin="0s" end="1s">text</p></body></tt>"#
        ))
        .settings;
        (settings.position, settings.line)
    };
    let at = |position, line| (Some(position), Some(line));
    assert_eq!(placed(""), at(10, 20));
    assert_eq!(placed(r#"tts:padding="10%""#), at(18, 25));
    assert_eq!(placed(r#"tts:padding="10% 5%""#), at(14, 25));
    assert_eq!(placed(r#"tts:padding="0% 0% 0% 20%""#), at(26, 20));
    assert_eq!(placed(r#"tts:padding="1c 2c""#), at(15, 25));
    let after = r#"tts:displayAlign="after" tts:padding="0% 0% 20%""#;
    let unpadded = placed(r#"tts:displayAlign="after""#).1.unwrap();
    assert_eq!(placed(after).1, Some(unpadded - 10));
}

// the first and last column with a background pixel of the drawn cue
fn background_columns(line_padding: &str) -> (usize, usize) {
    const WIDTH: usize = 640;
    const HEIGHT: usize = 360;
    let document = format!(
        r#"<tt><head><layout><region xml:id="r" tts:origin="25% 20%" tts:extent="50% 50%"/>
        </layout></head><body region="r"><p begin="0s" end="1s" {line_padding}>
        <span tts:backgroundColor="blue">text</span></p></body></tt>"#
    );
    let mut canvas = vec![0; WIDTH * HEIGHT * 4];
    TextOverlay::from_ttml(&document).render_onto(&mut canvas, (WIDTH as u32, HEIGHT as u32), 0);
    let columns = canvas
        .chunks(4)
        .enumerate()
        .filter(|(_, pixel)| **pixel == BLUE)
        .map(|(index, _)| index % WIDTH);
    columns.fold((WIDTH, 0), |(first, last), x| (first.min(x), last.max(x)))
}

#[test]
fn line_padding_widens_the_background_of_a_line() {
    let cue = only_cue(r#"<p begin="0s" end="1s" ebutts:linePadding="0.5c">text</p>"#);
    // half of one of 32 cells
    assert_eq!(
        cue.settings.line_padding,
        (LINE_PADDING_WHOLE_FRAME as f32 / 64.0).round() as u16
    );
    let (left, right) = background_columns("");
    let (padded_left, padded_right) = background_columns(r#"ebutts:linePadding="0.5c""#);
    assert_eq!((left, padded_left), (160, 160));
    // ten pixels before the text and ten after it
    assert_eq!(padded_right - right, 20);
}

#[test]
fn hostile_animations_stay_bounded() {
    let sets = r#"<set begin="1ms" tts:color="red"/>"#.repeat(10_000);
    let breaks = "<br/>x".repeat(10_000);
    let document = format!(r#"<p begin="0s" end="9s">{sets}{breaks}</p>"#);
    assert_eq!(parse_ttml(&document).len(), 2);

    let sequence = r#"<p dur="1000000h">x</p>"#.repeat(10_000);
    let document = format!(r#"<div timeContainer="seq">{sequence}</div>"#);
    for cue in parse_ttml(&document) {
        assert!(cue.start_ns < cue.end_ns);
    }
}
