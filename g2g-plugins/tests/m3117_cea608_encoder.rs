// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::cea::{Cc608Enc, Cea608};
use g2g_plugins::subparse::{Cue, CueSettings, TextAlign};

const COLUMNS: u8 = 32;

fn cue(text: &str, line: Option<u8>, position: Option<u8>) -> Cue {
    Cue {
        start_ns: 0,
        end_ns: 1,
        text: text.into(),
        settings: CueSettings {
            line,
            position,
            align: TextAlign::Start,
            ..CueSettings::default()
        },
    }
}

fn shown(cue: &Cue) -> Cue {
    let mut encoder = Cc608Enc::new();
    encoder.push_cue(cue);
    let mut decoder = Cea608::new();
    while encoder.pending() {
        let (b0, b1) = encoder.next_pair();
        decoder.push_pair(b0, b1, 0);
    }
    decoder.flush(1);
    let [shown] = decoder.take_cues().try_into().unwrap();
    shown
}

#[test]
fn a_two_line_cue_at_the_bottom_has_both_lines() {
    let text = "HELLO THERE MY FRIEND\nBYE";
    let bottom = shown(&cue(text, None, None));
    assert_eq!(bottom.text, text);
    // rows 14 and 15 of 15
    assert_eq!(bottom.settings.line, Some(92));
    assert_eq!(shown(&cue(text, Some(100), None)).text, text);
}

#[test]
fn a_line_too_long_for_a_row_continues_on_the_next() {
    let long = "the quick brown fox jumps over the lazy dog";
    assert_eq!(
        shown(&cue(long, None, None)).text,
        "the quick brown fox jumps over\nthe lazy dog"
    );
    let one_word = "0123456789012345678901234567890123456789";
    assert_eq!(
        shown(&cue(one_word, None, None)).text,
        "01234567890123456789012345678901\n23456789"
    );
}

#[test]
fn an_indented_line_stays_inside_the_row() {
    let text = "twenty four characters!!";
    let moved = shown(&cue(text, None, Some(50)));
    assert_eq!(moved.text, text);
    assert_eq!(moved.settings.position, Some(25));
}

#[test]
fn a_decoded_caption_is_encoded_in_the_same_place() {
    for row in 0..15u8 {
        for indent in (0..COLUMNS).step_by(4) {
            let line = u32::from(row) * 100 / 14;
            let position = u32::from(indent) * 100 / u32::from(COLUMNS);
            let placed = cue("HI", Some(line as u8), Some(position as u8));
            assert_eq!(shown(&placed).settings, placed.settings);
        }
    }
}
