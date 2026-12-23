// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::cea::{Cc708Enc, Cea708};
use g2g_plugins::subparse::parse_srt;

const DEFINE_WINDOW_0: u8 = 0x98;
const CARRIAGE_RETURN: u8 = 0x0D;
const HIDE_WINDOWS: u8 = 0x8A;
const DISPLAY_WINDOWS: u8 = 0x89;
const WINDOW_0: u8 = 0x01;

fn window(visible: bool, rows: u8, columns: u8) -> Vec<u8> {
    let visible = if visible { 0x20 } else { 0 };
    // anchored at 90 percent of the height and 10 of the width
    let parameters = [visible, 0x80 | 90, 10, rows - 1, columns - 1, 0x09];
    [&[DEFINE_WINDOW_0][..], &parameters].concat()
}

// `commands` as one DTVCC packet with a block for service 1
fn push(decoder: &mut Cea708, pts_ns: u64, commands: &[&[u8]]) {
    let commands = commands.concat();
    let mut data = vec![1 << 5 | commands.len() as u8];
    data.extend(commands);
    if data.len().is_multiple_of(2) {
        data.push(0);
    }
    let mut packet = vec![data.len().div_ceil(2) as u8];
    packet.extend(data);
    for (index, pair) in packet.chunks(2).enumerate() {
        let cc_type = if index == 0 { 3 } else { 2 };
        decoder.push_triple(cc_type, pair[0], pair[1], pts_ns);
    }
}

fn texts(decoder: &mut Cea708, end_ns: u64) -> Vec<String> {
    decoder.flush(end_ns);
    let cues = decoder.take_cues();
    cues.into_iter().map(|cue| cue.text).collect()
}

#[test]
fn a_repeated_definition_leaves_the_window_as_it_is() {
    let mut decoder = Cea708::new();
    let definition = window(true, 2, 32);
    push(&mut decoder, 0, &[&definition, b"ONE"]);
    push(&mut decoder, 1, &[&definition, &[CARRIAGE_RETURN], b"TWO"]);
    push(&mut decoder, 2, &[&definition, &[CARRIAGE_RETURN], b"SIX"]);
    assert_eq!(texts(&mut decoder, 3), ["ONE", "ONE\nTWO", "TWO\nSIX"]);
}

#[test]
fn a_repeated_definition_does_not_hide_a_displayed_window() {
    let mut decoder = Cea708::new();
    let hidden = window(false, 1, 32);
    push(
        &mut decoder,
        0,
        &[&hidden, b"HELLO", &[DISPLAY_WINDOWS, WINDOW_0]],
    );
    push(&mut decoder, 1, &[&hidden]);
    push(&mut decoder, 5, &[&[HIDE_WINDOWS, WINDOW_0]]);
    let cues = decoder.take_cues();
    assert_eq!(cues.len(), 1);
    assert_eq!((cues[0].start_ns, cues[0].end_ns), (0, 5));
}

#[test]
fn a_changed_definition_keeps_the_newest_rows_and_the_pen() {
    let mut decoder = Cea708::new();
    push(&mut decoder, 0, &[&window(true, 3, 32), b"ONE\rTWO\rSIX"]);
    push(&mut decoder, 1, &[&window(true, 2, 32), b"TY"]);
    push(&mut decoder, 2, &[&window(true, 4, 32), b"\rTEN"]);
    assert_eq!(
        texts(&mut decoder, 3),
        ["ONE\nTWO\nSIX", "TWO\nSIXTY", "TWO\nSIXTY\nTEN"]
    );
}

#[test]
fn a_cue_written_by_the_encoder_replaces_the_one_before_it() {
    let mut encoder = Cc708Enc::new();
    let mut decoder = Cea708::new();
    let cues = parse_srt(
        "1\n00:00:01,000 --> 00:00:02,000\nLONG\n\n2\n00:00:02,000 --> 00:00:03,000\nNEW \n",
    );
    let mut pts_ns = 0;
    for cue in &cues {
        encoder.push_cue(cue);
        while encoder.pending() {
            let (cc_type, b0, b1) = encoder.next_triple();
            decoder.push_triple(cc_type, b0, b1, pts_ns);
            pts_ns += 1;
        }
    }
    assert_eq!(texts(&mut decoder, pts_ns + 1), ["LONG", "NEW"]);
}
