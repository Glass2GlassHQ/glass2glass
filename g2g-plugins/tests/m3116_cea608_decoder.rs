// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::cea::{Cea608, Cea608Channel};
use g2g_plugins::subparse::Cue;

const YELLOW: [u8; 4] = [255, 255, 0, 255];

// the byte pairs of an .scc line
fn pairs(scc: &str) -> impl Iterator<Item = (u8, u8)> + '_ {
    scc.split_whitespace().map(|pair| {
        let [b0, b1] = u16::from_str_radix(pair, 16).unwrap().to_be_bytes();
        (b0, b1)
    })
}

fn decode(channel: Cea608Channel, lines: &[(u64, &str)]) -> Vec<Cue> {
    let mut decoder = Cea608::for_channel(channel);
    for (seconds, scc) in lines {
        for (b0, b1) in pairs(scc) {
            decoder.push_pair(b0, b1, *seconds);
        }
    }
    decoder.take_cues()
}

fn texts(cues: &[Cue]) -> Vec<(u64, u64, &str)> {
    cues.iter()
        .map(|cue| (cue.start_ns, cue.end_ns, cue.text.as_str()))
        .collect()
}

// the text of each coloured run of a cue
fn colored(cue: &Cue) -> Vec<(&str, [u8; 4])> {
    let whole = cue.settings.color.map(|color| (cue.text.as_str(), color));
    let runs = cue.settings.spans.iter();
    let runs = runs.filter_map(|span| Some((&cue.text[span.start..span.end], span.color?)));
    whole.into_iter().chain(runs).collect()
}

#[test]
fn field_2_control_codes_have_their_own_first_byte() {
    let cc3 = [
        (1, "1520 1520 9470 9470 c845 4c4c 4f80 152f 152f"),
        (4, "152c 152c"),
    ];
    let cc4 = [
        (1, "9d20 9d20 1c70 1c70 c845 4c4c 4f80 9d2f 9d2f"),
        (4, "9d2c 9d2c"),
    ];
    assert_eq!(texts(&decode(Cea608Channel::Cc3, &cc3)), [(1, 4, "HELLO")]);
    assert_eq!(texts(&decode(Cea608Channel::Cc4, &cc4)), [(1, 4, "HELLO")]);
}

#[test]
fn a_roll_up_caption_above_the_last_row_keeps_its_lines() {
    let cues = decode(
        Cea608Channel::Cc1,
        &[
            (1, "9426 9426 94ad 94ad 1370 1370 4c49 ce45 204f ce45"),
            (3, "9426 9426 94ad 94ad 1370 1370 4c49 ce45 2054 574f"),
            (5, "9426 9426 94ad 94ad 1370 1370 4c49 ce45 2054 c852 4545"),
            (8, "942c 942c"),
        ],
    );
    assert_eq!(
        texts(&cues),
        [
            (1, 3, "LINE ONE"),
            (3, 5, "LINE ONE\nLINE TWO"),
            (5, 8, "LINE ONE\nLINE TWO\nLINE THREE"),
        ]
    );
    // rows 13, 12 and 11 of 15
    let lines: Vec<Option<u8>> = cues.iter().map(|cue| cue.settings.line).collect();
    assert_eq!(lines, [Some(85), Some(78), Some(71)]);
}

#[test]
fn a_new_base_row_moves_the_roll_up_window() {
    // two rows with row 15 as the base, then a preamble for row 13
    let cues = decode(
        Cea608Channel::Cc1,
        &[
            (1, "9425 9425 9470 9470 4fce 4580"),
            (3, "94ad 94ad 5457 4f80"),
            (5, "1370 1370"),
            (7, "942c 942c"),
        ],
    );
    assert_eq!(
        texts(&cues),
        [(1, 3, "ONE"), (3, 5, "ONE\nTWO"), (5, 7, "ONE\nTWO")]
    );
    assert_eq!(cues[1].settings.line, Some(92));
    assert_eq!(cues[2].settings.line, Some(78));
}

#[test]
fn a_roll_up_window_at_the_top_fits_all_its_rows() {
    // three rows, a preamble for row 1
    let cues = decode(
        Cea608Channel::Cc1,
        &[
            (1, "9426 9426 91d0 91d0 4fce 4580"),
            (3, "94ad 94ad 5457 4f80"),
            (5, "942c 942c"),
        ],
    );
    assert_eq!(texts(&cues), [(1, 3, "ONE"), (3, 5, "ONE\nTWO")]);
}

#[test]
fn a_caption_being_loaded_leaves_the_colour_of_the_one_on_screen() {
    let cues = decode(
        Cea608Channel::Cc1,
        &[
            (1, "9420 9420 9470 9470 57c8 4954 4580 942f 942f"),
            (3, "9420 9420 944a 944a d945 4c4c 4f57"),
            (5, "942f 942f"),
            (7, "942c 942c"),
        ],
    );
    assert_eq!(texts(&cues), [(1, 5, "WHITE"), (5, 7, "YELLOW")]);
    assert_eq!(colored(&cues[0]), []);
    assert_eq!(colored(&cues[1]), [("YELLOW", YELLOW)]);
}

#[test]
fn an_indent_preamble_is_white_and_the_row_above_keeps_its_colour() {
    let cues = decode(
        Cea608Channel::Cc1,
        &[
            (
                1,
                "9420 9420 944a 944a d945 4c4c 4f57 94f2 94f2 57c8 4954 4580 942f 942f",
            ),
            (4, "942c 942c"),
        ],
    );
    assert_eq!(texts(&cues), [(1, 4, "YELLOW\nWHITE")]);
    assert_eq!(colored(&cues[0]), [("YELLOW", YELLOW)]);
}

#[test]
fn an_italics_code_keeps_the_colour() {
    let cues = decode(
        Cea608Channel::Cc1,
        &[
            (1, "9420 9420 944a 944a 91ae 91ae 4142 942f 942f"),
            (4, "942c 942c"),
        ],
    );
    assert_eq!(colored(&cues[0]), [("AB", YELLOW)]);
}

#[test]
fn extended_data_on_field_2_is_no_caption_text() {
    // the packet 01 03 "Star" 0f 1d between the two halves of the caption
    let cues = decode(
        Cea608Channel::Cc3,
        &[
            (
                1,
                "1520 1520 9470 9470 c845 0183 d3f4 61f2 8f9d 1520 1520 4c4c 4f80 152f 152f",
            ),
            (4, "152c 152c"),
        ],
    );
    assert_eq!(texts(&cues), [(1, 4, "HELLO")]);
}

#[cfg(feature = "metadata")]
#[tokio::test]
async fn cea708overlay_draws_the_caption_on_screen_in_its_own_colour() {
    use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
    use g2g_core::meta::CaptionMeta;
    use g2g_core::{
        AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, Rate, RawVideoFormat,
    };
    use g2g_plugins::cea::CcTriple;
    use g2g_plugins::cea708overlay::Cea708Overlay;

    const WIDTH: usize = 320;
    const HEIGHT: usize = 240;

    let mut overlay = Cea708Overlay::new();
    overlay
        .configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(WIDTH as u32),
            height: Dim::Fixed(HEIGHT as u32),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Progressive,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        })
        .unwrap();
    let mut sink = collect_sink::CollectSink::default();
    let captions = [
        "9420 9420 9470 9470 57c8 4954 4580 942f 942f",
        "9420 9420 944a 944a d945 4c4c 4f57",
    ];
    for (index, scc) in captions.into_iter().enumerate() {
        let timing = FrameTiming {
            pts_ns: index as u64 * 40_000_000,
            ..FrameTiming::default()
        };
        let mut frame = Frame::from_system_bytes(vec![0; WIDTH * HEIGHT * 4], timing, 0);
        let mut meta = CaptionMeta::new();
        for (b0, b1) in pairs(scc) {
            meta.push(CcTriple { cc_type: 0, b0, b1 }.into());
        }
        frame.meta.attach(meta);
        overlay
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
    }
    let has_white_pixel = |packet: &PipelinePacket| {
        let PipelinePacket::DataFrame(frame) = packet else {
            panic!("{packet:?}");
        };
        let rgba = frame.domain.as_system_slice().unwrap();
        rgba.chunks(4)
            .any(|pixel| pixel[..3].iter().all(|channel| *channel > 200))
    };
    assert!(sink.packets.iter().all(has_white_pixel));
}

#[cfg(feature = "metadata")]
#[path = "common/collect_sink.rs"]
mod collect_sink;
