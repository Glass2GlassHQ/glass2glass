// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_plugins::subparse::{parse_ttml, CueSettings, TextAlign};

fn settings(document: &str) -> CueSettings {
    let mut cues = parse_ttml(document);
    assert_eq!(cues.len(), 1, "{document}");
    cues.remove(0).settings
}

fn in_region(region_attributes: &str, paragraph_attributes: &str) -> CueSettings {
    settings(&format!(
        r#"<tt><head><layout><region xml:id="r" {region_attributes}/></layout></head>
        <body><div><p region="r" begin="0s" end="1s" {paragraph_attributes}>HI</p></div></body></tt>"#
    ))
}

#[test]
fn text_without_an_alignment_starts_at_the_edge_of_its_region() {
    let placed = r#"tts:origin="10% 20%" tts:extent="80% 20%""#;
    let start = in_region(placed, "");
    assert_eq!((start.align, start.position), (TextAlign::Start, Some(10)));

    let centred = in_region(placed, r#"tts:textAlign="center""#);
    assert_eq!(
        (centred.align, centred.position),
        (TextAlign::Center, Some(50))
    );
}

#[test]
fn a_paragraph_without_a_placed_region_is_centred() {
    let unplaced = in_region("", "");
    assert_eq!(
        (unplaced.align, unplaced.position),
        (TextAlign::Center, None)
    );
}

#[test]
fn every_ttml_colour_name_is_known() {
    let named: [(&str, [u8; 4]); 19] = [
        ("transparent", [0, 0, 0, 0]),
        ("black", [0, 0, 0, 255]),
        ("silver", [192, 192, 192, 255]),
        ("gray", [128, 128, 128, 255]),
        ("white", [255, 255, 255, 255]),
        ("maroon", [128, 0, 0, 255]),
        ("red", [255, 0, 0, 255]),
        ("purple", [128, 0, 128, 255]),
        ("fuchsia", [255, 0, 255, 255]),
        ("magenta", [255, 0, 255, 255]),
        ("green", [0, 128, 0, 255]),
        ("lime", [0, 255, 0, 255]),
        ("olive", [128, 128, 0, 255]),
        ("yellow", [255, 255, 0, 255]),
        ("navy", [0, 0, 128, 255]),
        ("blue", [0, 0, 255, 255]),
        ("teal", [0, 128, 128, 255]),
        ("aqua", [0, 255, 255, 255]),
        ("cyan", [0, 255, 255, 255]),
    ];
    for (name, rgba) in named {
        let document = format!(r#"<p begin="0s" end="1s" tts:color="{name}">HI</p>"#);
        assert_eq!(settings(&document).color, Some(rgba), "{name}");
    }
}
