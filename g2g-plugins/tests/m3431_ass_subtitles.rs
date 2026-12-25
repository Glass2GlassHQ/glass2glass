// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "text-shaping")]

use g2g_plugins::assrender::{AssTarget, AssTrack};
use g2g_plugins::subparse::parse_ssa;
use g2g_plugins::textshape::TextShaper;

const CANVAS: (u32, u32) = (320, 180);
const SCALE: u32 = 2;
const TARGET: AssTarget = target(SCALE);
const FONT_SIZE: u32 = 40;
const OUTLINE: u32 = 3;
const LINE_HEIGHT: u32 = FONT_SIZE * SCALE;
const NS_PER_MS: u64 = 1_000_000;
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];
// the script's colours are blue, green, red
const RED_TAG: &str = r"\c&H0000FF&";

const fn target(scale: u32) -> AssTarget {
    AssTarget {
        width: CANVAS.0 * scale,
        height: CANVAS.1 * scale,
        video_height: CANVAS.1 * scale,
    }
}

fn script(events: &[&str]) -> String {
    let mut script = format!(
        "[Script Info]\n\
         ScriptType: v4.00+\n\
         PlayResX: {}\n\
         PlayResY: {}\n\
         ScaledBorderAndShadow: yes\n\
         \n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, \
         BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, \
         BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,DejaVu Sans,{FONT_SIZE},&H00FFFFFF,&H000000FF,&H00FF0000,&H0000FF00,\
         0,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1\n\
         Style: Outlined,DejaVu Sans,{FONT_SIZE},&H00FFFFFF,&H000000FF,&H00FF0000,&H0000FF00,\
         0,0,0,0,100,100,0,0,1,{OUTLINE},0,5,0,0,0,1\n\
         Style: Box,DejaVu Sans,{FONT_SIZE},&H00FFFFFF,&H000000FF,&H00FF0000,&H0000FF00,\
         0,0,0,0,100,100,0,0,3,{OUTLINE},0,5,0,0,0,1\n\
         \n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        CANVAS.0, CANVAS.1
    );
    for event in events {
        let (style, text) = event.split_once('|').unwrap_or(("Default", event));
        script.push_str(&format!(
            "Dialogue: 0,0:00:00.00,0:00:02.00,{style},,0,0,0,,{text}\n"
        ));
    }
    script
}

fn has_font() -> bool {
    let has_font = TextShaper::new(&[]).default_face().is_some();
    if !has_font {
        eprintln!("no system font; skipping");
    }
    has_font
}

struct Picture {
    rgba: Vec<u8>,
    width: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Bounds {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

impl Bounds {
    fn width(self) -> u32 {
        self.right - self.left
    }

    fn height(self) -> u32 {
        self.bottom - self.top
    }

    fn is_near(self, other: Bounds, tolerance: u32) -> bool {
        [
            (self.left, other.left),
            (self.top, other.top),
            (self.right, other.right),
            (self.bottom, other.bottom),
        ]
        .iter()
        .all(|(a, b)| a.abs_diff(*b) <= tolerance)
    }
}

impl Picture {
    fn of(track: &mut AssTrack, target: AssTarget, at_ms: u64) -> Self {
        let mut rgba = vec![0; target.width as usize * target.height as usize * 4];
        track.render_onto(&mut rgba, target, at_ms * NS_PER_MS);
        Self {
            rgba,
            width: target.width,
        }
    }

    fn pixels(&self) -> impl Iterator<Item = (u32, u32, [u8; 4])> + '_ {
        let pixels = self.rgba.as_chunks::<4>().0.iter().zip(0..);
        pixels.map(|(pixel, at)| (at % self.width, at / self.width, *pixel))
    }

    fn bounds(&self, is_wanted: impl Fn([u8; 4]) -> bool) -> Option<Bounds> {
        self.pixels()
            .filter(|(_, _, pixel)| is_wanted(*pixel))
            .fold(None, |bounds: Option<Bounds>, (x, y, _)| {
                let bounds = bounds.unwrap_or(Bounds {
                    left: x,
                    top: y,
                    right: x + 1,
                    bottom: y + 1,
                });
                Some(Bounds {
                    left: bounds.left.min(x),
                    top: bounds.top.min(y),
                    right: bounds.right.max(x + 1),
                    bottom: bounds.bottom.max(y + 1),
                })
            })
    }

    fn ink(&self) -> Bounds {
        self.bounds(|pixel| pixel[3] != 0).expect("text is drawn")
    }

    fn is_empty(&self) -> bool {
        self.rgba.iter().all(|&byte| byte == 0)
    }

    fn strongest_alpha(&self) -> u8 {
        self.pixels().map(|(_, _, pixel)| pixel[3]).max().unwrap()
    }
}

fn drawn(events: &[&str]) -> Picture {
    Picture::of(&mut AssTrack::parse(&script(events)), TARGET, 1000)
}

#[test]
fn a_red_line_with_alignment_8_is_red_and_at_the_top() {
    if !has_font() {
        return;
    }
    let picture = drawn(&[&format!(r"{{\an8{RED_TAG}}}Hello")]);
    assert!(picture.pixels().any(|(_, _, pixel)| pixel == RED));
    assert!(picture
        .pixels()
        .all(|(_, _, [red, green, blue, alpha])| red == alpha && green == 0 && blue == 0));
    let ink = picture.ink();
    assert!(ink.bottom <= LINE_HEIGHT, "{ink:?}");
    let bottom = drawn(&["Hello"]).ink();
    assert!(bottom.top >= TARGET.height - LINE_HEIGHT, "{bottom:?}");
    assert_eq!((ink.left, ink.width()), (bottom.left, bottom.width()));
}

#[test]
fn a_position_is_where_the_alignment_of_the_text_is() {
    if !has_font() {
        return;
    }
    let (x, y) = (100, 60);
    let at = |alignment: u32| drawn(&[&format!(r"{{\an{alignment}\pos({x},{y})}}HHH")]).ink();
    let point = (x * SCALE, y * SCALE);
    let side_bearing = LINE_HEIGHT / 8;
    let left = at(7);
    assert!(
        (point.0..point.0 + side_bearing).contains(&left.left),
        "{left:?}"
    );
    assert!(
        left.top >= point.1 && left.bottom <= point.1 + LINE_HEIGHT,
        "{left:?}"
    );
    let right = at(3);
    assert!(
        (point.0 - side_bearing..=point.0).contains(&right.right),
        "{right:?}"
    );
    assert!(
        right.top >= point.1 - LINE_HEIGHT && right.bottom <= point.1,
        "{right:?}"
    );
    let centred = at(5);
    assert!(
        (centred.left + centred.right).abs_diff(2 * point.0) <= 2,
        "{centred:?}"
    );
    assert!(
        centred.top < point.1 && point.1 < centred.bottom,
        "{centred:?}"
    );
}

#[test]
fn margins_of_the_event_replace_those_of_the_style() {
    if !has_font() {
        return;
    }
    let placed = |margins: &str| {
        let event = script(&[r"{\an1}HHH"]).replace("Default,,0,0,0,,", margins);
        Picture::of(&mut AssTrack::parse(&event), TARGET, 1000).ink()
    };
    let at_edge = placed("Default,,0,0,0,,");
    let inset = placed("Default,,50,0,30,,");
    assert_eq!(inset.left - at_edge.left, 50 * SCALE);
    assert_eq!(at_edge.top - inset.top, 30 * SCALE);
}

#[test]
fn the_outline_surrounds_the_fill() {
    if !has_font() {
        return;
    }
    let picture = drawn(&["Outlined|Hello"]);
    let fill = picture.bounds(|pixel| pixel == WHITE).unwrap();
    let outline = picture.bounds(|pixel| pixel == BLUE).unwrap();
    let width = OUTLINE * SCALE;
    let expected = Bounds {
        left: fill.left - width,
        top: fill.top - width,
        right: fill.right + width,
        bottom: fill.bottom + width,
    };
    assert!(outline.is_near(expected, 2), "{outline:?} around {fill:?}");
}

#[test]
fn a_box_covers_the_line_and_a_shadow_lies_below_it() {
    if !has_font() {
        return;
    }
    let width = OUTLINE * SCALE;
    let boxed = drawn(&["Box|Hello"]).bounds(|pixel| pixel == BLUE).unwrap();
    assert_eq!(boxed.height(), LINE_HEIGHT + 2 * width);
    let shadow = 10;
    let picture = drawn(&[&format!(r"Box|{{\shad{shadow}}}Hello")]);
    let green = picture.bounds(|pixel| pixel == GREEN).unwrap();
    assert_eq!(
        (green.right, green.bottom),
        (boxed.right + shadow * SCALE, boxed.bottom + shadow * SCALE)
    );
}

#[test]
fn a_translucent_fill_shows_no_outline_through_itself() {
    if !has_font() {
        return;
    }
    let picture = drawn(&[r"Outlined|{\1a&H80&}Hello"]);
    // H80 is 127 of 255 opaque, premultiplied
    assert!(picture
        .pixels()
        .any(|(_, _, pixel)| pixel == [127, 127, 127, 127]));
}

#[test]
fn a_script_scales_with_the_target() {
    if !has_font() {
        return;
    }
    let mut track = AssTrack::parse(&script(&[r"Outlined|{\pos(120,70)}Hello"]));
    let once = Picture::of(&mut track, target(1), 1000).ink();
    let four_times = Picture::of(&mut track, target(4), 1000).ink();
    let expected = Bounds {
        left: 4 * once.left,
        top: 4 * once.top,
        right: 4 * once.right,
        bottom: 4 * once.bottom,
    };
    assert!(four_times.is_near(expected, 4), "{four_times:?} {once:?}");
}

#[test]
fn borders_without_scaling_are_in_pixels_of_the_video() {
    if !has_font() {
        return;
    }
    let unscaled = script(&["Box|Hello"]).replace("ScaledBorderAndShadow: yes\n", "");
    let boxed = Picture::of(&mut AssTrack::parse(&unscaled), TARGET, 1000)
        .bounds(|pixel| pixel == BLUE)
        .unwrap();
    assert_eq!(boxed.height(), LINE_HEIGHT + 2 * OUTLINE);
}

#[test]
fn a_font_size_is_the_distance_between_lines() {
    if !has_font() {
        return;
    }
    let one = drawn(&[r"{\an8}HHH"]).ink();
    let two = drawn(&[r"{\an8}HHH\NHHH"]).ink();
    assert_eq!(two.bottom - one.bottom, LINE_HEIGHT);
    let tall = drawn(&[r"{\an8\fs80}HHH"]).ink();
    assert!(tall.height().abs_diff(2 * one.height()) <= 2, "{tall:?}");
}

#[test]
fn override_tags_change_the_text_after_them() {
    if !has_font() {
        return;
    }
    let plain = drawn(&["{\\an5}HoH"]).ink();
    let wider = |tags: &str| drawn(&[&format!("{{\\an5{tags}}}HoH")]).ink().width() - plain.width();
    let glyph_gaps = 2;
    assert!(wider(r"\fsp10").abs_diff(glyph_gaps * 10 * SCALE) <= 1);
    assert!(wider(r"\fscx200").abs_diff(plain.width()) <= 2);
    assert!(wider(r"\b1") > 0);
    let underlined = drawn(&[r"{\an5\u1}HoH"]).ink();
    assert!(underlined.bottom > plain.bottom && underlined.top == plain.top);
    let turned = drawn(&[r"{\an5\frz90}HoH"]).ink();
    assert!(turned.width().abs_diff(plain.height()) <= 2, "{turned:?}");
    assert!(turned.height().abs_diff(plain.width()) <= 2, "{turned:?}");

    let recoloured = drawn(&[&format!(r"{{\an5{RED_TAG}}}H{{\r}}H")]);
    let red = recoloured.bounds(|pixel| pixel == RED).unwrap();
    let white = recoloured.bounds(|pixel| pixel == WHITE).unwrap();
    assert!(red.right <= white.left);
}

#[test]
fn a_long_line_wraps_inside_the_margins() {
    if !has_font() {
        return;
    }
    let text = "one two three four five six";
    let wrapped = drawn(&[text]).ink();
    assert!(wrapped.width() <= TARGET.width);
    assert!(wrapped.height() > LINE_HEIGHT);
    let unwrapped = drawn(&[&format!(r"{{\q2}}{text}")]).ink();
    assert!(unwrapped.height() <= LINE_HEIGHT);
}

#[test]
fn simultaneous_events_stack_and_layers_do_not() {
    if !has_font() {
        return;
    }
    let one = drawn(&["HHH"]).ink();
    let stacked = drawn(&["HHH", "HHH"]).ink();
    assert_eq!(stacked.bottom, one.bottom);
    assert_eq!(one.top - stacked.top, LINE_HEIGHT);
    let layered = script(&["HHH", "HHH"]).replacen("Dialogue: 0", "Dialogue: 1", 1);
    let layered = Picture::of(&mut AssTrack::parse(&layered), TARGET, 1000).ink();
    assert_eq!(layered, one);
}

#[test]
fn a_fade_changes_the_opacity_over_time() {
    if !has_font() {
        return;
    }
    // the events last 2 s
    let mut track = AssTrack::parse(&script(&[r"{\fad(400,800)}HHH"]));
    let mut alpha_at = |ms| Picture::of(&mut track, TARGET, ms).strongest_alpha();
    assert_eq!(alpha_at(0), 0);
    assert_eq!(alpha_at(100), 64);
    assert_eq!(alpha_at(400), 255);
    assert_eq!(alpha_at(1200), 255);
    assert_eq!(alpha_at(1600), 128);
}

#[test]
fn a_movement_changes_the_position_over_time() {
    if !has_font() {
        return;
    }
    let mut track = AssTrack::parse(&script(&[r"{\an7\move(10,20,110,60,500,1500)}HHH"]));
    let mut ink_at = |ms| Picture::of(&mut track, TARGET, ms).ink();
    let start = ink_at(0);
    assert_eq!(ink_at(500), start);
    let half_way = ink_at(1000);
    assert_eq!(half_way.left - start.left, 50 * SCALE);
    assert_eq!(half_way.top - start.top, 20 * SCALE);
    assert_eq!(ink_at(1900).left - start.left, 100 * SCALE);
}

#[test]
fn unsupported_tags_and_drawings_leave_no_text() {
    if !has_font() {
        return;
    }
    let plain = drawn(&["HHH"]);
    let tagged = drawn(&[
        r"{\blur2\be1\fax0.5\k20\kf30\clip(0,0,10,10)\t(0,500,\fs90\frz40)\org(1,1)\fe1}HHH",
    ]);
    assert_eq!(tagged.rgba, plain.rgba);
    let square = r"{\p1}m 0 0 l 100 0 100 100 0 100{\p0}";
    assert!(drawn(&[square]).is_empty());
    assert_eq!(drawn(&[&format!("{square}HHH")]).rgba, plain.rgba);
    let cues = parse_ssa(&script(&[square, &format!("{square}HHH")]));
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "HHH");
}

#[test]
fn a_legacy_script_draws_its_outline_in_the_back_colour() {
    if !has_font() {
        return;
    }
    // decimal colours, alignment 6 is top centre in SSA
    let script = "[Script Info]\nPlayResX: 320\nPlayResY: 180\n\n[V4 Styles]\n\
        Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, TertiaryColour, \
        BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, \
        MarginV, AlphaLevel, Encoding\n\
        Style: Old,DejaVu Sans,40,255,0,0,16711680,0,0,1,3,0,6,0,0,10,0,1\n\n[Events]\n\
        Format: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
        Dialogue: Marked=0,0:00:00.00,0:00:02.00,*Old,,0000,0000,0000,,HHH\n";
    let picture = Picture::of(&mut AssTrack::parse(script), TARGET, 1000);
    let red = picture.bounds(|pixel| pixel == RED).unwrap();
    let blue = picture.bounds(|pixel| pixel == BLUE).unwrap();
    assert!(blue.top < red.top && blue.bottom > red.bottom);
    assert!(blue.bottom < TARGET.height / 2);
}

fn assert_renders(script: &str) {
    let small = AssTarget {
        width: 64,
        height: 36,
        video_height: 0,
    };
    let mut track = AssTrack::parse(script);
    for at_ms in [0, 700, 1999] {
        Picture::of(&mut track, small, at_ms);
    }
}

#[test]
fn malformed_and_extreme_input_does_not_panic() {
    if !has_font() {
        return;
    }
    let values = [
        "",
        "-",
        "99999",
        "-99999",
        "1e9",
        "nan",
        "inf",
        "&H",
        "&HFFFFFFFFFFFFFFFFFFFF&",
        "é",
        "2147483648",
        "0.00001",
        "(",
        "((((",
        "(1,2",
        "(,,,)",
        "(-99999,99999)",
        "(1,2,3,4,5,6,7)",
        "(99999,-99999,-99999,99999,5,1)",
    ];
    let tags = [
        "b", "i", "u", "s", "fn", "fs", "c", "1c", "3c", "4a", "alpha", "bord", "shad", "an", "a",
        "pos", "r", "fad", "fade", "move", "fscx", "fscy", "fsp", "frz", "p", "q", "t",
    ];
    for tag in tags {
        let blocks: String = values
            .iter()
            .map(|value| format!("{{\\u1\\{tag}{value}}}a é\u{2028}\u{5d0}\u{301} "))
            .collect();
        assert_renders(&script(&[&blocks, &blocks.replace('}', "")]));
    }
    let extremes = [
        r"{\fs99999\fscx99999\bord99999\shad99999\frz33}WWW",
        r"{\fs0.001\fscx0}W",
        r"{\fsp-500}WWWW",
        r"{\",
        r"\",
        r"{}\N\N\N",
        "}{",
    ];
    assert_renders(&script(&extremes));
    assert_renders(&script(&[&"{\\b1}W{\\b0}w".repeat(20_000)]));
    assert_renders(&script(&extremes).replace("PlayResX: 320", "PlayResX: 4294967295"));

    // every line cut short and with fields missing
    let whole = script(&[r"{\pos(5,5)\fad(1,1)}text"]);
    for end in (0..whole.len()).step_by(7) {
        assert_renders(&whole[..end]);
        assert_renders(&whole.replacen(',', "", end / 7));
    }
}
