// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::CaptionMeta;
use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::cea::CcTriple;
use g2g_plugins::cea708overlay::Cea708Overlay;

const WIDTH: usize = 640;
const HEIGHT: usize = 480;
const GREY: [u8; 3] = [0x40; 3];
const BLACK: [u8; 3] = [0; 3];
const WHITE: [u8; 3] = [0xFF; 3];
const RED: [u8; 3] = [0xFF, 0, 0];
const GREEN: [u8; 3] = [0, 0xFF, 0];
const BLUE: [u8; 3] = [0, 0, 0xFF];
const YELLOW: [u8; 3] = [0xFF, 0xFF, 0];

const SOLID: u8 = 0 << 6;
const TRANSLUCENT: u8 = 2 << 6;
const TRANSPARENT: u8 = 3 << 6;
const RED_BITS: u8 = 0b11_00_00;
const GREEN_BITS: u8 = 0b00_11_00;
const BLUE_BITS: u8 = 0b00_00_11;
const YELLOW_BITS: u8 = RED_BITS | GREEN_BITS;

const LEFT: u8 = 0;
const RIGHT: u8 = 1;
const CENTER: u8 = 2;

const CLEAR_WINDOW_0: [u8; 2] = [0x88, 0x01];

// two rows of 21 columns, half a caption screen, from the top left corner of the safe area
fn define_window(window_style: u8, pen_style: u8) -> [u8; 7] {
    [0x98, 0x20, 0x80, 0, 1, 20, window_style << 3 | pen_style]
}

fn window_attributes(fill: u8, justify: u8) -> [u8; 5] {
    [0x97, fill, 0, justify, 0]
}

fn pen_color(foreground: u8, background: u8) -> [u8; 4] {
    [0x91, foreground, background, 0]
}

// service 1, one DTVCC packet for each entry
fn triples(commands: &[&[u8]]) -> Vec<CcTriple> {
    let mut triples = Vec::new();
    for commands in commands {
        let mut packet = vec![0, 1 << 5 | commands.len() as u8];
        packet.extend_from_slice(commands);
        packet.resize(packet.len().next_multiple_of(2), 0);
        packet[0] = packet.len() as u8 / 2;
        for (index, pair) in packet.chunks(2).enumerate() {
            triples.push(CcTriple {
                cc_type: if index == 0 { 3 } else { 2 },
                b0: pair[0],
                b1: pair[1],
            });
        }
    }
    triples
}

struct Picture(Vec<u8>);

#[derive(Debug, Clone, Copy, PartialEq)]
struct Bounds {
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
}

impl Picture {
    fn pixels(&self) -> impl Iterator<Item = (usize, usize, [u8; 3])> + '_ {
        self.0.chunks(4).enumerate().map(|(index, pixel)| {
            let rgb = [pixel[0], pixel[1], pixel[2]];
            (index % WIDTH, index / WIDTH, rgb)
        })
    }

    fn bounds(&self, rgb: [u8; 3]) -> Option<Bounds> {
        let of_color = self.pixels().filter(|(_, _, pixel)| *pixel == rgb);
        of_color.fold(None, |bounds: Option<Bounds>, (x, y, _)| {
            let bounds = bounds.unwrap_or(Bounds {
                left: x,
                right: x,
                top: y,
                bottom: y,
            });
            Some(Bounds {
                left: bounds.left.min(x),
                right: bounds.right.max(x),
                top: bounds.top.min(y),
                bottom: bounds.bottom.max(y),
            })
        })
    }
}

fn draw(commands: &[&[u8]]) -> Picture {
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
    let grey = [GREY[0], GREY[1], GREY[2], 0xFF].repeat(WIDTH * HEIGHT);
    let mut frame = Frame::from_system_bytes(grey, FrameTiming::default(), 0);
    let mut meta = CaptionMeta::new();
    for triple in triples(commands) {
        meta.push(triple.into());
    }
    frame.meta.attach(meta);
    let mut sink = CollectSink::default();
    block_on(overlay.process(PipelinePacket::DataFrame(frame), &mut sink)).unwrap();
    match sink.packets.remove(0) {
        PipelinePacket::DataFrame(frame) => {
            Picture(frame.domain.as_system_slice().unwrap().to_vec())
        }
        other => panic!("{other:?}"),
    }
}

// the safe area is 80 percent of the picture, the window half of its width and two fifteenths of its height
const WINDOW: Bounds = Bounds {
    left: WIDTH / 10,
    right: WIDTH / 2 - 1,
    top: HEIGHT / 10,
    bottom: HEIGHT / 10 + HEIGHT * 8 / 10 * 2 / 15 - 1,
};

#[test]
fn each_character_is_drawn_with_its_pen() {
    let picture = draw(&[
        &define_window(1, 1),
        &window_attributes(SOLID | BLUE_BITS, LEFT),
        &pen_color(SOLID | YELLOW_BITS, SOLID | RED_BITS),
        b"AB",
        &pen_color(SOLID | GREEN_BITS, TRANSPARENT),
        b"CD",
    ]);
    assert_eq!(picture.bounds(BLUE), Some(WINDOW));

    let (yellow, green) = (picture.bounds(YELLOW), picture.bounds(GREEN));
    let (yellow, green) = (yellow.expect("yellow text"), green.expect("green text"));
    let red = picture.bounds(RED).expect("red background");
    assert!(
        red.left <= yellow.left && yellow.right <= red.right && red.right < green.left,
        "{red:?} {yellow:?} {green:?}"
    );
    assert_eq!(picture.bounds(WHITE), None);
}

#[test]
fn a_window_is_filled_as_its_attributes_say() {
    let clear = draw(&[
        &define_window(1, 1),
        &window_attributes(TRANSPARENT, LEFT),
        &pen_color(SOLID | YELLOW_BITS, TRANSPARENT),
        b"AB",
    ]);
    assert!(clear.bounds(YELLOW).is_some());
    // beside the text, which a font may smooth
    let mut corner = clear.pixels().filter(|(x, _, _)| *x == WINDOW.right);
    assert!(corner.all(|(_, _, pixel)| pixel == GREY));

    let translucent = draw(&[
        &define_window(1, 1),
        &window_attributes(TRANSLUCENT | BLUE_BITS, LEFT),
        &pen_color(SOLID | YELLOW_BITS, TRANSPARENT),
        b"AB",
    ]);
    let (_, _, [r, g, b]) = translucent
        .pixels()
        .find(|(x, y, _)| (*x, *y) == (WINDOW.right, WINDOW.bottom))
        .unwrap();
    assert!(r == g && r < GREY[0] && (GREY[2]..0xFF).contains(&b) && b > GREY[2]);

    let erased = draw(&[&define_window(1, 1), b"AB", &CLEAR_WINDOW_0]);
    assert!(erased.pixels().all(|(_, _, pixel)| pixel == GREY));
}

#[test]
fn the_rows_of_a_window_are_justified() {
    let text = |justify| {
        let picture = draw(&[
            &define_window(1, 1),
            &window_attributes(SOLID | BLUE_BITS, justify),
            &pen_color(SOLID | YELLOW_BITS, SOLID | YELLOW_BITS),
            b"WIDE ROW\rROW",
        ]);
        let rows = picture.bounds(YELLOW).expect("text");
        let middle = (rows.top + rows.bottom) / 2;
        let last_row = picture
            .pixels()
            .filter(|(_, y, pixel)| *y > middle + 4 && *pixel == YELLOW)
            .map(|(x, _, _)| x);
        let (last_left, last_right) =
            last_row.fold((WIDTH, 0), |(left, right), x| (left.min(x), right.max(x)));
        ((rows.left, rows.right), (last_left, last_right))
    };
    let near = |a: usize, b: usize| a.abs_diff(b) <= 8;

    let (all, last) = text(LEFT);
    assert!(near(all.0, WINDOW.left) && near(all.0, last.0) && last.1 < all.1);
    let (all, last) = text(RIGHT);
    assert!(near(all.1, WINDOW.right) && near(all.1, last.1) && last.0 > all.0);
    let (all, last) = text(CENTER);
    let middle = (WINDOW.left + WINDOW.right) / 2;
    assert!(near((all.0 + all.1) / 2, middle) && near((last.0 + last.1) / 2, middle));
    assert!(last.0 > all.0 && last.1 < all.1);
}

#[test]
fn define_window_selects_the_predefined_styles() {
    // white on black in a black window, then outlined white on the picture
    let boxed = draw(&[&define_window(0, 0), b"AB"]);
    assert_eq!(boxed.bounds(BLACK), Some(WINDOW));
    assert!(boxed.bounds(WHITE).is_some());

    let unboxed = draw(&[&define_window(2, 6), b"AB"]);
    assert!(unboxed.bounds(WHITE).is_some());
    let corner = |(x, y, _): &(usize, usize, [u8; 3])| (*x, *y) == (WINDOW.right, WINDOW.bottom);
    let (_, _, pixel) = unboxed.pixels().find(corner).unwrap();
    assert_eq!(pixel, GREY);

    let centred = draw(&[&define_window(3, 1), b"AB"]);
    let text = centred.bounds(WHITE).unwrap();
    assert!((text.left + text.right) / 2 > WINDOW.left + 100);
}

#[test]
fn a_carriage_return_moves_the_pens_up_with_the_text() {
    let picture = draw(&[
        &define_window(1, 1),
        &pen_color(SOLID | RED_BITS, SOLID),
        b"ONE\r",
        &pen_color(SOLID | GREEN_BITS, SOLID),
        b"TWO\r",
        &pen_color(SOLID | YELLOW_BITS, SOLID),
        b"THREE",
    ]);
    let (green, yellow) = (picture.bounds(GREEN), picture.bounds(YELLOW));
    assert!(green.expect("row two").bottom < yellow.expect("row three").top);
    assert_eq!(picture.bounds(RED), None);
}

#[test]
fn text_keeps_its_pen_when_its_window_is_defined_again() {
    let mut one_row = define_window(1, 1);
    one_row[4] = 0;
    let mut three_rows = define_window(1, 1);
    three_rows[4] = 2;
    let written: [&[u8]; 5] = [
        &define_window(1, 1),
        &pen_color(SOLID | RED_BITS, SOLID),
        b"ONE\r",
        &pen_color(SOLID | GREEN_BITS, SOLID),
        b"TWO",
    ];

    let taller = draw(&[&written[..], &[&three_rows]].concat());
    let (red, green) = (taller.bounds(RED), taller.bounds(GREEN));
    assert!(red.expect("row one").bottom < green.expect("row two").top);

    // the row the pen is in stays
    let shorter = draw(&[&written[..], &[&one_row]].concat());
    assert_eq!(shorter.bounds(RED), None);
    assert!(shorter.bounds(GREEN).is_some());
}
