// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;
use core::ops::Range;

use crate::subparse::TextAlign;

const WHITE: [u8; 4] = [0xFF; 4];
const BLACK: [u8; 4] = [0, 0, 0, 0xFF];
const CLEAR_BLACK: [u8; 4] = [0; 4];

const EDGE_UNIFORM: u8 = 3;

// CTA-708 colour byte: two bits of opacity, then two bits for each of red, green and blue
fn rgba(byte: u8) -> [u8; 4] {
    let channel = |shift: u8| (byte >> shift & 0b11) * 0x55;
    let alpha = match byte >> 6 {
        // flashing is drawn as solid
        0 | 1 => 0xFF,
        2 => 0x55,
        _ => 0,
    };
    [channel(4), channel(2), channel(0), alpha]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pen {
    pub(crate) foreground: [u8; 4],
    pub(crate) background: [u8; 4],
    pub(crate) italic: bool,
    pub(crate) underline: bool,
    has_uniform_edge: bool,
    edge_color: [u8; 4],
}

impl Pen {
    // CTA-708 predefined pen styles, of which 6 and 7 are outlined text on the picture
    fn predefined(id: u8) -> Self {
        let is_outlined = matches!(id, 6 | 7);
        Self {
            foreground: WHITE,
            background: if is_outlined { CLEAR_BLACK } else { BLACK },
            italic: false,
            underline: false,
            has_uniform_edge: is_outlined,
            edge_color: BLACK,
        }
    }

    pub(crate) fn set_attributes(&mut self, params: &[u8]) {
        let [_, attributes, ..] = *params else {
            return;
        };
        self.italic = attributes & 0x80 != 0;
        self.underline = attributes & 0x40 != 0;
        self.has_uniform_edge = attributes >> 3 & 0b111 == EDGE_UNIFORM;
    }

    pub(crate) fn set_color(&mut self, params: &[u8]) {
        let [foreground, background, edge, ..] = *params else {
            return;
        };
        self.foreground = rgba(foreground);
        self.background = rgba(background);
        // CTA-708 gives the edge no opacity of its own
        self.edge_color = rgba(edge & 0x3F);
    }

    pub(crate) fn outline(&self) -> Option<[u8; 4]> {
        self.has_uniform_edge.then_some(self.edge_color)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowStyle {
    pub(crate) fill: [u8; 4],
    pub(crate) justify: TextAlign,
}

impl WindowStyle {
    // CTA-708 predefined window styles
    fn predefined(id: u8) -> Self {
        Self {
            fill: if matches!(id, 2 | 5) {
                CLEAR_BLACK
            } else {
                BLACK
            },
            justify: if matches!(id, 3 | 6) {
                TextAlign::Center
            } else {
                TextAlign::Start
            },
        }
    }

    pub(crate) fn set_attributes(&mut self, params: &[u8]) {
        let [fill, _, layout, ..] = *params else {
            return;
        };
        self.fill = rgba(fill);
        self.justify = match layout & 0b11 {
            1 => TextAlign::End,
            2 => TextAlign::Center,
            // full justification is drawn as left
            _ => TextAlign::Start,
        };
    }
}

// How a window and the characters written to it look, a pen for each written cell of its grid.
#[derive(Debug, Clone)]
pub(crate) struct WindowLook {
    pub(crate) style: WindowStyle,
    pub(crate) pen: Pen,
    written: Vec<Vec<Option<Pen>>>,
}

impl Default for WindowLook {
    fn default() -> Self {
        Self {
            style: WindowStyle::predefined(1),
            pen: Pen::predefined(1),
            written: Vec::new(),
        }
    }
}

impl WindowLook {
    // DefineWindow's style byte, where 0 is style 1 in a new window and no change in one that exists
    pub(crate) fn redefine(&mut self, styles: u8) {
        let (window_id, pen_id) = (styles >> 3 & 0b111, styles & 0b111);
        if window_id != 0 {
            self.style = WindowStyle::predefined(window_id);
        }
        if pen_id != 0 {
            self.pen = Pen::predefined(pen_id);
        }
    }

    // keeps the pens of the characters the window keeps, without its first `rolled_up` rows
    pub(crate) fn resize(&mut self, rolled_up: usize, rows: usize, columns: usize) {
        self.written.drain(..rolled_up);
        self.written.resize_with(rows, Vec::new);
        for row in &mut self.written {
            row.resize(columns, None);
        }
    }

    pub(crate) fn write(&mut self, row: usize, column: usize) {
        let cell = self.written.get_mut(row).and_then(|r| r.get_mut(column));
        if let Some(cell) = cell {
            *cell = Some(self.pen);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.written.iter_mut().for_each(|row| row.fill(None));
    }

    pub(crate) fn scroll_up(&mut self) {
        if let Some(first) = self.written.first_mut() {
            first.fill(None);
            self.written.rotate_left(1);
        }
    }

    // the pens `text`, which starts at that cell, is written in, each over a byte range of it
    pub(crate) fn pens(&self, row: usize, column: usize, text: &str) -> Vec<(Range<usize>, Pen)> {
        let mut runs: Vec<(Range<usize>, Pen)> = Vec::new();
        let cells = self.written.get(row).into_iter().flatten().skip(column);
        for ((start, character), pen) in text.char_indices().zip(cells) {
            let Some(pen) = *pen else { continue };
            let end = start + character.len_utf8();
            match runs.last_mut() {
                Some((range, last)) if *last == pen && range.end == start => range.end = end,
                _ => runs.push((start..end, pen)),
            }
        }
        runs
    }
}

// The filled area of a window, in percent of the safe caption area.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowFill {
    pub(crate) line_percent: f32,
    pub(crate) position_percent: f32,
    pub(crate) height_percent: f32,
    pub(crate) width_percent: f32,
    pub(crate) rgba: [u8; 4],
}
