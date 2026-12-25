// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::ssareader::{
    numpad_alignment, parse_positive, style_key, Fields, SsaLine, SsaMargins, SsaReader,
};
use crate::subparse::{legacy_alignment, parse_timestamp, BOLD_FONT_WEIGHT, NORMAL_FONT_WEIGHT};

const MAX_EVENT_CHARS: usize = 4096;
const LARGEST_NUMBER: f32 = 1e5;
const PERCENT: f32 = 100.0;
pub(crate) const OPAQUE: u8 = 255;

const DEFAULT_STYLE_NAME: &str = "Default";
const BOTTOM_CENTRE: u8 = 2;

// the canvas a script without PlayResX and PlayResY is written for
const DEFAULT_CANVAS: (u32, u32) = (384, 288);

// Matroska blocks have this order whatever the script's Format line is
#[cfg(feature = "metadata")]
const BLOCK_COLUMNS: &str =
    "ReadOrder, Layer, Style, Name, MarginL, MarginR, MarginV, Effect, Text";

// leading digits count, as in strtod
fn number(value: &str) -> Option<f32> {
    let value = value.trim_start();
    let end = value
        .char_indices()
        .find(|&(at, c)| !(c.is_ascii_digit() || c == '.' || (at == 0 && (c == '-' || c == '+'))))
        .map_or(value.len(), |(at, _)| at);
    value[..end]
        .parse::<f32>()
        .ok()
        .filter(|value| (-LARGEST_NUMBER..=LARGEST_NUMBER).contains(value))
}

fn integer(value: &str) -> Option<i32> {
    number(value).map(|value| value as i32)
}

// &HAABBGGRR& or a decimal number, as 0xAABBGGRR
fn packed_colour(value: &str) -> Option<u32> {
    let value = value.trim().trim_matches('&');
    let hexadecimal = value.strip_prefix(['H', 'h']);
    let Some(digits) = hexadecimal else {
        return value.parse::<i64>().ok().map(|value| value as u32);
    };
    let end = digits
        .find(|c: char| !c.is_ascii_hexdigit())
        .unwrap_or(digits.len());
    u64::from_str_radix(&digits[..end], 16)
        .ok()
        .map(|value| value as u32)
}

// the script's alpha is 0 for opaque
fn rgba_of(packed: u32) -> [u8; 4] {
    let [transparency, blue, green, red] = packed.to_be_bytes();
    [red, green, blue, OPAQUE - transparency]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AssBorder {
    Outline,
    Box,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AssTextStyle {
    pub(crate) font: Arc<str>,
    pub(crate) size: f32,
    pub(crate) fill: [u8; 4],
    pub(crate) outline: [u8; 4],
    pub(crate) shadow: [u8; 4],
    pub(crate) weight: u16,
    pub(crate) italic: bool,
    pub(crate) underline: bool,
    pub(crate) strikeout: bool,
    pub(crate) scale_x: f32,
    pub(crate) scale_y: f32,
    pub(crate) spacing: f32,
    pub(crate) angle: f32,
    pub(crate) border: AssBorder,
    pub(crate) outline_width: f32,
    pub(crate) shadow_offset: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AssStyle {
    pub(crate) text: AssTextStyle,
    pub(crate) alignment: u8,
    pub(crate) margins: SsaMargins,
}

impl Default for AssStyle {
    // libass's built-in style
    fn default() -> Self {
        const MARGIN: u32 = 20;
        Self {
            text: AssTextStyle {
                font: "Arial".into(),
                size: 18.0,
                fill: [255, 255, 255, OPAQUE],
                outline: [0, 0, 0, OPAQUE],
                shadow: [0, 0, 0, 127],
                weight: NORMAL_FONT_WEIGHT,
                italic: false,
                underline: false,
                strikeout: false,
                scale_x: 1.0,
                scale_y: 1.0,
                spacing: 0.0,
                angle: 0.0,
                border: AssBorder::Outline,
                outline_width: 2.0,
                shadow_offset: 3.0,
            },
            alignment: BOTTOM_CENTRE,
            margins: SsaMargins {
                left: MARGIN,
                right: MARGIN,
                vertical: MARGIN,
            },
        }
    }
}

fn weight_of(bold: f32) -> Option<u16> {
    const LIGHTEST: f32 = 100.0;
    match bold {
        0.0 => Some(NORMAL_FONT_WEIGHT),
        // styles write -1 for bold and tags write 1
        1.0 | -1.0 => Some(BOLD_FONT_WEIGHT),
        LIGHTEST..=900.0 => Some(bold as u16),
        _ => None,
    }
}

impl AssStyle {
    fn of(fields: &Fields<'_, '_>, alignment: Option<u8>) -> Self {
        let defaults = AssStyle::default();
        let base = defaults.text;
        let colour = |name, unset| {
            fields
                .value(name)
                .and_then(packed_colour)
                .map_or(unset, rgba_of)
        };
        let shadow = colour("BackColour", base.shadow);
        // SSA has a TertiaryColour instead, and draws the outline in BackColour
        let unset_outline = fields
            .value("TertiaryColour")
            .map_or(base.outline, |_| shadow);
        let outline = colour("OutlineColour", unset_outline);
        let field_number = |name| fields.value(name).and_then(number);
        let flag = |name| field_number(name).is_some_and(|value| value != 0.0);
        let positive = |name, unset| field_number(name).map_or(unset, |value: f32| value.max(0.0));
        Self {
            text: AssTextStyle {
                font: fields
                    .value("Fontname")
                    .filter(|name| !name.is_empty())
                    .map_or(base.font, font_name),
                size: positive("Fontsize", base.size),
                fill: colour("PrimaryColour", base.fill),
                outline,
                shadow,
                weight: field_number("Bold")
                    .and_then(weight_of)
                    .unwrap_or(base.weight),
                italic: flag("Italic"),
                underline: flag("Underline"),
                strikeout: flag("StrikeOut"),
                scale_x: positive("ScaleX", PERCENT) / PERCENT,
                scale_y: positive("ScaleY", PERCENT) / PERCENT,
                spacing: field_number("Spacing").unwrap_or(0.0),
                angle: field_number("Angle").unwrap_or(0.0),
                border: match field_number("BorderStyle") {
                    Some(3.0) => AssBorder::Box,
                    _ => AssBorder::Outline,
                },
                outline_width: positive("Outline", base.outline_width),
                shadow_offset: positive("Shadow", base.shadow_offset),
            },
            alignment: alignment.unwrap_or(BOTTOM_CENTRE),
            margins: fields.margins(),
        }
    }
}

// a leading @ asks for the font's vertical glyphs
fn font_name(name: &str) -> Arc<str> {
    name.trim().trim_start_matches('@').into()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AssWrap {
    Balanced,
    EndOfLine,
    Never,
}

fn wrap_mode(value: &str) -> Option<AssWrap> {
    match integer(value)? {
        0 | 3 => Some(AssWrap::Balanced),
        1 => Some(AssWrap::EndOfLine),
        2 => Some(AssWrap::Never),
        _ => None,
    }
}

fn is_yes(value: &str) -> bool {
    value.eq_ignore_ascii_case("yes") || integer(value).is_some_and(|value| value != 0)
}

#[derive(Debug, Clone)]
pub(crate) struct AssScript {
    play_res: (u32, u32),
    wrap: AssWrap,
    scales_borders: bool,
    has_kerning: bool,
    styles: BTreeMap<String, AssStyle>,
}

impl AssScript {
    // a whole script, or the header in the CodecPrivate of a Matroska track
    pub(crate) fn parse(script: &str) -> Self {
        let mut parsed = Self {
            play_res: (0, 0),
            wrap: AssWrap::Balanced,
            scales_borders: false,
            has_kerning: false,
            styles: BTreeMap::new(),
        };
        let mut reader = SsaReader::default();
        for line in script.lines() {
            match reader.feed_line(line) {
                Some(SsaLine::Info { name, value }) => parsed.set_info(name, value),
                Some(SsaLine::Style {
                    name,
                    alignment,
                    fields,
                }) => {
                    let style = AssStyle::of(&fields, alignment);
                    parsed.styles.insert(name, style);
                }
                Some(SsaLine::Dialogue(_)) | None => {}
            }
        }
        parsed
    }

    fn set_info(&mut self, name: &str, value: &str) {
        match name.to_ascii_lowercase().as_str() {
            "playresx" => self.play_res.0 = parse_positive(value).unwrap_or(0),
            "playresy" => self.play_res.1 = parse_positive(value).unwrap_or(0),
            "wrapstyle" => self.wrap = wrap_mode(value).unwrap_or(self.wrap),
            "scaledborderandshadow" => self.scales_borders = is_yes(value),
            "kerning" => self.has_kerning = is_yes(value),
            _ => {}
        }
    }

    fn style(&self, name: &str) -> Option<&AssStyle> {
        self.styles.get(&style_key(name))
    }

    fn canvas(&self) -> (f32, f32) {
        let (width, height) = match self.play_res {
            (0, 0) => DEFAULT_CANVAS,
            // 1280 by 1024 is the one common size that is not 4 by 3
            (1280, 0) | (0, 1024) => (1280, 1024),
            (width, 0) => (width, (width / 4).saturating_mul(3).max(1)),
            (0, height) => ((height / 3).saturating_mul(4).max(1), height),
            declared => declared,
        };
        (width as f32, height as f32)
    }

    fn event(&self, fields: &Fields<'_, '_>, read_order: u64) -> Option<AssEvent> {
        let style = fields
            .value("Style")
            .and_then(|name| self.style(name))
            .or_else(|| self.style(DEFAULT_STYLE_NAME))
            .cloned()
            .unwrap_or_default();
        let mut event = AssEvent {
            layer: fields.value("Layer").and_then(integer).unwrap_or(0),
            read_order,
            alignment: style.alignment,
            margins: fields.margins().or(style.margins),
            placement: None,
            fade: None,
            wrap: self.wrap,
            canvas: self.canvas(),
            scales_borders: self.scales_borders,
            has_kerning: self.has_kerning,
            text: String::new(),
            runs: Vec::new(),
        };
        EventText {
            script: self,
            style: style.text.clone(),
            base: style.text,
            is_aligned: false,
            is_drawing: false,
            event: &mut event,
        }
        .read(fields.raw("Text")?);
        Some(event)
    }

    #[cfg(feature = "metadata")]
    pub(crate) fn block_event(&self, block: &str) -> Option<AssEvent> {
        let columns = crate::ssareader::Columns::parse(BLOCK_COLUMNS);
        let fields = columns.fields(block);
        let read_order = fields.value("ReadOrder")?.parse().ok()?;
        self.event(&fields, read_order)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AssPlacement {
    from: (f32, f32),
    to: (f32, f32),
    window_ms: Option<(f32, f32)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum AssFade {
    InOut {
        in_ms: f32,
        out_ms: f32,
    },
    Steps {
        opacities: [f32; 3],
        times_ms: [f32; 4],
    },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AssRun {
    pub(crate) end: usize,
    pub(crate) style: AssTextStyle,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssEvent {
    pub(crate) layer: i32,
    pub(crate) read_order: u64,
    pub(crate) alignment: u8,
    pub(crate) margins: SsaMargins,
    placement: Option<AssPlacement>,
    fade: Option<AssFade>,
    pub(crate) wrap: AssWrap,
    pub(crate) canvas: (f32, f32),
    pub(crate) scales_borders: bool,
    pub(crate) has_kerning: bool,
    pub(crate) text: String,
    pub(crate) runs: Vec<AssRun>,
}

fn between(from: f32, to: f32, (start, end): (f32, f32), now: f32) -> f32 {
    if now <= start {
        from
    } else if now >= end {
        to
    } else {
        from + (to - from) * (now - start) / (end - start)
    }
}

const NS_PER_MS: f32 = 1e6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssPose {
    pub(crate) opacity: u8,
    pub(crate) position: Option<(f32, f32)>,
}

#[derive(Debug, Clone)]
pub struct AssCue {
    pub start_ns: u64,
    pub end_ns: u64,
    pub event: Arc<AssEvent>,
}

impl AssCue {
    pub(crate) fn covers(&self, t_ns: u64) -> bool {
        (self.start_ns..self.end_ns).contains(&t_ns)
    }

    pub(crate) fn pose_at(&self, t_ns: u64) -> AssPose {
        let now = t_ns.saturating_sub(self.start_ns) as f32 / NS_PER_MS;
        let duration = self.end_ns.saturating_sub(self.start_ns) as f32 / NS_PER_MS;
        let opacity = self.event.fade.map_or(1.0, |fade| {
            let (opacities, times) = match fade {
                AssFade::InOut { in_ms, out_ms } => {
                    ([0.0, 1.0, 0.0], [0.0, in_ms, duration - out_ms, duration])
                }
                AssFade::Steps {
                    opacities,
                    times_ms,
                } => (opacities, times_ms),
            };
            if now < times[2] {
                between(opacities[0], opacities[1], (times[0], times[1]), now)
            } else {
                between(opacities[1], opacities[2], (times[2], times[3]), now)
            }
        });
        let position = self.event.placement.map(|placement| {
            let window = placement.window_ms.unwrap_or((0.0, duration));
            (
                between(placement.from.0, placement.to.0, window, now),
                between(placement.from.1, placement.to.1, window, now),
            )
        });
        AssPose {
            opacity: (opacity * f32::from(OPAQUE) + 0.5) as u8,
            position,
        }
    }
}

fn cue_of(script: &AssScript, line: &SsaLine<'_, '_>, read_order: u64) -> Option<AssCue> {
    let SsaLine::Dialogue(fields) = line else {
        return None;
    };
    Some(AssCue {
        start_ns: parse_timestamp(fields.value("Start")?)?,
        end_ns: parse_timestamp(fields.value("End")?)?,
        event: Arc::new(script.event(fields, read_order)?),
    })
}

pub fn parse_ass(input: &str) -> Vec<AssCue> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    // events can come ahead of the styles they use
    let script = AssScript::parse(input);
    let mut reader = SsaReader::default();
    input
        .lines()
        .zip(0..)
        .filter_map(|(line, read_order)| cue_of(&script, &reader.feed_line(line)?, read_order))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tag {
    Alignment,
    LegacyAlignment,
    Alpha,
    Bold,
    Border,
    Drawing,
    Fade,
    Fill,
    FillAlpha,
    Font,
    FontSize,
    Italic,
    Move,
    Outline,
    OutlineAlpha,
    Position,
    Reset,
    Rotation,
    ScaleBoth,
    ScaleX,
    ScaleY,
    Shadow,
    ShadowAlpha,
    ShadowOffset,
    Spacing,
    Strikeout,
    Underline,
    Wrap,
    Unsupported,
}

// a longer tag comes ahead of a tag it starts with
const TAGS: [(&str, Tag); 38] = [
    ("1a", Tag::FillAlpha),
    ("1c", Tag::Fill),
    ("3a", Tag::OutlineAlpha),
    ("3c", Tag::Outline),
    ("4a", Tag::ShadowAlpha),
    ("4c", Tag::Shadow),
    ("alpha", Tag::Alpha),
    ("an", Tag::Alignment),
    ("a", Tag::LegacyAlignment),
    ("be", Tag::Unsupported),
    ("blur", Tag::Unsupported),
    ("bord", Tag::Border),
    ("b", Tag::Bold),
    ("clip", Tag::Unsupported),
    ("c", Tag::Fill),
    ("fade", Tag::Fade),
    ("fad", Tag::Fade),
    ("fn", Tag::Font),
    ("frx", Tag::Unsupported),
    ("fry", Tag::Unsupported),
    ("frz", Tag::Rotation),
    ("fr", Tag::Rotation),
    ("fscx", Tag::ScaleX),
    ("fscy", Tag::ScaleY),
    ("fsc", Tag::ScaleBoth),
    ("fsp", Tag::Spacing),
    ("fs", Tag::FontSize),
    ("iclip", Tag::Unsupported),
    ("i", Tag::Italic),
    ("move", Tag::Move),
    ("pbo", Tag::Unsupported),
    ("pos", Tag::Position),
    ("p", Tag::Drawing),
    ("q", Tag::Wrap),
    ("r", Tag::Reset),
    ("shad", Tag::ShadowOffset),
    ("s", Tag::Strikeout),
    ("u", Tag::Underline),
];

// `\name(arguments)` or `\namevalue`, the arguments of `\t` can contain tags
fn split_tag(tag: &str) -> (&str, &str, &str) {
    let name_end = tag.find(['(', '\\']).unwrap_or(tag.len());
    let (name, rest) = tag.split_at(name_end);
    let Some(arguments) = rest.strip_prefix('(') else {
        return (name.trim(), "", rest);
    };
    let mut depth = 1usize;
    for (at, c) in arguments.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return (name.trim(), &arguments[..at], &arguments[at + 1..]);
        }
    }
    (name.trim(), arguments, "")
}

fn override_tags(block: &str) -> impl Iterator<Item = (Tag, &str, &str)> {
    let mut rest = block;
    core::iter::from_fn(move || loop {
        let start = rest.find('\\')?;
        let (name, arguments, after) = split_tag(&rest[start + 1..]);
        rest = after;
        let known = TAGS
            .iter()
            .find_map(|(prefix, tag)| Some((*tag, name.strip_prefix(prefix)?)));
        if let Some((tag, value)) = known {
            return Some((tag, value.trim(), arguments));
        }
    })
}

fn numbers<const N: usize>(arguments: &str) -> Option<[f32; N]> {
    let mut values = [0.0; N];
    let mut parts = arguments.split(',');
    for value in &mut values {
        *value = number(parts.next()?)?;
    }
    parts.next().is_none().then_some(values)
}

fn fade_of(arguments: &str) -> Option<AssFade> {
    if let Some([in_ms, out_ms]) = numbers(arguments) {
        return Some(AssFade::InOut { in_ms, out_ms });
    }
    let [before, during, after, times_ms @ ..] = numbers::<7>(arguments)?;
    let opacity = |alpha: f32| 1.0 - alpha.clamp(0.0, 255.0) / 255.0;
    Some(AssFade::Steps {
        opacities: [opacity(before), opacity(during), opacity(after)],
        times_ms,
    })
}

fn position_of(arguments: &str) -> Option<AssPlacement> {
    let [x, y] = numbers(arguments)?;
    Some(AssPlacement {
        from: (x, y),
        to: (x, y),
        window_ms: None,
    })
}

fn movement_of(arguments: &str) -> Option<AssPlacement> {
    let path = |[from_x, from_y, to_x, to_y]: [f32; 4], window_ms| AssPlacement {
        from: (from_x, from_y),
        to: (to_x, to_y),
        window_ms,
    };
    if let Some(ends) = numbers(arguments) {
        return Some(path(ends, None));
    }
    let [from_x, from_y, to_x, to_y, start, end] = numbers(arguments)?;
    let window = (start.min(end), start.max(end));
    Some(path(
        [from_x, from_y, to_x, to_y],
        Some(window).filter(|window| *window != (0.0, 0.0)),
    ))
}

struct EventText<'a> {
    script: &'a AssScript,
    base: AssTextStyle,
    style: AssTextStyle,
    is_aligned: bool,
    is_drawing: bool,
    event: &'a mut AssEvent,
}

impl EventText<'_> {
    fn read(mut self, text: &str) {
        let mut rest = text;
        let mut characters_left = MAX_EVENT_CHARS;
        while characters_left > 0 {
            if let Some((block, after)) = rest
                .strip_prefix('{')
                .and_then(|block| block.split_once('}'))
            {
                self.apply_block(block);
                rest = after;
                continue;
            }
            let Some((character, after)) = self.next_character(rest) else {
                break;
            };
            rest = after;
            // the shaper ends a line at the other line separators
            let is_shapeable = !matches!(character, '\u{2028}' | '\u{2029}')
                && (character == '\n' || !character.is_control());
            if !self.is_drawing && is_shapeable {
                self.push(character);
                characters_left -= 1;
            }
        }
    }

    fn next_character<'t>(&self, rest: &'t str) -> Option<(char, &'t str)> {
        const ESCAPE_LEN: usize = 2;
        let mut characters = rest.chars();
        let escaped = match (characters.next()?, characters.next()) {
            ('\t', _) => return Some((' ', &rest[1..])),
            ('\\', Some('N')) => '\n',
            ('\\', Some('n')) if self.event.wrap == AssWrap::Never => '\n',
            ('\\', Some('n')) => ' ',
            ('\\', Some('h')) => '\u{a0}',
            ('\\', Some(brace @ ('{' | '}'))) => brace,
            (character, _) => return Some((character, &rest[character.len_utf8()..])),
        };
        Some((escaped, &rest[ESCAPE_LEN..]))
    }

    fn push(&mut self, character: char) {
        self.event.text.push(character);
        let end = self.event.text.len();
        match self.event.runs.last_mut() {
            Some(run) if run.style == self.style => run.end = end,
            _ => self.event.runs.push(AssRun {
                end,
                style: self.style.clone(),
            }),
        }
    }

    fn apply_block(&mut self, block: &str) {
        for (tag, value, arguments) in override_tags(block) {
            self.apply(tag, value, arguments);
        }
    }

    fn apply(&mut self, tag: Tag, value: &str, arguments: &str) {
        let base = &self.base;
        let style = &mut self.style;
        let flag = |unset| match integer(value) {
            Some(0) => false,
            Some(1) => true,
            _ => unset,
        };
        let colour = |[_, _, _, alpha]: [u8; 4], [red, green, blue, _]: [u8; 4]| {
            let [red, green, blue, _] =
                packed_colour(value).map_or([red, green, blue, alpha], rgba_of);
            [red, green, blue, alpha]
        };
        let alpha = |[red, green, blue, _]: [u8; 4], unset: [u8; 4]| {
            let alpha = packed_colour(value).map_or(unset[3], |value| OPAQUE - value as u8);
            [red, green, blue, alpha]
        };
        let positive = |unset: f32| number(value).map_or(unset, |value| value.max(0.0));
        let scale = |unset: f32| number(value).map_or(unset, |percent| percent.max(0.0) / PERCENT);
        match tag {
            Tag::Alignment => self.align(value.parse().ok().and_then(numpad_alignment)),
            Tag::LegacyAlignment => self.align(value.parse().ok().and_then(legacy_alignment)),
            Tag::Alpha => {
                style.fill = alpha(style.fill, base.fill);
                style.outline = alpha(style.outline, base.outline);
                style.shadow = alpha(style.shadow, base.shadow);
            }
            Tag::Bold => {
                style.weight = number(value).and_then(weight_of).unwrap_or(base.weight);
            }
            Tag::Border => style.outline_width = positive(base.outline_width),
            Tag::Drawing => self.is_drawing = integer(value).is_some_and(|scale| scale > 0),
            Tag::Fade => self.event.fade = self.event.fade.or_else(|| fade_of(arguments)),
            Tag::Fill => style.fill = colour(style.fill, base.fill),
            Tag::FillAlpha => style.fill = alpha(style.fill, base.fill),
            Tag::Font => {
                style.font = match value {
                    "" | "0" => base.font.clone(),
                    name => font_name(name),
                };
            }
            Tag::FontSize => {
                const RELATIVE_STEP: f32 = 10.0;
                let size = number(value).map(|size| match value.starts_with(['+', '-']) {
                    true => style.size * (1.0 + size / RELATIVE_STEP),
                    false => size,
                });
                style.size = size.filter(|size| *size > 0.0).unwrap_or(base.size);
            }
            Tag::Italic => style.italic = flag(base.italic),
            Tag::Move => self.place(movement_of(arguments)),
            Tag::Outline => style.outline = colour(style.outline, base.outline),
            Tag::OutlineAlpha => style.outline = alpha(style.outline, base.outline),
            Tag::Position => self.place(position_of(arguments)),
            Tag::Reset => {
                self.style = self
                    .script
                    .style(value)
                    .map_or_else(|| self.base.clone(), |style| style.text.clone());
            }
            Tag::Rotation => style.angle = number(value).unwrap_or(base.angle),
            Tag::ScaleBoth => {
                style.scale_x = base.scale_x;
                style.scale_y = base.scale_y;
            }
            Tag::ScaleX => style.scale_x = scale(base.scale_x),
            Tag::ScaleY => style.scale_y = scale(base.scale_y),
            Tag::Shadow => style.shadow = colour(style.shadow, base.shadow),
            Tag::ShadowAlpha => style.shadow = alpha(style.shadow, base.shadow),
            Tag::ShadowOffset => style.shadow_offset = positive(base.shadow_offset),
            Tag::Spacing => style.spacing = number(value).unwrap_or(base.spacing),
            Tag::Strikeout => style.strikeout = flag(base.strikeout),
            Tag::Underline => style.underline = flag(base.underline),
            Tag::Wrap => self.event.wrap = wrap_mode(value).unwrap_or(self.script.wrap),
            Tag::Unsupported => {}
        }
    }

    // only the first alignment and the first position of an event count
    fn align(&mut self, alignment: Option<u8>) {
        if let Some(alignment) = alignment.filter(|_| !self.is_aligned) {
            self.is_aligned = true;
            self.event.alignment = alignment;
        }
    }

    fn place(&mut self, placement: Option<AssPlacement>) {
        self.event.placement = self.event.placement.or(placement);
    }
}

#[cfg(feature = "metadata")]
#[derive(Debug, Clone)]
pub struct AssEventMeta {
    pub event: Arc<AssEvent>,
}

#[cfg(feature = "metadata")]
impl g2g_core::FrameMeta for AssEventMeta {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }
    fn clone_box(&self) -> alloc::boxed::Box<dyn g2g_core::FrameMeta> {
        alloc::boxed::Box::new(self.clone())
    }
}
