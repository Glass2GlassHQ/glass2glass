// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::subparse::{
    decode_entities, frac_of_unit_ns, parse_css_color, parse_timestamp, positive_length,
    round_to_u32, span_style, Cue, CueFontSize, CueSettings, SpanStyle, StrokeWidth, TextAlign,
    TextStroke, WritingMode, BOLD_FONT_WEIGHT, LINE_PADDING_WHOLE_FRAME, MAX_CUE_FONT_PERCENT,
    MAX_CUE_FONT_PX, NORMAL_FONT_WEIGHT,
};

const MAX_OPEN_ELEMENTS: usize = 64;
const MAX_STYLE_REFERENCES: usize = 16;
// each one repeats the text that spans it
const MAX_WINDOWS_PER_PARAGRAPH: usize = 64;
const MAX_ANIMATION_STEPS: usize = 16;
// the start of an element that follows one without an end
const NEVER_NS: u64 = u64::MAX;

const NANOSECONDS_PER_SECOND: u64 = 1_000_000_000;
const DEFAULT_FRAME_RATE: u32 = 30;
const DEFAULT_CELL_COLUMNS: f32 = 32.0;
const DEFAULT_CELL_ROWS: f32 = 15.0;
// the renderer draws a cue that asks for no size at a twentieth of the frame height
const DEFAULT_FONT_FRAME_FRACTION: f32 = 0.05;
const LINE_HEIGHT_PER_FONT_SIZE: f32 = 1.25;
const RENDERED_TEXT_COLOR: [u8; 4] = [0xFF; 4];

#[derive(Debug, PartialEq)]
enum Token<'a> {
    Open {
        name: &'a str,
        attributes: &'a str,
        self_closing: bool,
    },
    Close(&'a str),
    Text(&'a str),
    CharacterData(&'a str),
}

#[derive(Debug)]
struct Tokens<'a> {
    rest: &'a str,
}

impl<'a> Tokens<'a> {
    // what lies before `end`, with `rest` moved past it, or all of `rest` when it has no `end`
    fn take_through(&mut self, end: &str) -> &'a str {
        let (taken, rest) = self.rest.split_once(end).unwrap_or((self.rest, ""));
        self.rest = rest;
        taken
    }
}

// where a tag ends, whose quoted attribute values may have a `>` in them
fn tag_end(tag: &str) -> Option<usize> {
    let mut quote = None;
    for (at, byte) in tag.bytes().enumerate() {
        match (quote, byte) {
            (Some(open), _) if byte == open => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => quote = Some(byte),
            (None, b'>') => return Some(at),
            _ => {}
        }
    }
    None
}

fn local_name(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

impl<'a> Iterator for Tokens<'a> {
    type Item = Token<'a>;

    fn next(&mut self) -> Option<Token<'a>> {
        loop {
            let markup = self.rest.find('<').unwrap_or(self.rest.len());
            if markup > 0 {
                let (text, rest) = self.rest.split_at(markup);
                self.rest = rest;
                return Some(Token::Text(text));
            }
            if self.rest.is_empty() {
                return None;
            }
            if let Some(comment) = self.rest.strip_prefix("<!--") {
                self.rest = comment;
                self.take_through("-->");
                continue;
            }
            if let Some(data) = self.rest.strip_prefix("<![CDATA[") {
                self.rest = data;
                return Some(Token::CharacterData(self.take_through("]]>")));
            }
            let tag = &self.rest[1..];
            let Some(end) = tag_end(tag) else {
                self.rest = "";
                return None;
            };
            let tag = &tag[..end];
            self.rest = &self.rest[1 + end + 1..];
            if tag.starts_with(['?', '!']) {
                continue;
            }
            if let Some(name) = tag.strip_prefix('/') {
                return Some(Token::Close(local_name(name.trim())));
            }
            let self_closing = tag.ends_with('/');
            let tag = tag.strip_suffix('/').unwrap_or(tag);
            let name_end = tag.find(char::is_whitespace).unwrap_or(tag.len());
            return Some(Token::Open {
                name: local_name(&tag[..name_end]),
                attributes: &tag[name_end..],
                self_closing,
            });
        }
    }
}

// each attribute as its name without the prefix and its value as written
fn attributes(tag: &str) -> impl Iterator<Item = (&str, &str)> {
    let mut rest = tag;
    core::iter::from_fn(move || {
        let (name, after) = rest.split_once('=')?;
        let after = after.trim_start();
        let quote = after.chars().next().filter(|c| matches!(c, '"' | '\''))?;
        let (value, after) = after[1..].split_once(quote)?;
        rest = after;
        Some((local_name(name.trim()), value))
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum TextLength {
    OfFrameHeight(f32),
    Pixels(f32),
    OfParent(f32),
}

impl TextLength {
    fn is_positive(&self) -> bool {
        let (Self::OfFrameHeight(length) | Self::Pixels(length) | Self::OfParent(length)) = *self;
        length > 0.0
    }
}

// a colour of `None` is that of the text, and a width of zero draws nothing
#[derive(Debug, Clone, Copy, PartialEq)]
struct Outline {
    color: Option<[u8; 4]>,
    width: TextLength,
}

#[derive(Debug, Clone, Default, PartialEq)]
struct Style {
    color: Option<[u8; 4]>,
    outline: Option<Outline>,
    // a fraction of the frame width
    line_padding: Option<f32>,
    font_size: Option<TextLength>,
    font_family: Option<String>,
    font_weight: Option<u16>,
    italic: Option<bool>,
    underline: Option<bool>,
    text_align: Option<TextAlign>,
    hidden: Option<bool>,
}

impl Style {
    fn under(self, child: &Style) -> Style {
        let font_size = match (self.font_size, child.font_size) {
            (Some(TextLength::OfFrameHeight(parent)), Some(TextLength::OfParent(scale))) => {
                Some(TextLength::OfFrameHeight(parent * scale))
            }
            (Some(TextLength::Pixels(parent)), Some(TextLength::OfParent(scale))) => {
                Some(TextLength::Pixels(parent * scale))
            }
            (Some(TextLength::OfParent(parent)), Some(TextLength::OfParent(scale))) => {
                Some(TextLength::OfParent(parent * scale))
            }
            (parent, child) => child.or(parent),
        };
        Style {
            color: child.color.or(self.color),
            outline: child.outline.or(self.outline),
            line_padding: child.line_padding.or(self.line_padding),
            font_size,
            font_family: child.font_family.clone().or(self.font_family),
            font_weight: child.font_weight.or(self.font_weight),
            italic: child.italic.or(self.italic),
            underline: child.underline.or(self.underline),
            text_align: child.text_align.or(self.text_align),
            hidden: child.hidden.or(self.hidden),
        }
    }
}

// what an element's style attributes set on it alone
#[derive(Debug, Clone, Default)]
struct Area {
    background: Option<[u8; 4]>,
    origin: Option<(f32, f32)>,
    extent: Option<(f32, f32)>,
    padding: Option<Padding>,
    display_align: Option<DisplayAlign>,
    vertical: Option<WritingMode>,
}

#[derive(Debug, Clone, Copy)]
enum PaddingLength {
    OfRegion(f32),
    OfFrame(f32),
}

impl PaddingLength {
    fn frame_fraction(self, region_size: f32) -> f32 {
        match self {
            Self::OfRegion(fraction) => fraction * region_size,
            Self::OfFrame(fraction) => fraction,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Padding {
    before: PaddingLength,
    end: PaddingLength,
    after: PaddingLength,
    start: PaddingLength,
}

impl Area {
    fn is_placed(&self) -> bool {
        self.origin.is_some() || self.extent.is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum DisplayAlign {
    #[default]
    Before,
    Center,
    After,
}

#[derive(Debug, Clone, Default)]
struct StyleSet {
    inherited: Style,
    area: Area,
}

impl StyleSet {
    fn override_with(&mut self, later: &StyleSet) {
        // the sizes of two styles on one element do not multiply
        let font_size = later.inherited.font_size.or(self.inherited.font_size);
        self.inherited = core::mem::take(&mut self.inherited).under(&later.inherited);
        self.inherited.font_size = font_size;
        let (own, later) = (&mut self.area, &later.area);
        own.background = later.background.or(own.background);
        own.origin = later.origin.or(own.origin);
        own.extent = later.extent.or(own.extent);
        own.padding = later.padding.or(own.padding);
        own.display_align = later.display_align.or(own.display_align);
        own.vertical = later.vertical.or(own.vertical);
    }
}

// the parameters of the `tt` element the document's lengths and times depend on
#[derive(Debug, Clone, Copy)]
struct Parameters {
    frames_per_second: f64,
    ticks_per_second: f64,
    cells: (f32, f32),
    pixels: Option<(f32, f32)>,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            frames_per_second: f64::from(DEFAULT_FRAME_RATE),
            ticks_per_second: 1.0,
            cells: (DEFAULT_CELL_COLUMNS, DEFAULT_CELL_ROWS),
            pixels: None,
        }
    }
}

fn pair<T>(value: &str, parse: impl Fn(&str) -> Option<T>) -> Option<(T, T)> {
    let mut parts = value.split_whitespace();
    Some((parse(parts.next()?)?, parse(parts.next()?)?))
}

impl Parameters {
    fn of(tag: &str) -> Self {
        let mut parameters = Self::default();
        let mut frame_rate = None;
        let mut multiplier = 1.0;
        let mut tick_rate = None;
        for (name, value) in attributes(tag) {
            let positive = |v: &str| positive_length(v);
            match name {
                "frameRate" => frame_rate = positive(value).map(f64::from),
                "frameRateMultiplier" => {
                    if let Some((numerator, denominator)) = pair(value, positive) {
                        multiplier = f64::from(numerator) / f64::from(denominator);
                    }
                }
                "tickRate" => tick_rate = positive(value).map(f64::from),
                "cellResolution" => {
                    parameters.cells = pair(value, positive).unwrap_or(parameters.cells);
                }
                "extent" => {
                    parameters.pixels = pair(value, |v| positive(v.trim().strip_suffix("px")?));
                }
                _ => {}
            }
        }
        parameters.frames_per_second =
            frame_rate.unwrap_or(f64::from(DEFAULT_FRAME_RATE)) * multiplier;
        // TTML 6.2.10: ticks are frames where only a frame rate is declared
        parameters.ticks_per_second =
            tick_rate.unwrap_or(frame_rate.map_or(1.0, |rate| rate * multiplier));
        parameters
    }

    fn time_ns(&self, value: &str) -> Option<u64> {
        let value = value.trim();
        if value.contains(':') {
            let Some(frames) = value.splitn(4, ':').nth(3) else {
                return parse_timestamp(value);
            };
            let clock = &value[..value.len() - frames.len() - 1];
            let seconds = f64::from(positive_or_zero(frames)?) / self.frames_per_second;
            let frames_ns = (seconds * NANOSECONDS_PER_SECOND as f64) as u64;
            return parse_timestamp(clock)?.checked_add(frames_ns);
        }
        let metric_at = value.find(|c: char| c.is_ascii_alphabetic())?;
        let (count, metric) = value.split_at(metric_at);
        let unit_ns: u64 = match metric {
            "h" => 3_600 * NANOSECONDS_PER_SECOND,
            "m" => 60 * NANOSECONDS_PER_SECOND,
            "s" => NANOSECONDS_PER_SECOND,
            "ms" => 1_000_000,
            "f" => return self.whole_units_ns(count, self.frames_per_second),
            "t" => return self.whole_units_ns(count, self.ticks_per_second),
            _ => return None,
        };
        let (whole, fraction) = count.split_once('.').unwrap_or((count, ""));
        whole
            .parse::<u64>()
            .ok()?
            .checked_mul(unit_ns)?
            .checked_add(frac_of_unit_ns(fraction, unit_ns))
    }

    // a tick count can need all 64 bits
    fn whole_units_ns(&self, count: &str, per_second: f64) -> Option<u64> {
        let count: u64 = count.parse().ok()?;
        let nanoseconds = count as f64 / per_second * NANOSECONDS_PER_SECOND as f64;
        (nanoseconds < u64::MAX as f64).then_some((nanoseconds + 0.5) as u64)
    }

    // a length as a fraction of the frame, across it or down it
    fn frame_fraction(&self, value: &str, down: bool) -> Option<f32> {
        let of = |whole: (f32, f32)| if down { whole.1 } else { whole.0 };
        if let Some(percent) = value
            .strip_suffix('%')
            .or_else(|| value.strip_suffix(if down { "rh" } else { "rw" }))
        {
            return Some(positive_or_zero(percent)? / 100.0);
        }
        if let Some(pixels) = value.strip_suffix("px") {
            return Some(positive_or_zero(pixels)? / of(self.pixels?));
        }
        Some(positive_or_zero(value.strip_suffix('c')?)? / of(self.cells))
    }

    fn frame_point(&self, value: &str) -> Option<(f32, f32)> {
        let mut parts = value.split_whitespace();
        let across = self.frame_fraction(parts.next()?, false)?;
        let down = self.frame_fraction(parts.next()?, true)?;
        Some((across.min(1.0), down.min(1.0)))
    }

    // from one length for all four sides to one for each, in CSS order
    fn padding(&self, value: &str) -> Option<Padding> {
        let lengths: Vec<&str> = value.split_whitespace().collect();
        let (before, end, after, start) = match lengths[..] {
            [all] => (all, all, all, all),
            [before, end] => (before, end, before, end),
            [before, end, after] => (before, end, after, end),
            [before, end, after, start] => (before, end, after, start),
            _ => return None,
        };
        let length = |value: &str, down: bool| match value.strip_suffix('%') {
            Some(percent) => Some(PaddingLength::OfRegion(positive_or_zero(percent)? / 100.0)),
            None => Some(PaddingLength::OfFrame(self.frame_fraction(value, down)?)),
        };
        Some(Padding {
            before: length(before, true)?,
            end: length(end, false)?,
            after: length(after, true)?,
            start: length(start, false)?,
        })
    }

    // a colour, a width and a blur radius, of which only the width is required
    fn outline(&self, value: &str) -> Option<Outline> {
        let mut parts = value.split_whitespace().peekable();
        if value.trim() == "none" {
            return Some(Outline {
                color: None,
                width: TextLength::Pixels(0.0),
            });
        }
        let color = parts.peek().and_then(|part| color(part));
        if color.is_some() {
            parts.next();
        }
        Some(Outline {
            color,
            width: self.text_length(parts.next()?)?,
        })
    }

    // the last of two sizes is the vertical one
    fn font_size(&self, value: &str) -> Option<TextLength> {
        self.text_length(value.split_whitespace().last()?)
            .filter(TextLength::is_positive)
    }

    fn text_length(&self, value: &str) -> Option<TextLength> {
        for unit in ["%", "em"] {
            if let Some(scale) = value.strip_suffix(unit) {
                let whole = if unit == "%" { 100.0 } else { 1.0 };
                return Some(TextLength::OfParent(positive_or_zero(scale)? / whole));
            }
        }
        if let (Some(pixels), None) = (value.strip_suffix("px"), self.pixels) {
            return Some(TextLength::Pixels(positive_or_zero(pixels)?));
        }
        self.frame_fraction(value, true)
            .map(TextLength::OfFrameHeight)
    }
}

fn positive_or_zero(value: &str) -> Option<f32> {
    let number: f32 = value.trim().parse().ok()?;
    (number.is_finite() && number >= 0.0).then_some(number)
}

// TTML's rgba() has an alpha of 0 to 255 where CSS has 0 to 1
fn color(value: &str) -> Option<[u8; 4]> {
    let Some(channels) = value
        .trim()
        .strip_prefix("rgba(")
        .and_then(|v| v.strip_suffix(')'))
    else {
        return parse_css_color(value);
    };
    let mut rgba = [0; 4];
    let mut values = channels.split(',');
    for channel in &mut rgba {
        *channel = values.next()?.trim().parse().ok()?;
    }
    values.next().is_none().then_some(rgba)
}

fn font_family(value: &str) -> Option<String> {
    let first = decode_entities(value.split(',').next()?);
    let name = first.trim().trim_matches(['"', '\'']);
    let name = match name {
        "" | "default" => return None,
        "monospaceSansSerif" | "monospaceSerif" => "monospace",
        "proportionalSansSerif" | "sansSerif" => "sans-serif",
        "proportionalSerif" => "serif",
        _ => name,
    };
    const LONGEST_FAMILY_NAME: usize = 128;
    (name.len() <= LONGEST_FAMILY_NAME).then(|| name.into())
}

#[derive(Debug, Clone, Copy, Default)]
struct Window {
    start_ns: u64,
    end_ns: Option<u64>,
    timed: bool,
}

impl Window {
    fn covers(&self, time_ns: u64) -> bool {
        !self.timed || (self.start_ns <= time_ns && self.end_ns.is_none_or(|end| end > time_ns))
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Times {
    begin: Option<u64>,
    end: Option<u64>,
    duration: Option<u64>,
    unreadable: bool,
}

impl Times {
    fn has_end(&self) -> bool {
        self.end.is_some() || self.duration.is_some()
    }
}

// how an element's text is drawn, before the region it is in
#[derive(Debug, Clone, Default)]
struct Look {
    style: Style,
    block_background: Option<[u8; 4]>,
    span_background: Option<[u8; 4]>,
}

impl Look {
    fn with_background(mut self, element: &str, background: Option<[u8; 4]>) -> Self {
        let own = if element == "span" {
            &mut self.span_background
        } else {
            &mut self.block_background
        };
        *own = background.or(*own);
        self
    }

    fn of_child(self, element: &str, set: &StyleSet) -> Self {
        Self {
            style: self.style.under(&set.inherited),
            ..self
        }
        .with_background(element, set.area.background)
    }

    fn animated(self, element: &str, set: &StyleSet) -> Self {
        let mut own = StyleSet {
            inherited: self.style,
            area: Area::default(),
        };
        own.override_with(set);
        Self {
            style: own.inherited,
            ..self
        }
        .with_background(element, set.area.background)
    }
}

#[derive(Debug, Clone)]
struct Animation<'a> {
    window: Window,
    element: &'a str,
    set: StyleSet,
}

#[derive(Debug, Clone)]
enum LookStep<'a> {
    Animation(Animation<'a>),
    Child { element: &'a str, set: StyleSet },
}

#[derive(Debug, Clone, Default)]
struct AnimatedLook<'a> {
    // without anything from the first animated element on
    look: Look,
    steps: Rc<Vec<LookStep<'a>>>,
}

impl<'a> AnimatedLook<'a> {
    fn at(&self, time_ns: u64) -> Look {
        self.steps
            .iter()
            .fold(self.look.clone(), |look, step| match step {
                LookStep::Child { element, set } => look.of_child(element, set),
                LookStep::Animation(animation) if animation.window.covers(time_ns) => {
                    look.animated(animation.element, &animation.set)
                }
                LookStep::Animation(_) => look,
            })
    }

    fn of_child(&self, element: &'a str, set: StyleSet) -> Self {
        if self.steps.is_empty() {
            return Self {
                look: self.look.clone().of_child(element, &set),
                steps: Rc::default(),
            };
        }
        let mut child = self.clone();
        child.push(LookStep::Child { element, set });
        child
    }

    fn push(&mut self, step: LookStep<'a>) {
        if self.steps.len() < MAX_ANIMATION_STEPS {
            Rc::make_mut(&mut self.steps).push(step);
        }
    }

    fn windows(&self) -> impl Iterator<Item = Window> + '_ {
        self.steps.iter().filter_map(|step| match step {
            LookStep::Animation(animation) => Some(animation.window),
            LookStep::Child { .. } => None,
        })
    }
}

#[derive(Debug, Clone, Default)]
struct Element<'a> {
    name: &'a str,
    window: Window,
    times: Times,
    is_sequential: bool,
    // when what it has so far ends, `None` for never
    content_end_ns: Option<u64>,
    look: AnimatedLook<'a>,
    region: Option<&'a str>,
    keeps_space: bool,
    unreadable_time: bool,
}

impl Element<'_> {
    fn end_ns(&self) -> Option<u64> {
        if self.times.has_end() {
            self.window.end_ns
        } else {
            self.content_end_ns
        }
    }

    // when a child with those times is active
    fn child_window(&self, times: &Times) -> Window {
        let origin_ns = if self.is_sequential {
            self.content_end_ns.unwrap_or(NEVER_NS)
        } else {
            self.window.start_ns
        };
        let start_ns = origin_ns.saturating_add(times.begin.unwrap_or(0));
        let end_ns = [
            self.window.end_ns,
            times.end.map(|end| origin_ns.saturating_add(end)),
            times
                .duration
                .map(|duration| start_ns.saturating_add(duration)),
        ]
        .into_iter()
        .flatten()
        .min();
        Window {
            start_ns,
            end_ns,
            timed: self.window.timed
                || times.begin.is_some()
                || times.has_end()
                || start_ns != self.window.start_ns,
        }
    }

    fn take_child_end(&mut self, end_ns: Option<u64>) {
        self.content_end_ns = if self.is_sequential {
            end_ns
        } else {
            self.content_end_ns.zip(end_ns).map(|(a, b)| a.max(b))
        };
    }
}

#[derive(Debug)]
struct Run<'a> {
    text: String,
    window: Window,
    look: AnimatedLook<'a>,
    keeps_space: bool,
    breaks_line: bool,
}

#[derive(Debug)]
struct Paragraph<'a> {
    element: Element<'a>,
    region: Option<&'a str>,
    runs: Vec<Run<'a>>,
}

#[derive(Debug, Clone, Default)]
struct Region<'a> {
    set: StyleSet,
    animations: Vec<Animation<'a>>,
}

impl Region<'_> {
    fn at(&self, time_ns: u64) -> StyleSet {
        let mut set = self.set.clone();
        for animation in &self.animations {
            if animation.window.covers(time_ns) {
                set.override_with(&animation.set);
            }
        }
        set
    }
}

#[derive(Debug, Default)]
struct Walk<'a> {
    parameters: Parameters,
    styles: BTreeMap<&'a str, StyleSet>,
    regions: BTreeMap<&'a str, Region<'a>>,
    open_region: Option<(&'a str, Region<'a>)>,
    open: Vec<Element<'a>>,
    too_deep: usize,
    paragraph: Option<Paragraph<'a>>,
    // when the document applies, for paragraphs without a time of their own
    applies: Option<(u64, u64)>,
    cues: Vec<Cue>,
}

/// Parse TTML / DFXP (W3C Timed Text, also SMPTE-TT / EBU-TT / IMSC) into cues, one
/// per paragraph and per change in the timed spans inside it, in document order.
/// Styles, regions and nested times are resolved. A paragraph with an unreadable time
/// is skipped, and so is one that never ends.
pub fn parse_ttml(input: &str) -> Vec<Cue> {
    parse_ttml_documents(input, None)
}

// `applies` is the time an MP4 sample gives its document, which stands in for the times the document leaves out
pub(crate) fn parse_ttml_documents(input: &str, applies: Option<(u64, u64)>) -> Vec<Cue> {
    let mut walk = Walk {
        applies,
        ..Walk::default()
    };
    for token in (Tokens { rest: input }) {
        match token {
            Token::Open {
                name,
                attributes,
                self_closing,
            } => walk.open(name, attributes, self_closing),
            Token::Close(name) => walk.close(name),
            Token::Text(text) => walk.text(decode_entities(text)),
            Token::CharacterData(text) => walk.text(text.into()),
        }
    }
    walk.cues
}

impl<'a> Walk<'a> {
    fn style_set(&self, tag: &'a str) -> StyleSet {
        let mut inline = StyleSet::default();
        let mut referenced = StyleSet::default();
        for (name, value) in attributes(tag) {
            let trimmed = value.trim();
            let (style, own) = (&mut inline.inherited, &mut inline.area);
            match name {
                "style" => {
                    for id in value.split_whitespace().take(MAX_STYLE_REFERENCES) {
                        if let Some(set) = self.styles.get(id) {
                            referenced.override_with(set);
                        }
                    }
                }
                "color" => style.color = color(value),
                "fontSize" => style.font_size = self.parameters.font_size(value),
                "textOutline" => style.outline = self.parameters.outline(trimmed),
                "linePadding" => {
                    let cells = trimmed.strip_suffix('c').and_then(positive_or_zero);
                    style.line_padding = cells.map(|cells| cells / self.parameters.cells.0);
                }
                "fontFamily" => style.font_family = font_family(value),
                "fontWeight" => {
                    style.font_weight = match trimmed {
                        "bold" => Some(BOLD_FONT_WEIGHT),
                        "normal" => Some(NORMAL_FONT_WEIGHT),
                        _ => None,
                    }
                }
                "fontStyle" => {
                    style.italic = match trimmed {
                        "italic" | "oblique" => Some(true),
                        "normal" => Some(false),
                        _ => None,
                    }
                }
                "textDecoration" => {
                    style.underline = match trimmed {
                        "none" | "noUnderline" => Some(false),
                        _ => trimmed
                            .split_whitespace()
                            .any(|v| v == "underline")
                            .then_some(true),
                    }
                }
                "textAlign" => {
                    style.text_align = match trimmed {
                        "left" | "start" => Some(TextAlign::Start),
                        "center" => Some(TextAlign::Center),
                        "right" | "end" => Some(TextAlign::End),
                        _ => None,
                    }
                }
                "visibility" | "display" => {
                    let hides = matches!(trimmed, "hidden" | "none");
                    style.hidden = Some(hides || style.hidden == Some(true));
                }
                "backgroundColor" => own.background = color(value),
                "origin" => own.origin = self.parameters.frame_point(value),
                "extent" => own.extent = self.parameters.frame_point(value),
                "padding" => own.padding = self.parameters.padding(value),
                "displayAlign" => {
                    own.display_align = match trimmed {
                        "center" => Some(DisplayAlign::Center),
                        "after" => Some(DisplayAlign::After),
                        "before" => Some(DisplayAlign::Before),
                        _ => None,
                    }
                }
                "writingMode" => {
                    own.vertical = match trimmed {
                        "tbrl" | "tb" => Some(WritingMode::VerticalRl),
                        "tblr" => Some(WritingMode::VerticalLr),
                        _ => None,
                    }
                }
                _ => {}
            }
        }
        referenced.override_with(&inline);
        referenced
    }

    fn open(&mut self, name: &'a str, tag: &'a str, self_closing: bool) {
        match name {
            "tt" => {
                let (cues, applies) = (core::mem::take(&mut self.cues), self.applies);
                *self = Self {
                    parameters: Parameters::of(tag),
                    cues,
                    applies,
                    ..Self::default()
                };
                self.push_element(name, tag, self_closing);
            }
            "style" => {
                let set = self.style_set(tag);
                if let Some((_, region)) = &mut self.open_region {
                    region.set.override_with(&set);
                } else if let Some((_, id)) = attributes(tag).find(|(name, _)| *name == "id") {
                    self.styles.insert(id, set);
                }
            }
            "region" => {
                let Some((_, id)) = attributes(tag).find(|(name, _)| *name == "id") else {
                    return;
                };
                let region = Region {
                    set: self.style_set(tag),
                    animations: Vec::new(),
                };
                self.open_region = Some((id, region));
                if self_closing {
                    self.close_region();
                }
            }
            "set" => self.animate(tag),
            "br" => self.push_run(String::new(), true),
            "body" | "div" | "p" | "span" => {
                if name == "p" {
                    self.finish_paragraph();
                }
                self.push_element(name, tag, self_closing);
            }
            _ => {}
        }
    }

    fn times(&self, tag: &'a str) -> Times {
        let mut times = Times::default();
        for (name, value) in attributes(tag) {
            let time = match name {
                "begin" => &mut times.begin,
                "end" => &mut times.end,
                "dur" => &mut times.duration,
                _ => continue,
            };
            *time = self.parameters.time_ns(value);
            times.unreadable |= time.is_none();
        }
        times
    }

    fn animate(&mut self, tag: &'a str) {
        let mut set = self.style_set(tag);
        let times = self.times(tag);
        if times.unreadable {
            return;
        }
        if let Some((_, region)) = &mut self.open_region {
            if region.animations.len() < MAX_ANIMATION_STEPS {
                region.animations.push(Animation {
                    window: Element::default().child_window(&times),
                    element: "region",
                    set,
                });
            }
            return;
        }
        let Some((element, ancestors)) = self.open.split_last_mut() else {
            return;
        };
        let mut window = element.child_window(&times);
        if element.is_sequential && !times.has_end() {
            window.end_ns = Some(window.start_ns);
        }
        element.take_child_end(times.has_end().then_some(window.end_ns).flatten());
        // a relative size is one of the parent's size, not of the size it replaces
        let around = ancestors
            .last()
            .map(|parent| parent.look.at(window.start_ns));
        let around = around.unwrap_or_default().style;
        set.inherited.font_size = set
            .inherited
            .font_size
            .and_then(|_| around.under(&set.inherited).font_size);
        let step = LookStep::Animation(Animation {
            window,
            element: element.name,
            set,
        });
        element.look.push(step);
        if let Some(paragraph) = self.paragraph.as_mut().filter(|_| element.name == "p") {
            paragraph.element.look = element.look.clone();
        }
    }

    fn push_element(&mut self, name: &'a str, tag: &'a str, self_closing: bool) {
        if self.open.len() == MAX_OPEN_ELEMENTS {
            self.too_deep += usize::from(!self_closing);
            return;
        }
        let parent = self.open.last().cloned().unwrap_or_default();
        let set = self.style_set(tag);
        let times = self.times(tag);
        let window = parent.child_window(&times);
        let mut element = Element {
            name,
            look: parent.look.of_child(name, set),
            region: None,
            window,
            times,
            is_sequential: false,
            content_end_ns: Some(window.start_ns).filter(|start| *start != NEVER_NS),
            unreadable_time: parent.unreadable_time || times.unreadable,
            keeps_space: parent.keeps_space,
        };
        for (name, value) in attributes(tag) {
            match name {
                "region" => element.region = Some(value),
                "space" => element.keeps_space = value == "preserve",
                "timeContainer" => element.is_sequential = value.trim() == "seq",
                _ => {}
            }
        }
        element.region = element.region.or(parent.region);
        if name == "p" {
            self.paragraph = Some(Paragraph {
                region: element.region,
                element: element.clone(),
                runs: Vec::new(),
            });
        } else if let Some(paragraph) = &mut self.paragraph {
            paragraph.region = paragraph.region.or(element.region);
        }
        self.open.push(element);
        if self_closing {
            self.close_innermost();
        }
    }

    fn close(&mut self, name: &str) {
        if name == "region" {
            self.close_region();
            return;
        }
        if self.too_deep > 0 && matches!(name, "tt" | "body" | "div" | "p" | "span") {
            self.too_deep -= 1;
            return;
        }
        let Some(depth) = self.open.iter().rposition(|element| element.name == name) else {
            return;
        };
        while self.open.len() > depth {
            self.close_innermost();
        }
        if name == "p" {
            self.finish_paragraph();
        }
    }

    fn close_innermost(&mut self) {
        let closed = self.open.pop();
        let Some(closed) = closed else {
            return;
        };
        if closed.name == "p" && self.applies.is_none() {
            if let Some(paragraph) = &mut self.paragraph {
                let window = &mut paragraph.element.window;
                window.end_ns = window.end_ns.or(closed.content_end_ns);
            }
        }
        if let Some(parent) = self.open.last_mut() {
            parent.take_child_end(closed.end_ns());
        }
    }

    fn close_region(&mut self) {
        if let Some((id, region)) = self.open_region.take() {
            self.regions.insert(id, region);
        }
    }

    fn text(&mut self, text: String) {
        self.push_run(text, false);
    }

    fn push_run(&mut self, text: String, breaks_line: bool) {
        let (Some(paragraph), Some(element)) = (&mut self.paragraph, self.open.last_mut()) else {
            return;
        };
        // TTML gives text and line breaks no duration in a sequence, and no end elsewhere
        if element.unreadable_time || element.is_sequential {
            return;
        }
        element.take_child_end(None);
        paragraph.runs.push(Run {
            text,
            window: element.window,
            look: element.look.clone(),
            keeps_space: element.keeps_space,
            breaks_line,
        });
    }

    fn finish_paragraph(&mut self) {
        let Some(paragraph) = self.paragraph.take() else {
            return;
        };
        if paragraph.element.unreadable_time {
            return;
        }
        let region = paragraph
            .region
            .and_then(|id| self.regions.get(id))
            .cloned()
            .unwrap_or_default();
        let windows = self.shown_windows(&paragraph, &region);
        let is_split = windows.len() > 1;
        for window in windows {
            let cue = self.cue_in(&paragraph, &region, window);
            // spans that only repeat their paragraph's times change nothing on screen
            match self.cues.last_mut() {
                Some(last)
                    if last.end_ns == cue.start_ns
                        && last.start_ns >= paragraph.element.window.start_ns
                        && last.text == cue.text
                        && last.settings == cue.settings
                        && is_split =>
                {
                    last.end_ns = cue.end_ns;
                }
                _ if !cue.text.trim().is_empty() => self.cues.push(cue),
                _ => {}
            }
        }
    }

    // the stretches of time over which the paragraph looks the same
    fn shown_windows(&self, paragraph: &Paragraph, region: &Region) -> Vec<Range<u64>> {
        let whole = self.resolved(paragraph.element.window);
        let Some(whole) = whole.filter(|window| window.start < window.end) else {
            return Vec::new();
        };
        let mut edges: Vec<u64> = Vec::from([whole.start, whole.end]);
        let of_runs = paragraph
            .runs
            .iter()
            .flat_map(|run| core::iter::once(run.window).chain(run.look.windows()));
        let of_region = region.animations.iter().map(|animation| animation.window);
        for window in paragraph
            .element
            .look
            .windows()
            .chain(of_region)
            .chain(of_runs)
        {
            if edges.len() > MAX_WINDOWS_PER_PARAGRAPH {
                break;
            }
            for edge in [Some(window.start_ns), window.end_ns] {
                if let Some(edge) = edge.filter(|edge| whole.contains(edge)) {
                    if let Err(position) = edges.binary_search(&edge) {
                        edges.insert(position, edge);
                    }
                }
            }
        }
        edges.windows(2).map(|edge| edge[0]..edge[1]).collect()
    }

    fn resolved(&self, window: Window) -> Option<Range<u64>> {
        match (window.end_ns, self.applies) {
            (Some(end_ns), _) => Some(window.start_ns..end_ns),
            (None, Some((start_ns, end_ns))) if window.timed => {
                (end_ns > start_ns).then_some(window.start_ns..end_ns)
            }
            (None, Some((start_ns, end_ns))) => Some(start_ns..end_ns),
            (None, None) => None,
        }
    }

    fn cue_in(&self, paragraph: &Paragraph, region: &Region, shown: Range<u64>) -> Cue {
        let region = &region.at(shown.start);
        let look = paragraph.element.look.at(shown.start);
        let base = region.inherited.clone().under(&look.style);
        let mut settings = self.settings(&base);
        if base.text_align.is_none() && region.area.is_placed() {
            settings.align = TextAlign::Start;
        }
        let mut text = String::new();
        let mut spans = Vec::new();
        let mut keeps_space = false;
        for run in &paragraph.runs {
            if !run.window.covers(shown.start) {
                continue;
            }
            let Look {
                style,
                span_background,
                ..
            } = run.look.at(shown.start);
            let style = region.inherited.clone().under(&style);
            if style.hidden == Some(true) {
                continue;
            }
            if run.breaks_line {
                text.truncate(text.trim_end_matches(' ').len());
                let trimmed = spans
                    .iter_mut()
                    .rev()
                    .take_while(|span: &&mut SpanStyle| span.end > text.len());
                for span in trimmed {
                    span.start = span.start.min(text.len());
                    span.end = text.len();
                }
                text.push('\n');
                continue;
            }
            let start = text.len();
            keeps_space |= run.keeps_space;
            if run.keeps_space {
                text.push_str(&run.text);
            } else {
                push_collapsed(&mut text, &run.text);
            }
            if style != base || span_background.is_some() {
                let run_settings = CueSettings {
                    background: span_background,
                    // a span's size is relative to the size of its cue
                    font_size: (style.font_size != base.font_size)
                        .then(|| self.font_size(&style, self.font_frame_fraction(&base)))
                        .flatten(),
                    ..self.settings(&style)
                };
                spans.push(span_style(&run_settings, start, text.len()));
            }
        }
        if !keeps_space {
            text.truncate(text.trim_end_matches([' ', '\n']).len());
        }
        for span in &mut spans {
            span.start = span.start.min(text.len());
            span.end = span.end.min(text.len());
        }
        spans.retain(|span| span.start < span.end);
        settings.background = look
            .block_background
            .or(region.area.background)
            .or_else(|| {
                let marks_its_text = spans.iter().any(|span| span.background.is_some());
                marks_its_text.then_some([0; 4])
            });
        settings.spans = spans;
        place(
            &mut settings,
            region,
            &text,
            self.font_frame_fraction(&base),
        );
        Cue {
            start_ns: shown.start,
            end_ns: shown.end,
            text,
            settings,
        }
    }

    fn settings(&self, style: &Style) -> CueSettings {
        CueSettings {
            stroke: style.outline.map(|outline| TextStroke {
                width: self.stroke_width(outline.width, style),
                color: outline.color.or(style.color).unwrap_or(RENDERED_TEXT_COLOR),
            }),
            line_padding: style.line_padding.map_or(0, |fraction| {
                (fraction.min(1.0) * f32::from(LINE_PADDING_WHOLE_FRAME) + 0.5) as u16
            }),
            color: style.color,
            font_size: self.font_size(style, DEFAULT_FONT_FRAME_FRACTION),
            font_family: style.font_family.clone(),
            font_weight: style.font_weight,
            italic: style.italic,
            underline: style.underline,
            align: style.text_align.unwrap_or_default(),
            ..CueSettings::default()
        }
    }

    fn stroke_width(&self, width: TextLength, style: &Style) -> StrokeWidth {
        let of_font = |fraction: f32| StrokeWidth::FontPercent(round_to_u32(fraction * 100.0));
        match width {
            TextLength::Pixels(pixels) => StrokeWidth::Pixels(round_to_u32(pixels)),
            TextLength::OfParent(fraction) => of_font(fraction),
            TextLength::OfFrameHeight(fraction) => {
                of_font(fraction / self.font_frame_fraction(style))
            }
        }
    }

    fn font_size(&self, style: &Style, whole_frame_fraction: f32) -> Option<CueFontSize> {
        Some(match style.font_size? {
            TextLength::Pixels(pixels) => {
                CueFontSize::Pixels(round_to_u32(pixels).clamp(1, MAX_CUE_FONT_PX))
            }
            TextLength::OfFrameHeight(_) | TextLength::OfParent(_) => {
                let fraction = self.font_frame_fraction(style) / whole_frame_fraction;
                let percent = round_to_u32(fraction * 100.0);
                CueFontSize::Percent(percent.clamp(1, MAX_CUE_FONT_PERCENT))
            }
        })
    }

    fn font_frame_fraction(&self, style: &Style) -> f32 {
        match style.font_size {
            Some(TextLength::OfFrameHeight(fraction)) => fraction,
            Some(TextLength::OfParent(scale)) => scale / self.parameters.cells.1,
            Some(TextLength::Pixels(_)) | None => DEFAULT_FONT_FRAME_FRACTION,
        }
    }
}

// the cue's anchor inside its region, with the edge its lines grow from turned into the top of the block
fn place(settings: &mut CueSettings, region: &StyleSet, text: &str, font_frame_fraction: f32) {
    let own = &region.area;
    settings.vertical = own.vertical.unwrap_or_default();
    if !own.is_placed() {
        return;
    }
    let (x, y) = own.origin.unwrap_or_default();
    let (width, height) = own.extent.unwrap_or((1.0 - x, 1.0 - y));
    let [before, end, after, start] = own.padding.map_or([0.0; 4], |padding| {
        [
            padding.before.frame_fraction(height),
            padding.end.frame_fraction(width),
            padding.after.frame_fraction(height),
            padding.start.frame_fraction(width),
        ]
    });
    let (x, y) = (x + start, y + before);
    let width = (width - start - end).max(0.0);
    let height = (height - before - after).max(0.0);
    let percent = |fraction: f32| (fraction.clamp(0.0, 1.0) * 100.0 + 0.001) as u8;
    let bottom = (y + height).min(1.0);
    let block_height =
        text.lines().count() as f32 * font_frame_fraction * LINE_HEIGHT_PER_FONT_SIZE;
    settings.position = Some(percent(match settings.align {
        TextAlign::Start => x,
        TextAlign::Center => x + width / 2.0,
        TextAlign::End => x + width,
    }));
    settings.line = match own.display_align.unwrap_or_default() {
        DisplayAlign::Before => Some(percent(y)),
        DisplayAlign::Center => Some(percent((y + bottom - block_height) / 2.0)),
        // cues without a line stack up from the bottom of the frame
        DisplayAlign::After if percent(bottom) >= 100 => None,
        DisplayAlign::After => Some(percent(bottom - block_height)),
    };
}

fn push_collapsed(out: &mut String, text: &str) {
    for c in text.chars() {
        // XML white space, which U+00A0 is not part of
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            if !out.is_empty() && !out.ends_with([' ', '\n']) {
                out.push(' ');
            }
        } else {
            out.push(c);
        }
    }
}
