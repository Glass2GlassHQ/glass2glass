// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{PropError, PropKind, PropValue, PropertySpec};

use crate::mathf::{clockwise_turns_from_up, floor};

const UP: f64 = 0.0;
const RIGHT: f64 = 0.25;
const DOWN: f64 = 0.5;
const LEFT: f64 = 0.75;

const DEFAULT_DEPTH: u32 = 16;
const MAX_DEPTH: u32 = 24;

#[derive(Debug, Clone, Copy)]
struct WipePoint {
    x: f64,
    y: f64,
    aspect: f64,
}

impl WipePoint {
    fn turn_about(self, x: f64, y: f64) -> f64 {
        clockwise_turns_from_up((self.x - x) * self.aspect, self.y - y)
    }

    fn top_half(self) -> Self {
        Self {
            y: self.y.min(1.0 - self.y),
            ..self
        }
    }

    fn left_half(self) -> Self {
        Self {
            x: self.x.min(1.0 - self.x),
            ..self
        }
    }

    fn falling_diagonal(self) -> f64 {
        clockwise_turns_from_up(self.aspect, 1.0)
    }

    fn rising_diagonal(self) -> f64 {
        clockwise_turns_from_up(self.aspect, -1.0)
    }
}

fn from_middle(position: f64) -> f64 {
    (2.0 * position - 1.0).abs()
}

fn within_half(position: f64) -> f64 {
    let doubled = 2.0 * position;
    doubled - floor(doubled)
}

fn past(turn: f64, direction: f64) -> f64 {
    let turned = turn - direction;
    turned - floor(turned)
}

fn before(turn: f64, direction: f64) -> f64 {
    past(direction, turn)
}

fn spread(turn: f64, direction: f64) -> f64 {
    let turned = past(turn, direction);
    2.0 * turned.min(1.0 - turned)
}

#[derive(Clone, Copy)]
pub struct WipeTransition {
    pub number: u32,
    pub name: &'static str,
    // when in the transition a pixel changes, 0.0 at its start and 1.0 at its end
    reveal_time: fn(WipePoint) -> f64,
}

impl core::fmt::Debug for WipeTransition {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} ({})", self.name, self.number)
    }
}

impl WipeTransition {
    pub fn named(name_or_number: &str) -> Option<Self> {
        let number = name_or_number.parse::<u32>().ok();
        WIPE_TRANSITIONS
            .iter()
            .find(|transition| {
                transition.name == name_or_number || Some(transition.number) == number
            })
            .copied()
    }
}

macro_rules! wipe_transitions {
    ($first_number:literal, $first_name:literal, $first_time:expr; $($number:literal, $name:literal, $time:expr;)*) => {
        pub static WIPE_TRANSITIONS: &[WipeTransition] = &[
            WipeTransition { number: $first_number, name: $first_name, reveal_time: $first_time },
            $(WipeTransition { number: $number, name: $name, reveal_time: $time },)*
        ];
        const WIPE_NAMES_AND_NUMBERS: &str = concat!(
            $first_name, " | ", $first_number
            $(, " | ", $name, " | ", $number)*
        );
    };
}

// SMPTE 258M wipe codes, the names GStreamer's `smpte` gives them
wipe_transitions! {
    1, "bar-wipe-lr", |p| p.x;
    2, "bar-wipe-tb", |p| p.y;
    3, "box-wipe-tl", |p| p.x.max(p.y);
    4, "box-wipe-tr", |p| (1.0 - p.x).max(p.y);
    5, "box-wipe-br", |p| (1.0 - p.x).max(1.0 - p.y);
    6, "box-wipe-bl", |p| p.x.max(1.0 - p.y);
    7, "four-box-wipe-ci", |p| (1.0 - from_middle(p.x)).max(1.0 - from_middle(p.y));
    8, "four-box-wipe-co", |p| from_middle(within_half(p.x)).max(from_middle(within_half(p.y)));
    21, "barndoor-v", |p| from_middle(p.x);
    22, "barndoor-h", |p| from_middle(p.y);
    23, "box-wipe-tc", |p| from_middle(p.x).max(p.y);
    24, "box-wipe-rc", |p| (1.0 - p.x).max(from_middle(p.y));
    25, "box-wipe-bc", |p| from_middle(p.x).max(1.0 - p.y);
    26, "box-wipe-lc", |p| p.x.max(from_middle(p.y));
    41, "diagonal-tl", |p| (p.x + p.y) / 2.0;
    42, "diagonal-tr", |p| (1.0 - p.x + p.y) / 2.0;
    43, "bowtie-v", |p| (from_middle(p.x) + 1.0 - from_middle(p.y)) / 2.0;
    44, "bowtie-h", |p| (1.0 - from_middle(p.x) + from_middle(p.y)) / 2.0;
    45, "barndoor-dbl", |p| (p.x + p.y - 1.0).abs();
    46, "barndoor-dtl", |p| (p.x - p.y).abs();
    47, "misc-diagonal-dbd", |p| (from_middle(p.x) - from_middle(p.y)).abs();
    48, "misc-diagonal-dd", |p| (from_middle(p.x) + from_middle(p.y) - 1.0).abs();
    61, "vee-d", |p| (p.y + from_middle(p.x)) / 2.0;
    62, "vee-l", |p| (1.0 - p.x + from_middle(p.y)) / 2.0;
    63, "vee-u", |p| (1.0 - p.y + from_middle(p.x)) / 2.0;
    64, "vee-r", |p| (p.x + from_middle(p.y)) / 2.0;
    65, "barnvee-d", |p| (from_middle(p.x) + p.y - 1.0).abs();
    66, "barnvee-l", |p| (from_middle(p.y) - p.x).abs();
    67, "barnvee-u", |p| (from_middle(p.x) - p.y).abs();
    68, "barnvee-r", |p| (from_middle(p.y) + p.x - 1.0).abs();
    101, "iris-rect", |p| from_middle(p.x).max(from_middle(p.y));
    201, "clock-cw12", |p| p.turn_about(0.5, 0.5);
    202, "clock-cw3", |p| past(p.turn_about(0.5, 0.5), RIGHT);
    203, "clock-cw6", |p| past(p.turn_about(0.5, 0.5), DOWN);
    204, "clock-cw9", |p| past(p.turn_about(0.5, 0.5), LEFT);
    205, "pinwheel-tbv", |p| past(2.0 * p.turn_about(0.5, 0.5), UP);
    206, "pinwheel-tbh", |p| past(2.0 * p.turn_about(0.5, 0.5), 2.0 * RIGHT);
    207, "pinwheel-fb", |p| past(4.0 * p.turn_about(0.5, 0.5), UP);
    211, "fan-ct", |p| spread(p.turn_about(0.5, 0.5), UP);
    212, "fan-cr", |p| spread(p.turn_about(0.5, 0.5), RIGHT);
    213, "doublefan-fov", |p| spread(2.0 * p.turn_about(0.5, 0.5), UP);
    214, "doublefan-foh", |p| spread(2.0 * p.turn_about(0.5, 0.5), 2.0 * RIGHT);
    221, "singlesweep-cwt", |p| 2.0 * past(p.turn_about(0.5, 0.0), RIGHT);
    222, "singlesweep-cwr", |p| 2.0 * past(p.turn_about(1.0, 0.5), DOWN);
    223, "singlesweep-cwb", |p| 2.0 * past(p.turn_about(0.5, 1.0), LEFT);
    224, "singlesweep-cwl", |p| 2.0 * past(p.turn_about(0.0, 0.5), UP);
    225, "doublesweep-pv", |p| match p.x >= 0.5 { true => 4.0 * past(p.turn_about(0.5, 0.0), RIGHT), false => 4.0 * past(p.turn_about(0.5, 1.0), LEFT) };
    226, "doublesweep-pd", |p| match p.y < 0.5 { true => 4.0 * past(p.turn_about(0.0, 0.5), UP), false => 4.0 * past(p.turn_about(1.0, 0.5), DOWN) };
    227, "doublesweep-ov", |p| 2.0 * past(p.top_half().turn_about(0.5, 0.0), RIGHT);
    228, "doublesweep-oh", |p| 2.0 * past(p.left_half().turn_about(0.0, 0.5), UP);
    231, "fan-t", |p| 2.0 * spread(p.turn_about(0.5, 0.0), DOWN);
    232, "fan-r", |p| 2.0 * spread(p.turn_about(1.0, 0.5), LEFT);
    233, "fan-b", |p| 2.0 * spread(p.turn_about(0.5, 1.0), UP);
    234, "fan-l", |p| 2.0 * spread(p.turn_about(0.0, 0.5), RIGHT);
    235, "doublefan-fiv", |p| 2.0 * spread(p.top_half().turn_about(0.5, 0.0), DOWN);
    236, "doublefan-fih", |p| 2.0 * spread(p.left_half().turn_about(0.0, 0.5), RIGHT);
    241, "singlesweep-cwtl", |p| 4.0 * past(p.turn_about(0.0, 0.0), RIGHT);
    242, "singlesweep-cwbl", |p| 4.0 * before(p.turn_about(0.0, 1.0), RIGHT);
    243, "singlesweep-cwbr", |p| 4.0 * past(p.turn_about(1.0, 1.0), LEFT);
    244, "singlesweep-cwtr", |p| 4.0 * before(p.turn_about(1.0, 0.0), LEFT);
    245, "doublesweep-pdtl", |p| match p.x > p.y { true => past(p.turn_about(0.0, 0.0), RIGHT) / past(p.falling_diagonal(), RIGHT), false => past(p.turn_about(1.0, 1.0), LEFT) / past(p.falling_diagonal(), RIGHT) };
    246, "doublesweep-pdbl", |p| match p.x + p.y < 1.0 { true => past(p.turn_about(0.0, 1.0), UP) / p.rising_diagonal(), false => past(p.turn_about(1.0, 0.0), DOWN) / p.rising_diagonal() };
    251, "saloondoor-t", |p| 4.0 * past(p.left_half().turn_about(0.0, 0.0), RIGHT);
    252, "saloondoor-l", |p| 4.0 * before(p.top_half().turn_about(0.0, 0.0), DOWN);
    253, "saloondoor-b", |p| 4.0 * before(p.left_half().turn_about(0.0, 1.0), RIGHT);
    254, "saloondoor-r", |p| 4.0 * past(p.top_half().turn_about(1.0, 0.0), DOWN);
    261, "windshield-r", |p| before(p.top_half().turn_about(0.5, 0.25), DOWN);
    262, "windshield-u", |p| before(p.left_half().turn_about(0.25, 0.5), RIGHT);
    263, "windshield-v", |p| spread(p.top_half().turn_about(0.5, 0.25), UP);
    264, "windshield-h", |p| spread(p.left_half().turn_about(0.25, 0.5), LEFT);
}

#[derive(Debug)]
struct WipeMask {
    width: u32,
    height: u32,
    reveal_levels: Vec<u32>,
}

#[derive(Debug)]
pub(crate) struct Wipe {
    transition: WipeTransition,
    depth: u32,
    border: u32,
    invert: bool,
    mask: Option<WipeMask>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WipeFrame<'a> {
    reveal_levels: &'a [u32],
    width: usize,
    levels: i64,
    // the level at and below which the outgoing picture is gone
    gone_level: i64,
    border: i64,
    invert: bool,
}

impl WipeFrame<'_> {
    // 255 where the outgoing picture is untouched, 0 where the incoming one has replaced it
    pub(crate) fn outgoing_opacity(&self, x: usize, y: usize) -> u8 {
        let level = i64::from(self.reveal_levels[y * self.width + x]);
        let level = match self.invert {
            true => (self.levels - level).min(self.levels - 1),
            false => level,
        };
        let above = level - self.gone_level;
        match self.border {
            0 if above >= 0 => u8::MAX,
            0 => 0,
            border => (above * i64::from(u8::MAX) / border).clamp(0, i64::from(u8::MAX)) as u8,
        }
    }
}

impl Wipe {
    pub(crate) fn new() -> Self {
        Self {
            transition: WIPE_TRANSITIONS[0],
            depth: DEFAULT_DEPTH,
            border: 0,
            invert: false,
            mask: None,
        }
    }

    pub(crate) fn set_transition(&mut self, transition: WipeTransition) {
        self.transition = transition;
        self.mask = None;
    }

    fn levels(&self) -> u32 {
        1 << self.depth
    }

    fn rendered_mask(&self, width: u32, height: u32) -> WipeMask {
        let levels = self.levels();
        let aspect = f64::from(width) / f64::from(height);
        let rows = (0..height).map(|row| f64::from(row) / f64::from(height));
        let reveal_levels = rows
            .flat_map(|y| {
                (0..width).map(move |column| WipePoint {
                    x: f64::from(column) / f64::from(width),
                    y,
                    aspect,
                })
            })
            .map(|point| {
                let level = (self.transition.reveal_time)(point) * f64::from(levels);
                (level as u32).min(levels - 1)
            })
            .collect();
        WipeMask {
            width,
            height,
            reveal_levels,
        }
    }

    pub(crate) fn at(&mut self, position: f64, width: u32, height: u32) -> WipeFrame<'_> {
        let mask = self
            .mask
            .take()
            .filter(|mask| (mask.width, mask.height) == (width, height))
            .unwrap_or_else(|| self.rendered_mask(width, height));
        let border = i64::from(self.border);
        let levels = i64::from(self.levels());
        let travel = (levels + border) as f64;
        WipeFrame {
            width: width as usize,
            levels,
            gone_level: (position * travel) as i64 - border,
            border,
            invert: self.invert,
            reveal_levels: &self.mask.insert(mask).reveal_levels,
        }
    }

    // `None` when `name` is not a wipe property
    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        let ranged = |low: u32, high: u32| {
            let number = value.as_int().ok_or(PropError::Type)?;
            u32::try_from(number)
                .ok()
                .filter(|number| (low..=high).contains(number))
                .ok_or(PropError::Value)
        };
        let applied = match name {
            "type" => value
                .as_str()
                .ok_or(PropError::Type)
                .and_then(|name| WipeTransition::named(name).ok_or(PropError::Value))
                .map(|transition| self.set_transition(transition)),
            "depth" => ranged(1, MAX_DEPTH).map(|depth| {
                self.depth = depth;
                self.mask = None;
            }),
            "border" => ranged(0, i32::MAX as u32).map(|border| self.border = border),
            "invert" => value
                .as_bool()
                .ok_or(PropError::Type)
                .map(|invert| self.invert = invert),
            _ => return None,
        };
        Some(applied)
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "type" => PropValue::Str(self.transition.name.into()),
            "depth" => PropValue::Int(self.depth.into()),
            "border" => PropValue::Int(self.border.into()),
            "invert" => PropValue::Bool(self.invert),
            _ => return None,
        })
    }
}

pub(crate) const TYPE_PROPERTY: PropertySpec = PropertySpec::new(
    "type",
    PropKind::Str,
    "shape of the wipe, by name or number",
)
.with_enum_values(WIPE_NAMES_AND_NUMBERS)
.with_default("bar-wipe-lr");
pub(crate) const BORDER_PROPERTY: PropertySpec = PropertySpec::new(
    "border",
    PropKind::Int,
    "width of the blended edge, in mask levels, of which there are 2 to the power of depth",
)
.with_range("0", "2147483647")
.with_default("0");
pub(crate) const DEPTH_PROPERTY: PropertySpec =
    PropertySpec::new("depth", PropKind::Int, "depth of the mask in bits")
        .with_range("1", "24")
        .with_default("16");
pub(crate) const INVERT_PROPERTY: PropertySpec = PropertySpec::new(
    "invert",
    PropKind::Bool,
    "run the wipe over the mask backwards",
)
.with_default("false");
