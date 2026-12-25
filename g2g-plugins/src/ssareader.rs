// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use crate::subparse::{legacy_alignment, strip_prefix_ci};

const MAX_COLUMNS: usize = 64;

// what the lines of a section without a Format line contain
const STYLE_COLUMNS: &str = "Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, \
    OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, \
    Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding";
const LEGACY_STYLE_COLUMNS: &str = "Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, \
    TertiaryColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, \
    MarginR, MarginV, AlphaLevel, Encoding";
const EVENT_COLUMNS: &str =
    "Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text";

#[derive(Debug, Clone)]
pub(crate) struct Columns(Vec<String>);

impl Columns {
    pub(crate) fn parse(names: &str) -> Self {
        let names = names.split(',').take(MAX_COLUMNS);
        Self(names.map(|name| name.trim().into()).collect())
    }

    pub(crate) fn fields<'columns, 'line>(
        &'columns self,
        line: &'line str,
    ) -> Fields<'columns, 'line> {
        Fields {
            columns: self,
            // the last column of an event is its text, which has commas of its own
            values: line.splitn(self.0.len(), ',').collect(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Fields<'columns, 'line> {
    columns: &'columns Columns,
    values: Vec<&'line str>,
}

impl<'line> Fields<'_, 'line> {
    pub(crate) fn raw(&self, name: &str) -> Option<&'line str> {
        let mut columns = self.columns.0.iter();
        let column = columns.position(|column| column.eq_ignore_ascii_case(name))?;
        self.values.get(column).copied()
    }

    pub(crate) fn value(&self, name: &str) -> Option<&'line str> {
        self.raw(name).map(str::trim)
    }

    pub(crate) fn margins(&self) -> SsaMargins {
        let margin = |name| self.value(name).and_then(parse_positive).unwrap_or(0);
        SsaMargins {
            left: margin("MarginL"),
            right: margin("MarginR"),
            vertical: margin("MarginV"),
        }
    }
}

// 0 stands for unset in both SSA and ASS
pub(crate) fn parse_positive(value: &str) -> Option<u32> {
    value.trim().parse::<u32>().ok().filter(|value| *value != 0)
}

// in script pixels, `vertical` from the edge the alignment anchors to
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SsaMargins {
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) vertical: u32,
}

impl SsaMargins {
    pub(crate) fn or(self, style: SsaMargins) -> SsaMargins {
        let or = |margin, inherited| if margin != 0 { margin } else { inherited };
        SsaMargins {
            left: or(self.left, style.left),
            right: or(self.right, style.right),
            vertical: or(self.vertical, style.vertical),
        }
    }
}

pub(crate) fn numpad_alignment(value: u8) -> Option<u8> {
    (1..=9).contains(&value).then_some(value)
}

// scripts converted from SSA put a star in front of a style name
pub(crate) fn style_key(name: &str) -> String {
    name.trim().trim_start_matches('*').to_ascii_lowercase()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    ScriptInfo,
    Styles { is_legacy: bool },
    Events,
    Other,
}

#[derive(Debug)]
pub(crate) enum SsaLine<'reader, 'line> {
    Info {
        name: &'line str,
        value: &'line str,
    },
    Style {
        name: String,
        alignment: Option<u8>,
        fields: Fields<'reader, 'line>,
    },
    Dialogue(Fields<'reader, 'line>),
}

#[derive(Debug, Clone)]
pub(crate) struct SsaReader {
    section: Section,
    style_columns: Option<Columns>,
    event_columns: Columns,
}

impl Default for SsaReader {
    fn default() -> Self {
        Self {
            section: Section::Other,
            style_columns: None,
            event_columns: Columns::parse(EVENT_COLUMNS),
        }
    }
}

impl SsaReader {
    pub(crate) fn feed_line<'line>(&mut self, line: &'line str) -> Option<SsaLine<'_, 'line>> {
        let line = line.trim();
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            self.enter_section(name.trim());
            return None;
        }
        match self.section {
            Section::ScriptInfo => {
                let (name, value) = line.split_once(':')?;
                Some(SsaLine::Info {
                    name: name.trim(),
                    value: value.trim(),
                })
            }
            Section::Styles { is_legacy } => self.read_style(line, is_legacy),
            Section::Events => {
                if let Some(names) = strip_prefix_ci(line, "Format:") {
                    self.event_columns = Columns::parse(names);
                    return None;
                }
                let values = strip_prefix_ci(line, "Dialogue:")?;
                Some(SsaLine::Dialogue(self.event_columns.fields(values)))
            }
            Section::Other => None,
        }
    }

    fn enter_section(&mut self, name: &str) {
        self.section = if name.eq_ignore_ascii_case("Script Info") {
            Section::ScriptInfo
        } else if name.eq_ignore_ascii_case("Events") {
            Section::Events
        } else if name.to_ascii_lowercase().ends_with("styles") {
            Section::Styles {
                is_legacy: !name.contains('+'),
            }
        } else {
            Section::Other
        };
    }

    fn read_style<'line>(
        &mut self,
        line: &'line str,
        is_legacy: bool,
    ) -> Option<SsaLine<'_, 'line>> {
        if let Some(names) = strip_prefix_ci(line, "Format:") {
            self.style_columns = Some(Columns::parse(names));
            return None;
        }
        let values = strip_prefix_ci(line, "Style:")?;
        let columns = self.style_columns.get_or_insert_with(|| {
            Columns::parse(if is_legacy {
                LEGACY_STYLE_COLUMNS
            } else {
                STYLE_COLUMNS
            })
        });
        let fields = columns.fields(values);
        let alignment = fields.value("Alignment").and_then(|value| {
            let value = value.parse().ok()?;
            if is_legacy {
                legacy_alignment(value)
            } else {
                numpad_alignment(value)
            }
        });
        Some(SsaLine::Style {
            name: style_key(fields.value("Name")?),
            alignment,
            fields,
        })
    }
}

// drawing mode turns the text after the block into vector commands
pub(crate) fn drawing_mode_after(block: &str) -> Option<bool> {
    let mut scales = block
        .split('\\')
        .filter_map(|tag| tag.trim().strip_prefix('p')?.parse::<u32>().ok());
    scales.next_back().map(|scale| scale > 0)
}
