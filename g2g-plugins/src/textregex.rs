// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use g2g_core::caps_parse::GstStructure;
use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    HardwareError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec,
};
use regex::{Regex, RegexBuilder};
use regex_automata::hybrid::dfa::{Cache, DFA};
use regex_automata::util::syntax;
use regex_automata::{Input, MatchError};

use crate::subparse::{frame_with_text, utf8_text};

const TEXTREGEX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "commands",
        PropKind::Str,
        "what to do to the text, in order: \
         <[replace-all, pattern=\"a regular expression\", replacement=\"its replacement\"], ...>. \
         A command also takes unicode, case-insensitive, multi-line, dot-matches-new-line, crlf, \
         swap-greed, ignore-whitespace and octal, each a boolean, line-terminator, size-limit, \
         dfa-size-limit and nest-limit",
    )
    .with_default("<>"),
    PropertySpec::new(
        "multi-buffer-mode",
        PropKind::Str,
        "disabled, or compress to hold back cues of a word each while a pattern of several words \
         can still match, and send them as one cue",
    )
    .with_enum_values("disabled | compress")
    .with_default("disabled"),
];

#[derive(Debug, Clone, Copy)]
struct RegexOptions {
    unicode: bool,
    case_insensitive: bool,
    multi_line: bool,
    dot_matches_new_line: bool,
    crlf: bool,
    swap_greed: bool,
    ignore_whitespace: bool,
    octal: bool,
    line_terminator: u8,
    size_limit: Option<usize>,
    dfa_size_limit: Option<usize>,
    nest_limit: Option<u32>,
}

impl Default for RegexOptions {
    fn default() -> Self {
        Self {
            unicode: true,
            case_insensitive: false,
            multi_line: false,
            dot_matches_new_line: false,
            crlf: false,
            swap_greed: false,
            ignore_whitespace: false,
            octal: false,
            line_terminator: b'\n',
            size_limit: None,
            dfa_size_limit: None,
            nest_limit: None,
        }
    }
}

impl RegexOptions {
    fn regex(&self, pattern: &str) -> Option<Regex> {
        let mut builder = RegexBuilder::new(pattern);
        builder
            .unicode(self.unicode)
            .case_insensitive(self.case_insensitive)
            .multi_line(self.multi_line)
            .dot_matches_new_line(self.dot_matches_new_line)
            .crlf(self.crlf)
            .swap_greed(self.swap_greed)
            .ignore_whitespace(self.ignore_whitespace)
            .octal(self.octal)
            .line_terminator(self.line_terminator);
        if let Some(limit) = self.size_limit {
            builder.size_limit(limit);
        }
        if let Some(limit) = self.dfa_size_limit {
            builder.dfa_size_limit(limit);
        }
        if let Some(limit) = self.nest_limit {
            builder.nest_limit(limit);
        }
        builder.build().ok()
    }

    // matches from the start of the text on, behind the rest of a word
    fn prefix_dfa(&self, pattern: &str) -> Option<DFA> {
        let syntax = syntax::Config::new()
            .unicode(self.unicode)
            .case_insensitive(self.case_insensitive)
            .multi_line(self.multi_line)
            .dot_matches_new_line(self.dot_matches_new_line)
            .crlf(self.crlf)
            .swap_greed(self.swap_greed)
            .ignore_whitespace(self.ignore_whitespace)
            .octal(self.octal)
            .line_terminator(self.line_terminator);
        DFA::builder()
            .syntax(syntax)
            .build(&alloc::format!("^[[:^blank:]]*(?:{pattern})"))
            .ok()
    }
}

#[derive(Debug)]
struct ReplaceAll {
    regex: Regex,
    prefix_dfa: DFA,
    prefix_cache: Cache,
    replacement: String,
}

impl ReplaceAll {
    fn of(structure: &GstStructure) -> Option<Self> {
        if !matches!(&*structure.name, "replace-all" | "replace_all") {
            return None;
        }
        let mut pattern = None;
        let mut replacement = None;
        let mut options = RegexOptions::default();
        for (name, value) in &structure.fields {
            let flag = match &**name {
                "pattern" => {
                    pattern = Some(value);
                    continue;
                }
                "replacement" => {
                    replacement = Some(value);
                    continue;
                }
                "line-terminator" => {
                    options.line_terminator = value.parse().ok()?;
                    continue;
                }
                "size-limit" => {
                    options.size_limit = Some(value.parse().ok()?);
                    continue;
                }
                "dfa-size-limit" => {
                    options.dfa_size_limit = Some(value.parse().ok()?);
                    continue;
                }
                "nest-limit" => {
                    options.nest_limit = Some(value.parse().ok()?);
                    continue;
                }
                "unicode" => &mut options.unicode,
                "case-insensitive" => &mut options.case_insensitive,
                "multi-line" => &mut options.multi_line,
                "dot-matches-new-line" => &mut options.dot_matches_new_line,
                "crlf" => &mut options.crlf,
                "swap-greed" => &mut options.swap_greed,
                "ignore-whitespace" => &mut options.ignore_whitespace,
                "octal" => &mut options.octal,
                _ => return None,
            };
            *flag = value.to_ascii_lowercase().parse().ok()?;
        }
        let pattern = pattern?;
        let prefix_dfa = options.prefix_dfa(pattern)?;
        Some(Self {
            regex: options.regex(pattern)?,
            prefix_cache: prefix_dfa.create_cache(),
            prefix_dfa,
            replacement: replacement?.clone(),
        })
    }

    fn apply(&self, text: &mut String) {
        if let Cow::Owned(replaced) = self.regex.replace_all(text, &*self.replacement) {
            *text = replaced;
        }
    }

    fn can_match_more(&mut self, text: &str) -> Result<bool, MatchError> {
        let mut rest = text.as_bytes();
        loop {
            match find_prefix(&self.prefix_dfa, &mut self.prefix_cache, rest)? {
                Prefix::Unfinished => return Ok(true),
                Prefix::EndsAt(end) if end > 0 => rest = &rest[end..],
                Prefix::EndsAt(_) | Prefix::NoMatch => return Ok(false),
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Prefix {
    // more text can still make or lengthen a match
    Unfinished,
    EndsAt(usize),
    NoMatch,
}

fn find_prefix(dfa: &DFA, cache: &mut Cache, text: &[u8]) -> Result<Prefix, MatchError> {
    let mut state = dfa
        .start_state_forward(cache, &Input::new(text))
        .map_err(|_| MatchError::gave_up(0))?;
    let mut match_end = None;
    for (at, byte) in text.iter().enumerate() {
        state = dfa
            .next_state(cache, state, *byte)
            .map_err(|_| MatchError::gave_up(at))?;
        if state.is_match() {
            // regex-automata reports a match one byte after its end
            match_end = Some(at);
        } else if state.is_dead() || (state.is_quit() && match_end.is_some()) {
            return Ok(match_end.map_or(Prefix::NoMatch, Prefix::EndsAt));
        } else if state.is_quit() {
            return Err(MatchError::quit(*byte, at));
        }
    }
    Ok(Prefix::Unfinished)
}

#[derive(Debug)]
struct HeldCues {
    text: String,
    last: Frame,
}

#[derive(Debug, Default)]
pub struct TextRegex {
    commands: Vec<ReplaceAll>,
    commands_text: Option<String>,
    compress: bool,
    held: Option<HeldCues>,
    configured: bool,
}

impl TextRegex {
    pub fn new() -> Self {
        Self::default()
    }

    // the cue to send, or `None` while a pattern can still match over the next one
    fn compressed(&mut self, frame: Frame, text: &str) -> Result<Option<Frame>, G2gError> {
        let mut joined = match self.held.take() {
            Some(held) => held.text,
            None => String::new(),
        };
        joined.push_str(text);
        // the cue after this one is a new word
        joined.push(' ');
        let mut replaced = joined.clone();
        for command in &mut self.commands {
            let can_match_more = command.can_match_more(&replaced).map_err(|error| {
                g2g_core::g2g_error!(
                    g2g_core::log::Target::category("regex"),
                    "no prefix match in {replaced:?}: {error}"
                );
                G2gError::Hardware(HardwareError::Other)
            })?;
            if can_match_more {
                self.held = Some(HeldCues {
                    text: joined,
                    last: frame,
                });
                return Ok(None);
            }
            command.apply(&mut replaced);
        }
        // a match can take the space with it
        if replaced.ends_with(' ') {
            replaced.pop();
        }
        Ok(Some(frame_with_text(&frame, frame.timing, replaced)))
    }

    fn take_held(&mut self) -> Option<Frame> {
        let HeldCues { mut text, last } = self.held.take()?;
        text.pop();
        for command in &self.commands {
            command.apply(&mut text);
        }
        Some(frame_with_text(&last, last.timing, text))
    }
}

impl AsyncElement for TextRegex {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if *upstream_caps != utf8_text() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::one(utf8_text()))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.intercept_caps(absolute_caps)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Regular expression processor",
            "Text/Filter",
            "Replaces what regular expressions match in text cues",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TEXTREGEX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let value = value.as_str().ok_or(PropError::Type)?;
        match name {
            "commands" => {
                let structures = GstStructure::parse_array(value).ok_or(PropError::Value)?;
                let commands = structures.iter().map(ReplaceAll::of);
                self.commands = commands.collect::<Option<_>>().ok_or(PropError::Value)?;
                self.commands_text = Some(value.into());
            }
            "multi-buffer-mode" => {
                self.compress = match value {
                    "disabled" => false,
                    "compress" => true,
                    _ => return Err(PropError::Value),
                }
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "commands" => {
                let text = self.commands_text.as_deref().unwrap_or("<>");
                Some(PropValue::Str(text.into()))
            }
            "multi-buffer-mode" => {
                let mode = if self.compress {
                    "compress"
                } else {
                    "disabled"
                };
                Some(PropValue::Str(mode.into()))
            }
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let mut text = String::from_utf8_lossy(bytes).into_owned();
                    let sent = if self.compress {
                        self.compressed(frame, &text)?
                    } else {
                        for command in &self.commands {
                            command.apply(&mut text);
                        }
                        Some(frame_with_text(&frame, frame.timing, text))
                    };
                    if let Some(frame) = sent {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                    }
                }
                // the held text covers it
                PipelinePacket::Gap { .. } if self.held.is_some() => {}
                PipelinePacket::Flush => {
                    self.held = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Eos => {
                    if let Some(frame) = self.take_held() {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                    }
                }
                PipelinePacket::Segment(segment) => {
                    if let Some(frame) = self.take_held() {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                    }
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for TextRegex {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(utf8_text())),
            PadTemplate::source(CapsSet::one(utf8_text())),
        ])
    }
}
