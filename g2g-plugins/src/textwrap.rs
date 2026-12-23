// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::query::LatencyReport;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::subparse::{frame_with_text, utf8_text};

// the width of a CEA-608 row
const DEFAULT_COLUMNS: u32 = 32;

const TEXTWRAP_PROPS: &[PropertySpec] = &[
    PropertySpec::new("columns", PropKind::Uint, "most columns of a line")
        .with_range("1", "4294967295")
        .with_default("32"),
    PropertySpec::new(
        "lines",
        PropKind::Uint,
        "most lines of an output cue, where a longer text becomes several cues that share its \
         duration by their word counts, or 0 for one cue whatever its length. A cue without a \
         duration is not divided",
    )
    .with_range("0", "4294967295")
    .with_default("0"),
    PropertySpec::new(
        "accumulate-time",
        PropKind::Uint,
        "nanoseconds of input joined into full lines before a cue goes out, or 0 to wrap each \
         cue on its own. It adds as much latency",
    )
    .with_range("0", "18446744073709551614")
    .with_default("0"),
];

#[derive(Debug)]
struct Accumulated {
    text: String,
    start_ns: u64,
    end_ns: u64,
}

impl Accumulated {
    fn take_cue(&mut self, text: String) -> WrappedCue {
        let start_ns = core::mem::replace(&mut self.start_ns, self.end_ns);
        WrappedCue {
            text,
            pts_ns: start_ns,
            duration_ns: self.end_ns.saturating_sub(start_ns),
        }
    }
}

#[derive(Debug)]
struct WrappedCue {
    text: String,
    pts_ns: u64,
    duration_ns: u64,
}

#[derive(Debug)]
pub struct TextWrap {
    columns: u32,
    lines: u32,
    accumulate_time_ns: u64,
    accumulated: Option<Accumulated>,
    sequence: u64,
    configured: bool,
}

impl Default for TextWrap {
    fn default() -> Self {
        Self::new()
    }
}

impl TextWrap {
    pub fn new() -> Self {
        Self {
            columns: DEFAULT_COLUMNS,
            lines: 0,
            accumulate_time_ns: 0,
            accumulated: None,
            sequence: 0,
            configured: false,
        }
    }

    fn cues_of(&self, text: &str, timing: &FrameTiming) -> Vec<WrappedCue> {
        let wrapped = textwrap::fill(text, self.columns as usize);
        let words = wrapped.split_whitespace().count() as u64;
        if self.lines == 0 || words == 0 || timing.duration_ns == 0 {
            return Vec::from([WrappedCue {
                text: wrapped,
                pts_ns: timing.pts_ns,
                duration_ns: timing.duration_ns,
            }]);
        }
        let word_ns = timing.duration_ns / words;
        let lines: Vec<&str> = wrapped.lines().collect();
        let mut pts_ns = timing.pts_ns;
        lines
            .chunks(self.lines as usize)
            .map(|lines| {
                let text = lines.join("\n");
                let duration_ns = word_ns * text.split_whitespace().count() as u64;
                let start_ns = pts_ns;
                pts_ns = pts_ns.saturating_add(duration_ns);
                WrappedCue {
                    text,
                    pts_ns: start_ns,
                    duration_ns,
                }
            })
            .collect()
    }

    fn take_accumulated(&mut self) -> Option<WrappedCue> {
        let mut accumulated = self.accumulated.take()?;
        let text = core::mem::take(&mut accumulated.text);
        (!text.is_empty()).then(|| accumulated.take_cue(text))
    }

    fn take_accumulated_by(&mut self, time_ns: u64) -> Option<WrappedCue> {
        let started_ns = self.accumulated.as_ref()?.start_ns;
        if started_ns.saturating_add(self.accumulate_time_ns) > time_ns {
            return None;
        }
        self.take_accumulated()
    }

    fn accumulate(&mut self, text: &str, pts_ns: u64, duration_ns: u64) -> Vec<WrappedCue> {
        let mut cues = Vec::from_iter(self.take_accumulated_by(pts_ns));
        let end_ns = pts_ns.saturating_add(duration_ns);
        let words = text.split_whitespace().count() as u64;
        if words == 0 && self.accumulated.is_none() {
            return cues;
        }
        let word_ns = duration_ns.checked_div(words).unwrap_or(0);
        let mut accumulated = self.accumulated.take().unwrap_or(Accumulated {
            text: String::new(),
            start_ns: pts_ns,
            end_ns: pts_ns,
        });
        accumulated.end_ns = pts_ns;
        for word in text.split_whitespace() {
            let is_punctuation = matches!(word, "." | "," | "?" | "!" | ";" | ":");
            if !accumulated.text.is_empty() && !is_punctuation {
                accumulated.text.push(' ');
            }
            accumulated.text.push_str(word);
            // no character is wider than its UTF-8 bytes
            if accumulated.text.len() > self.columns as usize {
                let lines = textwrap::wrap(&accumulated.text, self.columns as usize);
                let mut chunks: Vec<String> = lines
                    .chunks(self.lines.max(1) as usize)
                    .map(|lines| lines.join("\n"))
                    .collect();
                let unfinished = chunks.pop().unwrap_or_default();
                cues.extend(chunks.into_iter().map(|text| accumulated.take_cue(text)));
                accumulated.text = unfinished;
            }
            accumulated.end_ns = accumulated.end_ns.saturating_add(word_ns);
        }
        accumulated.end_ns = end_ns;
        self.accumulated = Some(accumulated);
        cues.extend(self.take_accumulated_by(end_ns));
        cues
    }

    async fn push_cues(
        &mut self,
        out: &mut dyn OutputSink,
        cues: impl IntoIterator<Item = WrappedCue>,
        source: Option<&Frame>,
    ) -> Result<(), G2gError> {
        for cue in cues {
            let timing = FrameTiming {
                pts_ns: cue.pts_ns,
                duration_ns: cue.duration_ns,
                ..source.map(|frame| frame.timing).unwrap_or_default()
            };
            let mut frame = match source {
                Some(source) => frame_with_text(source, timing, cue.text),
                None => Frame::from_system_bytes(cue.text.into_bytes(), timing, 0),
            };
            frame.sequence = self.sequence;
            self.sequence += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl AsyncElement for TextWrap {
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

    fn latency(&self) -> LatencyReport {
        if self.accumulate_time_ns == 0 {
            LatencyReport::ZERO
        } else {
            LatencyReport::buffered(self.accumulate_time_ns, None)
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Text wrapper",
            "Text/Filter",
            "Breaks text cues into lines of at most a number of columns",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TEXTWRAP_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let value = value.as_uint().ok_or(PropError::Type)?;
        match name {
            "columns" => {
                let columns = u32::try_from(value).map_err(|_| PropError::Value)?;
                if columns == 0 {
                    return Err(PropError::Value);
                }
                self.columns = columns;
            }
            "lines" => self.lines = u32::try_from(value).map_err(|_| PropError::Value)?,
            "accumulate-time" => self.accumulate_time_ns = value,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "columns" => Some(PropValue::Uint(self.columns.into())),
            "lines" => Some(PropValue::Uint(self.lines.into())),
            "accumulate-time" => Some(PropValue::Uint(self.accumulate_time_ns)),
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
                    let text = String::from_utf8_lossy(bytes);
                    let timing = &frame.timing;
                    if self.accumulate_time_ns != 0 {
                        let cues = self.accumulate(&text, timing.pts_ns, timing.duration_ns);
                        return self.push_cues(out, cues, None).await;
                    }
                    let cues = self.cues_of(&text, timing);
                    self.push_cues(out, cues, Some(&frame)).await
                }
                PipelinePacket::Gap {
                    pts_ns,
                    duration_ns,
                } if self.accumulated.is_some() => {
                    let cues = self.accumulate("", pts_ns, duration_ns);
                    self.push_cues(out, cues, None).await
                }
                PipelinePacket::Eos => {
                    let last = self.take_accumulated();
                    self.push_cues(out, last, None).await
                }
                PipelinePacket::Segment(segment) => {
                    let last = self.take_accumulated();
                    self.push_cues(out, last, None).await?;
                    out.push(PipelinePacket::Segment(segment)).await.map(|_| ())
                }
                other => {
                    if matches!(other, PipelinePacket::Flush) {
                        self.accumulated = None;
                    }
                    out.push(other).await.map(|_| ())
                }
            }
        })
    }
}

impl PadTemplates for TextWrap {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(utf8_text())),
            PadTemplate::source(CapsSet::one(utf8_text())),
        ])
    }
}
