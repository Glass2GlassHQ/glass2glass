// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, TextFormat,
};

use crate::subenc::{CueWriter, DURATION_PROP, TIMESTAMP_PROP};
use crate::subparse::{ttml_document, ttml_paragraph};

#[derive(Debug, Default)]
pub struct TtmlEnc {
    writer: CueWriter,
    // one document for the whole stream at its end, not one per cue
    single_document: bool,
    paragraphs: Vec<String>,
    // from the first cue's start to the last end, only the start and duration are set
    document_timing: FrameTiming,
}

impl TtmlEnc {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_timestamp_offset(mut self, offset_ns: i64) -> Self {
        self.writer.set_timestamp_offset(offset_ns);
        self
    }

    pub fn with_duration_offset(mut self, offset_ns: i64) -> Self {
        self.writer.set_duration_offset(offset_ns);
        self
    }

    fn collect_paragraph(&mut self, frame: &Frame) -> Result<(), G2gError> {
        let bytes = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        let window = self.writer.cue_window(&frame.timing);
        let text = String::from_utf8_lossy(bytes);
        let paragraph = ttml_paragraph(window.start, window.end, &text);
        if paragraph.is_empty() {
            return Ok(());
        }
        let timing = &mut self.document_timing;
        let end_ns = timing.pts_ns.saturating_add(timing.duration_ns);
        if self.paragraphs.is_empty() {
            timing.pts_ns = window.start;
        }
        timing.duration_ns = end_ns.max(window.end).saturating_sub(timing.pts_ns);
        self.paragraphs.push(paragraph);
        Ok(())
    }

    pub(crate) fn input_caps() -> Caps {
        Caps::Text {
            format: TextFormat::Utf8,
        }
    }

    pub(crate) fn output_caps() -> Caps {
        Caps::Text {
            format: TextFormat::Ttml,
        }
    }
}

impl AsyncElement for TtmlEnc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if *upstream_caps == Self::input_caps() {
            Ok(upstream_caps.clone())
        } else {
            Err(G2gError::CapsMismatch)
        }
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| {
            if *input == TtmlEnc::input_caps() {
                CapsSet::one(TtmlEnc::output_caps())
            } else {
                CapsSet::from_alternatives(Vec::new())
            }
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if *absolute_caps != Self::input_caps() {
            return Err(G2gError::CapsMismatch);
        }
        self.writer.configure();
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "TTML subtitle encoder",
            "Codec/Encoder/Subtitle",
            "Writes each timed UTF-8 cue as an IMSC1 TTML document",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TTMLENC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "single-document" => {
                self.single_document = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => self.writer.set_property(name, value),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "single-document" => Some(PropValue::Bool(self.single_document)),
            _ => self.writer.get_property(name),
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.writer.is_configured() {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) if self.single_document => {
                    self.collect_paragraph(&frame)
                }
                PipelinePacket::DataFrame(frame) => {
                    self.writer
                        .push_cue_block(out, &frame, TextFormat::Ttml)
                        .await
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.writer
                        .forward_output_caps(out, caps, &Self::output_caps())
                        .await
                }
                PipelinePacket::Eos if self.single_document => {
                    let document = ttml_document(&self.paragraphs.join("\n"));
                    self.writer
                        .push_text(out, document, self.document_timing, 0, Self::output_caps())
                        .await
                }
                PipelinePacket::Eos => Ok(()),
                other => out.push(other).await.map(|_| ()),
            }
        })
    }
}

static TTMLENC_PROPS: &[PropertySpec] = &[
    TIMESTAMP_PROP,
    DURATION_PROP,
    PropertySpec::new(
        "single-document",
        PropKind::Bool,
        "write every cue into one TTML document at the end of the stream, the form of a .ttml file (false = a document per cue, the form of an MP4 stpp track)",
    )
    .with_default("false"),
];

impl PadTemplates for TtmlEnc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(CapsSet::one(Self::output_caps())),
        ])
    }
}
