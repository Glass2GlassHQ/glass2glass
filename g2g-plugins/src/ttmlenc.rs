// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropValue, PropertySpec,
    TextFormat,
};

use crate::subenc::{CueWriter, SUBTITLE_ENC_PROPS};

#[derive(Debug, Default)]
pub struct TtmlEnc {
    writer: CueWriter,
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
        SUBTITLE_ENC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.writer.set_property(name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.writer.get_property(name)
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
                PipelinePacket::Eos => Ok(()),
                other => out.push(other).await.map(|_| ()),
            }
        })
    }
}

impl PadTemplates for TtmlEnc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(CapsSet::one(Self::output_caps())),
        ])
    }
}
