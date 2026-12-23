// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::{ElementSeekRoute, SeekController};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket,
};

use crate::ac4::Ac4Header;
use crate::compressed_audio_passthrough::{pad_templates, passthrough_caps, require_format};
use crate::syncframeparser::SyncFrameParser;

const PARSED_FORMATS: &[AudioFormat] = &[AudioFormat::Ac4];

/// # Example
///
/// ```no_run
/// use g2g_plugins::ac4parse::Ac4Parse;
///
/// // gst-launch equivalent: filesrc location=a.ac4 ! ac4parse ! mp4mux ! filesink location=a.mp4
/// let parser = Ac4Parse::new();
/// ```
#[derive(Debug, Default)]
pub struct Ac4Parse {
    configured: bool,
    parser: SyncFrameParser<Ac4Header>,
}

impl Ac4Parse {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AsyncElement for Ac4Parse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.parser.set_seek(app, upstream);
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        require_format(PARSED_FORMATS, upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(passthrough_caps(PARSED_FORMATS))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        require_format(PARSED_FORMATS, absolute_caps)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "AC-4 parser",
            "Codec/Parser/Audio",
            "Splits an AC-4 stream into frames and refines caps",
            crate::AARON_BOXER,
        )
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
            let element = short_type_name::<Self>();
            self.parser.process(element, packet, out).await
        })
    }
}

impl PadTemplates for Ac4Parse {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates(PARSED_FORMATS)
    }
}
