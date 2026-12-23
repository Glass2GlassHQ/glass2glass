// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata,
    FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, Rate,
    RawVideoFormat, VideoCodec,
};
use resvg::tiny_skia::Transform;

use crate::stillframe::MAX_ENCODED_BYTES;
use crate::stillimage::StillImageOutput;
use crate::videofx::any_geometry;

const CLOSING_TAGS: [&[u8]; 2] = [b"</svg>", b"</svg:svg>"];

/// # Example
///
/// ```no_run
/// use g2g_plugins::rsvgdec::RsvgDec;
///
/// let decoder = RsvgDec::new();
/// ```
#[derive(Debug)]
pub struct RsvgDec {
    framerate: Option<Rate>,
    document: Vec<u8>,
    // parsed in vain, where a buffer ended at the closing tag of a nested element
    parsed_in_vain: usize,
    timing: FrameTiming,
    output: StillImageOutput,
}

impl Default for RsvgDec {
    fn default() -> Self {
        Self::new()
    }
}

impl RsvgDec {
    pub fn new() -> Self {
        Self {
            framerate: None,
            document: Vec::new(),
            parsed_in_vain: 0,
            timing: FrameTiming::default(),
            output: StillImageOutput::default(),
        }
    }

    fn input_template() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Svg,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn take(&mut self, bytes: &[u8], timing: FrameTiming) -> Result<(), G2gError> {
        if self.document.len().saturating_add(bytes.len()) > MAX_ENCODED_BYTES {
            return Err(G2gError::CapsMismatch);
        }
        if self.document.is_empty() {
            self.timing = timing;
        }
        self.document.extend_from_slice(bytes);
        Ok(())
    }

    fn may_be_complete(&self) -> bool {
        let document = self.document.trim_ascii_end();
        document.len() + self.parsed_in_vain <= MAX_ENCODED_BYTES
            && CLOSING_TAGS.iter().any(|tag| document.ends_with(tag))
    }

    fn reset(&mut self) {
        self.document = Vec::new();
        self.parsed_in_vain = 0;
    }

    async fn push_picture(
        &mut self,
        tree: &resvg::usvg::Tree,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        self.reset();
        let rounded = |side: f32| side.round().max(1.0) as u32;
        let (width, height) = (rounded(tree.size().width()), rounded(tree.size().height()));
        let picture =
            crate::svgimage::render_premultiplied(tree, Transform::identity(), (width, height))?;
        let framerate = self.framerate.as_ref().ok_or(G2gError::NotConfigured)?;
        self.output
            .push_rgba(
                out,
                picture.take_demultiplied(),
                width,
                height,
                framerate,
                self.timing,
            )
            .await
    }
}

impl AsyncElement for RsvgDec {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SVG image decoder",
            "Codec/Decoder/Image",
            "Draws an SVG document as an RGBA picture",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&Self::input_template())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::CompressedVideo {
                codec: VideoCodec::Svg,
                width,
                height,
                framerate,
                ..
            } => CapsSet::one(Caps::RawVideo {
                format: RawVideoFormat::Rgba8,
                width: width.clone(),
                height: height.clone(),
                framerate: framerate.clone(),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
            }),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::CompressedVideo {
            codec: VideoCodec::Svg,
            framerate,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        self.framerate = Some(framerate.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.take(bytes, frame.timing)?;
                    if self.may_be_complete() {
                        match crate::svgimage::parse(&self.document) {
                            Ok(tree) => self.push_picture(&tree, out).await?,
                            Err(_) => self.parsed_in_vain += self.document.len(),
                        }
                    }
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    self.reset();
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Eos => {
                    if !self.document.trim_ascii().is_empty() {
                        let tree = crate::svgimage::parse(&self.document)?;
                        self.push_picture(&tree, out).await?;
                    }
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for RsvgDec {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_template())),
            PadTemplate::source(CapsSet::one(any_geometry(RawVideoFormat::Rgba8))),
        ])
    }
}
