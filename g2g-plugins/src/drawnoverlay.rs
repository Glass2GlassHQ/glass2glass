// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use g2g_core::meta::MetaRequests;
use g2g_core::{
    AllocationParams, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim,
    ElementMetadata, Frame, G2gError, OutputSink, OverlayCompositionMeta, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropValue, PropertySpec, Rate,
};

use crate::overlaycomposition::{stack_on_frame, OverlayComposition, BLENDED_FORMATS};
use crate::videofx::{any_geometry, pad_templates_for};

#[derive(Debug, Clone, PartialEq)]
pub struct DrawnPicture {
    pub width: u32,
    pub height: u32,
    pub framerate: Rate,
}

pub trait OverlayDrawing: core::fmt::Debug + Send + 'static {
    const LOG_CATEGORY: &'static str;
    const METADATA: ElementMetadata;
    const PROPERTIES: &'static [PropertySpec];

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError>;
    fn get_property(&self, name: &str) -> Option<PropValue>;
    fn set_instance_name(&mut self, _name: String) {}
    fn flush(&mut self) {}
    fn draw(&mut self, frame: &Frame, picture: &DrawnPicture) -> Option<OverlayCompositionMeta>;
}

#[derive(Debug, Default)]
pub struct DrawnOverlay<D> {
    drawing: D,
    picture: Option<DrawnPicture>,
    composition: OverlayComposition,
}

impl<D: OverlayDrawing + Default> DrawnOverlay<D> {
    pub fn new() -> Self {
        Self::default()
    }
}

impl<D: OverlayDrawing> AsyncElement for DrawnOverlay<D> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        D::METADATA
    }

    fn log_category(&self) -> &'static str {
        D::LOG_CATEGORY
    }

    fn set_instance_name(&mut self, name: String) {
        self.drawing.set_instance_name(name);
    }

    fn output_domain_follows_input(&self) -> bool {
        self.composition.output_domain_follows_input()
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        BLENDED_FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::from_alternatives(
            BLENDED_FORMATS.map(any_geometry).to_vec(),
        ))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let outcome = self.composition.configure_pipeline(absolute_caps)?;
        let Caps::RawVideo {
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        self.picture = Some(DrawnPicture {
            width: *width,
            height: *height,
            framerate: framerate.clone(),
        });
        Ok(outcome)
    }

    fn configure_allocation(&mut self, params: &AllocationParams) {
        self.composition.configure_allocation(params);
    }

    fn meta_requests(&self) -> MetaRequests {
        self.composition.meta_requests()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        D::PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.drawing.set_property(name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.drawing.get_property(name)
    }

    fn process<'a>(
        &'a mut self,
        mut packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match &mut packet {
                PipelinePacket::DataFrame(frame) => {
                    let picture = self.picture.as_ref().ok_or(G2gError::NotConfigured)?;
                    if let Some(composition) = self.drawing.draw(frame, picture) {
                        stack_on_frame(frame, composition);
                    }
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.configure_pipeline(caps)?;
                }
                PipelinePacket::Flush => self.drawing.flush(),
                _ => {}
            }
            self.composition.process(packet, out).await
        })
    }
}

impl<D: OverlayDrawing> PadTemplates for DrawnOverlay<D> {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates_for(&BLENDED_FORMATS)
    }
}
