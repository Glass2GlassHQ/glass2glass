// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, Colorimetry, ConfigureOutcome, ElementMetadata,
    G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, RawVideoFormat,
};

use crate::videoconvert::convert;
use crate::videofx::{self, any_geometry, FilterState, PixelFilter, RawStream};
use crate::wipe::{
    Wipe, WipeTransition, BORDER_PROPERTY, DEPTH_PROPERTY, INVERT_PROPERTY, TYPE_PROPERTY,
};

const BYTES_PER_PIXEL: usize = 4;

/// # Example
///
/// ```no_run
/// use g2g_plugins::smptealpha::SmpteAlpha;
/// use g2g_plugins::wipe::WipeTransition;
///
/// let half_wiped = SmpteAlpha::new()
///     .with_transition(WipeTransition::named("clock-cw12").unwrap())
///     .with_position(0.5);
/// ```
#[derive(Debug)]
pub struct SmpteAlpha {
    wipe: Wipe,
    position: f64,
    state: FilterState,
}

impl Default for SmpteAlpha {
    fn default() -> Self {
        Self::new()
    }
}

impl SmpteAlpha {
    pub fn new() -> Self {
        Self {
            wipe: Wipe::new(),
            position: 0.0,
            state: FilterState::new(),
        }
    }

    pub fn with_transition(mut self, transition: WipeTransition) -> Self {
        self.wipe.set_transition(transition);
        self
    }

    pub fn with_position(mut self, position: f64) -> Self {
        self.position = position;
        self
    }
}

fn caps_with_alpha(input: &Caps) -> Caps {
    let mut output = input.clone();
    if let Caps::RawVideo { format, .. } = &mut output {
        if *format == RawVideoFormat::I420 {
            *format = RawVideoFormat::Ayuv;
        }
    }
    output
}

impl PixelFilter for SmpteAlpha {
    const FORMATS: &'static [RawVideoFormat] = &[
        RawVideoFormat::Rgba8,
        RawVideoFormat::Bgra8,
        RawVideoFormat::Argb8,
        RawVideoFormat::Ayuv,
        RawVideoFormat::I420,
    ];

    fn state(&self) -> &FilterState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut FilterState {
        &mut self.state
    }

    fn output_caps(&self, input: &RawStream) -> Result<Caps, G2gError> {
        Ok(caps_with_alpha(&input.caps()))
    }

    fn apply_resized(
        &mut self,
        format: RawVideoFormat,
        w: u32,
        h: u32,
        src: &[u8],
    ) -> Option<Box<[u8]>> {
        if format != RawVideoFormat::I420 {
            return None;
        }
        let mut pixels = convert(
            src,
            format,
            RawVideoFormat::Ayuv,
            w as usize,
            h as usize,
            Colorimetry::UNKNOWN,
        );
        self.apply(RawVideoFormat::Ayuv, w, h, &mut pixels);
        Some(pixels)
    }

    fn apply(&mut self, format: RawVideoFormat, w: u32, h: u32, pixels: &mut [u8]) {
        let alpha_offset = match format {
            RawVideoFormat::Argb8 | RawVideoFormat::Ayuv => 0,
            _ => 3,
        };
        let wipe = self.wipe.at(self.position, w, h);
        let rows = pixels.chunks_exact_mut(w as usize * BYTES_PER_PIXEL);
        for (y, row) in rows.enumerate() {
            for (x, pixel) in row
                .as_chunks_mut::<BYTES_PER_PIXEL>()
                .0
                .iter_mut()
                .enumerate()
            {
                let opacity = u32::from(wipe.outgoing_opacity(x, y));
                let alpha = u32::from(pixel[alpha_offset]);
                pixel[alpha_offset] = (alpha * opacity / u32::from(u8::MAX)) as u8;
            }
        }
    }
}

impl AsyncElement for SmpteAlpha {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SMPTE transitions",
            "Filter/Editor/Video",
            "Applies the standard SMPTE wipes as alpha on a video stream",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        videofx::intercept_caps::<Self>(upstream_caps)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::RawVideo { format, .. } if Self::FORMATS.contains(format) => {
                CapsSet::one(caps_with_alpha(input))
            }
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        videofx::configure(self, absolute_caps)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        videofx::drive(self, packet, out)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SMPTEALPHA_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(applied) = self.wipe.set_property(name, &value) {
            return applied;
        }
        match name {
            "position" => {
                let position = value.as_double().ok_or(PropError::Type)?;
                if !(0.0..=1.0).contains(&position) {
                    return Err(PropError::Value);
                }
                self.position = position;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "position" => Some(PropValue::Double(self.position)),
            _ => self.wipe.get_property(name),
        }
    }
}

static SMPTEALPHA_PROPS: &[PropertySpec] = &[
    TYPE_PROPERTY,
    BORDER_PROPERTY,
    DEPTH_PROPERTY,
    INVERT_PROPERTY,
    PropertySpec::new(
        "position",
        PropKind::Double,
        "how far the transition is, 0.0 opaque to 1.0 transparent",
    )
    .with_range("0", "1")
    .with_default("0"),
];

impl PadTemplates for SmpteAlpha {
    fn pad_templates() -> Vec<PadTemplate> {
        let accepted = Self::FORMATS.iter().copied().map(any_geometry);
        let produced = accepted.clone().map(|caps| caps_with_alpha(&caps));
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(accepted.collect())),
            PadTemplate::source(CapsSet::from_alternatives(produced.collect())),
        ])
    }
}
