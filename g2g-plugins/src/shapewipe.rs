// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::{PadKind, PadRequest};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, Frame, G2gError,
    MemoryDomain, MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, RawVideoFormat, MOST_PICTURES_AHEAD,
};

use crate::pixel::{frame_byte_size, RawVideoGeometry};
use crate::videofx::any_geometry;

const VIDEO: usize = 0;
const MASK: usize = 1;
const INPUTS: usize = 2;

const VIDEO_FORMATS: [RawVideoFormat; 4] = [
    RawVideoFormat::Rgba8,
    RawVideoFormat::Bgra8,
    RawVideoFormat::Argb8,
    RawVideoFormat::Ayuv,
];
const MASK_FORMATS: [RawVideoFormat; 1] = [RawVideoFormat::Gray8];

fn accepted_formats(input: usize) -> &'static [RawVideoFormat] {
    match input {
        VIDEO => &VIDEO_FORMATS,
        _ => &MASK_FORMATS,
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::shapewipe::ShapeWipe;
///
/// let half_wiped = ShapeWipe::new().with_position(0.5).with_border(0.1);
/// ```
#[derive(Debug, Default)]
pub struct ShapeWipe {
    position: f64,
    border: f64,
    video_caps: Option<Caps>,
    mask_geometry: Option<RawVideoGeometry>,
    mask: Option<Frame>,
    before_first_mask: VecDeque<PipelinePacket>,
}

fn opacity_by_mask_value(position: f64, border: f64) -> [u32; 256] {
    const WHOLE: f64 = 65536.0;
    const MASK_VALUE_STEP: u32 = 256;

    let (low, high) = (position - border / 2.0, position + border / 2.0);
    let (low, high) = match (low < 0.0, high > 1.0) {
        (_, true) => (1.0, 1.0),
        (true, false) => (0.0, 0.0),
        (false, false) => (low, high),
    };
    let (low, high) = ((low * WHOLE) as u32, (high * WHOLE) as u32);
    core::array::from_fn(|value| match value as u32 * MASK_VALUE_STEP {
        level if level < low => 0,
        level if level >= high => WHOLE as u32,
        level => (((level - low) << 16) + (high - low) / 2) / (high - low),
    })
}

impl ShapeWipe {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_position(mut self, position: f64) -> Self {
        self.position = position;
        self
    }

    pub fn with_border(mut self, border: f64) -> Self {
        self.border = border;
        self
    }

    fn wipe(&self, frame: &mut Frame, mask: &Frame) -> Result<(), G2gError> {
        const HALF: u32 = 1 << 15;

        let video = self
            .video_caps
            .as_ref()
            .and_then(RawVideoGeometry::of)
            .ok_or(G2gError::NotConfigured)?;
        let geometry = self.mask_geometry.ok_or(G2gError::NotConfigured)?;
        if (geometry.width, geometry.height) != (video.width, video.height) {
            return Err(G2gError::CapsMismatch);
        }
        let mask = mask
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        let MemoryDomain::System(pixels) = &mut frame.domain else {
            return Err(G2gError::UnsupportedDomain);
        };
        let video_bytes = frame_byte_size(video.format, video.width, video.height);
        let mask_bytes = frame_byte_size(geometry.format, geometry.width, geometry.height);
        if pixels.as_slice().len() < video_bytes || mask.len() < mask_bytes {
            return Err(G2gError::CapsMismatch);
        }
        let alpha_byte = match video.format {
            RawVideoFormat::Argb8 | RawVideoFormat::Ayuv => 0,
            _ => 3,
        };
        let opacity = opacity_by_mask_value(self.position, self.border);
        let (pixels, _) = pixels.as_mut_slice()[..video_bytes].as_chunks_mut::<4>();
        for (pixel, &value) in pixels.iter_mut().zip(mask) {
            let alpha = u32::from(pixel[alpha_byte]);
            pixel[alpha_byte] = ((alpha * opacity[usize::from(value)] + HALF) >> 16) as u8;
        }
        Ok(())
    }

    async fn forward_video(
        &mut self,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let packet = match packet {
            PipelinePacket::DataFrame(mut frame) => {
                let mask = self.mask.as_ref().ok_or(G2gError::NotConfigured)?;
                self.wipe(&mut frame, mask)?;
                PipelinePacket::DataFrame(frame)
            }
            PipelinePacket::CapsChanged(caps) => {
                self.configure_pipeline(VIDEO, &caps)?;
                PipelinePacket::CapsChanged(caps)
            }
            other => other,
        };
        out.push(packet).await?;
        Ok(())
    }
}

impl MultiInputElement for ShapeWipe {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Shape wipe transition filter",
            "Filter/Editor/Video",
            "Wipes a video out in the shape of a grayscale picture",
            crate::AARON_BOXER,
        )
    }

    fn input_count(&self) -> usize {
        INPUTS
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn output_follows_input(&self) -> Option<usize> {
        Some(VIDEO)
    }

    fn may_read_input(&self, input: usize) -> bool {
        input != VIDEO || self.before_first_mask.len() < MOST_PICTURES_AHEAD
    }

    // the launch parser gives a pad named `mask_sink` the text kind
    fn input_pad_index(&self, request: &PadRequest, ordinal: usize) -> Option<usize> {
        match request.kind {
            PadKind::Video => Some(VIDEO),
            PadKind::Text => Some(MASK),
            PadKind::Any => Some(ordinal),
            PadKind::Audio => None,
        }
    }

    fn intercept_caps(&self, input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        accepted_formats(input)
            .iter()
            .find_map(|&format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_input(&self, input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::from_alternatives(
            accepted_formats(input)
                .iter()
                .copied()
                .map(any_geometry)
                .collect(),
        ))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let geometry = RawVideoGeometry::of(absolute_caps)
            .filter(|geometry| accepted_formats(input).contains(&geometry.format))
            .ok_or(G2gError::CapsMismatch)?;
        match input {
            VIDEO => self.video_caps = Some(absolute_caps.clone()),
            _ => self.mask_geometry = Some(geometry),
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        self.video_caps.clone().ok_or(G2gError::NotConfigured)
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match (input, packet) {
                (VIDEO, PipelinePacket::Eos) => {}
                (VIDEO, PipelinePacket::Flush) => {
                    self.before_first_mask.clear();
                    out.push(PipelinePacket::Flush).await?;
                }
                (VIDEO, packet) if self.mask.is_none() => self.before_first_mask.push_back(packet),
                (VIDEO, packet) => self.forward_video(packet, out).await?,
                (_, PipelinePacket::DataFrame(frame)) => {
                    self.mask = Some(frame);
                    while let Some(packet) = self.before_first_mask.pop_front() {
                        self.forward_video(packet, out).await?;
                    }
                }
                (_, PipelinePacket::CapsChanged(caps)) => {
                    self.configure_pipeline(MASK, &caps)?;
                }
                (_, PipelinePacket::Eos) if self.mask.is_none() => {
                    g2g_core::g2g_error!(
                        g2g_core::log::Target::category("ShapeWipe"),
                        "the mask input ended without a picture"
                    );
                    return Err(G2gError::CapsMismatch);
                }
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SHAPEWIPE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let target = match name {
            "position" => &mut self.position,
            "border" => &mut self.border,
            _ => return Err(PropError::Unknown),
        };
        let fraction = value.as_double().ok_or(PropError::Type)?;
        if !(0.0..=1.0).contains(&fraction) {
            return Err(PropError::Value);
        }
        *target = fraction;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "position" => Some(PropValue::Double(self.position)),
            "border" => Some(PropValue::Double(self.border)),
            _ => None,
        }
    }
}

static SHAPEWIPE_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "position",
        PropKind::Double,
        "mask brightness, black 0.0 to white 1.0, below which the video is transparent",
    )
    .with_range("0", "1")
    .with_default("0"),
    PropertySpec::new(
        "border",
        PropKind::Double,
        "range of mask brightness around the position over which the alpha is blended",
    )
    .with_range("0", "1")
    .with_default("0"),
];
