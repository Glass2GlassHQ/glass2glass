// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use color_thief::{get_palette, ColorFormat};
use g2g_core::bus::{BusHandle, BusMessage};
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, RawVideoFormat,
};

use crate::pixel::frame_byte_size;
use crate::videofx::{any_geometry, pad_templates_for};

const FORMATS: [RawVideoFormat; 5] = [
    RawVideoFormat::Rgb8,
    RawVideoFormat::Rgba8,
    RawVideoFormat::Argb8,
    RawVideoFormat::Bgr8,
    RawVideoFormat::Bgra8,
];

const DEFAULT_QUALITY: u8 = 10;
const MAX_QUALITY: u8 = 10;
const DEFAULT_MAX_COLORS: u8 = 2;

// color-thief adds up to 252 for each pixel it reads in an i32
const MAX_PIXELS_READ: usize = i32::MAX as usize / 252;

// color-thief steps over quality times the bytes of a pixel, counted in pixels
fn lowest_safe_quality(pixels: usize, bytes_per_pixel: usize) -> Option<u8> {
    let quality = pixels.div_ceil(bytes_per_pixel * MAX_PIXELS_READ);
    u8::try_from(quality)
        .ok()
        .filter(|quality| *quality <= MAX_QUALITY)
}

#[derive(Debug, Clone, Copy)]
struct Input {
    format: ColorFormat,
    frame_bytes: usize,
    lowest_safe_quality: u8,
}

fn color_format(format: RawVideoFormat) -> Option<ColorFormat> {
    Some(match format {
        RawVideoFormat::Rgb8 => ColorFormat::Rgb,
        RawVideoFormat::Rgba8 => ColorFormat::Rgba,
        RawVideoFormat::Argb8 => ColorFormat::Argb,
        RawVideoFormat::Bgr8 => ColorFormat::Bgr,
        RawVideoFormat::Bgra8 => ColorFormat::Bgra,
        _ => return None,
    })
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::colordetect::ColorDetect;
///
/// let detect = ColorDetect::new();
/// ```
#[derive(Debug)]
pub struct ColorDetect {
    quality: u8,
    max_colors: u8,
    input: Option<Input>,
    dominant_color: Option<String>,
    bus: Option<BusHandle>,
    log_name: LogName,
}

impl Default for ColorDetect {
    fn default() -> Self {
        Self::new()
    }
}

impl ColorDetect {
    pub fn new() -> Self {
        Self {
            quality: DEFAULT_QUALITY,
            max_colors: DEFAULT_MAX_COLORS,
            input: None,
            dominant_color: None,
            bus: None,
            log_name: LogName::new(),
        }
    }

    fn post_changed_color(&mut self, frame: &Frame) -> Result<(), G2gError> {
        let Some(bus) = &self.bus else {
            return Ok(());
        };
        let input = self.input.ok_or(G2gError::NotConfigured)?;
        let pixels = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?
            .get(..input.frame_bytes)
            .ok_or(G2gError::CapsMismatch)?;
        let palette = get_palette(
            pixels,
            input.format,
            self.quality.max(input.lowest_safe_quality),
            self.max_colors,
        )
        .map_err(|_| G2gError::CapsMismatch)?;
        let palette: Vec<[u8; 3]> = palette.iter().map(|c| [c.r, c.g, c.b]).collect();
        let Some(dominant) = palette.first() else {
            return Ok(());
        };
        let dominant_color = color_name::css::Color::similar(*dominant).to_lowercase();
        if self.dominant_color.as_ref() == Some(&dominant_color) {
            return Ok(());
        }
        bus.try_post(BusMessage::ColorDetect {
            element: self
                .log_name
                .instance()
                .unwrap_or(short_type_name::<Self>())
                .into(),
            pts_ns: frame.timing.pts_ns,
            dominant_color: dominant_color.clone(),
            palette,
        });
        self.dominant_color = Some(dominant_color);
        Ok(())
    }
}

impl AsyncElement for ColorDetect {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Dominant color detection",
            "Filter/Video",
            "Detects the dominant color of a video",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::from_alternatives(
            FORMATS.map(any_geometry).to_vec(),
        ))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width @ 1..),
            height: Dim::Fixed(height @ 1..),
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        let color_format = color_format(*format).ok_or(G2gError::CapsMismatch)?;
        let frame_bytes = frame_byte_size(*format, *width, *height);
        let pixels = *width as usize * *height as usize;
        self.input = Some(Input {
            format: color_format,
            frame_bytes,
            lowest_safe_quality: lowest_safe_quality(pixels, frame_bytes / pixels)
                .ok_or(G2gError::CapsMismatch)?,
        });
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
                    self.post_changed_color(&frame)?;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        COLORDETECT_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let number = u8::try_from(value.as_uint().ok_or(PropError::Type)?);
        match (name, number) {
            ("quality", Ok(quality @ 1..=MAX_QUALITY)) => self.quality = quality,
            ("max-colors", Ok(max_colors @ 2..)) => self.max_colors = max_colors,
            ("quality" | "max-colors", _) => return Err(PropError::Value),
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "quality" => Some(PropValue::Uint(self.quality.into())),
            "max-colors" => Some(PropValue::Uint(self.max_colors.into())),
            _ => None,
        }
    }
}

static COLORDETECT_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "quality",
        PropKind::Uint,
        "one pixel is read in every quality times the bytes of a pixel, and fewer in pictures over 25 megapixels where a low quality reads too many",
    )
    .with_range("1", "10")
    .with_default("10"),
    PropertySpec::new(
        "max-colors",
        PropKind::Uint,
        "most colors in the palette, an image can have fewer",
    )
    .with_range("2", "255")
    .with_default("2"),
];

impl PadTemplates for ColorDetect {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates_for(&FORMATS)
    }
}
