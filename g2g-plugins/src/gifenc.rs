// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::caps::frame_period_ns_or_assumed;
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, Rate, RawVideoFormat, VideoCodec,
};
use gif::{DisposalMethod, Encoder, Repeat};

use crate::stillimage::packed_byte_size;
use crate::videofx::any_geometry;

const FORMATS: [RawVideoFormat; 2] = [RawVideoFormat::Rgb8, RawVideoFormat::Rgba8];

pub(crate) const DELAY_UNIT_NS: u64 = 10_000_000;

const REPEAT_FOREVER: i32 = -1;
const DEFAULT_SPEED: i32 = 10;
const SPEED_RANGE: core::ops::RangeInclusive<i64> = 1..=30;
const REPEAT_RANGE: core::ops::RangeInclusive<i64> = REPEAT_FOREVER as i64..=u16::MAX as i64;

#[derive(Debug, Clone, PartialEq)]
struct Input {
    format: RawVideoFormat,
    width: u16,
    height: u16,
    frame_bytes: usize,
}

struct Animation {
    encoder: Encoder<Vec<u8>>,
    start_ns: u64,
    // the delays written so far, which are whole hundredths of a second
    written_ns: u64,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::gifenc::GifEnc;
///
/// let looping = GifEnc::new().with_repeat(-1);
/// ```
pub struct GifEnc {
    repeat: i32,
    speed: i32,
    input: Option<Input>,
    framerate: Rate,
    animation: Option<Animation>,
    // the end of an animation that a new picture size cut short
    unsent_trailer: Option<Vec<u8>>,
    last_timing: FrameTiming,
    sent_caps: Option<Caps>,
    sequence: u64,
}

impl core::fmt::Debug for GifEnc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GifEnc")
            .field("repeat", &self.repeat)
            .field("speed", &self.speed)
            .field("input", &self.input)
            .finish_non_exhaustive()
    }
}

impl Default for GifEnc {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn gif_caps(width: Dim, height: Dim, framerate: Rate) -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::Gif,
        width,
        height,
        framerate,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

impl GifEnc {
    pub fn new() -> Self {
        Self {
            repeat: 0,
            speed: DEFAULT_SPEED,
            input: None,
            framerate: Rate::Any,
            animation: None,
            unsent_trailer: None,
            last_timing: FrameTiming::default(),
            sent_caps: None,
            sequence: 0,
        }
    }

    pub fn with_repeat(mut self, repeat: i32) -> Self {
        self.repeat = repeat;
        self
    }

    fn new_animation(&self, input: &Input, start_ns: u64) -> Result<Animation, G2gError> {
        let repeat = match u16::try_from(self.repeat) {
            Ok(times) => Repeat::Finite(times),
            Err(_) => Repeat::Infinite,
        };
        let mut encoder = Encoder::new(Vec::new(), input.width, input.height, &[])
            .map_err(|_| G2gError::CapsMismatch)?;
        encoder
            .set_repeat(repeat)
            .map_err(|_| G2gError::CapsMismatch)?;
        Ok(Animation {
            encoder,
            start_ns,
            written_ns: 0,
        })
    }

    fn encode(&mut self, pixels: &[u8], timing: FrameTiming) -> Result<Vec<u8>, G2gError> {
        let input = self.input.clone().ok_or(G2gError::NotConfigured)?;
        let pixels = pixels
            .get(..input.frame_bytes)
            .ok_or(G2gError::CapsMismatch)?;
        let mut frame = match input.format {
            RawVideoFormat::Rgb8 => {
                gif::Frame::from_rgb_speed(input.width, input.height, pixels, self.speed)
            }
            _ => {
                let mut frame = gif::Frame::from_rgba_speed(
                    input.width,
                    input.height,
                    &mut pixels.to_vec(),
                    self.speed,
                );
                // decoders draw a transparent pixel by leaving the previous picture's pixel there
                frame.dispose = DisposalMethod::Background;
                frame
            }
        };

        let mut animation = match self.animation.take() {
            Some(animation) => animation,
            None => self.new_animation(&input, timing.pts_ns)?,
        };
        let duration_ns = match timing.duration_ns {
            0 => frame_period_ns_or_assumed(&self.framerate),
            duration_ns => duration_ns,
        };
        let end_ns = timing
            .pts_ns
            .saturating_add(duration_ns)
            .saturating_sub(animation.start_ns);
        let delay = end_ns
            .saturating_sub(animation.written_ns)
            .saturating_add(DELAY_UNIT_NS / 2)
            / DELAY_UNIT_NS;
        frame.delay = u16::try_from(delay).unwrap_or(u16::MAX);
        animation.written_ns += u64::from(frame.delay) * DELAY_UNIT_NS;
        animation
            .encoder
            .write_frame(&frame)
            .map_err(|_| G2gError::CapsMismatch)?;
        let encoded = core::mem::take(animation.encoder.get_mut());
        self.animation = Some(animation);
        Ok(encoded)
    }

    fn trailer(&mut self) -> Result<Option<Vec<u8>>, G2gError> {
        self.animation
            .take()
            .map(|animation| animation.encoder.into_inner())
            .transpose()
            .map_err(|_| G2gError::CapsMismatch)
    }

    async fn send(
        &mut self,
        bytes: Vec<u8>,
        timing: FrameTiming,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let frame = Frame::from_system_bytes(bytes, timing, self.sequence);
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }
}

impl AsyncElement for GifEnc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "GIF encoder",
            "Encoder/Video",
            "Encodes video to an animated GIF",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<g2g_core::meta::Transform> {
        Some(g2g_core::meta::Transform::Encode)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::RawVideo {
                format: RawVideoFormat::Rgb8 | RawVideoFormat::Rgba8,
                width,
                height,
                framerate,
                ..
            } => CapsSet::one(gif_caps(width.clone(), height.clone(), framerate.clone())),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        let samples = match format {
            RawVideoFormat::Rgb8 => 3,
            RawVideoFormat::Rgba8 => 4,
            _ => return Err(G2gError::CapsMismatch),
        };
        let input = Input {
            format: *format,
            width: u16::try_from(*width).map_err(|_| G2gError::CapsMismatch)?,
            height: u16::try_from(*height).map_err(|_| G2gError::CapsMismatch)?,
            frame_bytes: packed_byte_size(*width, *height, samples)?,
        };
        self.framerate = framerate.clone();
        if self.input.as_ref() != Some(&input) {
            self.unsent_trailer = self.trailer()?;
            self.input = Some(input);
        }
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
                    if let Some(trailer) = self.unsent_trailer.take() {
                        self.send(trailer, self.last_timing, out).await?;
                    }
                    let pixels = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let encoded = self.encode(pixels, frame.timing)?;
                    if let Some(input) = &self.input {
                        let caps = gif_caps(
                            Dim::Fixed(input.width.into()),
                            Dim::Fixed(input.height.into()),
                            self.framerate.clone(),
                        );
                        if self.sent_caps.as_ref() != Some(&caps) {
                            out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                            self.sent_caps = Some(caps);
                        }
                    }
                    self.last_timing = FrameTiming {
                        keyframe: true,
                        ..frame.timing
                    };
                    self.send(encoded, self.last_timing, out).await?;
                }
                PipelinePacket::Eos => {
                    if let Some(trailer) = self.trailer()? {
                        self.send(trailer, self.last_timing, out).await?;
                    }
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    self.animation = None;
                    self.unsent_trailer = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        GIFENC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let number = value.as_int().ok_or(PropError::Type);
        match name {
            "repeat" => {
                let repeat = number?;
                if !REPEAT_RANGE.contains(&repeat) {
                    return Err(PropError::Value);
                }
                self.repeat = repeat as i32;
            }
            "speed" => {
                let speed = number?;
                if !SPEED_RANGE.contains(&speed) {
                    return Err(PropError::Value);
                }
                self.speed = speed as i32;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "repeat" => Some(PropValue::Int(self.repeat.into())),
            "speed" => Some(PropValue::Int(self.speed.into())),
            _ => None,
        }
    }
}

static GIFENC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "repeat",
        PropKind::Int,
        "how often a player repeats the animation, -1 forever, 0 plays it once",
    )
    .with_range("-1", "65535")
    .with_default("0"),
    PropertySpec::new(
        "speed",
        PropKind::Int,
        "palette search speed for pictures of more than 256 colors, higher is faster and coarser",
    )
    .with_range("1", "30")
    .with_default("10"),
];

impl PadTemplates for GifEnc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(
                FORMATS.map(any_geometry).to_vec(),
            )),
            PadTemplate::source(CapsSet::one(gif_caps(Dim::Any, Dim::Any, Rate::Any))),
        ])
    }
}
