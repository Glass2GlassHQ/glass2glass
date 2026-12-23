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
use g2g_core::meta::FrameMetaSet;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, Rate, RawVideoFormat, Segment, VideoCodec,
};
use gif::{DisposalMethod, Encoder, Repeat};

use crate::access_unit::lowers_start;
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

struct Picture {
    frame: gif::Frame<'static>,
    caps: Caps,
    timing: FrameTiming,
    meta: FrameMetaSet,
    // running times, which go on when a segment starts again
    start_ns: u64,
    end_ns: u64,
}

struct Animation {
    encoder: Encoder<Vec<u8>>,
    input: Input,
    start_ns: u64,
    // the delays written so far, which are whole hundredths of a second
    written_ns: u64,
    // players show a picture for the delay in front of it, known once the next picture arrives
    picture: Picture,
}

impl Animation {
    fn write_picture(&mut self, shown_until_ns: u64) -> Result<Vec<u8>, G2gError> {
        let delay = shown_until_ns
            .saturating_sub(self.start_ns)
            .saturating_sub(self.written_ns)
            .saturating_add(DELAY_UNIT_NS / 2)
            / DELAY_UNIT_NS;
        let frame = &mut self.picture.frame;
        frame.delay = u16::try_from(delay).unwrap_or(u16::MAX);
        self.written_ns += u64::from(frame.delay) * DELAY_UNIT_NS;
        self.encoder
            .write_frame(frame)
            .map_err(|_| G2gError::CapsMismatch)?;
        Ok(core::mem::take(self.encoder.get_mut()))
    }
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
    segment: Segment,
    // sent once the picture ahead of them is written
    waiting_segments: Vec<Segment>,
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
            segment: Segment::new(),
            waiting_segments: Vec::new(),
            sent_caps: None,
            sequence: 0,
        }
    }

    pub fn with_repeat(mut self, repeat: i32) -> Self {
        self.repeat = repeat;
        self
    }

    fn new_encoder(&self, input: &Input) -> Result<Encoder<Vec<u8>>, G2gError> {
        let repeat = match u16::try_from(self.repeat) {
            Ok(times) => Repeat::Finite(times),
            Err(_) => Repeat::Infinite,
        };
        let mut encoder = Encoder::new(Vec::new(), input.width, input.height, &[])
            .map_err(|_| G2gError::CapsMismatch)?;
        encoder
            .set_repeat(repeat)
            .map_err(|_| G2gError::CapsMismatch)?;
        Ok(encoder)
    }

    fn picture(&self, input: &Input, frame: Frame) -> Result<Picture, G2gError> {
        let (timing, meta) = (frame.timing, frame.meta);
        #[cfg(feature = "metadata")]
        let meta = {
            let mut meta = meta;
            meta.propagate(g2g_core::meta::Transform::Encode);
            meta
        };
        let pixels = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?
            .get(..input.frame_bytes)
            .ok_or(G2gError::CapsMismatch)?;
        let frame = match input.format {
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
        let duration_ns = match timing.duration_ns {
            0 => frame_period_ns_or_assumed(&self.framerate),
            duration_ns => duration_ns,
        };
        let running_time = |pts_ns: u64| {
            let inside = pts_ns.max(self.segment.start);
            let inside = inside.min(self.segment.stop.unwrap_or(u64::MAX));
            self.segment.to_running_time(inside).unwrap_or(pts_ns)
        };
        let shown_ns = [
            running_time(timing.pts_ns),
            running_time(timing.pts_ns.saturating_add(duration_ns)),
        ];
        Ok(Picture {
            frame,
            caps: gif_caps(
                Dim::Fixed(input.width.into()),
                Dim::Fixed(input.height.into()),
                self.framerate.clone(),
            ),
            timing: FrameTiming {
                keyframe: true,
                ..timing
            },
            meta,
            start_ns: shown_ns[0].min(shown_ns[1]),
            end_ns: shown_ns[0].max(shown_ns[1]),
        })
    }

    async fn show(&mut self, frame: Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let input = self.input.clone().ok_or(G2gError::NotConfigured)?;
        let next = self.picture(&input, frame)?;
        let animation = match self.animation.take() {
            Some(mut animation) if animation.input == input => {
                let encoded = animation.write_picture(next.start_ns)?;
                let mut shown = core::mem::replace(&mut animation.picture, next);
                self.send(encoded, &mut shown, out).await?;
                animation
            }
            replaced => {
                if let Some(replaced) = replaced {
                    self.finish(replaced, next.start_ns, out).await?;
                }
                Animation {
                    encoder: self.new_encoder(&input)?,
                    input,
                    start_ns: next.start_ns,
                    written_ns: 0,
                    picture: next,
                }
            }
        };
        self.animation = Some(animation);
        self.send_waiting_segments(out).await
    }

    async fn finish(
        &mut self,
        mut animation: Animation,
        shown_until_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let encoded = animation.write_picture(shown_until_ns)?;
        self.send(encoded, &mut animation.picture, out).await?;
        let trailer = animation
            .encoder
            .into_inner()
            .map_err(|_| G2gError::CapsMismatch)?;
        self.send(trailer, &mut animation.picture, out).await
    }

    async fn send_waiting_segments(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        for segment in core::mem::take(&mut self.waiting_segments) {
            out.push(PipelinePacket::Segment(segment)).await?;
        }
        Ok(())
    }

    async fn send(
        &mut self,
        bytes: Vec<u8>,
        picture: &mut Picture,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.sent_caps.as_ref() != Some(&picture.caps) {
            let caps = picture.caps.clone();
            out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
            self.sent_caps = Some(caps);
        }
        let mut frame = Frame::from_system_bytes(bytes, picture.timing, self.sequence);
        frame.meta = core::mem::take(&mut picture.meta);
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
        self.input = Some(input);
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.show(frame, out).await?,
                PipelinePacket::Eos => {
                    if let Some(animation) = self.animation.take() {
                        let end_ns = animation.picture.end_ns;
                        self.finish(animation, end_ns, out).await?;
                    }
                    self.send_waiting_segments(out).await?;
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    self.animation = None;
                    self.send_waiting_segments(out).await?;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    // pictures behind a lowered start keep the running times of the ones before it
                    if self.animation.is_none() || !lowers_start(&self.segment, &segment) {
                        self.segment = segment;
                    }
                    self.waiting_segments.push(segment);
                    if self.animation.is_none() {
                        self.send_waiting_segments(out).await?;
                    }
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
