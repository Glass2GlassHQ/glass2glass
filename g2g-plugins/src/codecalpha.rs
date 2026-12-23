// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::meta::FrameMeta;
use g2g_core::runtime::{PadKind, PadRequest};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, Frame, G2gError,
    MultiInputElement, MultiOutputElement, MultiOutputSink, OutputSink, PipelinePacket,
    RawVideoFormat, Segment, VideoCodec, MOST_PICTURES_AHEAD,
};

use crate::access_unit::lowers_start;
use crate::jointflush::FlushLead;
use crate::st2038ancdemux::{forward_to_every_port, push_to_ports};
use crate::st2038extractor::{extractor_ports, name_extractor_ports, ports_where, ExtractorPort};
use crate::uncompressedvideo::raw_video_placeholder_caps;
use crate::videofx::any_geometry;

const ALPHA_PAD: &str = "alpha";
const OPAQUE: u8 = 0xFF;

/// The alpha picture of a VP8 or VP9 frame, coded as a frame of the same codec
/// whose luma plane is the alpha plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecAlphaMeta {
    pub data: Vec<u8>,
}

impl FrameMeta for CodecAlphaMeta {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }
    fn clone_box(&self) -> Box<dyn FrameMeta> {
        Box::new(self.clone())
    }
}

pub(crate) fn with_alpha(mut frame: Frame, alpha: Option<Vec<u8>>) -> Frame {
    if let Some(data) = alpha {
        frame.meta.attach(CodecAlphaMeta { data });
    }
    frame
}

/// Splits VP8 or VP9 video with alpha into the colour stream on `src` and the
/// alpha stream on `alpha`, both of the input's codec.
#[derive(Debug)]
pub struct CodecAlphaDemux {
    ports: Vec<ExtractorPort>,
    sequence: u64,
}

impl CodecAlphaDemux {
    pub fn new(ports: usize) -> Self {
        Self {
            ports: extractor_ports(ports),
            sequence: 0,
        }
    }

    fn color_ports(&self) -> Vec<usize> {
        ports_where(&self.ports, |port| *port == ExtractorPort::Video)
    }

    fn alpha_ports(&self) -> Vec<usize> {
        ports_where(&self.ports, |port| *port != ExtractorPort::Video)
    }

    async fn push_alpha(
        &mut self,
        alpha: Option<CodecAlphaMeta>,
        color: &Frame,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let ports = self.alpha_ports();
        let Some(alpha) = alpha else {
            let gap = || PipelinePacket::Gap {
                pts_ns: color.timing.pts_ns,
                duration_ns: color.timing.duration_ns,
            };
            return push_to_ports(ports, gap, out).await;
        };
        let mut frame = Frame::from_system_bytes(alpha.data, color.timing, self.sequence);
        self.sequence += 1;
        frame.domain.make_shareable();
        push_to_ports(ports, || PipelinePacket::DataFrame(frame.share()), out).await
    }
}

impl MultiOutputElement for CodecAlphaDemux {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::CompressedVideo {
                codec: VideoCodec::Vp8 | VideoCodec::Vp9,
                ..
            } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::from_alternatives(Vec::from([
            Caps::any_compressed_video(VideoCodec::Vp8),
            Caps::any_compressed_video(VideoCodec::Vp9),
        ])))
    }

    fn port_caps_constraint(&self, port: usize) -> Option<CapsConstraint<'_>> {
        self.ports.get(port).map(|_| CapsConstraint::IdentityAny)
    }

    fn name_output_ports(&mut self, pad_names: &[&str]) -> Result<(), usize> {
        self.ports = name_extractor_ports(pad_names, ALPHA_PAD)?;
        Ok(())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "CODEC Alpha Demuxer",
            "Codec/Demuxer",
            "Splits VP8 or VP9 video with alpha into its colour and alpha streams",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    let alpha = frame.meta.get::<CodecAlphaMeta>().cloned();
                    frame.meta.remove::<CodecAlphaMeta>();
                    self.push_alpha(alpha, &frame, out).await?;
                    frame.domain.make_shareable();
                    let packet = || PipelinePacket::DataFrame(frame.share());
                    push_to_ports(self.color_ports(), packet, out).await
                }
                PipelinePacket::CapsChanged(caps) => {
                    let packet = || PipelinePacket::CapsChanged(caps.clone());
                    push_to_ports(0..self.ports.len(), packet, out).await
                }
                other => forward_to_every_port(other, self.ports.len(), out).await,
            }
        })
    }
}

#[derive(Clone, Debug)]
struct RawInput {
    caps: Caps,
    luma_bytes: usize,
}

impl RawInput {
    fn new(caps: &Caps) -> Result<Self, G2gError> {
        let Caps::RawVideo {
            format,
            width: g2g_core::Dim::Fixed(width),
            height: g2g_core::Dim::Fixed(height),
            ..
        } = caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        let luma_bytes = format
            .plane_bytes(0, *width, *height)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(G2gError::CapsMismatch)?;
        Ok(Self {
            caps: caps.clone(),
            luma_bytes,
        })
    }

    fn luma<'a>(&self, frame: &'a Frame) -> Result<&'a [u8], G2gError> {
        frame
            .domain
            .require_system_slice(short_type_name::<AlphaCombine>())?
            .get(..self.luma_bytes)
            .ok_or(G2gError::CapsMismatch)
    }

    fn combined_caps(&self) -> Caps {
        let mut caps = self.caps.clone();
        if let Caps::RawVideo { format, .. } = &mut caps {
            *format = RawVideoFormat::A420;
        }
        caps
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct StreamPosition {
    flushes: u64,
    // segments can start again at an earlier pts
    segments: u64,
    pts_ns: u64,
}

#[derive(Debug, Default)]
struct InputTimeline {
    flushes: u64,
    segments: u64,
    segment_has_pictures: bool,
    last_segment: Option<Segment>,
}

impl StreamPosition {
    fn join(&mut self, other: &InputTimeline) {
        self.flushes = other.flushes;
        self.segments = other.segments;
    }
}

impl InputTimeline {
    fn join(&mut self, other: &Self) {
        self.flushes = other.flushes;
        self.segments = other.segments;
    }

    fn at(&mut self, pts_ns: u64) -> StreamPosition {
        self.segment_has_pictures = true;
        StreamPosition {
            flushes: self.flushes,
            segments: self.segments,
            pts_ns,
        }
    }

    fn follow_segment(&mut self, segment: Segment) {
        let last = self.last_segment.replace(segment);
        if last.is_some_and(|last| lowers_start(&last, &segment)) {
            return;
        }
        // inputs from two sources can open with different numbers of segments
        self.segments += u64::from(core::mem::take(&mut self.segment_has_pictures));
    }

    fn flush(&mut self) {
        *self = Self {
            flushes: self.flushes + 1,
            ..Self::default()
        };
    }
}

#[derive(Debug)]
enum HeldColor {
    Frame {
        frame: Frame,
        input: RawInput,
        position: StreamPosition,
    },
    Control(PipelinePacket),
}

#[derive(Debug)]
struct AlphaPlane {
    position: StreamPosition,
    samples: Vec<u8>,
}

/// Joins an I420 picture on `sink` and the picture on `alpha` with the same
/// timestamp into one A420 picture, taking the alpha plane from the second one's
/// luma.
#[derive(Debug, Default)]
pub struct AlphaCombine {
    color: Option<RawInput>,
    alpha: Option<RawInput>,
    held_color: VecDeque<HeldColor>,
    alpha_planes: VecDeque<AlphaPlane>,
    color_timeline: InputTimeline,
    alpha_timeline: InputTimeline,
    // of alpha against colour
    flush_lead: FlushLead,
    // every alpha picture up to this one has arrived
    alpha_known_to: Option<StreamPosition>,
    alpha_ended: bool,
    announced: Option<Caps>,
}

impl AlphaCombine {
    const COLOR: usize = 0;
    const ALPHA: usize = 1;

    pub fn new() -> Self {
        Self::default()
    }

    // a frame without an alpha picture takes the one before it, as gst's does
    fn take_alpha(&mut self, position: StreamPosition) -> Option<&AlphaPlane> {
        while self
            .alpha_planes
            .get(1)
            .is_some_and(|plane| plane.position <= position)
        {
            self.alpha_planes.pop_front();
        }
        self.alpha_planes
            .front()
            .filter(|plane| plane.position <= position)
    }

    fn combine(
        &mut self,
        frame: Frame,
        position: StreamPosition,
        luma_bytes: usize,
    ) -> Result<Frame, G2gError> {
        let color = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?;
        let mut picture = Vec::with_capacity(color.len() + luma_bytes);
        picture.extend_from_slice(color);
        match self.take_alpha(position) {
            Some(plane) if plane.samples.len() == luma_bytes => {
                picture.extend_from_slice(&plane.samples)
            }
            Some(_) => return Err(G2gError::CapsMismatch),
            None => picture.resize(color.len() + luma_bytes, OPAQUE),
        }
        let mut combined = Frame::from_system_bytes(picture, frame.timing, frame.sequence);
        combined.meta = frame.meta;
        Ok(combined)
    }

    fn flush_leads(&self) -> bool {
        self.flush_lead.is_ahead() || self.flush_lead.is_behind()
    }

    fn note_color_picture(&mut self) {
        let alpha_had_flushed = self.flush_leads();
        self.flush_lead.note_frame_of_other();
        if !alpha_had_flushed || self.flush_leads() {
            return;
        }
        // alpha flushed alone, so the colour of its new pictures is that of the old timeline
        self.alpha_timeline.join(&self.color_timeline);
        let planes = self
            .alpha_planes
            .iter_mut()
            .map(|plane| &mut plane.position);
        for position in planes.chain(&mut self.alpha_known_to) {
            position.join(&self.color_timeline);
        }
    }

    fn note_alpha_picture(&mut self) {
        let color_had_flushed = self.flush_leads();
        self.flush_lead.note_frame();
        if !color_had_flushed || self.flush_leads() {
            return;
        }
        // colour flushed alone, so its new pictures take the alpha of the old timeline
        self.color_timeline.join(&self.alpha_timeline);
        for held in &mut self.held_color {
            if let HeldColor::Frame { position, .. } = held {
                position.join(&self.alpha_timeline);
            }
        }
    }

    async fn release_color(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(held) = self.held_color.pop_front() {
            let (frame, input, position) = match held {
                HeldColor::Control(packet) => {
                    out.push(packet).await?;
                    continue;
                }
                HeldColor::Frame {
                    frame,
                    input,
                    position,
                } => (frame, input, position),
            };
            let alpha_known =
                self.alpha_ended || self.alpha_known_to.is_some_and(|known| known >= position);
            if !alpha_known {
                self.held_color.push_front(HeldColor::Frame {
                    frame,
                    input,
                    position,
                });
                return Ok(());
            }
            let caps = input.combined_caps();
            if self.announced.as_ref() != Some(&caps) {
                self.announced = Some(caps.clone());
                out.push(PipelinePacket::CapsChanged(caps)).await?;
            }
            let combined = self.combine(frame, position, input.luma_bytes)?;
            out.push(PipelinePacket::DataFrame(combined)).await?;
        }
        Ok(())
    }

    fn take_alpha_packet(&mut self, packet: PipelinePacket) -> Result<(), G2gError> {
        let position = match packet {
            PipelinePacket::DataFrame(frame) => {
                let input = self.alpha.as_ref().ok_or(G2gError::NotConfigured)?;
                let position = self.alpha_timeline.at(frame.timing.pts_ns);
                self.alpha_planes.push_back(AlphaPlane {
                    position,
                    samples: input.luma(&frame)?.to_vec(),
                });
                position
            }
            PipelinePacket::Gap { pts_ns, .. } => self.alpha_timeline.at(pts_ns),
            PipelinePacket::Segment(segment) => {
                self.alpha_timeline.follow_segment(segment);
                return Ok(());
            }
            PipelinePacket::Eos => {
                self.alpha_ended = true;
                return Ok(());
            }
            PipelinePacket::Flush => {
                self.alpha_planes.clear();
                self.alpha_known_to = None;
                self.alpha_timeline.flush();
                self.flush_lead.flushed();
                self.alpha_ended = false;
                return Ok(());
            }
            _ => return Ok(()),
        };
        self.alpha_known_to = self.alpha_known_to.max(Some(position));
        self.note_alpha_picture();
        Ok(())
    }
}

impl MultiInputElement for AlphaCombine {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_count(&self) -> usize {
        2
    }

    // alpha older than the colour that is held is read on, since that colour waits for it
    fn may_read_input(&self, input: usize) -> bool {
        match input {
            Self::COLOR => self.held_color.len() < MOST_PICTURES_AHEAD,
            _ => !self.held_color.is_empty() || self.alpha_planes.len() < MOST_PICTURES_AHEAD,
        }
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn forwards_caps_changes(&self) -> bool {
        true
    }

    // the launch parser gives a pad named `alpha` the text kind
    fn input_pad_index(&self, request: &PadRequest, _ordinal: usize) -> Option<usize> {
        match request.kind {
            PadKind::Video | PadKind::Any => Some(Self::COLOR),
            PadKind::Text => Some(Self::ALPHA),
            PadKind::Audio => None,
        }
    }

    fn intercept_caps(&self, input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match (input, upstream_caps) {
            (
                Self::COLOR,
                Caps::RawVideo {
                    format: RawVideoFormat::I420,
                    ..
                },
            )
            | (
                Self::ALPHA,
                Caps::RawVideo {
                    format: RawVideoFormat::I420 | RawVideoFormat::Nv12 | RawVideoFormat::Gray8,
                    ..
                },
            ) => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_input(&self, input: usize) -> CapsConstraint<'_> {
        let formats: &[RawVideoFormat] = match input {
            Self::ALPHA => &[
                RawVideoFormat::I420,
                RawVideoFormat::Nv12,
                RawVideoFormat::Gray8,
            ],
            _ => &[RawVideoFormat::I420],
        };
        CapsConstraint::Accepts(CapsSet::from_alternatives(
            formats.iter().map(|&format| any_geometry(format)).collect(),
        ))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let raw = Some(RawInput::new(absolute_caps)?);
        match input {
            Self::COLOR => self.color = raw,
            _ => self.alpha = raw,
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(self.color.as_ref().map_or_else(
            || raw_video_placeholder_caps(RawVideoFormat::A420),
            RawInput::combined_caps,
        ))
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Alpha Combiner",
            "Codec/Decoder",
            "Joins a colour picture and an alpha picture into one with an alpha plane",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match (input, packet) {
                // the runner sends the merged Eos once both inputs have ended
                (Self::COLOR, PipelinePacket::Eos) => {}
                (Self::COLOR, PipelinePacket::Flush) => {
                    self.held_color.clear();
                    self.color_timeline.flush();
                    self.flush_lead.other_flushed();
                    out.push(PipelinePacket::Flush).await?;
                }
                // each frame's caps are announced when it is released
                (Self::COLOR, PipelinePacket::CapsChanged(_)) => {}
                (Self::COLOR, PipelinePacket::DataFrame(frame)) => {
                    let input = self.color.clone().ok_or(G2gError::NotConfigured)?;
                    let position = self.color_timeline.at(frame.timing.pts_ns);
                    self.held_color.push_back(HeldColor::Frame {
                        frame,
                        input,
                        position,
                    });
                    self.note_color_picture();
                }
                (Self::COLOR, PipelinePacket::Segment(segment)) => {
                    self.color_timeline.follow_segment(segment);
                    self.held_color
                        .push_back(HeldColor::Control(PipelinePacket::Segment(segment)));
                }
                (Self::COLOR, packet) => self.held_color.push_back(HeldColor::Control(packet)),
                (_, packet) => self.take_alpha_packet(packet)?,
            }
            self.release_color(out).await
        })
    }
}
