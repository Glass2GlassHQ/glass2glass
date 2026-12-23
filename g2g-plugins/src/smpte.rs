// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;

use g2g_core::caps::frame_period_ns_or_assumed;
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::{DomainSet, MemoryDomainKind, SystemSlice};
use g2g_core::time::NANOS_PER_SECOND;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    InputAggregator, MemoryDomain, MultiInputElement, OutputSink, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, RawVideoFormat,
};

use crate::paint::blend_u8;
use crate::pixel::{frame_byte_size, planar_planes};
use crate::videofx::any_geometry;
use crate::wipe::{
    Wipe, WipeFrame, WipeTransition, BORDER_PROPERTY, DEPTH_PROPERTY, INVERT_PROPERTY,
    TYPE_PROPERTY,
};

const OUTGOING: usize = 0;
const INPUTS: usize = 2;

const BLACK_LUMA: u8 = 16;
const NEUTRAL_CHROMA: u8 = 128;

#[derive(Debug, Clone, Copy)]
struct OutputClock {
    start_ns: u64,
    frames: u64,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::smpte::Smpte;
/// use g2g_plugins::wipe::WipeTransition;
///
/// let wipe = Smpte::new()
///     .with_transition(WipeTransition::named("iris-rect").unwrap())
///     .with_duration_ns(2_000_000_000);
/// ```
#[derive(Debug)]
pub struct Smpte {
    wipe: Wipe,
    duration_ns: u64,
    inputs: InputAggregator<Frame>,
    input_caps: [Option<Caps>; INPUTS],
    clock: Option<OutputClock>,
    emitted: u64,
}

impl Default for Smpte {
    fn default() -> Self {
        Self::new()
    }
}

impl Smpte {
    pub fn new() -> Self {
        Self {
            wipe: Wipe::new(),
            duration_ns: NANOS_PER_SECOND,
            inputs: InputAggregator::new(INPUTS),
            input_caps: [None, None],
            clock: None,
            emitted: 0,
        }
    }

    pub fn with_transition(mut self, transition: WipeTransition) -> Self {
        self.wipe.set_transition(transition);
        self
    }

    pub fn with_duration_ns(mut self, duration_ns: u64) -> Self {
        self.duration_ns = duration_ns;
        self
    }

    fn geometry(&self) -> Result<(u32, u32), G2gError> {
        let [outgoing, incoming] = &self.input_caps;
        let geometry = |caps: &Option<Caps>| match caps {
            Some(Caps::RawVideo {
                width: Dim::Fixed(width),
                height: Dim::Fixed(height),
                ..
            }) => Ok((*width, *height)),
            _ => Err(G2gError::NotConfigured),
        };
        let outgoing = geometry(outgoing)?;
        match geometry(incoming)? == outgoing {
            true => Ok(outgoing),
            false => Err(G2gError::CapsMismatch),
        }
    }

    // the time of the next output on the outgoing input's timeline, and how far into the wipe it is
    fn next_output_time(&mut self, first_pts_ns: u64) -> Result<(u64, f64), G2gError> {
        let Some(Caps::RawVideo { framerate, .. }) = &self.input_caps[OUTGOING] else {
            return Err(G2gError::NotConfigured);
        };
        let period_ns = frame_period_ns_or_assumed(framerate);
        let clock = self.clock.get_or_insert(OutputClock {
            start_ns: first_pts_ns,
            frames: 0,
        });
        let elapsed_ns = clock.frames.saturating_mul(period_ns);
        clock.frames += 1;
        let position = match elapsed_ns < self.duration_ns {
            true => elapsed_ns as f64 / self.duration_ns as f64,
            false => 1.0,
        };
        Ok((clock.start_ns.saturating_add(elapsed_ns), position))
    }

    fn mixed(
        &mut self,
        outgoing: MemoryDomain,
        incoming: MemoryDomain,
        position: f64,
    ) -> Result<MemoryDomain, G2gError> {
        let (width, height) = self.geometry()?;
        let frame_bytes = frame_byte_size(RawVideoFormat::I420, width, height);
        let element = g2g_core::log::short_type_name::<Self>();
        for domain in [&outgoing, &incoming] {
            if domain.require_system_slice(element)?.len() < frame_bytes {
                return Err(G2gError::CapsMismatch);
            }
        }
        if position >= 1.0 {
            return Ok(incoming);
        }
        let mut mixed = outgoing;
        let MemoryDomain::System(pixels) = &mut mixed else {
            return Err(G2gError::UnsupportedDomain);
        };
        blend_incoming(
            pixels.as_mut_slice(),
            incoming.require_system_slice(element)?,
            self.wipe.at(position, width, height),
            (width as usize, height as usize),
        );
        Ok(mixed)
    }

    fn black_frame(&self) -> Result<MemoryDomain, G2gError> {
        let (width, height) = self.geometry()?;
        let mut pixels =
            alloc::vec![NEUTRAL_CHROMA; frame_byte_size(RawVideoFormat::I420, width, height)];
        pixels[..width as usize * height as usize].fill(BLACK_LUMA);
        Ok(MemoryDomain::System(SystemSlice::from_boxed(
            pixels.into_boxed_slice(),
        )))
    }

    async fn emit_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(round) = self.inputs.take_round() {
            let mut domains = [None, None];
            let mut timing = None;
            for (input, frame) in round {
                timing.get_or_insert(frame.timing);
                domains[input] = Some(frame.domain);
            }
            let Some(timing) = timing else {
                return Ok(());
            };
            let (pts_ns, position) = self.next_output_time(timing.pts_ns)?;
            let [outgoing, incoming] = domains;
            let outgoing = outgoing.map_or_else(|| self.black_frame(), Ok)?;
            let incoming = incoming.map_or_else(|| self.black_frame(), Ok)?;
            let domain = self.mixed(outgoing, incoming, position)?;
            let frame = Frame {
                domain,
                timing: FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    ..timing
                },
                sequence: self.emitted,
                meta: Default::default(),
            };
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

fn blend_incoming(
    pixels: &mut [u8],
    incoming: &[u8],
    wipe: WipeFrame<'_>,
    (width, height): (usize, usize),
) {
    let planes = planar_planes(RawVideoFormat::I420, width, height);
    for (plane, (offset, plane_width, plane_height)) in planes.into_iter().enumerate() {
        // chroma takes the opacity of the top left of the four luma pixels it covers
        let subsampling = if plane == 0 { 1 } else { 2 };
        for y in 0..plane_height {
            for x in 0..plane_width {
                let opacity = wipe.outgoing_opacity(x * subsampling, y * subsampling);
                let at = offset + y * plane_width + x;
                pixels[at] = blend_u8(incoming[at], pixels[at], opacity);
            }
        }
    }
}

impl MultiInputElement for Smpte {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SMPTE transitions",
            "Filter/Editor/Video",
            "Applies the standard SMPTE wipes between two video streams",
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
        Some(OUTGOING)
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps
            .intersect(&any_geometry(RawVideoFormat::I420))
            .map_err(|_| G2gError::CapsMismatch)
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(any_geometry(RawVideoFormat::I420)))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(1..),
            height: Dim::Fixed(1..),
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if self.input_caps[input].as_ref() != Some(absolute_caps) {
            self.inputs.clear(input);
            self.input_caps[input] = Some(absolute_caps.clone());
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        self.input_caps[OUTGOING]
            .clone()
            .ok_or(G2gError::NotConfigured)
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.inputs.push(input, frame);
                    self.emit_ready(out).await?;
                }
                PipelinePacket::Eos => {
                    self.inputs.mark_ended(input);
                    self.emit_ready(out).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.configure_pipeline(input, &caps)?;
                    if input == OUTGOING {
                        out.push(PipelinePacket::CapsChanged(caps)).await?;
                    }
                }
                PipelinePacket::Flush => {
                    self.inputs.clear(input);
                    if input == OUTGOING {
                        self.clock = None;
                    }
                }
                // output frames are timed on the outgoing input's segment
                PipelinePacket::Segment(segment) if input == OUTGOING => {
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                tags @ PipelinePacket::Tags { .. } if input == OUTGOING => {
                    out.push(tags).await?;
                }
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SMPTE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(applied) = self.wipe.set_property(name, &value) {
            return applied;
        }
        match name {
            "duration" => self.duration_ns = value.as_uint().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "duration" => Some(PropValue::Uint(self.duration_ns)),
            _ => self.wipe.get_property(name),
        }
    }
}

static SMPTE_PROPS: &[PropertySpec] = &[
    TYPE_PROPERTY,
    BORDER_PROPERTY,
    DEPTH_PROPERTY,
    INVERT_PROPERTY,
    PropertySpec::new(
        "duration",
        PropKind::Uint,
        "length of the transition in nanoseconds",
    )
    .with_default("1000000000"),
];
