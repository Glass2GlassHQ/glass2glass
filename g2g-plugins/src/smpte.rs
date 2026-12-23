// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;

use g2g_core::caps::frame_period_ns_or_assumed;
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::{DomainSet, MemoryDomainKind, SystemSlice};
use g2g_core::time::NANOS_PER_SECOND;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    InputAggregator, MemoryDomain, MultiInputElement, OutputSink, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, RawVideoFormat, Segment, MOST_PICTURES_AHEAD,
};

use crate::jointflush::{FanInEvent, JointFlush};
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
    last_ns: u64,
    next_ns: u64,
}

#[derive(Debug, Clone, Copy)]
struct WaitingSegment {
    segment: Segment,
    outgoing_frames_ahead: u64,
}

#[derive(Debug)]
struct QueuedPicture {
    frame: Frame,
    caps: Caps,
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
    inputs: InputAggregator<QueuedPicture>,
    joint_flush: JointFlush,
    // of the next picture to arrive
    input_caps: [Option<Caps>; INPUTS],
    // of the last picture mixed, the outgoing one is announced
    mixed_caps: [Option<Caps>; INPUTS],
    clock: Option<OutputClock>,
    outgoing_queued: u64,
    outgoing_taken: u64,
    waiting_segments: VecDeque<WaitingSegment>,
    segment_began: bool,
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
            joint_flush: JointFlush::new(INPUTS),
            input_caps: [None, None],
            mixed_caps: [None, None],
            clock: None,
            outgoing_queued: 0,
            outgoing_taken: 0,
            waiting_segments: VecDeque::new(),
            segment_began: false,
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
        let [outgoing, incoming] = &self.mixed_caps;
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
    fn next_output_time(
        &mut self,
        timing: FrameTiming,
        has_outgoing: bool,
    ) -> Result<(u64, f64), G2gError> {
        let Some(Caps::RawVideo { framerate, .. }) = &self.mixed_caps[OUTGOING] else {
            return Err(G2gError::NotConfigured);
        };
        let period_ns = match timing.duration_ns {
            0 => frame_period_ns_or_assumed(framerate),
            duration_ns => duration_ns,
        };
        let outgoing_pts_ns = timing.pts().filter(|_| has_outgoing);
        let next_ns = self.clock.map(|clock| clock.next_ns);
        let goes_back = outgoing_pts_ns
            .zip(self.clock)
            .is_some_and(|(pts_ns, clock)| pts_ns <= clock.last_ns);
        if has_outgoing && core::mem::take(&mut self.segment_began) && goes_back {
            self.clock = None;
        }
        let pts_ns = outgoing_pts_ns
            .or(next_ns)
            .or(timing.pts())
            .unwrap_or_default();
        let clock = self.clock.get_or_insert(OutputClock {
            start_ns: pts_ns,
            last_ns: pts_ns,
            next_ns: pts_ns,
        });
        clock.last_ns = pts_ns;
        clock.next_ns = pts_ns.saturating_add(period_ns);
        let elapsed_ns = pts_ns.saturating_sub(clock.start_ns);
        let position = match elapsed_ns < self.duration_ns {
            true => elapsed_ns as f64 / self.duration_ns as f64,
            false => 1.0,
        };
        Ok((pts_ns, position))
    }

    async fn flush_input(
        &mut self,
        input: usize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        self.inputs.clear(input);
        if input == OUTGOING {
            self.outgoing_taken = self.outgoing_queued;
            self.waiting_segments.clear();
            self.clock = None;
            out.push(PipelinePacket::Flush).await?;
        }
        Ok(())
    }

    async fn take_packet(
        &mut self,
        input: usize,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        match packet {
            PipelinePacket::DataFrame(frame) => {
                self.outgoing_queued += u64::from(input == OUTGOING);
                let caps = self.input_caps[input]
                    .clone()
                    .ok_or(G2gError::NotConfigured)?;
                self.inputs.push(input, QueuedPicture { frame, caps });
                self.emit_ready(out).await?;
            }
            PipelinePacket::Eos => {
                self.inputs.mark_ended(input);
                self.emit_ready(out).await?;
            }
            PipelinePacket::CapsChanged(caps) => {
                self.configure_pipeline(input, &caps)?;
            }
            // output frames are timed on the outgoing input's segment
            PipelinePacket::Segment(segment) if input == OUTGOING => {
                self.waiting_segments.push_back(WaitingSegment {
                    segment,
                    outgoing_frames_ahead: self.outgoing_queued,
                });
                self.send_due_segments(out).await?;
            }
            tags @ PipelinePacket::Tags { .. } if input == OUTGOING => {
                out.push(tags).await?;
            }
            _ => {}
        }
        Ok(())
    }

    async fn send_due_segments(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(due) = self
            .waiting_segments
            .pop_front_if(|waiting| waiting.outgoing_frames_ahead <= self.outgoing_taken)
        {
            self.segment_began = true;
            out.push(PipelinePacket::Segment(due.segment)).await?;
        }
        Ok(())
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
            for (input, QueuedPicture { frame, caps }) in round {
                timing.get_or_insert(frame.timing);
                domains[input] = Some(frame.domain);
                if self.mixed_caps[input].as_ref() == Some(&caps) {
                    continue;
                }
                self.mixed_caps[input] = Some(caps.clone());
                if input == OUTGOING {
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
            }
            let Some(timing) = timing else {
                return Ok(());
            };
            let [outgoing, incoming] = domains;
            let (pts_ns, position) = self.next_output_time(timing, outgoing.is_some())?;
            self.outgoing_taken += u64::from(outgoing.is_some());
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
            self.send_due_segments(out).await?;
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

    // the pictures still queued go out under the caps they came with
    fn forwards_caps_changes(&self) -> bool {
        true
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
        self.input_caps[input] = Some(absolute_caps.clone());
        // downstream is negotiated with the first caps
        self.mixed_caps[input].get_or_insert_with(|| absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn may_read_input(&self, input: usize) -> bool {
        let has_room = self.inputs.queued(input) < MOST_PICTURES_AHEAD;
        self.joint_flush.may_read_input(input).unwrap_or(has_room)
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
            self.joint_flush.push(input, packet);
            while let Some(event) = self.joint_flush.pop() {
                match event {
                    FanInEvent::AllInputsFlushed => {
                        for input in 0..INPUTS {
                            self.flush_input(input, out).await?;
                        }
                    }
                    FanInEvent::InputFlushed(input) => self.flush_input(input, out).await?,
                    FanInEvent::Packet(input, packet) => {
                        self.take_packet(input, packet, out).await?
                    }
                }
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
