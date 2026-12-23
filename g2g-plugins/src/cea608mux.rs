// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::{PadKind, PadRequest};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ClosedCaptionFormat, ConfigureOutcome, ElementMetadata,
    FrameTiming, G2gError, JointRestart, MultiInputElement, OutputSink, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, Segment,
};

use crate::access_unit::lowers_start;
use crate::cea::{parse_cea608_raw, write_s334_1a, CcTriple, CC_NULL};
use crate::livemux::{wall_clock_ns, LIVE_MUX_LATENCY_PROPERTY};
use crate::mux::push_muxed_bytes;
use crate::windowedmux::{LiveAnchor, MuxInput, QueuedPayload};

const NANOSECONDS_PER_SECOND: u64 = 1_000_000_000;

// the rates gst's cea608mux offers
const FRAME_RATES: [(u32, u32); 8] = [
    (60, 1),
    (60_000, 1_001),
    (50, 1),
    (30, 1),
    (30_000, 1_001),
    (25, 1),
    (24, 1),
    (24_000, 1_001),
];

// line 21 carries one byte pair in each of its two fields
const FIELDS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StartTimeSelection {
    Zero,
    First,
}

const ZERO: &str = "zero";
const FIRST: &str = "first";

static CEA608MUX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "framerate",
        PropKind::Fraction,
        "output frame rate: above 30 fps each frame has one field's byte pair, the fields taking turns, and otherwise both",
    )
    .with_default("60/1"),
    PropertySpec::new(
        "start-time-selection",
        PropKind::Str,
        "whether the output starts at time zero or at the first input frame",
    )
    .with_default(ZERO)
    .with_enum_values("zero | first"),
    LIVE_MUX_LATENCY_PROPERTY,
];

#[derive(Debug, Clone, Copy)]
struct OutputFrame {
    start_ns: u64,
    end_ns: u64,
}

#[derive(Debug)]
pub struct Cea608Mux {
    inputs: Vec<MuxInput<Vec<CcTriple>>>,
    // per input, 0 for `cc1` and 1 for `cc3`
    fields: Vec<usize>,
    waiting: [VecDeque<CcTriple>; FIELDS],
    segments: Vec<Option<Segment>>,
    segment_has_frames: Vec<bool>,
    // new segments, as at a loop
    restarts: JointRestart,
    // from the inputs that are a pass of the loop ahead
    next_pass: VecDeque<(usize, PipelinePacket)>,
    framerate: (u32, u32),
    start_time_selection: StartTimeSelection,
    first_pts_ns: Option<u64>,
    frames_sent: u64,
    caps_emitted: bool,
    live: bool,
    live_anchor: Option<LiveAnchor>,
    latency_ns: u64,
    sequence: u64,
}

impl Cea608Mux {
    pub fn new(inputs: usize) -> Self {
        Self {
            inputs: (0..inputs).map(|_| MuxInput::default()).collect(),
            fields: (0..inputs).collect(),
            waiting: Default::default(),
            segments: vec![None; inputs],
            segment_has_frames: vec![false; inputs],
            restarts: JointRestart::new(inputs),
            next_pass: VecDeque::new(),
            framerate: FRAME_RATES[0],
            start_time_selection: StartTimeSelection::Zero,
            first_pts_ns: None,
            frames_sent: 0,
            caps_emitted: false,
            live: false,
            live_anchor: None,
            latency_ns: 0,
            sequence: 0,
        }
    }

    fn frames_ns(&self, frames: u64) -> u64 {
        let (numerator, denominator) = self.framerate;
        let nanoseconds =
            u128::from(frames) * u128::from(denominator) * u128::from(NANOSECONDS_PER_SECOND)
                / u128::from(numerator);
        nanoseconds as u64
    }

    fn next_frame(&self) -> Option<OutputFrame> {
        let origin_ns = match self.start_time_selection {
            StartTimeSelection::Zero => 0,
            StartTimeSelection::First => self.first_pts_ns?,
        };
        Some(OutputFrame {
            start_ns: origin_ns.saturating_add(self.frames_ns(self.frames_sent)),
            end_ns: origin_ns.saturating_add(self.frames_ns(self.frames_sent + 1)),
        })
    }

    fn is_complete(&self, frame: OutputFrame, now_ns: Option<u64>) -> bool {
        let deadline_passed = self
            .live_anchor
            .filter(|_| self.live)
            .zip(now_ns)
            .is_some_and(|(anchor, now_ns)| {
                anchor.deadline_passed(frame.end_ns, self.latency_ns, now_ns)
            });
        deadline_passed
            || self
                .inputs
                .iter()
                .all(|input| input.has_nothing_more_before(frame.end_ns))
    }

    fn take_pairs_before(&mut self, end_ns: u64) {
        for (input, &field) in self.inputs.iter_mut().zip(&self.fields) {
            while let Some(queued) = input
                .queue
                .pop_front_if(|queued| queued.timing.pts_ns < end_ns)
            {
                self.waiting[field].extend(queued.payload);
            }
        }
    }

    fn has_ended(&self) -> bool {
        self.inputs
            .iter()
            .all(|input| input.ended && input.queue.is_empty())
            && self.waiting.iter().all(VecDeque::is_empty)
    }

    fn next_pair(&mut self, field: usize) -> CcTriple {
        self.waiting[field].pop_front().unwrap_or(CcTriple {
            cc_type: field as u8,
            b0: CC_NULL,
            b1: CC_NULL,
        })
    }

    async fn drain(
        &mut self,
        now_ns: Option<u64>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        while let Some(frame) = self.next_frame() {
            if !self.is_complete(frame, now_ns) {
                return Ok(());
            }
            self.take_pairs_before(frame.end_ns);
            if self.has_ended() {
                return Ok(());
            }
            let (numerator, denominator) = self.framerate;
            let one_field_per_frame = numerator > 30 * denominator;
            let pairs = if one_field_per_frame {
                let field = (self.frames_sent % FIELDS as u64) as usize;
                Vec::from([self.next_pair(field)])
            } else {
                (0..FIELDS).map(|field| self.next_pair(field)).collect()
            };
            if !self.caps_emitted {
                out.push(PipelinePacket::CapsChanged(self.output_caps()?))
                    .await?;
                self.caps_emitted = true;
            }
            self.frames_sent += 1;
            let timing = FrameTiming {
                pts_ns: frame.start_ns,
                duration_ns: frame.end_ns - frame.start_ns,
                ..FrameTiming::default()
            };
            push_muxed_bytes(out, write_s334_1a(&pairs), timing, &mut self.sequence).await?;
        }
        Ok(())
    }

    fn queue(&mut self, input: usize, timing: FrameTiming, payload: &[u8], now_ns: Option<u64>) {
        let field = self.fields[input];
        let mut pairs = parse_cea608_raw(payload, field as u8);
        // padding is written again wherever a field has nothing to send
        pairs.retain(|pair| (pair.b0 | pair.b1) & 0x7F != 0);
        let Some(pts_ns) = timing.pts() else {
            self.waiting[field].extend(pairs);
            return;
        };
        if self.frames_sent == 0 {
            self.first_pts_ns = Some(self.first_pts_ns.map_or(pts_ns, |first| first.min(pts_ns)));
        }
        if let Some(wall_ns) = now_ns {
            self.live_anchor
                .get_or_insert(LiveAnchor { pts_ns, wall_ns });
        }
        self.inputs[input].queue.push_back(QueuedPayload {
            timing,
            payload: pairs,
        });
    }
}

impl Cea608Mux {
    // whether `segment` starts the stream of an input over, as at a loop
    fn begins_next_pass(&mut self, input: usize, segment: Segment) -> bool {
        let last = self.segments[input].replace(segment);
        let only_lowered = last.is_some_and(|last| lowers_start(&last, &segment));
        !only_lowered && core::mem::take(&mut self.segment_has_frames[input])
    }

    async fn receive(
        &mut self,
        input: usize,
        packet: PipelinePacket,
        now_ns: Option<u64>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let is_a_pass_ahead = self.restarts.is_waiting() && !self.restarts.awaits(input);
        match packet {
            PipelinePacket::Flush => return self.flush(input, out).await,
            PipelinePacket::Tick => {}
            packet if is_a_pass_ahead => {
                if matches!(
                    packet,
                    PipelinePacket::DataFrame(_) | PipelinePacket::Gap { .. }
                ) {
                    self.restarts.note_frame(input);
                }
                self.next_pass.push_back((input, packet));
                return Ok(());
            }
            PipelinePacket::DataFrame(frame) => {
                let payload = frame
                    .domain
                    .require_system_slice(short_type_name::<Self>())?;
                self.queue(input, frame.timing, payload, now_ns);
                self.segment_has_frames[input] = true;
                self.restarts.note_frame(input);
            }
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => {
                self.inputs[input].note_gap(pts_ns, duration_ns);
                self.restarts.note_frame(input);
            }
            // the runner sends the merged Eos once every input has ended
            PipelinePacket::Eos => {
                self.inputs[input].ended = true;
                self.restarts.note_end(input);
            }
            PipelinePacket::Segment(segment) if self.begins_next_pass(input, segment) => {
                // nothing more comes for the pass the others are still in
                self.inputs[input].ended = true;
                self.restarts.note_restart(input);
                self.next_pass.push_back((input, packet));
            }
            PipelinePacket::CapsChanged(_) | PipelinePacket::Tags { .. } => return Ok(()),
            PipelinePacket::Segment(_) if input != 0 => return Ok(()),
            other => return out.push(other).await.map(|_| ()),
        }
        self.drain(now_ns, out).await
    }

    async fn flush(&mut self, input: usize, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        self.inputs[input] = MuxInput::default();
        self.waiting[self.fields[input]].clear();
        self.segments[input] = None;
        self.segment_has_frames[input] = false;
        self.restarts.forget_restart(input);
        self.next_pass.retain(|(held, _)| *held != input);
        // the first input's flush restarts the output
        if input != 0 {
            return Ok(());
        }
        let queued = self.inputs.iter().filter_map(|input| input.queue.front());
        self.first_pts_ns = queued.map(|payload| payload.timing.pts_ns).min();
        self.frames_sent = 0;
        self.live_anchor = None;
        out.push(PipelinePacket::Flush).await.map(|_| ())
    }

    async fn begin_next_pass(
        &mut self,
        now_ns: Option<u64>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.restarts.every_input_restarted() {
            self.drain(now_ns, out).await?;
            self.first_pts_ns = None;
            self.frames_sent = 0;
            self.live_anchor = None;
        }
        for (input, state) in self.inputs.iter_mut().enumerate() {
            if self.restarts.has_restarted(input) {
                state.ended = self.restarts.has_ended(input);
            }
        }
        self.restarts.reset();
        for (input, packet) in core::mem::take(&mut self.next_pass) {
            self.receive(input, packet, now_ns, out).await?;
        }
        Ok(())
    }
}

impl MultiInputElement for Cea608Mux {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.inputs.len()
    }

    fn input_pad_index(&self, request: &PadRequest, _ordinal: usize) -> Option<usize> {
        // the pad of field 2 is the only input when nothing is linked to that of field 1
        (request.kind == PadKind::Any && request.index < FIELDS)
            .then(|| request.index.min(self.inputs.len() - 1))
    }

    fn set_input_pad_request(&mut self, input: usize, request: &PadRequest) {
        self.fields[input] = request.index;
    }

    fn tick_interval_ns(&self) -> Option<u64> {
        Some(self.frames_ns(1))
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::ClosedCaption {
                format: ClosedCaptionFormat::Cea608Raw,
            } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(Caps::ClosedCaption {
            format: ClosedCaptionFormat::Cea608Raw,
        }))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        if input >= FIELDS {
            return Err(G2gError::CapsMismatch);
        }
        self.intercept_caps(input, absolute_caps)?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Caps::ClosedCaption {
            format: ClosedCaptionFormat::Cea608S334,
        })
    }

    fn configure_liveness(&mut self, live: bool) {
        self.live = live;
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "CEA-608 field muxer",
            "Muxer/ClosedCaption",
            "Joins the raw CEA-608 byte pairs of the two line-21 fields into an S334-1A stream at a fixed frame rate",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        CEA608MUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match (name, value) {
            ("framerate", PropValue::Fraction(numerator, denominator)) => {
                self.framerate = FRAME_RATES
                    .into_iter()
                    .find(|(n, d)| {
                        (i64::from(*n), i64::from(*d))
                            == (i64::from(numerator), i64::from(denominator))
                    })
                    .ok_or(PropError::Value)?;
            }
            ("start-time-selection", PropValue::Str(nick)) => {
                self.start_time_selection = match nick.as_str() {
                    ZERO => StartTimeSelection::Zero,
                    FIRST => StartTimeSelection::First,
                    _ => return Err(PropError::Value),
                };
            }
            ("latency", PropValue::Uint(latency_ns)) => self.latency_ns = latency_ns,
            ("framerate" | "start-time-selection" | "latency", _) => return Err(PropError::Type),
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "framerate" => Some(PropValue::Fraction(
                self.framerate.0 as i32,
                self.framerate.1 as i32,
            )),
            "start-time-selection" => Some(PropValue::Str(String::from(
                match self.start_time_selection {
                    StartTimeSelection::Zero => ZERO,
                    StartTimeSelection::First => FIRST,
                },
            ))),
            "latency" => Some(PropValue::Uint(self.latency_ns)),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let now_ns = wall_clock_ns();
            self.receive(input, packet, now_ns, out).await?;
            while self.restarts.is_settled() {
                self.begin_next_pass(now_ns, out).await?;
            }
            Ok(())
        })
    }
}
