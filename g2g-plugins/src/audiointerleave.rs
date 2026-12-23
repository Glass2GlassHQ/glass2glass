// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Channel interleaver on a common timeline (`audiointerleave`). Input pad `i` is
//! channel `i` of the output, as in [`interleave`](crate::interleave), but each
//! buffer goes where its running time puts it: a pad that starts late or skips
//! ahead is silent for that time, and the output starts at running time 0. A pad more
//! than a second ahead of the slowest open one is not read until the others catch up.
//! When every pad has flushed, as after a seek, one `Flush` goes out and the output
//! starts again at 0. A pad that flushes alone plays on behind what it sent.
//!
//! The PCM shape is set with `format` and `rate`, since a fan-in declares its output
//! caps before the pads negotiate.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, FrameTiming, G2gError,
    MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
    Segment,
};

use crate::audioconvert::{
    at_most_a_second_ahead, get_pcm_shape_property, ns_to_samples, samples_to_ns,
    set_pcm_shape_property, silence_byte, PCM_FORMAT_PROPERTY, PCM_RATE_PROPERTY,
};
use crate::interleave::ChannelPerInput;
use crate::jointflush::{FanInEvent, JointFlush};

const DEFAULT_ALIGNMENT_THRESHOLD_NS: u64 = 40_000_000;
const DEFAULT_ALIGNMENT_THRESHOLD_TEXT: &str = "40000000";
const DEFAULT_DISCONT_WAIT_NS: u64 = 1_000_000_000;
const DEFAULT_DISCONT_WAIT_TEXT: &str = "1000000000";
const DEFAULT_OUTPUT_BUFFER_DURATION_NS: u64 = 10_000_000;
const DEFAULT_OUTPUT_BUFFER_DURATION_TEXT: &str = "10000000";

#[derive(Debug)]
struct Run {
    start: u64,
    bytes: Vec<u8>,
}

#[derive(Debug, Default)]
struct PadTimeline {
    segment: Option<Segment>,
    // positions are in samples of the output timeline, and a hole between runs is silence
    runs: VecDeque<Run>,
    end: u64,
    has_started: bool,
    // the pad flushed alone, so its new timestamps are not those of the output
    ignores_timestamps: bool,
    // running time where the timestamps left the sample count
    misaligned_since_ns: Option<u64>,
    done: bool,
}

#[derive(Debug, Clone, Copy)]
struct AlignmentRule {
    threshold_ns: u64,
    discont_wait_ns: u64,
}

impl PadTimeline {
    fn running_time(&self, pts_ns: u64) -> Option<u64> {
        match &self.segment {
            Some(segment) => segment.to_running_time(pts_ns),
            None => Some(pts_ns),
        }
    }

    // where a buffer goes: behind the last one, unless its time is off by the threshold for `discont_wait_ns`
    fn place(&mut self, running_time_ns: u64, sample_rate: u32, rule: AlignmentRule) -> u64 {
        let position = ns_to_samples(running_time_ns, sample_rate);
        if self.ignores_timestamps {
            return self.end;
        }
        if !self.has_started {
            self.has_started = true;
            return position;
        }
        if position.abs_diff(self.end) <= ns_to_samples(rule.threshold_ns, sample_rate) {
            self.misaligned_since_ns = None;
            return self.end;
        }
        let since_ns = *self.misaligned_since_ns.get_or_insert(running_time_ns);
        if running_time_ns.abs_diff(since_ns) < rule.discont_wait_ns {
            return self.end;
        }
        self.misaligned_since_ns = None;
        position
    }

    // samples before `earliest` are already output or already queued, so they are cut off
    fn queue(&mut self, start: u64, bytes: &[u8], bytes_per_sample: usize, output_position: u64) {
        let earliest = self.end.max(output_position);
        let late_samples = earliest.saturating_sub(start);
        let late_bytes = usize::try_from(late_samples)
            .unwrap_or(usize::MAX)
            .saturating_mul(bytes_per_sample);
        let Some(bytes) = bytes.get(late_bytes..).filter(|bytes| !bytes.is_empty()) else {
            return;
        };
        let start = start.max(earliest);
        self.end = start + (bytes.len() / bytes_per_sample) as u64;
        self.runs.push_back(Run {
            start,
            bytes: bytes.to_vec(),
        });
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::audiointerleave::AudioInterleave;
///
/// // gst-launch equivalent: a. ! i.  b. ! i.  audiointerleave name=i ! autoaudiosink
/// let element = AudioInterleave::new(2);
/// ```
#[derive(Debug)]
pub struct AudioInterleave {
    shape: ChannelPerInput,
    alignment: AlignmentRule,
    output_buffer_duration_ns: u64,
    pads: Vec<PadTimeline>,
    joint_flush: JointFlush,
    output_position: u64,
    sequence: u64,
}

impl AudioInterleave {
    /// Panics if `inputs` is zero or more than 255.
    pub fn new(inputs: usize) -> Self {
        Self {
            shape: ChannelPerInput::new(inputs),
            alignment: AlignmentRule {
                threshold_ns: DEFAULT_ALIGNMENT_THRESHOLD_NS,
                discont_wait_ns: DEFAULT_DISCONT_WAIT_NS,
            },
            output_buffer_duration_ns: DEFAULT_OUTPUT_BUFFER_DURATION_NS,
            pads: (0..inputs).map(|_| PadTimeline::default()).collect(),
            joint_flush: JointFlush::new(inputs),
            output_position: 0,
            sequence: 0,
        }
    }

    fn receive(&mut self, input: usize, frame: &Frame) -> Result<(), G2gError> {
        let bytes = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?;
        let bytes_per_sample = self.shape.bytes_per_sample()?;
        if !bytes.len().is_multiple_of(bytes_per_sample) {
            return Err(G2gError::CapsMismatch);
        }
        let pad = &mut self.pads[input];
        let start = match frame.timing.pts() {
            None => pad.end.max(self.output_position),
            Some(pts_ns) => {
                // a buffer outside the pad's segment is not played
                let Some(running_time_ns) = pad.running_time(pts_ns) else {
                    return Ok(());
                };
                pad.place(running_time_ns, self.shape.sample_rate, self.alignment)
            }
        };
        pad.queue(start, bytes, bytes_per_sample, self.output_position);
        Ok(())
    }

    // the samples every open pad has delivered, all that is left once each pad has ended
    fn complete_until(&self) -> u64 {
        let open = self.pads.iter().filter(|pad| !pad.done);
        open.map(|pad| pad.end)
            .min()
            .unwrap_or_else(|| self.pads.iter().map(|pad| pad.end).max().unwrap_or(0))
    }

    async fn emit_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let block = ns_to_samples(self.output_buffer_duration_ns, self.shape.sample_rate).max(1);
        let complete_until = self.complete_until();
        let ended = self.pads.iter().all(|pad| pad.done);
        while self.output_position < complete_until {
            let samples = block.min(complete_until - self.output_position);
            if samples < block && !ended {
                return Ok(());
            }
            self.emit(samples, out).await?;
        }
        Ok(())
    }

    async fn emit(&mut self, samples: u64, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let bytes_per_sample = self.shape.bytes_per_sample()?;
        let (block_start, block_end) = (self.output_position, self.output_position + samples);
        let silence = silence_byte(self.shape.format);
        let mut block = vec![silence; samples as usize * bytes_per_sample * self.pads.len()];
        for (channel, pad) in self.pads.iter_mut().enumerate() {
            while let Some(run) = pad.runs.front() {
                let run_end = run.start + (run.bytes.len() / bytes_per_sample) as u64;
                let (start, end) = (run.start.max(block_start), run_end.min(block_end));
                if start < end {
                    let byte_at = |sample: u64| (sample - run.start) as usize * bytes_per_sample;
                    let taken = &run.bytes[byte_at(start)..byte_at(end)];
                    let at = (start - block_start) as usize;
                    self.shape.write_channel(&mut block, at, channel, taken)?;
                }
                if run_end > block_end {
                    break;
                }
                pad.runs.pop_front();
            }
        }
        self.output_position = block_end;
        let pts_ns = samples_to_ns(block_start, self.shape.sample_rate);
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns: samples_to_ns(block_end, self.shape.sample_rate) - pts_ns,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(block, timing, self.sequence);
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await.map(|_| ())
    }

    async fn take_event(
        &mut self,
        event: FanInEvent,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let (input, packet) = match event {
            FanInEvent::AllInputsFlushed => {
                for pad in &mut self.pads {
                    *pad = PadTimeline {
                        done: pad.done,
                        ..PadTimeline::default()
                    };
                }
                self.output_position = 0;
                return out.push(PipelinePacket::Flush).await.map(|_| ());
            }
            FanInEvent::InputFlushed(input) => {
                self.pads[input].ignores_timestamps = true;
                return Ok(());
            }
            FanInEvent::Packet(input, packet) => (input, packet),
        };
        match packet {
            PipelinePacket::DataFrame(frame) => self.receive(input, &frame)?,
            // the runner sends the merged Eos once every pad has ended
            PipelinePacket::Eos => self.pads[input].done = true,
            PipelinePacket::Segment(segment) => self.pads[input].segment = Some(segment),
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => {
                let pad = &mut self.pads[input];
                if let Some(end_ns) = pad.running_time(pts_ns.saturating_add(duration_ns)) {
                    pad.end = pad.end.max(ns_to_samples(end_ns, self.shape.sample_rate));
                }
            }
            PipelinePacket::CapsChanged(caps) => self.shape.accept_input(&caps)?,
            _ => {}
        }
        Ok(())
    }
}

static AUDIOINTERLEAVE_PROPS: &[PropertySpec] = &[
    PCM_FORMAT_PROPERTY,
    PCM_RATE_PROPERTY,
    PropertySpec::new(
        "alignment-threshold",
        PropKind::Uint,
        "nanoseconds a timestamp may be off the sample count before the buffer is misaligned",
    )
    .with_default(DEFAULT_ALIGNMENT_THRESHOLD_TEXT),
    PropertySpec::new(
        "discont-wait",
        PropKind::Uint,
        "nanoseconds a pad stays misaligned before its buffers move to their timestamps",
    )
    .with_default(DEFAULT_DISCONT_WAIT_TEXT),
    PropertySpec::new(
        "output-buffer-duration",
        PropKind::Uint,
        "nanoseconds of audio in each output buffer",
    )
    .with_default(DEFAULT_OUTPUT_BUFFER_DURATION_TEXT),
];

impl MultiInputElement for AudioInterleave {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.pads.len()
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&self.shape.input_caps())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(self.shape.input_caps()))
    }

    fn caps_constraint_for_output(&self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(
            self.shape.output_caps(),
        )))
    }

    fn configure_pipeline(
        &mut self,
        _input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        self.shape.accept_input(absolute_caps)?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn may_read_input(&self, input: usize) -> bool {
        let position = |pad: &PadTimeline| pad.end.max(self.output_position);
        let open = self.pads.iter().filter(|pad| !pad.done);
        self.joint_flush.may_read_input(input).unwrap_or_else(|| {
            at_most_a_second_ahead(
                position(&self.pads[input]),
                open.map(position),
                self.shape.sample_rate,
            )
        })
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(self.shape.output_caps())
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Audio interleaver on a common timeline",
            "Filter/Converter/Audio",
            "Merges mono PCM inputs into one stream with a channel for each, aligned by running time",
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
            self.joint_flush.push(input, packet);
            while let Some(event) = self.joint_flush.pop() {
                self.take_event(event, out).await?;
                self.emit_ready(out).await?;
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        AUDIOINTERLEAVE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let ns = || value.as_uint().ok_or(PropError::Type);
        match name {
            "alignment-threshold" => self.alignment.threshold_ns = ns()?,
            "discont-wait" => self.alignment.discont_wait_ns = ns()?,
            "output-buffer-duration" => {
                self.output_buffer_duration_ns = match ns()? {
                    0 => return Err(PropError::Value),
                    duration_ns => duration_ns,
                }
            }
            _ => {
                let (format, rate) = (&mut self.shape.format, &mut self.shape.sample_rate);
                return set_pcm_shape_property(format, rate, name, value);
            }
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let ns = match name {
            "alignment-threshold" => self.alignment.threshold_ns,
            "discont-wait" => self.alignment.discont_wait_ns,
            "output-buffer-duration" => self.output_buffer_duration_ns,
            _ => return get_pcm_shape_property(self.shape.format, self.shape.sample_rate, name),
        };
        Some(PropValue::Uint(ns))
    }
}
