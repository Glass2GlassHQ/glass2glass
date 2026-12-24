// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Audio mixer (`audiomixer`), the summing fan-in counterpart to the
//! passthrough `InterleaveMux`. Combines N interleaved S16LE inputs into one
//! output by adding samples and clamping to the i16 range. CPU-only `no_std`.
//!
//! Alignment is by running time: each input buffer lands on a shared output timeline
//! at the sample-frame its PTS maps to under its input's `Segment`, so streams that
//! arrive out of step still mix at the right instant. Overlapping regions sum; a gap between an input's
//! buffers (a PTS jump) mixes as silence for that input. A buffer whose PTS is
//! at or behind where the input already wrote is treated as continuous and
//! appended (covers zero / duplicate PTS). A span is emitted once every open
//! input has covered it; an input at EOS stops driving the timeline (its place
//! mixed as silence), and one that sent a `Gap` counts as silent up to its end.
//! An input more than a second ahead of the slowest open one is not read until
//! the others catch up. When every input has flushed, as after a seek, one `Flush` and
//! the first new `Segment` go out; an input that flushes alone plays on behind what it
//! sent. Sample-rate and channel reconciliation stay upstream
//! (`audioresample` / `audioconvert`), matching gst `audiomixer`.

use core::future::Future;
use core::ops::Range;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::SystemSlice;
use g2g_core::{
    AudioFormat, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    MemoryDomain, MultiInputElement, OutputSink, PipelinePacket, Segment,
};

use crate::audioconvert::{at_most_a_second_ahead, ns_to_samples, samples_to_ns};
use crate::jointflush::{FanInEvent, JointFlush};
use crate::padtimeline::PadTimeline;

// matroska rounds timestamps to a millisecond
const ROUNDED_STAMP_NS: u64 = 1_000_000;
const BYTES_PER_SAMPLE: usize = 2;

/// # Example
///
/// ```no_run
/// use g2g_core::{AudioFormat, Caps, ChannelLayout};
/// use g2g_plugins::audiomixer::AudioMixer;
///
/// let output = Caps::Audio {
///     format: AudioFormat::PcmS16Le,
///     channels: 2,
///     sample_rate: 48_000,
///     channel_layout: ChannelLayout::UNSPECIFIED,
/// };
/// let mixer = AudioMixer::new(2, output);
/// ```
#[derive(Debug)]
pub struct AudioMixer {
    output: Caps,
    channels: usize,
    sample_rate: u32,
    pads: Vec<MixerPad>,
    joint_flush: JointFlush,
    awaits_segment: bool,
    // the start of the segment sent behind a Flush
    segment_start_ns: u64,
    // sample frames up to here are sent, `None` before the first
    sent_until: Option<u64>,
    emitted: u64,
}

#[derive(Debug, Default)]
struct MixerPad {
    timeline: PadTimeline,
    // sample frame its `Gap`s reach
    quiet_until: u64,
    done: bool,
}

impl MixerPad {
    /// The sample-frame up to which nothing more is to come from this input.
    fn covered_until(&self) -> u64 {
        self.timeline.end.max(self.quiet_until)
    }
}

impl AudioMixer {
    /// A mixer with `inputs` input pads producing `output` caps. `output` is the
    /// fixed merged-output caps (the negotiated S16LE shape); its channel count
    /// and sample rate drive the PTS-to-sample-frame mapping.
    pub fn new(inputs: usize, output: Caps) -> Self {
        assert!(inputs > 0, "AudioMixer needs at least one input");
        let (channels, sample_rate) = match &output {
            Caps::Audio {
                channels,
                sample_rate,
                ..
            } => (*channels as usize, *sample_rate),
            _ => panic!("AudioMixer output must be Caps::Audio"),
        };
        Self {
            output,
            channels,
            sample_rate,
            pads: (0..inputs).map(|_| MixerPad::default()).collect(),
            joint_flush: JointFlush::new(inputs),
            awaits_segment: false,
            segment_start_ns: 0,
            sent_until: None,
            emitted: 0,
        }
    }

    fn bytes_per_frame(&self) -> usize {
        self.channels * BYTES_PER_SAMPLE
    }

    fn open_pads(&self) -> impl Iterator<Item = &MixerPad> {
        self.pads.iter().filter(|pad| !pad.done)
    }

    // the next sample frame to send, which starts at the earliest one queued
    fn output_position(&self) -> u64 {
        let first_queued = || {
            let queued = self
                .pads
                .iter()
                .filter_map(|pad| pad.timeline.first_queued());
            queued.min().unwrap_or(0)
        };
        self.sent_until.unwrap_or_else(first_queued)
    }

    fn queue(&mut self, input: usize, pts_ns: Option<u64>, bytes: &[u8]) {
        let bytes_per_frame = self.bytes_per_frame();
        if bytes_per_frame == 0 {
            return;
        }
        let whole_frames = &bytes[..bytes.len() - bytes.len() % bytes_per_frame];
        let output_position = self.output_position();
        let timeline = &mut self.pads[input].timeline;
        let (position, played) = match pts_ns {
            None => (output_position, whole_frames),
            Some(pts_ns) => {
                let clipped =
                    timeline.clip(pts_ns, whole_frames, bytes_per_frame, self.sample_rate);
                let Some((running_time_ns, played)) = clipped else {
                    return;
                };
                (ns_to_samples(running_time_ns, self.sample_rate), played)
            }
        };
        // Continuous append when the PTS is at or behind the input's own
        // position (zero / duplicate / slightly-behind PTS); honor a forward
        // gap otherwise.
        let rounding = ns_to_samples(ROUNDED_STAMP_NS, self.sample_rate);
        let start = if timeline.end > 0 && position < timeline.end + rounding {
            timeline.end
        } else {
            position
        };
        let sent_until = self.sent_until.unwrap_or(0);
        // a buffer inside its input's own `Gap` can be behind what is already emitted
        let start = start.max(sent_until);
        timeline.queue(start, played, bytes_per_frame, sent_until);
    }

    fn restart(&mut self) {
        for pad in &mut self.pads {
            *pad = MixerPad {
                done: pad.done,
                ..MixerPad::default()
            };
        }
        self.sent_until = None;
        self.segment_start_ns = 0;
    }

    async fn take_event(
        &mut self,
        event: FanInEvent,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let (input, packet) = match event {
            FanInEvent::AllInputsFlushed => {
                self.restart();
                self.awaits_segment = true;
                return out.push(PipelinePacket::Flush).await.map(|_| ());
            }
            FanInEvent::InputFlushed(input) => {
                self.pads[input].quiet_until = 0;
                return Ok(());
            }
            FanInEvent::Packet(input, packet) => (input, packet),
        };
        match packet {
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame
                    .domain
                    .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                self.queue(input, frame.timing.pts(), bytes);
            }
            // A per-input Eos is informational: the runner emits the single
            // merged Eos once every input ends (the InterleaveMux contract).
            // The finished input stops driving the timeline; its place mixes
            // as silence past its coverage.
            PipelinePacket::Eos => self.pads[input].done = true,
            PipelinePacket::Segment(segment) => {
                self.pads[input].timeline.segment = Some(segment);
                // the samples after a seek keep the stream time of the first input that restarts
                if core::mem::take(&mut self.awaits_segment) {
                    self.segment_start_ns = segment.start;
                    let sent = Segment {
                        start: segment.start,
                        time: segment.time,
                        ..Segment::new()
                    };
                    out.push(PipelinePacket::Segment(sent)).await?;
                }
            }
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => {
                let pad = &mut self.pads[input];
                if let Some(end_ns) = pad.timeline.gap_end(pts_ns, duration_ns) {
                    let end = ns_to_samples(end_ns, self.sample_rate);
                    pad.quiet_until = pad.quiet_until.max(end);
                }
            }
            // Output caps are fixed; per-input caps are not forwarded.
            _ => {}
        }
        Ok(())
    }

    /// Emit every span the timeline can now safely commit: contiguous from
    /// the output position up to the earliest coverage among still-open inputs (or all
    /// remaining samples once every input is done).
    async fn emit_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let last_queued = self.pads.iter().map(|pad| pad.timeline.end).max();
        let last_queued = last_queued.unwrap_or(0);
        let covered = self.open_pads().map(MixerPad::covered_until).min();
        // a `Gap` on every open input reaches past the samples there are
        let safe = covered.map_or(last_queued, |covered| covered.min(last_queued));
        let mut position = self.output_position();
        while position < safe {
            // the distance to a damaged timestamp has no limit, so one frame lasts a second at most
            let end = safe.min(position + u64::from(self.sample_rate));
            self.emit(position..end, out).await?;
            position = end;
        }
        Ok(())
    }

    async fn emit(&mut self, span: Range<u64>, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let mut sums = vec![0i32; (span.end - span.start) as usize * self.channels];
        let bytes_per_frame = self.bytes_per_frame();
        for pad in &mut self.pads {
            pad.timeline
                .take_block(span.clone(), bytes_per_frame, |at, bytes| {
                    accumulate(&mut sums[at * self.channels..], bytes);
                    Ok(())
                })?;
        }
        self.sent_until = Some(span.end);
        let running_time_ns = samples_to_ns(span.start, self.sample_rate);
        let end_ns = samples_to_ns(span.end, self.sample_rate);
        let out_frame = Frame {
            domain: MemoryDomain::System(SystemSlice::from_boxed(clamp_to_bytes(&sums))),
            timing: FrameTiming {
                pts_ns: self.segment_start_ns.saturating_add(running_time_ns),
                duration_ns: end_ns.saturating_sub(running_time_ns),
                ..FrameTiming::default()
            },
            sequence: self.emitted,
            meta: Default::default(),
        };
        self.emitted += 1;
        out.push(PipelinePacket::DataFrame(out_frame)).await?;
        Ok(())
    }
}

impl MultiInputElement for AudioMixer {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Sums host memory, so every pad takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.pads.len()
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&self.output)
    }

    /// Samples are summed as they come, so every input carries the output's
    /// rate and channel count.
    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(self.output.clone()))
    }

    /// The merged output caps are fixed at construction (the negotiated S16LE
    /// shape), like `InterleaveMux`.
    fn caps_constraint_for_output(&self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(self.output.clone())))
    }

    fn configure_pipeline(
        &mut self,
        _input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        match absolute_caps.intersect(&self.output)? {
            Caps::Audio {
                format: AudioFormat::PcmS16Le,
                ..
            } => Ok(ConfigureOutcome::Accepted),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn may_read_input(&self, input: usize) -> bool {
        let output_position = self.output_position();
        let position = |pad: &MixerPad| pad.covered_until().max(output_position);
        self.joint_flush.may_read_input(input).unwrap_or_else(|| {
            at_most_a_second_ahead(
                position(&self.pads[input]),
                self.open_pads().map(position),
                self.sample_rate,
            )
        })
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(self.output.clone())
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Audio mixer",
            "Filter/Audio",
            "Sums N time-aligned PCM audio inputs into one output stream (the gst `audiomixer` analog).",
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
}

/// Add S16LE `bytes` into an i32 accumulator lane-for-lane; excess bytes past
/// `acc` are ignored.
fn accumulate(acc: &mut [i32], bytes: &[u8]) {
    for (dst, chunk) in acc.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
        *dst += i16::from_le_bytes([chunk[0], chunk[1]]) as i32;
    }
}

/// Clamp an i32 accumulator to the i16 range as S16LE bytes.
fn clamp_to_bytes(acc: &[i32]) -> Box<[u8]> {
    let mut out = vec![0u8; acc.len() * 2].into_boxed_slice();
    for (v, chunk) in acc.iter().zip(out.as_chunks_mut::<2>().0.iter_mut()) {
        let s = (*v).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        chunk.copy_from_slice(&s.to_le_bytes());
    }
    out
}

/// Sum N interleaved S16LE buffers sample-wise, clamping to the i16 range.
/// Shorter buffers contribute zero past their end, so the result spans the
/// longest input.
#[cfg(test)]
fn mix(buffers: &[&[u8]]) -> Box<[u8]> {
    let max_samples = buffers.iter().map(|b| b.len() / 2).max().unwrap_or(0);
    let mut acc = vec![0i32; max_samples];
    for b in buffers {
        accumulate(&mut acc, b);
    }
    clamp_to_bytes(&acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(samples: &[i16]) -> Vec<u8> {
        let mut v = vec![0u8; samples.len() * 2];
        for (i, s) in samples.iter().enumerate() {
            v[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
        }
        v
    }

    fn unpack(bytes: &[u8]) -> Vec<i16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[test]
    fn mixes_and_clamps() {
        let a = pack(&[100, -200, 20000]);
        let b = pack(&[50, 100, 20000]);
        // 100+50, -200+100, 20000+20000 (saturates).
        assert_eq!(unpack(&mix(&[&a, &b])), [150, -100, i16::MAX]);
    }

    #[test]
    fn unequal_lengths_span_the_longest() {
        let a = pack(&[1000, 2000, 3000]);
        let b = pack(&[1, 2]);
        // third sample takes a alone (b is shorter).
        assert_eq!(unpack(&mix(&[&a, &b])), [1001, 2002, 3000]);
    }

    #[test]
    fn single_buffer_passes_through() {
        let a = pack(&[7, -7]);
        assert_eq!(unpack(&mix(&[&a])), [7, -7]);
    }
}
