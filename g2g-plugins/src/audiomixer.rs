// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Audio mixer (`audiomixer`), the summing fan-in counterpart to the
//! passthrough `InterleaveMux`. Combines N interleaved S16LE inputs into one
//! output by adding samples and clamping to the i16 range. CPU-only `no_std`.
//!
//! Alignment is PTS-based: each input buffer lands on a shared output timeline
//! at the sample-frame its PTS maps to, so streams that arrive out of step still
//! mix at the right instant. Overlapping regions sum; a gap between an input's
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
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::SystemSlice;
use g2g_core::{
    AudioFormat, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    MemoryDomain, MultiInputElement, OutputSink, PipelinePacket,
};

use crate::audioconvert::{at_most_a_second_ahead, ns_to_samples, samples_to_ns};
use crate::fifobuffer::FifoBuffer;
use crate::jointflush::{FanInEvent, JointFlush};

// matroska rounds timestamps to a millisecond
const ROUNDED_STAMP_NS: u64 = 1_000_000;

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
    inputs: usize,
    output: Caps,
    channels: usize,
    sample_rate: u32,
    done: Vec<bool>,
    /// Per input: the absolute sample-frame up to which the input has delivered
    /// (where its next buffer appends when continuous).
    end_frame: Vec<u64>,
    /// Per input: the absolute sample-frame its `Gap`s reach.
    quiet_until_frame: Vec<u64>,
    joint_flush: JointFlush,
    awaits_segment: bool,
    /// Interleaved i32 accumulator of summed samples, `acc[0]` at `acc_start`.
    acc: FifoBuffer<i32>,
    /// Absolute sample-frame index of the first slot in `acc`.
    acc_start: u64,
    /// Whether `acc_start` has been anchored to the first buffer's position.
    started: bool,
    /// Whether any span has been emitted (locks `acc_start` from moving down).
    emitted_any: bool,
    emitted: u64,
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
            inputs,
            output,
            channels,
            sample_rate,
            done: vec![false; inputs],
            end_frame: vec![0; inputs],
            quiet_until_frame: vec![0; inputs],
            joint_flush: JointFlush::new(inputs),
            awaits_segment: false,
            acc: FifoBuffer::default(),
            acc_start: 0,
            started: false,
            emitted_any: false,
            emitted: 0,
        }
    }

    /// The sample-frame up to which nothing more is to come from `input`.
    fn covered_until(&self, input: usize) -> u64 {
        self.end_frame[input].max(self.quiet_until_frame[input])
    }

    fn open_inputs(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.inputs).filter(|&input| !self.done[input])
    }

    /// Place an input buffer on the timeline: sum its samples into `acc` at the
    /// sample-frame its PTS maps to, and advance the input's coverage.
    fn accumulate_frame(&mut self, input: usize, pts_ns: Option<u64>, bytes: &[u8]) {
        let bytes_per_frame = self.channels * 2;
        if bytes_per_frame == 0 {
            return;
        }
        let n_frames = bytes.len() / bytes_per_frame;
        if n_frames == 0 {
            return;
        }
        // Continuous append when the PTS is at or behind the input's own
        // position (zero / duplicate / slightly-behind PTS); honor a forward
        // gap otherwise.
        let pts_frame = pts_ns.map_or(self.acc_start, |pts_ns| {
            ns_to_samples(pts_ns, self.sample_rate)
        });
        let end_frame = self.end_frame[input];
        let rounding = ns_to_samples(ROUNDED_STAMP_NS, self.sample_rate);
        let start = if end_frame > 0 && pts_frame < end_frame + rounding {
            end_frame
        } else {
            pts_frame
        };
        // a buffer inside its input's own `Gap` can be behind what is already emitted
        let start = if self.emitted_any {
            start.max(self.acc_start)
        } else {
            start
        };

        if !self.started {
            self.acc_start = start;
            self.started = true;
        } else if start < self.acc_start && !self.emitted_any {
            // A later-arriving input opened earlier than the current origin:
            // grow the accumulator downward. Only reachable before the first
            // emit (afterwards every input's coverage is >= acc_start).
            let shift = (self.acc_start - start) as usize * self.channels;
            self.acc.prepend(shift, 0);
            self.acc_start = start;
        }

        let off = (start - self.acc_start) as usize * self.channels;
        let needed = off + n_frames * self.channels;
        if self.acc.len() < needed {
            self.acc.resize(needed, 0);
        }
        accumulate(
            &mut self.acc.as_mut_slice()[off..],
            &bytes[..n_frames * bytes_per_frame],
        );
        self.end_frame[input] = start + n_frames as u64;
    }

    fn restart(&mut self) {
        self.acc.clear();
        self.acc_start = 0;
        self.started = false;
        self.emitted_any = false;
        self.end_frame.fill(0);
        self.quiet_until_frame.fill(0);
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
                self.quiet_until_frame[input] = 0;
                return Ok(());
            }
            FanInEvent::Packet(input, packet) => (input, packet),
        };
        match packet {
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame
                    .domain
                    .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                self.accumulate_frame(input, frame.timing.pts(), bytes);
            }
            // A per-input Eos is informational: the runner emits the single
            // merged Eos once every input ends (the InterleaveMux contract).
            // The finished input stops driving the timeline; its place mixes
            // as silence past its coverage.
            PipelinePacket::Eos => self.done[input] = true,
            // output timestamps are those of the inputs, so a sink needs the new segment to place them
            PipelinePacket::Segment(_) if core::mem::take(&mut self.awaits_segment) => {
                out.push(packet).await?;
            }
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => {
                let gap_end = ns_to_samples(pts_ns.saturating_add(duration_ns), self.sample_rate);
                self.quiet_until_frame[input] = self.quiet_until_frame[input].max(gap_end);
            }
            // Output caps are fixed; per-input caps / segments are not
            // forwarded (the merged stream carries its own).
            _ => {}
        }
        Ok(())
    }

    /// Emit every span the timeline can now safely commit: contiguous from
    /// `acc_start` up to the earliest coverage among still-open inputs (or all
    /// remaining samples once every input is done).
    async fn emit_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let safe = match self
            .open_inputs()
            .map(|input| self.covered_until(input))
            .min()
        {
            Some(open_min) => open_min,
            None => self
                .end_frame
                .iter()
                .copied()
                .max()
                .unwrap_or(self.acc_start),
        };
        if !self.started || safe <= self.acc_start {
            return Ok(());
        }

        // a `Gap` on every open input reaches past the samples there are
        let safe = safe.min(self.acc_start + (self.acc.len() / self.channels) as u64);
        let n_samples = (safe - self.acc_start) as usize * self.channels;
        if n_samples == 0 {
            return Ok(());
        }
        let pts_ns = samples_to_ns(self.acc_start, self.sample_rate);
        let duration_ns = samples_to_ns(safe, self.sample_rate).saturating_sub(pts_ns);
        let bytes = clamp_to_bytes(&self.acc.as_slice()[..n_samples]);
        self.acc.discard(n_samples);
        self.acc_start = safe;
        self.emitted_any = true;

        let out_frame = Frame {
            domain: MemoryDomain::System(SystemSlice::from_boxed(bytes)),
            timing: FrameTiming {
                pts_ns,
                duration_ns,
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
        self.inputs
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
        let position = |input: usize| self.covered_until(input).max(self.acc_start);
        self.joint_flush.may_read_input(input).unwrap_or_else(|| {
            at_most_a_second_ahead(
                position(input),
                self.open_inputs().map(position),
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
