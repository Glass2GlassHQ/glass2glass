// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    BatchMeta, BatchStream, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, Frame,
    FrameTiming, G2gError, InputAggregator, MemoryDomain, MultiInputElement, OutputSink,
    PipelinePacket, Segment, SystemSlice, MOST_PICTURES_AHEAD,
};

use crate::jointflush::{FanInEvent, JointFlush};

#[derive(Debug)]
struct QueuedFrame {
    frame: Frame,
    caps: Caps,
    // those that came ahead of it on the input the output follows
    segments: Vec<Segment>,
}

/// The `streammux` element: N raw video inputs in, one [`Caps::Batch`] frame
/// out per round of one frame from every input still running, the frames
/// riding in its [`BatchMeta`]. Modelled on gst-plugins-rs's
/// `analyticscombiner`. A late input holds the batch back: there is no timeout.
#[derive(Debug)]
pub struct BatchMux {
    // of the next frame to arrive
    streams: Vec<Option<Caps>>,
    // of the batches sent
    announced: Option<Vec<Caps>>,
    waiting_segments: Vec<Segment>,
    aggregator: InputAggregator<QueuedFrame>,
    joint_flush: JointFlush,
    batches: u64,
}

impl BatchMux {
    /// A mux batching `inputs` streams.
    pub fn new(inputs: usize) -> Self {
        Self {
            streams: vec![None; inputs],
            announced: None,
            waiting_segments: Vec::new(),
            aggregator: InputAggregator::new(inputs),
            joint_flush: JointFlush::new(inputs),
            batches: 0,
        }
    }

    async fn flush_input(
        &mut self,
        input: usize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        self.aggregator.clear(input);
        if input == 0 {
            self.waiting_segments.clear();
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
            PipelinePacket::DataFrame(mut frame) => {
                if !matches!(frame.domain, MemoryDomain::System(_)) {
                    return Err(G2gError::UnsupportedDomain);
                }
                // a teed batch then shares its frames instead of copying them
                frame.domain.make_shareable();
                let segments = match input {
                    0 => core::mem::take(&mut self.waiting_segments),
                    _ => Vec::new(),
                };
                let caps = self.streams[input].clone().ok_or(G2gError::NotConfigured)?;
                let queued = QueuedFrame {
                    frame,
                    caps,
                    segments,
                };
                self.aggregator.push(input, queued);
                self.drain(out).await
            }
            PipelinePacket::Eos => {
                self.aggregator.mark_ended(input);
                self.drain(out).await
            }
            PipelinePacket::Segment(segment) if input == 0 => {
                self.waiting_segments.push(segment);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(round) = self.aggregator.take_round() {
            let timing = round_timing(&round);
            let announced = self.announced.as_mut().ok_or(G2gError::NotConfigured)?;
            let mut has_new_caps = false;
            let mut streams = Vec::with_capacity(round.len());
            for (index, queued) in round {
                for segment in queued.segments {
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                if announced[index] != queued.caps {
                    announced[index] = queued.caps.clone();
                    has_new_caps = true;
                }
                streams.push(BatchStream {
                    index,
                    caps: queued.caps,
                    frame: Some(queued.frame),
                });
            }
            if has_new_caps {
                let streams = announced.clone();
                out.push(PipelinePacket::CapsChanged(Caps::Batch { streams }))
                    .await?;
            }
            let mut batch = Frame::new(
                MemoryDomain::System(SystemSlice::from_boxed(Box::new([]))),
                timing,
                self.batches,
            );
            batch.meta.attach(BatchMeta { streams });
            self.batches += 1;
            out.push(PipelinePacket::DataFrame(batch)).await?;
        }
        Ok(())
    }
}

fn round_timing(round: &[(usize, QueuedFrame)]) -> FrameTiming {
    match round.iter().find(|(index, _)| *index == 0) {
        Some((_, queued)) => queued.frame.timing,
        None => round
            .iter()
            .map(|(_, queued)| queued.frame.timing)
            .min_by_key(|timing| timing.pts_ns)
            .unwrap_or_default(),
    }
}

impl MultiInputElement for BatchMux {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_count(&self) -> usize {
        self.streams.len()
    }

    // a batch still queued goes out under the caps of its frames
    fn forwards_caps_changes(&self) -> bool {
        true
    }

    fn output_batches_inputs(&self) -> bool {
        true
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::RawVideo { .. } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    // a caps set cannot say "raw video of any format", configure_pipeline checks it
    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let caps = self.intercept_caps(input, absolute_caps)?;
        *self.streams.get_mut(input).ok_or(G2gError::CapsMismatch)? = Some(caps);
        // downstream is negotiated with the first caps of every input
        if self.announced.is_none() {
            self.announced = self.streams.iter().cloned().collect();
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn may_read_input(&self, input: usize) -> bool {
        let has_room = self.aggregator.queued(input) < MOST_PICTURES_AHEAD;
        self.joint_flush.may_read_input(input).unwrap_or(has_room)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        let streams = self
            .streams
            .iter()
            .cloned()
            .collect::<Option<Vec<Caps>>>()
            .ok_or(G2gError::NotConfigured)?;
        Ok(Caps::Batch { streams })
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Stream mux",
            "Mux/Batch",
            "Batches one raw video frame from every input into one frame",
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
                match event {
                    FanInEvent::AllInputsFlushed => {
                        for input in 0..self.streams.len() {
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
}
