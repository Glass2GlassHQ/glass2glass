// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

extern crate std;

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::sync::Arc;
use std::sync::Mutex;

use crate::caps::Caps;
use crate::element::{AsyncElement, ConfigureOutcome, OutputSink};
use crate::error::G2gError;
use crate::format_element::CapsConstraint;
use crate::frame::{FrameTiming, PipelinePacket};
use crate::segment::Segment;

// how far the streams of one source have played, over every life of it
#[derive(Debug, Default)]
struct SharedTimeline {
    lives: u64,
    // the running time the current life starts at
    life_start_ns: u64,
    end_ns: u64,
}

// Behind a demuxer whose byte source restarts: a `Flush` out of the demuxer starts a new life, which plays on
// from the running time the last one ended at. Timestamps stay continuous, so a decoder keeps the pictures it holds.
#[derive(Debug)]
pub(crate) struct RestartedTimeline {
    // the ports of one source share it, so they stay in time with each other
    shared: Arc<Mutex<SharedTimeline>>,
    lives: u64,
    life_start_ns: u64,
    // as the demuxer sent it
    segment: Segment,
    sent_segment: Segment,
    // set while a restarted life plays on in the segment sent before it
    unsent_segment: bool,
    // added to every timestamp of this life
    shift_ns: i128,
    last_dts_ns: Option<u64>,
}

impl RestartedTimeline {
    // one for each port of a source
    pub(crate) fn for_ports(ports: usize) -> impl Iterator<Item = Self> {
        let shared = Arc::new(Mutex::new(SharedTimeline::default()));
        (0..ports).map(move |_| Self {
            shared: shared.clone(),
            lives: 0,
            life_start_ns: 0,
            segment: Segment::new(),
            sent_segment: Segment::new(),
            unsent_segment: false,
            shift_ns: 0,
            last_dts_ns: None,
        })
    }

    fn start_life(&mut self) {
        let mut shared = self.shared.lock().unwrap();
        if self.lives == shared.lives {
            shared.lives += 1;
            shared.life_start_ns = shared.end_ns;
        }
        self.lives = shared.lives;
        self.life_start_ns = shared.life_start_ns;
        drop(shared);
        self.last_dts_ns = None;
        self.place_segment();
    }

    // running time stays the same function of the timestamps sent on
    fn place_segment(&mut self) {
        let running_time_at_zero =
            |segment: &Segment| i128::from(segment.base) - i128::from(segment.start);
        self.shift_ns = running_time_at_zero(&self.segment) + i128::from(self.life_start_ns)
            - running_time_at_zero(&self.sent_segment);
        self.unsent_segment = true;
    }

    fn shifted(&self, ns: u64) -> u64 {
        u64::try_from((i128::from(ns) + self.shift_ns).max(0)).unwrap_or(u64::MAX)
    }

    fn shifted_segment(&self) -> Segment {
        Segment {
            start: self.shifted(self.segment.start),
            stop: self.segment.stop.map(|stop| self.shifted(stop)),
            position: self.shifted(self.segment.position),
            base: self.segment.base.saturating_add(self.life_start_ns),
            ..self.segment
        }
    }

    // a segment with an edge that cuts a frame has to be sent, though a decoder can drop the pictures it holds there
    fn needs_segment(&self, pts_ns: u64) -> bool {
        self.unsent_segment
            && (pts_ns < self.segment.start
                || self.segment.stop.is_some()
                || self.sent_segment.stop.is_some())
    }

    fn note_played(&mut self, timing: &FrameTiming) {
        let dts_ns = timing.dts().unwrap_or(timing.pts_ns);
        let step_ns = self
            .last_dts_ns
            .and_then(|last| dts_ns.checked_sub(last))
            .unwrap_or(0);
        self.last_dts_ns = Some(dts_ns);
        let Some(running_ns) = self.segment.to_running_time(timing.pts_ns) else {
            return;
        };
        let duration_ns = match timing.duration_ns {
            0 => step_ns,
            duration_ns => duration_ns,
        };
        let within_segment_ns = self.segment.stop.map_or(duration_ns, |stop| {
            duration_ns.min(stop.saturating_sub(timing.pts_ns))
        });
        let end_ns = running_ns
            .saturating_add(self.life_start_ns)
            .saturating_add(within_segment_ns);
        let mut shared = self.shared.lock().unwrap();
        shared.end_ns = shared.end_ns.max(end_ns);
    }
}

impl AsyncElement for RestartedTimeline {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let packet = match packet {
                PipelinePacket::Flush => {
                    self.start_life();
                    return Ok(());
                }
                PipelinePacket::Eos => return Ok(()),
                PipelinePacket::Segment(segment) => {
                    self.segment = segment;
                    if self.lives > 0 {
                        self.place_segment();
                        return Ok(());
                    }
                    self.sent_segment = segment;
                    PipelinePacket::Segment(segment)
                }
                PipelinePacket::DataFrame(mut frame) => {
                    if let Some(pts_ns) = frame.timing.pts() {
                        if self.needs_segment(pts_ns) {
                            self.sent_segment = self.shifted_segment();
                            self.unsent_segment = false;
                            out.push(PipelinePacket::Segment(self.sent_segment)).await?;
                        }
                        self.note_played(&frame.timing);
                        frame.timing.pts_ns = self.shifted(pts_ns);
                    }
                    frame.timing.dts_ns = frame
                        .timing
                        .dts()
                        .map_or(FrameTiming::DTS_NONE, |dts_ns| self.shifted(dts_ns));
                    PipelinePacket::DataFrame(frame)
                }
                PipelinePacket::Gap {
                    pts_ns,
                    duration_ns,
                } => PipelinePacket::Gap {
                    pts_ns: self.shifted(pts_ns),
                    duration_ns,
                },
                other => other,
            };
            out.push(packet).await?;
            Ok(())
        })
    }
}
