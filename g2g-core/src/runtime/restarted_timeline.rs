// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

extern crate std;

use core::future::{poll_fn, Future};
use core::pin::Pin;
use core::task::{Poll, Waker};

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::Mutex;

use crate::caps::Caps;
use crate::element::{AsyncElement, ConfigureOutcome, OutputSink};
use crate::error::G2gError;
use crate::format_element::CapsConstraint;
use crate::frame::{FrameTiming, PipelinePacket};
use crate::runtime::SpliceInfoShift;
use crate::segment::{shifted_ns, Segment};

// how far the streams of one source have played, over every life of it
#[derive(Debug, Default)]
struct SharedTimeline {
    // by port
    restarts_reached: Vec<u64>,
    // the last restart every port has reached
    restarts: u64,
    // the running time the life after that restart starts at
    life_start_ns: u64,
    end_ns: u64,
    waiting_ports: Vec<Waker>,
}

impl SharedTimeline {
    fn reach_restart(&mut self, port: usize) {
        // `end_ns` is final once every port has passed the last frame of its life on
        self.restarts_reached[port] += 1;
        if self
            .restarts_reached
            .iter()
            .all(|restarts| *restarts > self.restarts)
        {
            self.restarts += 1;
            self.life_start_ns = self.end_ns;
            for waker in self.waiting_ports.drain(..) {
                waker.wake();
            }
        }
    }
}

// Behind a demuxer whose byte source restarts: a `Flush` out of the demuxer starts a new life, which plays on
// from the running time the last one ended at. Timestamps stay continuous, so a decoder keeps the pictures it holds.
#[derive(Debug)]
pub(crate) struct RestartedTimeline {
    // the ports of one source share it, so they stay in time with each other
    shared: Arc<Mutex<SharedTimeline>>,
    port: usize,
    restarts: u64,
    // set from a restart to the first timestamp after it
    awaits_life_start: bool,
    life_start_ns: u64,
    // as the demuxer sent it
    segment: Segment,
    sent_segment: Segment,
    // set while a restarted life plays on in the segment sent before it
    unsent_segment: bool,
    // moves an SCTE-35 cue as far as the frames
    splice_info_shift: Option<SpliceInfoShift>,
    // added to every timestamp of this life
    shift_ns: i128,
    last_dts_ns: Option<u64>,
}

impl RestartedTimeline {
    // one for each port of a source, whose demuxers flush either every port at a restart or none
    pub(crate) fn for_ports(
        ports: usize,
        splice_info_shift: Option<SpliceInfoShift>,
    ) -> impl Iterator<Item = Self> {
        let shared = Arc::new(Mutex::new(SharedTimeline {
            restarts_reached: alloc::vec![0; ports],
            ..SharedTimeline::default()
        }));
        (0..ports).map(move |port| Self {
            shared: shared.clone(),
            port,
            restarts: 0,
            awaits_life_start: false,
            life_start_ns: 0,
            segment: Segment::new(),
            sent_segment: Segment::new(),
            unsent_segment: false,
            splice_info_shift,
            shift_ns: 0,
            last_dts_ns: None,
        })
    }

    fn restart(&mut self) {
        self.restarts += 1;
        self.awaits_life_start = true;
        self.last_dts_ns = None;
        self.shared.lock().unwrap().reach_restart(self.port);
    }

    async fn join_life(&mut self) {
        if !self.awaits_life_start {
            return;
        }
        let Self {
            shared, restarts, ..
        } = self;
        self.life_start_ns = poll_fn(|context| {
            let mut shared = shared.lock().unwrap();
            if shared.restarts < *restarts {
                let waiting = &mut shared.waiting_ports;
                if !waiting.iter().any(|waker| waker.will_wake(context.waker())) {
                    waiting.push(context.waker().clone());
                }
                return Poll::Pending;
            }
            Poll::Ready(shared.life_start_ns)
        })
        .await;
        self.awaits_life_start = false;
        self.place_segment();
    }

    // running time stays the same function of the timestamps sent on
    fn place_segment(&mut self) {
        self.shift_ns = self.segment.running_time_at_zero() + i128::from(self.life_start_ns)
            - self.sent_segment.running_time_at_zero();
        self.unsent_segment = true;
    }

    fn shifted(&self, ns: u64) -> u64 {
        shifted_ns(ns, self.shift_ns)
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
                    self.restart();
                    return Ok(());
                }
                PipelinePacket::Eos => return Ok(()),
                PipelinePacket::Segment(segment) => {
                    self.segment = segment;
                    if self.restarts > 0 {
                        if !self.awaits_life_start {
                            self.place_segment();
                        }
                        return Ok(());
                    }
                    self.sent_segment = segment;
                    PipelinePacket::Segment(segment)
                }
                PipelinePacket::DataFrame(mut frame) => {
                    self.join_life().await;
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
                } => {
                    self.join_life().await;
                    PipelinePacket::Gap {
                        pts_ns: self.shifted(pts_ns),
                        duration_ns,
                    }
                }
                PipelinePacket::SpliceInfo(mut cue) => {
                    self.join_life().await;
                    if self.shift_ns != 0 {
                        let shift = self.splice_info_shift.ok_or(G2gError::NotConfigured)?;
                        shift(&mut cue, self.shift_ns)?;
                    }
                    PipelinePacket::SpliceInfo(cue)
                }
                other => other,
            };
            out.push(packet).await?;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::PushOutcome;
    use crate::frame::Frame;
    use core::task::Context;

    const FRAME_NS: u64 = 100;

    #[derive(Default)]
    struct SentTimes(Vec<u64>);

    impl OutputSink for SentTimes {
        fn poll_push(
            &mut self,
            _context: &mut Context<'_>,
            packet: &mut Option<PipelinePacket>,
        ) -> Poll<Result<PushOutcome, G2gError>> {
            if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
                self.0.push(frame.timing.pts_ns);
            }
            Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    fn frame(pts_ns: u64) -> PipelinePacket {
        let timing = FrameTiming {
            pts_ns,
            duration_ns: FRAME_NS,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(Vec::from([0]), timing, 0))
    }

    struct Port {
        timeline: RestartedTimeline,
        sent: SentTimes,
    }

    impl Port {
        fn pair() -> [Self; 2] {
            let mut ports = RestartedTimeline::for_ports(2, None).map(|timeline| Self {
                timeline,
                sent: SentTimes::default(),
            });
            [ports.next().unwrap(), ports.next().unwrap()]
        }

        fn take(&mut self, packet: PipelinePacket) {
            let mut context = Context::from_waker(Waker::noop());
            let taken = self.timeline.process(packet, &mut self.sent);
            assert!(core::pin::pin!(taken).poll(&mut context).is_ready());
        }
    }

    #[test]
    fn restarts_close_together_keep_the_ports_on_one_timeline() {
        let [mut ahead, mut behind] = Port::pair();
        ahead.take(frame(0));
        behind.take(frame(0));
        ahead.take(PipelinePacket::Flush);
        ahead.take(PipelinePacket::Flush);
        {
            let mut context = Context::from_waker(Waker::noop());
            let mut third_life = core::pin::pin!(ahead.timeline.process(frame(0), &mut ahead.sent));
            assert!(third_life.as_mut().poll(&mut context).is_pending());
            behind.take(frame(FRAME_NS));
            behind.take(PipelinePacket::Flush);
            behind.take(frame(0));
            assert!(third_life.as_mut().poll(&mut context).is_pending());
            behind.take(PipelinePacket::Flush);
            assert!(third_life.as_mut().poll(&mut context).is_ready());
        }
        behind.take(frame(0));
        assert_eq!(behind.sent.0, [0, FRAME_NS, 2 * FRAME_NS, 3 * FRAME_NS]);
        assert_eq!(ahead.sent.0, [0, 3 * FRAME_NS]);
    }

    #[test]
    fn a_port_without_frames_holds_back_no_other_port() {
        let [mut playing, mut quiet] = Port::pair();
        for life in 0..3 {
            playing.take(frame(0));
            assert_eq!(playing.sent.0.last(), Some(&(life * FRAME_NS)));
            quiet.take(PipelinePacket::Flush);
            playing.take(PipelinePacket::Flush);
        }
    }
}
