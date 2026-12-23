// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::{poll_fn, Future};
use core::pin::Pin;
use core::task::Poll;

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;

use spin::Mutex;

use g2g_core::{
    Caps, ConfigureOutcome, ElementMetadata, Frame, G2gError, MultiInputElement,
    MultiOutputElement, MultiOutputSink, OutputSink, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, Segment,
};

use crate::jointflush::{FanInEvent, JointFlush};
use crate::outputselector::push_to_every_port;

const DEFAULT_DISPATCH_LOG: &str = "default";

#[derive(Debug, Default)]
struct Dispatches {
    // of the frames sent since the last Flush
    ports: VecDeque<usize>,
    flushes: u64,
}

type PortsInDispatchOrder = Mutex<Dispatches>;

static DISPATCH_LOGS: Mutex<BTreeMap<String, Weak<PortsInDispatchOrder>>> =
    Mutex::new(BTreeMap::new());

fn shared_dispatch_log(name: &str) -> Arc<PortsInDispatchOrder> {
    let mut logs = DISPATCH_LOGS.lock();
    logs.retain(|_, log| log.strong_count() > 0);
    if let Some(log) = logs.get(name).and_then(Weak::upgrade) {
        return log;
    }
    let log = Arc::new(Mutex::new(Dispatches::default()));
    logs.insert(name.to_string(), Arc::downgrade(&log));
    log
}

static DISPATCH_LOG_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "dispatch-log",
    PropKind::Str,
    "name shared by a framesplit and the framemerge that restores its frame order",
)
.with_default(DEFAULT_DISPATCH_LOG)];

#[derive(Debug)]
pub struct FrameSplit {
    ports: usize,
    dispatch_log_name: String,
    dispatch_log: Arc<PortsInDispatchOrder>,
}

impl FrameSplit {
    pub fn new(ports: usize) -> Self {
        assert!(ports > 0, "FrameSplit needs at least one output");
        Self {
            ports,
            dispatch_log_name: DEFAULT_DISPATCH_LOG.to_string(),
            dispatch_log: shared_dispatch_log(DEFAULT_DISPATCH_LOG),
        }
    }

    pub fn with_dispatch_log(mut self, name: &str) -> Self {
        self.dispatch_log_name = name.to_string();
        self.dispatch_log = shared_dispatch_log(name);
        self
    }
}

impl MultiOutputElement for FrameSplit {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Frame split",
            "Generic",
            "Sends each frame to the first output with room, for framemerge to put back in order",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        DISPATCH_LOG_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "dispatch-log" => {
                let log_name = value.as_str().ok_or(PropError::Type)?;
                self.dispatch_log_name = log_name.to_string();
                self.dispatch_log = shared_dispatch_log(log_name);
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "dispatch-log" => Some(PropValue::Str(self.dispatch_log_name.clone())),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(_) => {
                    let ports = self.ports;
                    let port = poll_fn(|cx| {
                        for port in 0..ports {
                            if let Poll::Ready(ready) = out.poll_port_ready(cx, port) {
                                return Poll::Ready(ready.map(|()| port));
                            }
                        }
                        Poll::Pending
                    })
                    .await?;
                    self.dispatch_log.lock().ports.push_back(port);
                    out.push_to(port, packet).await?;
                }
                PipelinePacket::Flush => {
                    {
                        let mut log = self.dispatch_log.lock();
                        log.ports.clear();
                        log.flushes += 1;
                    }
                    push_to_every_port(PipelinePacket::Flush, out).await?;
                }
                control => push_to_every_port(control, out).await?,
            }
            Ok(())
        })
    }
}

#[derive(Debug)]
enum Arrival {
    Caps(Caps),
    Segment(Segment),
    Gap { pts_ns: u64, duration_ns: u64 },
    Frame(Frame),
}

#[derive(Debug, Default)]
struct Branch {
    arrivals: VecDeque<Arrival>,
    segments_taken: usize,
}

#[derive(Debug)]
pub struct FrameMerge {
    dispatch_log_name: String,
    dispatch_log: Arc<PortsInDispatchOrder>,
    joint_flush: JointFlush,
    // compared with that of the dispatch log
    flushes: u64,
    configured: Vec<Option<Caps>>,
    branches: Vec<Branch>,
    ended: Vec<bool>,
    emitted_caps: Option<Caps>,
    emitted_frames: u64,
    // framesplit sends every branch the same segments and gaps, and the first copy goes out
    segments_sent: usize,
    last_segment: Option<Segment>,
    gaps_sent_until_ns: u64,
}

impl FrameMerge {
    pub fn new(inputs: usize) -> Self {
        assert!(inputs > 0, "FrameMerge needs at least one input");
        let dispatch_log = shared_dispatch_log(DEFAULT_DISPATCH_LOG);
        let flushes = dispatch_log.lock().flushes;
        Self {
            dispatch_log_name: DEFAULT_DISPATCH_LOG.to_string(),
            dispatch_log,
            joint_flush: JointFlush::new(inputs),
            flushes,
            configured: vec![None; inputs],
            branches: (0..inputs).map(|_| Branch::default()).collect(),
            ended: vec![false; inputs],
            emitted_caps: None,
            emitted_frames: 0,
            segments_sent: 0,
            last_segment: None,
            gaps_sent_until_ns: 0,
        }
    }

    pub fn with_dispatch_log(mut self, name: &str) -> Self {
        self.use_dispatch_log(name);
        self
    }

    fn use_dispatch_log(&mut self, name: &str) {
        self.dispatch_log_name = name.to_string();
        self.dispatch_log = shared_dispatch_log(name);
        self.flushes = self.dispatch_log.lock().flushes;
    }

    async fn send_segment(
        &mut self,
        port: usize,
        segment: Segment,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let branch = &mut self.branches[port];
        branch.segments_taken += 1;
        if branch.segments_taken <= self.segments_sent {
            return Ok(());
        }
        self.segments_sent = branch.segments_taken;
        if self.last_segment.replace(segment) != Some(segment) {
            self.gaps_sent_until_ns = 0;
            out.push(PipelinePacket::Segment(segment)).await?;
        }
        Ok(())
    }

    async fn send_gap(
        &mut self,
        port: usize,
        pts_ns: u64,
        duration_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let end_ns = pts_ns.saturating_add(duration_ns);
        let is_of_earlier_segment = self.branches[port].segments_taken < self.segments_sent;
        if is_of_earlier_segment || end_ns <= self.gaps_sent_until_ns {
            return Ok(());
        }
        self.gaps_sent_until_ns = end_ns;
        out.push(PipelinePacket::Gap {
            pts_ns,
            duration_ns,
        })
        .await
        .map(|_| ())
    }

    // returns the frame, which goes out only in its turn
    async fn forward(
        &mut self,
        port: usize,
        arrival: Arrival,
        out: &mut dyn OutputSink,
    ) -> Result<Option<Frame>, G2gError> {
        match arrival {
            Arrival::Caps(caps) => {
                if self.emitted_caps.as_ref() != Some(&caps) {
                    self.emitted_caps = Some(caps.clone());
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
            }
            Arrival::Segment(segment) => self.send_segment(port, segment, out).await?,
            Arrival::Gap {
                pts_ns,
                duration_ns,
            } => self.send_gap(port, pts_ns, duration_ns, out).await?,
            Arrival::Frame(frame) => return Ok(Some(frame)),
        }
        Ok(None)
    }

    // `None` when the branch has no frame yet
    async fn take_frame(
        &mut self,
        port: usize,
        out: &mut dyn OutputSink,
    ) -> Result<Option<Frame>, G2gError> {
        while let Some(arrival) = self.branches[port].arrivals.pop_front() {
            if let Some(frame) = self.forward(port, arrival, out).await? {
                return Ok(Some(frame));
            }
        }
        Ok(None)
    }

    // with every dispatched frame out, what is first in a branch comes after them all
    async fn send_segments_and_gaps(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        for port in 0..self.branches.len() {
            while let Some(arrival) = self.branches[port].arrivals.pop_front_if(|arrival| {
                matches!(arrival, Arrival::Segment(_) | Arrival::Gap { .. })
            }) {
                self.forward(port, arrival, out).await?;
            }
        }
        Ok(())
    }

    async fn flush_input(
        &mut self,
        input: usize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        self.branches[input] = Branch {
            segments_taken: self.segments_sent,
            ..Branch::default()
        };
        if input != 0 {
            return Ok(());
        }
        self.last_segment = None;
        self.gaps_sent_until_ns = 0;
        out.push(PipelinePacket::Flush).await.map(|_| ())
    }

    async fn take_packet(
        &mut self,
        input: usize,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let arrival = match packet {
            PipelinePacket::DataFrame(frame) => Arrival::Frame(frame),
            PipelinePacket::CapsChanged(caps) => Arrival::Caps(caps),
            PipelinePacket::Segment(segment) => Arrival::Segment(segment),
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => Arrival::Gap {
                pts_ns,
                duration_ns,
            },
            PipelinePacket::Eos => {
                self.ended[input] = true;
                return self.emit_in_dispatch_order(out).await;
            }
            tags @ PipelinePacket::Tags { .. } if input == 0 => {
                return out.push(tags).await.map(|_| ());
            }
            _ => return Ok(()),
        };
        self.branches[input].arrivals.push_back(arrival);
        self.emit_in_dispatch_order(out).await
    }

    async fn emit_in_dispatch_order(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        loop {
            let next_port = {
                let log = self.dispatch_log.lock();
                // the Flush is on its way, and drops what the branches still send
                if log.flushes > self.flushes {
                    return Ok(());
                }
                log.ports.front().copied()
            };
            let Some(port) = next_port else {
                return self.send_segments_and_gaps(out).await;
            };
            match self.take_frame(port, out).await? {
                Some(mut frame) => {
                    self.dispatch_log.lock().ports.pop_front();
                    // branch elements number their own output from zero
                    frame.sequence = self.emitted_frames;
                    self.emitted_frames += 1;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                None if self.ended[port] => {
                    self.dispatch_log.lock().ports.pop_front();
                }
                None => return Ok(()),
            }
        }
    }
}

impl MultiInputElement for FrameMerge {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_count(&self) -> usize {
        self.branches.len()
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn output_follows_input(&self) -> Option<usize> {
        Some(0)
    }

    fn may_read_input(&self, input: usize) -> bool {
        self.joint_flush.may_read_input(input).unwrap_or(true)
    }

    fn forwards_caps_changes(&self) -> bool {
        true
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        self.configured[input] = Some(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        self.configured[0].clone().ok_or(G2gError::NotConfigured)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Frame merge",
            "Generic",
            "Puts the branches of a framesplit back into the order it split the frames in",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        DISPATCH_LOG_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "dispatch-log" => {
                let log_name = value.as_str().ok_or(PropError::Type)?;
                self.use_dispatch_log(log_name);
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "dispatch-log" => Some(PropValue::Str(self.dispatch_log_name.clone())),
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
            if input == 0 && matches!(packet, PipelinePacket::Flush) {
                self.flushes += 1;
            }
            self.joint_flush.push(input, packet);
            while let Some(event) = self.joint_flush.pop() {
                match event {
                    FanInEvent::AllInputsFlushed => {
                        for input in 0..self.branches.len() {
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
