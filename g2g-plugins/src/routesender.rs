// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::SocketAddr;
use core::time::Duration;

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use std::io;
use std::net::UdpSocket;
use std::sync::{mpsc, Arc};
use std::time::Instant;

use tokio::sync::{oneshot, watch};

use g2g_core::G2gError;

use crate::filesink::io_err;
use crate::route::{
    alc_packets, signalling_package, write_stsid, ObjectHeader, RouteFlow, RouteManifest,
    CODEPOINT_INIT_SEGMENT, CODEPOINT_MEDIA_SEGMENT, CODEPOINT_SIGNALLING_PACKAGE, INIT_TOI,
    SIGNALLING_HAS_MPD, SIGNALLING_HAS_STSID, SIGNALLING_TSI,
};
use crate::udpsocket::unspecified_address;

// GPAC's routeout raises a stream's bitrate by the same ten percent, so a segment that arrives late is caught up
const SEND_TIME_PERCENT: u32 = 90;
// media clocks run up to a few hundred parts per million off the system clock, and a slower pace would add delay for ever
const MEDIA_CLOCK_SPEEDUP_PER_THOUSAND: u64 = 1;
// one segment on the wire and one waiting, past that the source is faster than real time
const MAX_UNSENT_SEGMENTS: u64 = 2;
const SIGNALLING_REPEAT: Duration = Duration::from_millis(100);

#[derive(Debug)]
pub(crate) struct RouteSegment {
    pub(crate) number: u64,
    pub(crate) bytes: Vec<u8>,
    pub(crate) start_ns: u64,
    pub(crate) duration_ns: u64,
}

#[derive(Debug)]
struct QueuedSegment {
    toi: u32,
    bytes: Vec<u8>,
    start_ns: u64,
    duration: Duration,
    // position among all segments of the session, in the order dashsink closed them
    position: u64,
}

#[derive(Debug)]
struct QueuedManifest {
    manifest: RouteManifest,
    // the segments before this position are listed in it
    listed_until: u64,
}

#[derive(Debug)]
enum Job {
    StartFlows(Vec<PacedFlow>),
    Segment { flow: usize, segment: QueuedSegment },
    Manifest(QueuedManifest),
    Finish,
}

#[derive(Debug)]
struct FlowProgress {
    representation_id: String,
    queued_segments: u64,
    sent_segments: watch::Receiver<u64>,
}

#[derive(Debug)]
pub(crate) struct RouteSender {
    jobs: mpsc::Sender<Job>,
    outcome: oneshot::Receiver<io::Result<()>>,
    flows: Vec<FlowProgress>,
    queued_segments: u64,
}

impl RouteSender {
    pub(crate) fn start(session: SocketAddr) -> Result<Self, G2gError> {
        let socket = UdpSocket::bind(unspecified_address(session, 0)).map_err(io_err)?;
        let (jobs, received_jobs) = mpsc::channel();
        let (outcome_sender, outcome) = oneshot::channel();
        let mut pacer = Pacer::new(socket, session);
        std::thread::Builder::new()
            .name("g2g-route-sender".into())
            .spawn(move || {
                // a dropped RouteSender no longer reads the outcome
                let _ = outcome_sender.send(pacer.run(&received_jobs));
            })
            .map_err(io_err)?;
        Ok(Self {
            jobs,
            outcome,
            flows: Vec::new(),
            queued_segments: 0,
        })
    }

    fn sender_failure(&mut self) -> G2gError {
        match self.outcome.try_recv() {
            Ok(Err(error)) => io_err(error),
            _ => G2gError::Shutdown,
        }
    }

    fn queue(&mut self, job: Job) -> Result<(), G2gError> {
        self.jobs.send(job).map_err(|_| self.sender_failure())
    }

    // TSI 0 carries the signalling
    pub(crate) fn next_tsi(&self) -> u32 {
        self.flows.len() as u32 + 1
    }

    // the representations of one input, which share its init segment
    pub(crate) fn start_flows(
        &mut self,
        flows: Vec<RouteFlow>,
        init: &[u8],
    ) -> Result<(), G2gError> {
        let init: Arc<[u8]> = init.into();
        let mut paced_flows = Vec::new();
        for flow in flows {
            let (sent_segments, received) = watch::channel(0);
            self.flows.push(FlowProgress {
                representation_id: flow.representation_id.clone(),
                queued_segments: 0,
                sent_segments: received,
            });
            paced_flows.push(PacedFlow {
                flow,
                init: init.clone(),
                clock: FlowClock::default(),
                waiting: VecDeque::new(),
                on_wire: None,
                sent_segments,
            });
        }
        self.queue(Job::StartFlows(paced_flows))
    }

    pub(crate) fn send_segment(
        &mut self,
        representation_id: &str,
        segment: RouteSegment,
    ) -> Result<(), G2gError> {
        let toi = u32::try_from(segment.number)
            .ok()
            .filter(|&toi| toi != INIT_TOI)
            .ok_or(G2gError::CapsMismatch)?;
        // start offsets are 32 bits
        u32::try_from(segment.bytes.len()).map_err(|_| G2gError::CapsMismatch)?;
        let flow = self
            .flows
            .iter()
            .position(|flow| flow.representation_id == representation_id)
            .ok_or(G2gError::NotConfigured)?;
        self.flows[flow].queued_segments += 1;
        let position = self.queued_segments;
        self.queued_segments += 1;
        self.queue(Job::Segment {
            flow,
            segment: QueuedSegment {
                toi,
                bytes: segment.bytes,
                start_ns: segment.start_ns,
                duration: Duration::from_nanos(segment.duration_ns),
                position,
            },
        })
    }

    pub(crate) fn send_manifest(&mut self, name: &str, xml: String) -> Result<(), G2gError> {
        let listed_until = self.queued_segments;
        self.queue(Job::Manifest(QueuedManifest {
            manifest: RouteManifest {
                name: name.into(),
                xml,
            },
            listed_until,
        }))
    }

    // a live source never waits here, a faster one is held to real time
    pub(crate) async fn wait_for_room(&mut self) -> Result<(), G2gError> {
        for index in 0..self.flows.len() {
            let flow = &mut self.flows[index];
            let queued = flow.queued_segments;
            let room = flow
                .sent_segments
                .wait_for(|sent| queued - *sent <= MAX_UNSENT_SEGMENTS)
                .await
                .is_ok();
            if !room {
                return Err(self.sender_failure());
            }
        }
        Ok(())
    }

    pub(crate) async fn finish(mut self) -> Result<(), G2gError> {
        self.queue(Job::Finish)?;
        self.outcome
            .await
            .map_err(|_| G2gError::Shutdown)?
            .map_err(io_err)
    }
}

// when a flow's next segment starts: in media time from the first one, or at once when that is past
#[derive(Debug, Default)]
struct FlowClock {
    // the start of the last segment in media time, and the earliest system time it was due
    last_start: Option<(u64, Instant)>,
}

impl FlowClock {
    fn start_time(&mut self, start_ns: u64, now: Instant) -> Instant {
        let due = self
            .last_start
            .and_then(|(last_ns, last_due)| {
                let media_ns = start_ns.checked_sub(last_ns)?;
                let speedup_ns = media_ns / 1000 * MEDIA_CLOCK_SPEEDUP_PER_THOUSAND;
                last_due.checked_add(Duration::from_nanos(media_ns - speedup_ns))
            })
            .unwrap_or(now);
        self.last_start = Some((start_ns, due));
        due.max(now)
    }
}

#[derive(Debug)]
struct SegmentOnWire {
    header: ObjectHeader,
    segment: QueuedSegment,
    started: Instant,
    sent_bytes: usize,
}

impl SegmentOnWire {
    // each packet goes out at its share of the segment's duration, as GPAC's routeout sends it
    fn next_packet_due(&self) -> Instant {
        let elapsed_ns = self.segment.duration.as_nanos() * self.sent_bytes as u128
            / self.segment.bytes.len().max(1) as u128
            * u128::from(SEND_TIME_PERCENT)
            / 100;
        self.started + Duration::from_nanos(elapsed_ns as u64)
    }
}

#[derive(Debug)]
struct PacedFlow {
    flow: RouteFlow,
    init: Arc<[u8]>,
    clock: FlowClock,
    waiting: VecDeque<QueuedSegment>,
    on_wire: Option<SegmentOnWire>,
    sent_segments: watch::Sender<u64>,
}

impl PacedFlow {
    fn first_unsent_position(&self) -> Option<u64> {
        self.on_wire
            .as_ref()
            .map(|on_wire| on_wire.segment.position)
            .or(self.waiting.front().map(|segment| segment.position))
    }
}

#[derive(Debug)]
struct Pacer {
    socket: UdpSocket,
    session: SocketAddr,
    flows: Vec<PacedFlow>,
    waiting_manifests: VecDeque<QueuedManifest>,
    manifest: Option<RouteManifest>,
    signalling_version: u8,
    signalling_sent: Option<Instant>,
    finishing: bool,
}

impl Pacer {
    fn new(socket: UdpSocket, session: SocketAddr) -> Self {
        Self {
            socket,
            session,
            flows: Vec::new(),
            waiting_manifests: VecDeque::new(),
            manifest: None,
            signalling_version: 0,
            signalling_sent: None,
            finishing: false,
        }
    }

    fn send_object(&self, tsi: u32, toi: u32, codepoint: u8, object: &[u8]) -> io::Result<()> {
        let header = ObjectHeader {
            tsi,
            toi,
            codepoint,
            transfer_length: object.len() as u64,
        };
        for packet in alc_packets(header, object) {
            self.socket.send_to(&packet, self.session)?;
        }
        Ok(())
    }

    fn send_signalling(&mut self) -> io::Result<()> {
        let flows: Vec<RouteFlow> = self.flows.iter().map(|paced| paced.flow.clone()).collect();
        let stsid = write_stsid(self.session, &flows);
        let package = signalling_package(&stsid, self.manifest.as_ref());
        let mpd_flag = if self.manifest.is_some() {
            SIGNALLING_HAS_MPD
        } else {
            0
        };
        let toi = SIGNALLING_HAS_STSID | mpd_flag | u32::from(self.signalling_version);
        self.send_object(
            SIGNALLING_TSI,
            toi,
            CODEPOINT_SIGNALLING_PACKAGE,
            package.as_bytes(),
        )?;
        self.signalling_sent = Some(Instant::now());
        Ok(())
    }

    // the segments of a tile set start together, and one package serves them all
    fn repeat_signalling(&mut self) -> io::Result<()> {
        let recent = self
            .signalling_sent
            .is_some_and(|sent| sent.elapsed() < SIGNALLING_REPEAT);
        if recent {
            return Ok(());
        }
        self.send_signalling()
    }

    fn send_new_signalling(&mut self) -> io::Result<()> {
        self.signalling_version = self.signalling_version.wrapping_add(1);
        self.send_signalling()
    }

    fn send_init(&self, flow: usize) -> io::Result<()> {
        let paced = &self.flows[flow];
        self.send_object(
            paced.flow.tsi,
            paced.flow.init_toi,
            CODEPOINT_INIT_SEGMENT,
            &paced.init,
        )
    }

    // an MPD goes out once the segments it lists have, so no receiver looks for one still on its way
    fn send_due_manifest(&mut self) -> io::Result<()> {
        let sent_until = self
            .flows
            .iter()
            .filter_map(PacedFlow::first_unsent_position)
            .min()
            .unwrap_or(u64::MAX);
        let mut due = None;
        while let Some(queued) = self
            .waiting_manifests
            .pop_front_if(|queued| queued.listed_until <= sent_until)
        {
            due = Some(queued.manifest);
        }
        if due.is_some() {
            self.manifest = due;
            self.send_new_signalling()?;
        }
        Ok(())
    }

    // sends what the flow has due, and returns when its next packet is
    fn advance_flow(&mut self, flow: usize) -> io::Result<Option<Instant>> {
        loop {
            let now = Instant::now();
            let paced = &mut self.flows[flow];
            let Some(on_wire) = &mut paced.on_wire else {
                let Some(segment) = paced.waiting.pop_front() else {
                    return Ok(None);
                };
                paced.on_wire = Some(SegmentOnWire {
                    header: ObjectHeader {
                        tsi: paced.flow.tsi,
                        toi: segment.toi,
                        codepoint: CODEPOINT_MEDIA_SEGMENT,
                        transfer_length: segment.bytes.len() as u64,
                    },
                    started: paced.clock.start_time(segment.start_ns, now),
                    segment,
                    sent_bytes: 0,
                });
                continue;
            };
            let due = on_wire.next_packet_due();
            if due > now {
                return Ok(Some(due));
            }
            if on_wire.sent_bytes == 0 {
                // receivers tuning in mid-session get the signalling and init segment before the segment
                self.repeat_signalling()?;
                self.send_init(flow)?;
            }
            self.send_next_packet(flow)?;
        }
    }

    fn send_next_packet(&mut self, flow: usize) -> io::Result<()> {
        let paced = &mut self.flows[flow];
        let Some(on_wire) = &mut paced.on_wire else {
            return Ok(());
        };
        let start = on_wire.sent_bytes;
        let length = on_wire.segment.bytes.len();
        let end = (start + on_wire.header.max_payload_len()).min(length);
        let packet = on_wire.header.packet(
            start as u32,
            &on_wire.segment.bytes[start..end],
            end == length,
        );
        self.socket.send_to(&packet, self.session)?;
        on_wire.sent_bytes = end;
        if end == length {
            paced.on_wire = None;
            paced.sent_segments.send_modify(|sent| *sent += 1);
            self.send_due_manifest()?;
        }
        Ok(())
    }

    fn apply(&mut self, job: Job) -> io::Result<()> {
        match job {
            Job::StartFlows(flows) => {
                let started = self.flows.len();
                self.flows.extend(flows);
                self.send_new_signalling()?;
                for flow in started..self.flows.len() {
                    self.send_init(flow)?;
                }
                Ok(())
            }
            Job::Segment { flow, segment } => {
                self.flows[flow].waiting.push_back(segment);
                Ok(())
            }
            Job::Manifest(queued) => {
                self.waiting_manifests.push_back(queued);
                self.send_due_manifest()
            }
            Job::Finish => {
                self.finishing = true;
                Ok(())
            }
        }
    }

    fn run(&mut self, jobs: &mpsc::Receiver<Job>) -> io::Result<()> {
        loop {
            let mut next_due: Option<Instant> = None;
            for flow in 0..self.flows.len() {
                if let Some(due) = self.advance_flow(flow)? {
                    next_due = Some(next_due.map_or(due, |earliest| earliest.min(due)));
                }
            }
            let received = match next_due {
                None if self.finishing => return Ok(()),
                Some(due) if self.finishing => {
                    std::thread::sleep(due.saturating_duration_since(Instant::now()));
                    continue;
                }
                Some(due) => jobs.recv_timeout(due.saturating_duration_since(Instant::now())),
                None => jobs
                    .recv()
                    .map_err(|_| mpsc::RecvTimeoutError::Disconnected),
            };
            match received {
                Ok(job) => self.apply(job)?,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                // the sink was dropped without an EOS
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND_NS: u64 = 1_000_000_000;

    #[test]
    fn segments_ahead_of_real_time_start_in_media_time() {
        let mut clock = FlowClock::default();
        let now = Instant::now();
        assert_eq!(clock.start_time(5 * SECOND_NS, now), now);
        let second = clock.start_time(7 * SECOND_NS, now) - now;
        assert_eq!(second, Duration::from_millis(1998));
    }

    #[test]
    fn a_late_segment_starts_at_once_and_does_not_delay_the_next() {
        let mut clock = FlowClock::default();
        let start = Instant::now();
        clock.start_time(0, start);
        let late = start + Duration::from_millis(1500);
        assert_eq!(clock.start_time(SECOND_NS, late), late);
        let next = start + Duration::from_millis(2000);
        assert_eq!(clock.start_time(2 * SECOND_NS, next), next);
    }

    #[test]
    fn a_restarted_timeline_starts_at_once() {
        let mut clock = FlowClock::default();
        let start = Instant::now();
        clock.start_time(100 * SECOND_NS, start);
        let later = start + Duration::from_secs(1);
        assert_eq!(clock.start_time(0, later), later);
        assert_eq!(
            clock.start_time(SECOND_NS, later) - later,
            Duration::from_millis(999)
        );
    }
}
