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

use g2g_core::{G2gError, PipelineClock};

use crate::atsclls::{service_list_table, system_time_table, AtscService, LLS_ENDPOINT};
use crate::atsctime::TimeZone;
use crate::clock::UnixEpochClock;
use crate::filesink::io_err;
use crate::flutewrite::FluteObject;
use crate::fmp4segment::segment_bits_per_second;
use crate::mabrsender::{MabrSignalling, ServiceComponent};
use crate::route::{
    alc_packets, signalling_package, write_stsid, ObjectHeader, RouteFlow, RouteManifest,
    CODEPOINT_INIT_SEGMENT, CODEPOINT_MEDIA_SEGMENT, CODEPOINT_SIGNALLING_PACKAGE, INIT_TOI,
    SIGNALLING_HAS_MPD, SIGNALLING_HAS_STSID, SIGNALLING_TSI,
};
use crate::routesettings::SessionProtocol;
use crate::udpsocket::{bind_udp_socket, set_multicast_ttl, unspecified_address, UdpBind};

// GPAC's routeout raises a stream's bitrate by the same ten percent, so a segment that arrives late is caught up
const SEND_TIME_PERCENT: u32 = 90;
// media clocks run up to a few hundred parts per million off the system clock, and a slower pace would add delay for ever
const MEDIA_CLOCK_SPEEDUP_PER_THOUSAND: u64 = 1;
// one segment on the wire and one waiting, past that the source is faster than real time
const MAX_UNSENT_SEGMENTS: u64 = 2;
// A/331 6.3 and 6.4 repeat the tables at least every five seconds, GPAC sends them every second
const ANNOUNCEMENT_PERIOD: Duration = Duration::from_secs(1);
const SIGNALLING_REPEAT: Duration = Duration::from_millis(100);

// a segment, or the next chunk of one still being filled
#[derive(Debug)]
pub(crate) struct RouteSegment<'a> {
    pub(crate) name: String,
    pub(crate) number: u64,
    pub(crate) bytes: &'a [u8],
    pub(crate) start_ns: u64,
    pub(crate) duration_ns: u64,
}

// a whole segment, or the bytes a growing one gained
#[derive(Debug)]
struct QueuedPart {
    segment_name: String,
    toi: u32,
    offset: usize,
    bytes: Vec<u8>,
    start_ns: u64,
    duration: Duration,
    // set on a segment's last part: its place among all segments of the session, in the order dashsink closed them
    closes: Option<u64>,
}

impl QueuedPart {
    fn new(
        segment: &RouteSegment<'_>,
        offset: usize,
        closes: Option<u64>,
    ) -> Result<Self, G2gError> {
        let toi = u32::try_from(segment.number)
            .ok()
            .filter(|&toi| toi != INIT_TOI)
            .ok_or(G2gError::CapsMismatch)?;
        // start offsets are 32 bits
        u32::try_from(offset + segment.bytes.len()).map_err(|_| G2gError::CapsMismatch)?;
        Ok(Self {
            segment_name: segment.name.clone(),
            toi,
            offset,
            bytes: segment.bytes.to_vec(),
            start_ns: segment.start_ns,
            duration: Duration::from_nanos(segment.duration_ns),
            closes,
        })
    }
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
    Part { flow: usize, part: QueuedPart },
    Manifest(QueuedManifest),
    Components(Vec<ServiceComponent>),
    Finish,
}

#[derive(Debug)]
struct FlowProgress {
    representation_id: String,
    // the chunks of the open segment queued so far
    chunk_bytes: usize,
    chunks_end_ns: u64,
    queued_segments: u64,
    sent_segments: watch::Receiver<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct RouteDestination {
    pub(crate) protocol: SessionProtocol,
    pub(crate) session: SocketAddr,
    pub(crate) manifest_name: String,
    pub(crate) mabr_service_id: String,
    pub(crate) mabr_repair_urls: Vec<String>,
    // the fragments of a segment are sent as they are muxed
    pub(crate) chunked: bool,
    pub(crate) multicast_ttl: u8,
    pub(crate) multicast_ifaces: Vec<String>,
    // announced on the ATSC 3.0 low level signalling address
    pub(crate) service: Option<AtscService>,
    pub(crate) time_zone: TimeZone,
}

impl RouteDestination {
    fn socket(&self, address: SocketAddr) -> io::Result<UdpSocket> {
        let socket = bind_udp_socket(UdpBind {
            local: unspecified_address(address, 0),
            ifaces: &self.multicast_ifaces,
            multicast: &[],
            reuse: false,
        })?;
        set_multicast_ttl(&socket, address.ip(), u32::from(self.multicast_ttl))?;
        Ok(socket.into())
    }

    fn signalling(&self) -> Signalling {
        match self.protocol {
            SessionProtocol::Route => Signalling::Route { version: 0 },
            SessionProtocol::DvbMabr => Signalling::Mabr(MabrSignalling::new(
                self.session,
                self.manifest_name.clone(),
                self.mabr_service_id.clone(),
                self.mabr_repair_urls.clone(),
                self.chunked,
            )),
        }
    }

    fn announcement(&self) -> Result<Option<Announcement>, G2gError> {
        let Some(service) = &self.service else {
            return Ok(None);
        };
        // connecting sends nothing, it selects the address packets to the session leave from
        let probe = self.socket(self.session).map_err(io_err)?;
        probe.connect(self.session).map_err(io_err)?;
        let source = probe.local_addr().map_err(io_err)?.ip();
        Ok(Some(Announcement {
            socket: self.socket(LLS_ENDPOINT).map_err(io_err)?,
            time_zone: self.time_zone.clone(),
            service_list: service_list_table(service, self.session, source)?,
            next_send: Instant::now(),
        }))
    }
}

#[derive(Debug)]
struct Announcement {
    socket: UdpSocket,
    time_zone: TimeZone,
    service_list: Vec<u8>,
    next_send: Instant,
}

impl Announcement {
    fn send_due(&mut self) -> io::Result<Instant> {
        let now = Instant::now();
        if now >= self.next_send {
            let unix_seconds = UnixEpochClock.now_ns() / 1_000_000_000;
            let station = self.time_zone.station_time(unix_seconds);
            let system_time = system_time_table(station)
                .map_err(|error| io::Error::other(alloc::format!("{error:?}")))?;
            for table in [&system_time, &self.service_list] {
                self.socket.send_to(table, LLS_ENDPOINT)?;
            }
            self.next_send = now + ANNOUNCEMENT_PERIOD;
        }
        Ok(self.next_send)
    }
}

#[derive(Debug)]
pub(crate) struct RouteSender {
    jobs: mpsc::Sender<Job>,
    outcome: oneshot::Receiver<io::Result<()>>,
    flows: Vec<FlowProgress>,
    queued_segments: u64,
    components: Vec<ServiceComponent>,
}

impl RouteSender {
    pub(crate) fn start(destination: &RouteDestination) -> Result<Self, G2gError> {
        let session = destination.session;
        let socket = destination.socket(session).map_err(io_err)?;
        let announcement = destination.announcement()?;
        let (jobs, received_jobs) = mpsc::channel();
        let (outcome_sender, outcome) = oneshot::channel();
        let mut pacer = Pacer::new(socket, session, announcement, destination.signalling());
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
            components: Vec::new(),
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
                chunk_bytes: 0,
                chunks_end_ns: 0,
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

    fn flow_index(&self, representation_id: &str) -> Result<usize, G2gError> {
        self.flows
            .iter()
            .position(|flow| flow.representation_id == representation_id)
            .ok_or(G2gError::NotConfigured)
    }

    pub(crate) fn send_chunk(
        &mut self,
        representation_id: &str,
        chunk: RouteSegment<'_>,
    ) -> Result<(), G2gError> {
        let flow = self.flow_index(representation_id)?;
        let progress = &mut self.flows[flow];
        let offset = progress.chunk_bytes;
        progress.chunk_bytes += chunk.bytes.len();
        progress.chunks_end_ns = chunk.start_ns.saturating_add(chunk.duration_ns);
        let part = QueuedPart::new(&chunk, offset, None)?;
        self.queue(Job::Part { flow, part })
    }

    // the whole segment, of which only the bytes past its chunks are queued
    pub(crate) fn send_segment(
        &mut self,
        representation_id: &str,
        segment: RouteSegment<'_>,
    ) -> Result<(), G2gError> {
        let flow = self.flow_index(representation_id)?;
        let progress = &mut self.flows[flow];
        let offset = core::mem::take(&mut progress.chunk_bytes);
        let start_ns = segment
            .start_ns
            .max(core::mem::take(&mut progress.chunks_end_ns));
        let end_ns = segment.start_ns.saturating_add(segment.duration_ns);
        let rest = RouteSegment {
            name: segment.name,
            number: segment.number,
            bytes: &segment.bytes[offset..],
            start_ns,
            // chunk ends are rounded to nanoseconds one by one, so they can pass the segment's
            duration_ns: end_ns.saturating_sub(start_ns),
        };
        let part = QueuedPart::new(&rest, offset, Some(self.queued_segments))?;
        progress.queued_segments += 1;
        self.queued_segments += 1;
        self.queue(Job::Part { flow, part })
    }

    // what a DVB-MABR gateway configuration calls the Representations
    pub(crate) fn set_components(
        &mut self,
        components: Vec<ServiceComponent>,
    ) -> Result<(), G2gError> {
        if self.components == components {
            return Ok(());
        }
        self.components.clone_from(&components);
        self.queue(Job::Components(components))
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
enum Signalling {
    Route { version: u8 },
    Mabr(MabrSignalling),
}

#[derive(Debug)]
enum MediaObject {
    // one object per segment
    Route {
        header: ObjectHeader,
        part_offset: usize,
    },
    // one object per part
    Flute(FluteObject),
}

impl MediaObject {
    fn max_payload_len(&self) -> usize {
        match self {
            Self::Route { header, .. } => header.max_payload_len(),
            Self::Flute(_) => FluteObject::MAX_PAYLOAD_LEN,
        }
    }

    // `None` for the empty end of a growing segment, which the FDT alone states
    fn packet(&self, start: usize, payload: &[u8], segment_sent: bool) -> Option<Vec<u8>> {
        match self {
            Self::Route {
                header,
                part_offset,
            } => Some(header.packet((part_offset + start) as u32, payload, segment_sent)),
            Self::Flute(_) if payload.is_empty() => None,
            Self::Flute(object) => Some(object.packet(start, payload, segment_sent)),
        }
    }
}

// ETSI TS 103 769 F.2.2 names the chunks of a growing segment, and GPAC's routeout does too
fn part_name(part: &QueuedPart) -> String {
    let (name, offset) = (&part.segment_name, part.offset);
    match part.closes {
        Some(_) if offset == 0 => name.clone(),
        Some(_) => alloc::format!("{name}?isLast#{offset}"),
        None => alloc::format!("{name}#{offset}"),
    }
}

#[derive(Debug)]
struct PartOnWire {
    // sent ahead of the part's first packet
    description: Vec<Vec<u8>>,
    object: MediaObject,
    part: QueuedPart,
    started: Instant,
    sent_bytes: usize,
}

impl PartOnWire {
    // each packet goes out at its share of the part's duration, as GPAC's routeout sends it
    fn next_packet_due(&self) -> Instant {
        let elapsed_ns = self.part.duration.as_nanos() * self.sent_bytes as u128
            / self.part.bytes.len().max(1) as u128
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
    waiting: VecDeque<QueuedPart>,
    on_wire: Option<PartOnWire>,
    sent_segments: watch::Sender<u64>,
}

impl PacedFlow {
    fn first_unsent_segment(&self) -> Option<u64> {
        self.on_wire
            .iter()
            .map(|on_wire| &on_wire.part)
            .chain(&self.waiting)
            .find_map(|part| part.closes)
    }
}

#[derive(Debug)]
struct Pacer {
    socket: UdpSocket,
    session: SocketAddr,
    announcement: Option<Announcement>,
    flows: Vec<PacedFlow>,
    waiting_manifests: VecDeque<QueuedManifest>,
    manifest: Option<RouteManifest>,
    signalling: Signalling,
    signalling_sent: Option<Instant>,
    finishing: bool,
}

impl Pacer {
    fn new(
        socket: UdpSocket,
        session: SocketAddr,
        announcement: Option<Announcement>,
        signalling: Signalling,
    ) -> Self {
        Self {
            socket,
            session,
            announcement,
            flows: Vec::new(),
            waiting_manifests: VecDeque::new(),
            manifest: None,
            signalling,
            signalling_sent: None,
            finishing: false,
        }
    }

    fn send_object(&self, tsi: u32, toi: u32, codepoint: u8, object: &[u8]) -> io::Result<()> {
        let header = ObjectHeader {
            tsi,
            toi,
            codepoint,
            transfer_length: Some(object.len() as u64),
        };
        for packet in alc_packets(header, object) {
            self.socket.send_to(&packet, self.session)?;
        }
        Ok(())
    }

    fn send_packets(&self, packets: &[Vec<u8>]) -> io::Result<()> {
        for packet in packets {
            self.socket.send_to(packet, self.session)?;
        }
        Ok(())
    }

    fn send_signalling(&mut self) -> io::Result<()> {
        match &mut self.signalling {
            Signalling::Route { version } => {
                let toi = SIGNALLING_HAS_STSID | u32::from(*version);
                self.send_route_signalling(toi)?;
            }
            Signalling::Mabr(mabr) => {
                let inits: Vec<(&RouteFlow, &[u8])> = self
                    .flows
                    .iter()
                    .map(|paced| (&paced.flow, &*paced.init))
                    .collect();
                let packets = mabr.packets(&inits, self.manifest.as_ref());
                self.send_packets(&packets)?;
            }
        }
        self.signalling_sent = Some(Instant::now());
        Ok(())
    }

    fn send_route_signalling(&self, toi: u32) -> io::Result<()> {
        let flows: Vec<RouteFlow> = self.flows.iter().map(|paced| paced.flow.clone()).collect();
        let stsid = write_stsid(self.session, &flows);
        let package = signalling_package(&stsid, self.manifest.as_ref());
        let mpd_flag = if self.manifest.is_some() {
            SIGNALLING_HAS_MPD
        } else {
            0
        };
        self.send_object(
            SIGNALLING_TSI,
            toi | mpd_flag,
            CODEPOINT_SIGNALLING_PACKAGE,
            package.as_bytes(),
        )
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
        if let Signalling::Route { version } = &mut self.signalling {
            *version = version.wrapping_add(1);
        }
        self.send_signalling()
    }

    fn send_init(&self, flow: usize) -> io::Result<()> {
        // DVB-MABR sends the init segments with its signalling
        if matches!(self.signalling, Signalling::Mabr(_)) {
            return Ok(());
        }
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
            .filter_map(PacedFlow::first_unsent_segment)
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

    fn put_on_wire(&mut self, flow: usize, part: QueuedPart, started: Instant) -> io::Result<()> {
        let paced = &mut self.flows[flow];
        let (description, object) = match &mut self.signalling {
            Signalling::Route { .. } => {
                let header = ObjectHeader {
                    tsi: paced.flow.tsi,
                    toi: part.toi,
                    codepoint: CODEPOINT_MEDIA_SEGMENT,
                    transfer_length: part.closes.map(|_| (part.offset + part.bytes.len()) as u64),
                };
                let part_offset = part.offset;
                let object = MediaObject::Route {
                    header,
                    part_offset,
                };
                (Vec::new(), object)
            }
            Signalling::Mabr(mabr) => {
                let duration_ns = part.duration.as_nanos() as u64;
                let rate = segment_bits_per_second(part.bytes.len(), duration_ns);
                if mabr.describe(&paced.flow, rate.unwrap_or_default()) {
                    // the next segment start sends the new gateway configuration
                    self.signalling_sent = None;
                }
                let (description, object) = mabr
                    .media_file(&paced.flow, &part_name(&part), part.bytes.len())
                    .ok_or(io::ErrorKind::FileTooLarge)?;
                (description, MediaObject::Flute(object))
            }
        };
        paced.on_wire = Some(PartOnWire {
            description,
            object,
            started,
            part,
            sent_bytes: 0,
        });
        Ok(())
    }

    // sends what the flow has due, and returns when its next packet is
    fn advance_flow(&mut self, flow: usize) -> io::Result<Option<Instant>> {
        loop {
            let now = Instant::now();
            let paced = &mut self.flows[flow];
            let Some(on_wire) = &mut paced.on_wire else {
                let Some(part) = paced.waiting.pop_front() else {
                    return Ok(None);
                };
                let started = paced.clock.start_time(part.start_ns, now);
                self.put_on_wire(flow, part, started)?;
                continue;
            };
            let due = on_wire.next_packet_due();
            if due > now {
                return Ok(Some(due));
            }
            if on_wire.part.offset + on_wire.sent_bytes == 0 {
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
        let part = &on_wire.part;
        let start = on_wire.sent_bytes;
        let end = (start + on_wire.object.max_payload_len()).min(part.bytes.len());
        let part_sent = end == part.bytes.len();
        let segment_sent = part_sent && part.closes.is_some();
        let description = core::mem::take(&mut on_wire.description);
        let packet = on_wire
            .object
            .packet(start, &part.bytes[start..end], segment_sent);
        for packet in description.iter().chain(&packet) {
            self.socket.send_to(packet, self.session)?;
        }
        on_wire.sent_bytes = end;
        if part_sent {
            paced.on_wire = None;
        }
        if segment_sent {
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
            Job::Part { flow, part } => {
                self.flows[flow].waiting.push_back(part);
                Ok(())
            }
            Job::Manifest(queued) => {
                self.waiting_manifests.push_back(queued);
                self.send_due_manifest()
            }
            Job::Components(components) => {
                if let Signalling::Mabr(mabr) = &mut self.signalling {
                    mabr.set_components(components);
                    // the next segment start sends the new gateway configuration
                    self.signalling_sent = None;
                }
                Ok(())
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
            if next_due.is_none() && self.finishing {
                return Ok(());
            }
            if let Some(announcement) = &mut self.announcement {
                let due = announcement.send_due()?;
                next_due = Some(next_due.map_or(due, |earliest| earliest.min(due)));
            }
            let received = match next_due {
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
