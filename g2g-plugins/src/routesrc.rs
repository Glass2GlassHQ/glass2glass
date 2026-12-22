// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::net::{IpAddr, SocketAddr};
use core::pin::Pin;
use core::task::{Context, Poll};

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::log::Target;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    g2g_error, g2g_warn, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet,
    ConfigureOutcome, ElementMetadata, G2gError, MultiOutputElement, MultiOutputSink,
    MultiOutputSource, OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
    PushOutcome, VideoCodec,
};

use crate::atsclls::{service_session, LLS_ENDPOINT};
use crate::dvbmabr::MabrReceiver;
use crate::fetch::{byte_frame, MAX_SEGMENT_BYTES};
use crate::filesink::io_err;
use crate::fmp4merge::{merge_init_segments, set_fragment_track_ids};
use crate::mp4box::box_spans;
use crate::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use crate::numbuffers::{
    finished_at_zero_limit, finished_at_zero_limit_multi, get_num_buffers, set_num_buffers,
};
use crate::oneport::OnePortSink;
use crate::route::{ReceivedObject, RouteFlow, RouteReceiver, MAX_DATAGRAM_LEN};
use crate::routesettings::{SessionProtocol, DEFAULT_PORT, ROUTE_PROTOCOL};
use crate::udpsocket::{bind_udp_socket, comma_list, unspecified_address, MulticastJoin, UdpBind};
use crate::unicastrepair::{RepairOutcome, RepairParameters, UnfinishedFile, UnicastRepair};

#[derive(Debug, Clone)]
struct RouteSession {
    protocol: SessionProtocol,
    // empty finds the session in an ATSC 3.0 service list table
    address: String,
    port: u16,
    multicast_ifaces: Vec<String>,
    low_latency: bool,
    // 0 takes the first service listed
    atsc_service_id: u16,
    // empty takes the first service listed
    mabr_service_id: String,
    // empty fetches nothing
    unicast_repair_hosts: Vec<String>,
}

impl Default for RouteSession {
    fn default() -> Self {
        Self {
            protocol: SessionProtocol::Route,
            address: String::new(),
            port: DEFAULT_PORT,
            multicast_ifaces: Vec::new(),
            low_latency: false,
            atsc_service_id: 0,
            mabr_service_id: String::new(),
            unicast_repair_hosts: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub struct RouteSrc {
    session: RouteSession,
    // empty takes the first video representation
    representation: String,
    num_buffers: u64,
    socket: Option<std::net::UdpSocket>,
}

impl Default for RouteSrc {
    fn default() -> Self {
        Self {
            session: RouteSession::default(),
            representation: String::new(),
            num_buffers: u64::MAX,
            socket: None,
        }
    }
}

fn output_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::IsoBmff,
    }
}

impl RouteSession {
    fn check(&self) -> Result<(), G2gError> {
        if self.protocol == SessionProtocol::Route && !self.unicast_repair_hosts.is_empty() {
            g2g_error!(
                Target::category("routesrc"),
                "unicast-repair-hosts needs protocol=dvb-mabr, ROUTE sessions are not repaired"
            );
            return Err(G2gError::NotConfigured);
        }
        Ok(())
    }

    // the ROUTE session itself, or the address its service list table is sent to
    fn first_endpoint(&self) -> Result<SocketAddr, G2gError> {
        if self.address.is_empty() && self.protocol == SessionProtocol::Route {
            return Ok(LLS_ENDPOINT);
        }
        let address: IpAddr = self.address.parse().map_err(|_| {
            g2g_error!(
                Target::category("routesrc"),
                "address {:?} is not an IP address",
                self.address
            );
            G2gError::NotConfigured
        })?;
        Ok(SocketAddr::new(address, self.port))
    }

    async fn tune(&self, socket: std::net::UdpSocket) -> Result<TunedSocket, G2gError> {
        let first_endpoint = self.first_endpoint()?;
        if first_endpoint != LLS_ENDPOINT {
            return TunedSocket::new(socket, first_endpoint);
        }
        let service_id = (self.atsc_service_id != 0).then_some(self.atsc_service_id);
        let tables = TunedSocket::new(socket, first_endpoint)?.socket;
        let mut datagram = alloc::vec![0; MAX_DATAGRAM_LEN];
        loop {
            let length = tables.recv(&mut datagram).await.map_err(io_err)?;
            if let Some(session) = service_session(&datagram[..length], service_id) {
                return TunedSocket::new(self.bind(session)?, session);
            }
        }
    }

    fn bind(&self, session: SocketAddr) -> Result<std::net::UdpSocket, G2gError> {
        let group = session.ip().is_multicast().then_some(MulticastJoin {
            group: session.ip(),
            sources: &[],
        });
        let local = match group {
            Some(_) => unspecified_address(session, session.port()),
            None => session,
        };
        let socket = bind_udp_socket(UdpBind {
            local,
            ifaces: &self.multicast_ifaces,
            multicast: group.as_slice(),
            reuse: true,
        })
        .map_err(io_err)?;
        Ok(socket.into())
    }

    fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        match name {
            "protocol" => self.protocol = SessionProtocol::from_property(value)?,
            "address" => self.address = value.as_str().ok_or(PropError::Type)?.into(),
            "port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                self.port = u16::try_from(port).map_err(|_| PropError::Value)?;
            }
            "multicast-iface" => {
                self.multicast_ifaces = comma_list(value.as_str().ok_or(PropError::Type)?);
            }
            "low-latency" => self.low_latency = value.as_bool().ok_or(PropError::Type)?,
            "atsc-service-id" => {
                let id = value.as_uint().ok_or(PropError::Type)?;
                self.atsc_service_id = u16::try_from(id).map_err(|_| PropError::Value)?;
            }
            "mabr-service-id" => {
                self.mabr_service_id = value.as_str().ok_or(PropError::Type)?.into();
            }
            "unicast-repair-hosts" => {
                self.unicast_repair_hosts = comma_list(value.as_str().ok_or(PropError::Type)?);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "protocol" => PropValue::Str(self.protocol.name().into()),
            "address" => PropValue::Str(self.address.clone()),
            "port" => PropValue::Uint(u64::from(self.port)),
            "multicast-iface" => PropValue::Str(self.multicast_ifaces.join(",")),
            "low-latency" => PropValue::Bool(self.low_latency),
            "atsc-service-id" => PropValue::Uint(u64::from(self.atsc_service_id)),
            "mabr-service-id" => PropValue::Str(self.mabr_service_id.clone()),
            "unicast-repair-hosts" => PropValue::Str(self.unicast_repair_hosts.join(",")),
            _ => return None,
        })
    }
}

impl RouteSrc {
    fn selected<'a>(&self, flows: &'a [RouteFlow]) -> Option<Vec<&'a RouteFlow>> {
        let selected = if self.representation.is_empty() {
            flows
                .iter()
                .find(|flow| flow.content_type == "video")
                .or(flows.first())
        } else {
            flows
                .iter()
                .find(|flow| flow.representation_id == self.representation)
        };
        selected.map(|flow| Vec::from([flow]))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum StreamedFile {
    Init(Vec<u8>),
    // a whole media segment, or its next chunks with low-latency
    Media(Vec<u8>),
}

#[derive(Debug, Clone, Copy)]
struct SegmentInProgress {
    toi: u32,
    streamed_bytes: usize,
    complete: bool,
}

#[derive(Debug)]
struct StreamedFlow {
    tsi: u32,
    init: Option<Vec<u8>>,
    segment: Option<SegmentInProgress>,
    // set by a changed init segment, as a restarted sender numbers the segments of every flow from the start
    numbers_may_restart: bool,
}

#[derive(Debug, Default)]
struct StreamedFlows(Vec<StreamedFlow>);

// up to the end of the last whole mdat, `None` before the first one
fn whole_chunks_len(bytes: &[u8]) -> Option<usize> {
    // a zero size runs to the end of the file, which is not known yet
    box_spans(bytes)
        .take_while(|span| bytes[span.start..span.start + 4] != [0; 4])
        .filter(|span| span.kind == b"mdat")
        .last()
        .map(|span| span.end)
}

impl StreamedFlows {
    // a representation selected after an S-TSID update starts from its own init segment
    fn follow(&mut self, selected: &[&RouteFlow]) {
        let same_flows = selected.iter().map(|flow| flow.tsi);
        if self.0.iter().map(|streamed| streamed.tsi).eq(same_flows) {
            return;
        }
        self.0 = selected
            .iter()
            .map(|flow| StreamedFlow {
                tsi: flow.tsi,
                init: None,
                segment: None,
                numbers_may_restart: false,
            })
            .collect();
    }

    // the init segment repeats before every segment, and goes downstream only when it changes
    fn take_init(&mut self, track: usize, init: Vec<u8>) -> Result<Option<StreamedFile>, G2gError> {
        if self.0[track].init.as_ref() == Some(&init) {
            return Ok(None);
        }
        self.0[track].init = Some(init);
        for streamed in &mut self.0 {
            streamed.numbers_may_restart = true;
        }
        let inits: Option<Vec<&[u8]>> = self
            .0
            .iter()
            .map(|streamed| streamed.init.as_deref())
            .collect();
        match inits.as_deref() {
            None => Ok(None),
            Some([single]) => Ok(Some(StreamedFile::Init(single.to_vec()))),
            Some(several) => Ok(Some(StreamedFile::Init(merge_init_segments(several)?))),
        }
    }

    // segments go downstream in rising TOI order, and an unfinished one is given up once a later one has media
    fn take_media(
        &mut self,
        track: usize,
        toi: u32,
        arrived: &[u8],
        complete: bool,
    ) -> Result<Option<StreamedFile>, G2gError> {
        if self.0.iter().any(|streamed| streamed.init.is_none()) {
            return Ok(None);
        }
        let flow = &mut self.0[track];
        let streamed_bytes = match flow.segment {
            Some(segment) if segment.toi > toi && !flow.numbers_may_restart => return Ok(None),
            Some(segment) if segment.toi == toi && segment.complete => return Ok(None),
            Some(segment) if segment.toi == toi => segment.streamed_bytes,
            _ => 0,
        };
        let new_bytes = arrived.get(streamed_bytes..).unwrap_or_default();
        let length = if complete {
            new_bytes.len()
        } else {
            match whole_chunks_len(new_bytes) {
                Some(length) => length,
                None => return Ok(None),
            }
        };
        flow.numbers_may_restart = false;
        flow.segment = Some(SegmentInProgress {
            toi,
            streamed_bytes: streamed_bytes + length,
            complete,
        });
        if length == 0 {
            return Ok(None);
        }
        let mut media = new_bytes[..length].to_vec();
        if self.0.len() > 1 {
            set_fragment_track_ids(&mut media, track as u32 + 1)?;
        }
        Ok(Some(StreamedFile::Media(media)))
    }
}

#[derive(Debug)]
struct TunedSocket {
    socket: tokio::net::UdpSocket,
    session: SocketAddr,
}

impl TunedSocket {
    fn new(socket: std::net::UdpSocket, session: SocketAddr) -> Result<Self, G2gError> {
        socket.set_nonblocking(true).map_err(io_err)?;
        let socket = tokio::net::UdpSocket::from_std(socket).map_err(io_err)?;
        Ok(Self { socket, session })
    }
}

#[derive(Debug)]
enum SessionReceiver {
    Route(RouteReceiver),
    Mabr(Box<MabrReceiver>),
}

impl SessionReceiver {
    fn receive(&mut self, endpoint: SocketAddr, datagram: &[u8]) -> Option<ReceivedObject> {
        match self {
            Self::Route(receiver) => receiver.receive(datagram),
            Self::Mabr(receiver) => receiver.receive(endpoint, datagram),
        }
    }

    fn flows(&self) -> &[RouteFlow] {
        match self {
            Self::Route(receiver) => receiver.flows(),
            Self::Mabr(receiver) => receiver.flows(),
        }
    }

    fn has_unfinished_before(&self, tsi: u32, toi: u32) -> bool {
        match self {
            Self::Route(_) => false,
            Self::Mabr(receiver) => receiver.has_unfinished_before(tsi, toi),
        }
    }

    fn unfinished(&self, flows: &[&RouteFlow]) -> Vec<(UnfinishedFile, RepairParameters)> {
        match self {
            Self::Route(_) => Vec::new(),
            Self::Mabr(receiver) => flows
                .iter()
                .flat_map(|flow| receiver.unfinished(flow.tsi))
                .collect(),
        }
    }

    // the objects the fetched bytes complete
    fn repair(&mut self, outcome: RepairOutcome) -> Vec<ReceivedObject> {
        let Self::Mabr(receiver) = self else {
            return Vec::new();
        };
        match outcome {
            RepairOutcome::Fetched(file, parts) => {
                let patched = parts
                    .iter()
                    .filter_map(|(start, bytes)| receiver.patch(file, *start, bytes))
                    .collect();
                // no second try for a file that still lacks bytes
                receiver.give_up(file);
                patched
            }
            RepairOutcome::GivenUp(file) => {
                receiver.give_up(file);
                Vec::new()
            }
        }
    }

    // a DVB-MABR configuration can put a flow on another group or port than its own
    fn endpoint(&self, flow: &RouteFlow) -> Option<SocketAddr> {
        match self {
            Self::Route(_) => None,
            Self::Mabr(receiver) => receiver.endpoint(flow),
        }
    }

    fn leading_bytes(&self, tsi: u32, toi: u32) -> &[u8] {
        match self {
            Self::Route(receiver) => receiver.leading_bytes(tsi, toi),
            Self::Mabr(receiver) => receiver.leading_bytes(tsi, toi),
        }
    }
}

#[derive(Debug)]
struct Reception {
    settings: RouteSession,
    sockets: Vec<TunedSocket>,
    receiver: SessionReceiver,
    streamed: StreamedFlows,
    datagram: Vec<u8>,
    repair: Option<UnicastRepair>,
    // what arrived after a file that is still being repaired, in the order it goes downstream
    held: VecDeque<ReceivedObject>,
}

impl Reception {
    fn start(tuned: TunedSocket, settings: &RouteSession) -> Result<Self, G2gError> {
        let receiver = match settings.protocol {
            SessionProtocol::Route => SessionReceiver::Route(RouteReceiver::new(tuned.session)),
            SessionProtocol::DvbMabr => {
                let service_id = Some(&settings.mabr_service_id).filter(|id| !id.is_empty());
                SessionReceiver::Mabr(Box::new(MabrReceiver::new(
                    tuned.session,
                    service_id.cloned(),
                )))
            }
        };
        let hosts = &settings.unicast_repair_hosts;
        let repair = (!hosts.is_empty()).then(|| UnicastRepair::new(hosts));
        Ok(Self {
            settings: settings.clone(),
            sockets: Vec::from([tuned]),
            receiver,
            streamed: StreamedFlows::default(),
            datagram: alloc::vec![0; MAX_DATAGRAM_LEN],
            repair: repair.transpose()?,
            held: VecDeque::new(),
        })
    }

    // `select` answers `None` until the signalling lists what it looks for
    fn poll_next_file(
        &mut self,
        cx: &mut Context<'_>,
        select: &FlowSelection<'_>,
    ) -> Poll<Result<StreamedFile, G2gError>> {
        loop {
            if let Some(file) = self.release_held(select) {
                return Poll::Ready(Ok(file));
            }
            let mut index = 0;
            while index < self.sockets.len() {
                let mut datagram = tokio::io::ReadBuf::new(&mut self.datagram);
                match self.sockets[index].socket.poll_recv(cx, &mut datagram) {
                    Poll::Pending => index += 1,
                    Poll::Ready(received) => {
                        received.map_err(io_err)?;
                        let length = datagram.filled().len();
                        let endpoint = self.sockets[index].session;
                        if let Some(file) = self.take_datagram(endpoint, length, select)? {
                            return Poll::Ready(Ok(file));
                        }
                    }
                }
            }
            core::task::ready!(self.poll_repair(cx, select));
        }
    }

    // ready when a file was repaired or given up, so held objects can go downstream
    fn poll_repair(&mut self, cx: &mut Context<'_>, select: &FlowSelection<'_>) -> Poll<()> {
        let Some(repair) = &mut self.repair else {
            return Poll::Pending;
        };
        let selected = select(self.receiver.flows()).unwrap_or_default();
        let unfinished = self.receiver.unfinished(&selected);
        let outcome = core::task::ready!(repair.poll(cx, &unfinished));
        for object in self.receiver.repair(outcome) {
            self.hold(object);
        }
        Poll::Ready(())
    }

    fn hold(&mut self, object: ReceivedObject) {
        let later = self
            .held
            .iter()
            .position(|held| held.tsi == object.tsi && held.toi > object.toi);
        self.held.insert(later.unwrap_or(self.held.len()), object);
    }

    fn awaits_repair(&self, object: &ReceivedObject) -> bool {
        let held_bytes: usize = self
            .held
            .iter()
            .filter_map(|held| held.complete_bytes.as_ref())
            .map(Vec::len)
            .sum();
        self.repair.is_some()
            && held_bytes < MAX_SEGMENT_BYTES
            && self.receiver.has_unfinished_before(object.tsi, object.toi)
    }

    fn release_held(&mut self, select: &FlowSelection<'_>) -> Option<StreamedFile> {
        loop {
            let at = self
                .held
                .iter()
                .position(|held| !self.awaits_repair(held))?;
            let object = self.held.remove(at)?;
            if let Some(file) = self.stream_object(object, select) {
                return Some(file);
            }
        }
    }

    fn take_datagram(
        &mut self,
        endpoint: SocketAddr,
        length: usize,
        select: &FlowSelection<'_>,
    ) -> Result<Option<StreamedFile>, G2gError> {
        if let Some(repair) = &mut self.repair {
            repair.datagram_received(length);
        }
        let object = self.receiver.receive(endpoint, &self.datagram[..length]);
        let Some(selected) = select(self.receiver.flows()) else {
            return Ok(None);
        };
        for flow in &selected {
            let unopened = self
                .receiver
                .endpoint(flow)
                .filter(|at| self.sockets.iter().all(|socket| socket.session != *at));
            if let Some(endpoint) = unopened {
                let socket = self.settings.bind(endpoint)?;
                self.sockets.push(TunedSocket::new(socket, endpoint)?);
            }
        }
        let is_selected =
            |object: &ReceivedObject| selected.iter().any(|flow| flow.tsi == object.tsi);
        let Some(object) = object.filter(is_selected) else {
            return Ok(None);
        };
        if !self.awaits_repair(&object) {
            return Ok(self.stream_object(object, select));
        }
        // the leading bytes of a growing segment are read when it is released, whichever object holds its place
        if !self.held.contains(&object) {
            self.held.push_back(object);
        }
        Ok(None)
    }

    fn stream_object(
        &mut self,
        object: ReceivedObject,
        select: &FlowSelection<'_>,
    ) -> Option<StreamedFile> {
        let selected = select(self.receiver.flows())?;
        let (tsi, toi) = (object.tsi, object.toi);
        let track = selected.iter().position(|flow| flow.tsi == tsi)?;
        self.streamed.follow(&selected);
        let is_init = toi == selected[track].init_toi;
        let streamed = match object.complete_bytes {
            Some(init) if is_init => self.streamed.take_init(track, init),
            Some(segment) => self.streamed.take_media(track, toi, &segment, true),
            None if self.settings.low_latency && !is_init => {
                let arrived = self.receiver.leading_bytes(tsi, toi);
                self.streamed.take_media(track, toi, arrived, false)
            }
            None => Ok(None),
        };
        streamed.unwrap_or_else(|_| {
            g2g_warn!(
                Target::category("routesrc"),
                "TSI {tsi} TOI {toi} is not a single-track fMP4 file, dropping it"
            );
            None
        })
    }
}

type FlowSelection<'s> = dyn for<'a> Fn(&'a [RouteFlow]) -> Option<Vec<&'a RouteFlow>> + 's;

#[derive(Debug, Default)]
struct WaitingPort {
    packets: VecDeque<PipelinePacket>,
    // the packet a started push has not handed over yet
    pushed_packet: Option<PipelinePacket>,
    push_started: bool,
}

// packets wait here per port, so a branch that plays in real time holds up neither the socket nor the other branch
#[derive(Debug)]
struct WaitingPackets {
    ports: Vec<WaitingPort>,
    media_bytes: usize,
}

fn media_len(packet: &PipelinePacket) -> usize {
    match packet {
        PipelinePacket::DataFrame(frame) => frame
            .domain
            .as_system_slice()
            .map_or(0, |bytes| bytes.len()),
        _ => 0,
    }
}

impl WaitingPackets {
    fn new(ports: usize) -> Self {
        Self {
            ports: (0..ports).map(|_| WaitingPort::default()).collect(),
            media_bytes: 0,
        }
    }

    fn add(&mut self, port: usize, packet: PipelinePacket) {
        self.media_bytes += media_len(&packet);
        self.ports[port].packets.push_back(packet);
    }

    // ready once every port is empty
    fn poll_push_all(
        &mut self,
        cx: &mut Context<'_>,
        out: &mut dyn MultiOutputSink,
    ) -> Poll<Result<(), G2gError>> {
        let mut all_pushed = true;
        for (index, port) in self.ports.iter_mut().enumerate() {
            loop {
                if !port.push_started {
                    let Some(packet) = port.packets.pop_front() else {
                        break;
                    };
                    self.media_bytes -= media_len(&packet);
                    port.pushed_packet = Some(packet);
                    port.push_started = true;
                    out.begin_push_to(index);
                }
                match out.poll_push_to(cx, index, &mut port.pushed_packet) {
                    Poll::Ready(outcome) => {
                        outcome?;
                        port.push_started = false;
                    }
                    Poll::Pending => {
                        all_pushed = false;
                        break;
                    }
                }
            }
        }
        if all_pushed {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }
}

impl MultiOutputSink for WaitingPackets {
    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(packet) = packet.take() {
            self.add(port, packet);
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.ports.len()
    }
}

#[derive(Debug)]
enum Unpacker {
    WholeFiles,
    Demux(Box<Mp4DemuxN>),
}

impl Unpacker {
    async fn unpack(
        &mut self,
        file: StreamedFile,
        sequence: u64,
        waiting: &mut WaitingPackets,
    ) -> Result<(), G2gError> {
        let (StreamedFile::Init(bytes) | StreamedFile::Media(bytes)) = file;
        let frame = PipelinePacket::DataFrame(byte_frame(bytes, sequence));
        match self {
            Self::WholeFiles => {
                waiting.add(0, frame);
                Ok(())
            }
            Self::Demux(demux) => demux.process(frame, waiting).await,
        }
    }

    async fn finish(&mut self, waiting: &mut WaitingPackets) -> Result<(), G2gError> {
        if let Self::Demux(demux) = self {
            demux.process(PipelinePacket::Eos, waiting).await?;
        }
        for port in 0..waiting.port_count() {
            waiting.add(port, PipelinePacket::Eos);
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Playback {
    reception: Reception,
    first_file: Option<StreamedFile>,
    unpacker: Unpacker,
    files: u64,
}

impl Playback {
    async fn run(
        mut self,
        select: &FlowSelection<'_>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<u64, G2gError> {
        let mut waiting = WaitingPackets::new(out.port_count());
        let mut sequence = 0u64;
        while sequence < self.files {
            let file = match self.first_file.take() {
                Some(file) => file,
                None => {
                    core::future::poll_fn(|cx| {
                        if let Poll::Ready(Err(error)) = waiting.poll_push_all(cx, out) {
                            return Poll::Ready(Err(error));
                        }
                        // the kernel drops what arrives while downstream is this far behind
                        if waiting.media_bytes >= MAX_SEGMENT_BYTES {
                            return Poll::Pending;
                        }
                        self.reception.poll_next_file(cx, select)
                    })
                    .await?
                }
            };
            self.unpacker.unpack(file, sequence, &mut waiting).await?;
            sequence += 1;
        }
        self.unpacker.finish(&mut waiting).await?;
        core::future::poll_fn(|cx| waiting.poll_push_all(cx, out)).await?;
        Ok(sequence)
    }
}

impl SourceLoop for RouteSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(output_caps()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(output_caps()))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.session.check()?;
        if self.socket.is_none() {
            // bound before run, so the packets a sender sends in between are queued
            self.socket = Some(self.session.bind(self.session.first_endpoint()?)?);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if finished_at_zero_limit(self.num_buffers, out).await? {
                return Ok(0);
            }
            let socket = self.socket.take().ok_or(G2gError::NotConfigured)?;
            let playback = Playback {
                reception: Reception::start(self.session.tune(socket).await?, &self.session)?,
                first_file: None,
                unpacker: Unpacker::WholeFiles,
                files: self.num_buffers,
            };
            playback
                .run(&|flows| self.selected(flows), &mut OnePortSink(out))
                .await
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ROUTESRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "ROUTE source",
            "Source/Network",
            "Receives a ROUTE (ATSC 3.0 A/331) session and streams one DASH representation's init and media segments",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "representation" => self.representation = value.as_str().ok_or(PropError::Type)?.into(),
            "num-buffers" => set_num_buffers(&mut self.num_buffers, &value)?,
            _ => return self.session.set_property(name, &value),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "representation" => PropValue::Str(self.representation.clone()),
            "num-buffers" => get_num_buffers(self.num_buffers),
            _ => return self.session.get_property(name),
        })
    }
}

const PROTOCOL_PROPERTY: PropertySpec = PropertySpec::new(
    "protocol",
    PropKind::Str,
    "route: ATSC 3.0 ROUTE; dvb-mabr: DVB-MABR FLUTE, address and port being where the multicast gateway configuration is sent",
)
.with_default(ROUTE_PROTOCOL);
const ADDRESS_PROPERTY: PropertySpec = PropertySpec::new(
    "address",
    PropKind::Str,
    "multicast group of the ROUTE session, or the local address unicast ROUTE arrives on (empty = find it through ATSC 3.0 service discovery)",
);
const PORT_PROPERTY: PropertySpec =
    PropertySpec::new("port", PropKind::Uint, "UDP port of the ROUTE session")
        .with_default("6000")
        .with_range("1", "65535");
const MULTICAST_IFACE_PROPERTY: PropertySpec = PropertySpec::new(
    "multicast-iface",
    PropKind::Str,
    "comma-separated network interfaces to join the multicast group on",
);
const ATSC_SERVICE_ID_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-service-id",
    PropKind::Uint,
    "service to find in the ATSC 3.0 service list table when address is empty (0 = the first one)",
)
.with_default("0")
.with_range("0", "65535");
const MABR_SERVICE_ID_PROPERTY: PropertySpec = PropertySpec::new(
    "mabr-service-id",
    PropKind::Str,
    "service to receive from a DVB-MABR gateway configuration, by its serviceIdentifier (empty = the first one)",
);
const UNICAST_REPAIR_HOSTS_PROPERTY: PropertySpec = PropertySpec::new(
    "unicast-repair-hosts",
    PropKind::Str,
    "comma-separated HTTP servers, as host or host:port, that bytes lost from a DVB-MABR session may be fetched from when its gateway configuration lists them (empty = fetch nothing)",
);
const LOW_LATENCY_PROPERTY: PropertySpec = PropertySpec::new(
    "low-latency",
    PropKind::Bool,
    "stream each chunk of a segment as it arrives, before the segment is complete",
)
.with_default("false");
const NUM_BUFFERS_PROPERTY: PropertySpec = crate::numbuffers::num_buffers_property(
    "init and media segments, or chunks with low-latency, to stream then EOS (-1 = forever)",
);

static ROUTESRC_PROPS: &[PropertySpec] = &[
    PROTOCOL_PROPERTY,
    ADDRESS_PROPERTY,
    PORT_PROPERTY,
    MULTICAST_IFACE_PROPERTY,
    LOW_LATENCY_PROPERTY,
    ATSC_SERVICE_ID_PROPERTY,
    MABR_SERVICE_ID_PROPERTY,
    UNICAST_REPAIR_HOSTS_PROPERTY,
    PropertySpec::new(
        "representation",
        PropKind::Str,
        "DASH representation ID to stream (empty = the first video representation)",
    ),
    NUM_BUFFERS_PROPERTY,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaStream {
    Video,
    Audio,
}

impl MediaStream {
    fn content_type(self) -> &'static str {
        match self {
            MediaStream::Video => "video",
            MediaStream::Audio => "audio",
        }
    }

    // what the branch is negotiated with until the init segment arrives
    fn assumed_caps(self) -> Caps {
        match self {
            MediaStream::Video => crate::typefind::elementary_video_caps(VideoCodec::H264),
            MediaStream::Audio => crate::typefind::elementary_audio_caps(AudioFormat::Aac),
        }
    }
}

// one pad per stream of a ROUTE session, demuxed, so its audio and video share one timeline
#[derive(Debug)]
pub struct RouteSrcN {
    session: RouteSession,
    streams: Vec<MediaStream>,
    // empty takes the first one listed
    video_representation: String,
    audio_representation: String,
    num_buffers: u64,
    tuned: Option<TunedSession>,
}

#[derive(Debug)]
struct TunedSession {
    reception: Reception,
    init: Vec<u8>,
    ports: Vec<Mp4Port>,
}

impl Default for RouteSrcN {
    fn default() -> Self {
        Self {
            session: RouteSession::default(),
            streams: Vec::from([MediaStream::Video, MediaStream::Audio]),
            video_representation: String::new(),
            audio_representation: String::new(),
            num_buffers: u64::MAX,
            tuned: None,
        }
    }
}

impl RouteSrcN {
    fn representation(&self, stream: MediaStream) -> &str {
        match stream {
            MediaStream::Video => &self.video_representation,
            MediaStream::Audio => &self.audio_representation,
        }
    }

    // one flow per pad, `None` until the signalling lists them all
    fn selected<'a>(&self, flows: &'a [RouteFlow]) -> Option<Vec<&'a RouteFlow>> {
        self.streams
            .iter()
            .map(|&stream| {
                let wanted = self.representation(stream);
                flows.iter().find(|flow| {
                    flow.content_type == stream.content_type()
                        && (wanted.is_empty() || flow.representation_id == wanted)
                })
            })
            .collect()
    }
}

impl MultiOutputSource for RouteSrcN {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    fn output_count(&self) -> usize {
        self.streams.len()
    }

    fn output_caps(&self, output: usize) -> Result<Caps, G2gError> {
        match &self.tuned {
            Some(tuned) => tuned.ports.get(output).map(|port| port.caps.clone()),
            None => self.streams.get(output).map(|stream| stream.assumed_caps()),
        }
        .ok_or(G2gError::CapsMismatch)
    }

    // the codecs are in the init segments, so negotiation waits for the session to be received
    async fn resolve_output_caps(&mut self) -> Result<(), G2gError> {
        if self.tuned.is_some() || self.num_buffers == 0 {
            return Ok(());
        }
        self.session.check()?;
        let socket = self.session.bind(self.session.first_endpoint()?)?;
        let mut reception = Reception::start(self.session.tune(socket).await?, &self.session)?;
        let init = loop {
            let file = core::future::poll_fn(|cx| {
                reception.poll_next_file(cx, &|flows| self.selected(flows))
            })
            .await?;
            if let StreamedFile::Init(init) = file {
                break init;
            }
        };
        let mut tracks = forwardable_streams(&init);
        // merge_init_segments numbers the tracks in the order of the streams
        let ports = (1u32..)
            .zip(&self.streams)
            .map(|(track_id, stream)| {
                let at = tracks
                    .iter()
                    .position(|track| track.track_id == track_id)
                    .ok_or_else(|| {
                        g2g_error!(
                            Target::category("routesrc"),
                            "the session's {} codec is not supported",
                            stream.content_type()
                        );
                        G2gError::CapsMismatch
                    })?;
                Ok(Mp4Port {
                    track_id,
                    caps: tracks.swap_remove(at).caps,
                })
            })
            .collect::<Result<Vec<_>, G2gError>>()?;
        self.tuned = Some(TunedSession {
            reception,
            init,
            ports,
        });
        Ok(())
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if finished_at_zero_limit_multi(self.num_buffers, self.streams.len(), out).await? {
                return Ok(0);
            }
            let tuned = self.tuned.take().ok_or(G2gError::NotConfigured)?;
            let mut demux = Mp4DemuxN::new(tuned.ports);
            demux.configure_pipeline(&output_caps())?;
            let playback = Playback {
                reception: tuned.reception,
                first_file: Some(StreamedFile::Init(tuned.init)),
                unpacker: Unpacker::Demux(Box::new(demux)),
                files: self.num_buffers,
            };
            playback.run(&|flows| self.selected(flows), out).await
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ROUTESRCN_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "streams" => {
                self.streams = match value.as_str().ok_or(PropError::Type)? {
                    "video,audio" => Vec::from([MediaStream::Video, MediaStream::Audio]),
                    "video" => Vec::from([MediaStream::Video]),
                    "audio" => Vec::from([MediaStream::Audio]),
                    _ => return Err(PropError::Value),
                };
            }
            "video-representation" => {
                self.video_representation = value.as_str().ok_or(PropError::Type)?.into();
            }
            "audio-representation" => {
                self.audio_representation = value.as_str().ok_or(PropError::Type)?.into();
            }
            "num-buffers" => set_num_buffers(&mut self.num_buffers, &value)?,
            _ => return self.session.set_property(name, &value),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "streams" => {
                let names: Vec<&str> = self.streams.iter().map(|s| s.content_type()).collect();
                PropValue::Str(names.join(","))
            }
            "video-representation" => PropValue::Str(self.video_representation.clone()),
            "audio-representation" => PropValue::Str(self.audio_representation.clone()),
            "num-buffers" => get_num_buffers(self.num_buffers),
            _ => return self.session.get_property(name),
        })
    }
}

static ROUTESRCN_PROPS: &[PropertySpec] = &[
    PROTOCOL_PROPERTY,
    ADDRESS_PROPERTY,
    PORT_PROPERTY,
    MULTICAST_IFACE_PROPERTY,
    LOW_LATENCY_PROPERTY,
    ATSC_SERVICE_ID_PROPERTY,
    MABR_SERVICE_ID_PROPERTY,
    UNICAST_REPAIR_HOSTS_PROPERTY,
    PropertySpec::new(
        "streams",
        PropKind::Str,
        "the pads: video,audio, video or audio",
    )
    .with_default("video,audio"),
    PropertySpec::new(
        "video-representation",
        PropKind::Str,
        "DASH representation ID the video pad plays (empty = the first video one)",
    ),
    PropertySpec::new(
        "audio-representation",
        PropKind::Str,
        "DASH representation ID the audio pad plays (empty = the first audio one)",
    ),
    NUM_BUFFERS_PROPERTY,
];
