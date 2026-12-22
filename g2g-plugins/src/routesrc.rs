// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::net::{IpAddr, SocketAddr};
use core::pin::Pin;
use core::task::{ready, Context, Poll};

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

use crate::fetch::{byte_frame, MAX_SEGMENT_BYTES};
use crate::filesink::io_err;
use crate::fmp4merge::{merge_init_segments, set_fragment_track_ids};
use crate::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use crate::numbuffers::{
    finished_at_zero_limit, finished_at_zero_limit_multi, get_num_buffers, set_num_buffers,
};
use crate::oneport::OnePortSink;
use crate::route::{ReceivedObject, RouteFlow, RouteReceiver, MAX_DATAGRAM_LEN};
use crate::udpsocket::{bind_udp_socket, comma_list, unspecified_address, MulticastJoin, UdpBind};

// the port GPAC's routeout sends a ROUTE session to when its URL names none
const DEFAULT_PORT: u16 = 6000;

#[derive(Debug)]
struct RouteSession {
    address: String,
    port: u16,
    multicast_ifaces: Vec<String>,
}

impl Default for RouteSession {
    fn default() -> Self {
        Self {
            address: String::new(),
            port: DEFAULT_PORT,
            multicast_ifaces: Vec::new(),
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
    fn endpoint(&self) -> Result<SocketAddr, G2gError> {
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

    fn bind(&self) -> Result<std::net::UdpSocket, G2gError> {
        let session = self.endpoint()?;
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
            "address" => self.address = value.as_str().ok_or(PropError::Type)?.into(),
            "port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                self.port = u16::try_from(port).map_err(|_| PropError::Value)?;
            }
            "multicast-iface" => {
                self.multicast_ifaces = comma_list(value.as_str().ok_or(PropError::Type)?);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "address" => PropValue::Str(self.address.clone()),
            "port" => PropValue::Uint(u64::from(self.port)),
            "multicast-iface" => PropValue::Str(self.multicast_ifaces.join(",")),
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

#[derive(Debug)]
struct StreamedFlow {
    tsi: u32,
    init: Option<Vec<u8>>,
    last_segment: Option<u32>,
}

#[derive(Debug, PartialEq, Eq)]
enum StreamedFile {
    Init(Vec<u8>),
    Segment(Vec<u8>),
}

#[derive(Debug, Default)]
struct StreamedFlows(Vec<StreamedFlow>);

impl StreamedFlows {
    // what goes downstream for a received object: the init segments once all are here, then the media segments in order
    fn take(
        &mut self,
        selected: &[&RouteFlow],
        object: ReceivedObject,
    ) -> Result<Option<StreamedFile>, G2gError> {
        let Some(track) = selected.iter().position(|flow| flow.tsi == object.tsi) else {
            return Ok(None);
        };
        // a representation selected after an S-TSID update starts from its own init segment
        let same_flows = selected.iter().map(|flow| flow.tsi);
        if !self.0.iter().map(|streamed| streamed.tsi).eq(same_flows) {
            self.0 = selected
                .iter()
                .map(|flow| StreamedFlow {
                    tsi: flow.tsi,
                    init: None,
                    last_segment: None,
                })
                .collect();
        }
        let merged = self.0.len() > 1;
        if object.toi == selected[track].init_toi {
            // the init segment repeats before every segment, and goes downstream only when it changes
            if self.0[track].init.as_ref() == Some(&object.bytes) {
                return Ok(None);
            }
            self.0[track].init = Some(object.bytes.clone());
            if !merged {
                return Ok(Some(StreamedFile::Init(object.bytes)));
            }
            let inits = self
                .0
                .iter()
                .map(|streamed| streamed.init.as_deref())
                .collect::<Option<Vec<&[u8]>>>();
            return inits
                .map(|inits| merge_init_segments(&inits).map(StreamedFile::Init))
                .transpose();
        }
        let inits_complete = self.0.iter().all(|streamed| streamed.init.is_some());
        if !inits_complete || self.0[track].last_segment >= Some(object.toi) {
            return Ok(None);
        }
        self.0[track].last_segment = Some(object.toi);
        let mut segment = object.bytes;
        if merged {
            set_fragment_track_ids(&mut segment, track as u32 + 1)?;
        }
        Ok(Some(StreamedFile::Segment(segment)))
    }
}

#[derive(Debug)]
struct Reception {
    socket: tokio::net::UdpSocket,
    receiver: RouteReceiver,
    streamed: StreamedFlows,
    datagram: Vec<u8>,
}

impl Reception {
    fn start(socket: std::net::UdpSocket, session: SocketAddr) -> Result<Self, G2gError> {
        socket.set_nonblocking(true).map_err(io_err)?;
        Ok(Self {
            socket: tokio::net::UdpSocket::from_std(socket).map_err(io_err)?,
            receiver: RouteReceiver::new(session),
            streamed: StreamedFlows::default(),
            datagram: alloc::vec![0; MAX_DATAGRAM_LEN],
        })
    }

    // `select` answers `None` until the S-TSID lists what it looks for
    fn poll_next_file(
        &mut self,
        cx: &mut Context<'_>,
        select: &FlowSelection<'_>,
    ) -> Poll<Result<StreamedFile, G2gError>> {
        loop {
            let mut datagram = tokio::io::ReadBuf::new(&mut self.datagram);
            ready!(self.socket.poll_recv(cx, &mut datagram)).map_err(io_err)?;
            let Some(object) = self.receiver.receive(datagram.filled()) else {
                continue;
            };
            let Some(selected) = select(self.receiver.flows()) else {
                continue;
            };
            let (tsi, toi) = (object.tsi, object.toi);
            match self.streamed.take(&selected, object) {
                Ok(Some(file)) => return Poll::Ready(Ok(file)),
                Ok(None) => {}
                Err(_) => g2g_warn!(
                    Target::category("routesrc"),
                    "TSI {tsi} TOI {toi} is not a single-track fMP4 file, dropping it"
                ),
            }
        }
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
        if sequence > 0 && matches!((&self, &file), (Self::Demux(_), StreamedFile::Init(_))) {
            g2g_warn!(
                Target::category("routesrc"),
                "an init segment changed, restart the source to play the new one"
            );
        }
        let (StreamedFile::Init(bytes) | StreamedFile::Segment(bytes)) = file;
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
        if self.socket.is_none() {
            // bound before run, so the packets a sender sends in between are queued
            self.socket = Some(self.session.bind()?);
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
                reception: Reception::start(socket, self.session.endpoint()?)?,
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

const ADDRESS_PROPERTY: PropertySpec = PropertySpec::new(
    "address",
    PropKind::Str,
    "multicast group of the ROUTE session, or the local address unicast ROUTE arrives on",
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
const NUM_BUFFERS_PROPERTY: PropertySpec = crate::numbuffers::num_buffers_property(
    "init and media segments to stream then EOS (-1 = forever)",
);

static ROUTESRC_PROPS: &[PropertySpec] = &[
    ADDRESS_PROPERTY,
    PORT_PROPERTY,
    MULTICAST_IFACE_PROPERTY,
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
            num_buffers: u64::MAX,
            tuned: None,
        }
    }
}

fn first_of_each<'a>(
    streams: &[MediaStream],
    flows: &'a [RouteFlow],
) -> Option<Vec<&'a RouteFlow>> {
    streams
        .iter()
        .map(|stream| {
            flows
                .iter()
                .find(|flow| flow.content_type == stream.content_type())
        })
        .collect()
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
        let mut reception = Reception::start(self.session.bind()?, self.session.endpoint()?)?;
        let init = loop {
            let file = core::future::poll_fn(|cx| {
                reception.poll_next_file(cx, &|flows| first_of_each(&self.streams, flows))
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
            playback
                .run(&|flows| first_of_each(&self.streams, flows), out)
                .await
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
            "num-buffers" => get_num_buffers(self.num_buffers),
            _ => return self.session.get_property(name),
        })
    }
}

static ROUTESRCN_PROPS: &[PropertySpec] = &[
    ADDRESS_PROPERTY,
    PORT_PROPERTY,
    MULTICAST_IFACE_PROPERTY,
    PropertySpec::new(
        "streams",
        PropKind::Str,
        "the pads and the first representation each one plays: video,audio, video or audio",
    )
    .with_default("video,audio"),
    NUM_BUFFERS_PROPERTY,
];
