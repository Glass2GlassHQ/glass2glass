// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use core::pin::Pin;
use core::task::{Context, Poll};
use core::time::Duration;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::bus::BusHandle;
use g2g_core::clock::ClockSync;
use g2g_core::element::BoxFuture;
use g2g_core::log::Target;
use g2g_core::runtime::{bounded, join_all, SourceLoop};
use g2g_core::{
    g2g_error, g2g_info, g2g_warn, Caps, G2gError, LatencyReport, MultiOutputSink,
    MultiOutputSinkExt, MultiOutputSource, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, PushOutcome,
};

use crate::filesink::io_err;
use crate::padforward::{forward_pads, PadSink, PAD_QUEUE};
use crate::sap::{
    announcement_groups_v6, parse_sap_packet, sdp_session_id, SapMessage, SapMessageKind,
    ANNOUNCEMENT_GROUPS, SAP_PORT,
};
use crate::sdp::{scan_sections, SdpMedia};
use crate::udpsocket::{bind_udp_socket, comma_list, unspecified_address, MulticastJoin, UdpBind};
use crate::udpsrc::UdpSrc;

// gst's sapsrc default jitter buffer latency
const DEFAULT_LATENCY_MS: u64 = 200;
// the largest UDP payload, so no announcement is cut short
const MAX_SAP_DATAGRAM_LEN: usize = 65_507;
// gst's SAP listener drops a session unheard for an hour, the shortest timeout RFC 2974 allows
const SESSION_TIMEOUT: Duration = Duration::from_secs(60 * 60);

const SAPSRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "session-id",
        PropKind::Str,
        "session ID to receive, the session ID of the SDP o= line",
    ),
    PropertySpec::new(
        "originating-source",
        PropKind::Str,
        "address of the SAP announcer whose session to receive",
    ),
    PropertySpec::new(
        "multicast-iface",
        PropKind::Str,
        "comma-separated network interfaces to join the SAP and media groups on",
    ),
    PropertySpec::new("latency", PropKind::Uint, "RTP jitter buffer latency in ms")
        .with_default("200"),
    PropertySpec::new(
        "timeout",
        PropKind::Uint,
        "post a receive timeout after this many nanoseconds without media on a pad, 0 never",
    )
    .with_default("0"),
];

#[derive(Debug)]
struct AnnouncementListener {
    // one per IP version the host can join the SAP groups on
    sockets: Vec<tokio::net::UdpSocket>,
}

impl AnnouncementListener {
    fn bind(multicast_ifaces: &[String]) -> Result<Self, G2gError> {
        let v4 = (
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            ANNOUNCEMENT_GROUPS.map(IpAddr::V4).to_vec(),
        );
        let v6 = (
            IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            announcement_groups_v6().map(IpAddr::V6).collect(),
        );
        let mut sockets = Vec::new();
        let mut failure = None;
        for (local, groups) in [v4, v6] {
            match announcement_socket(local, &groups, multicast_ifaces) {
                Ok(socket) => sockets.push(socket),
                Err(error) => {
                    g2g_warn!(
                        Target::category("sapsrc"),
                        "cannot join the SAP groups on {local}: {error}"
                    );
                    failure = Some(error);
                }
            }
        }
        match failure {
            Some(error) if sockets.is_empty() => Err(io_err(error)),
            _ => Ok(Self { sockets }),
        }
    }

    async fn next_message(&self) -> Result<SapMessage, G2gError> {
        let mut datagram = alloc::vec![0; MAX_SAP_DATAGRAM_LEN];
        loop {
            let length = core::future::poll_fn(|cx| {
                for socket in &self.sockets {
                    let mut buffer = tokio::io::ReadBuf::new(&mut datagram);
                    if let Poll::Ready(received) = socket.poll_recv(cx, &mut buffer) {
                        return Poll::Ready(received.map(|()| buffer.filled().len()));
                    }
                }
                Poll::Pending
            })
            .await
            .map_err(io_err)?;
            if let Some(message) = parse_sap_packet(&datagram[..length]) {
                return Ok(message);
            }
        }
    }
}

fn announcement_socket(
    local: IpAddr,
    groups: &[IpAddr],
    multicast_ifaces: &[String],
) -> std::io::Result<tokio::net::UdpSocket> {
    let joins: Vec<MulticastJoin<'_>> = groups
        .iter()
        .map(|&group| MulticastJoin {
            group,
            sources: &[],
        })
        .collect();
    let socket = bind_udp_socket(UdpBind {
        local: SocketAddr::new(local, SAP_PORT),
        ifaces: multicast_ifaces,
        multicast: &joins,
        reuse: true,
    })?;
    let socket: std::net::UdpSocket = socket.into();
    socket.set_nonblocking(true)?;
    tokio::net::UdpSocket::from_std(socket)
}

#[derive(Debug)]
enum SessionChange {
    // the media of an announcement that differs from the one the pads were built from
    Updated(Vec<SdpMedia>),
    Ended,
}

#[derive(Debug)]
struct AnnouncedSession {
    origin: IpAddr,
    session_id: String,
    media: Vec<SdpMedia>,
    expires: tokio::time::Instant,
    listener: AnnouncementListener,
}

impl AnnouncedSession {
    async fn next_change(&mut self) -> Result<SessionChange, G2gError> {
        loop {
            let next = tokio::time::timeout_at(self.expires, self.listener.next_message()).await;
            let Ok(message) = next else {
                g2g_warn!(
                    Target::category("sapsrc"),
                    "session {} expired, its announcements stopped",
                    self.session_id
                );
                return Ok(SessionChange::Ended);
            };
            let message = message?;
            if message.origin != self.origin
                || sdp_session_id(&message.sdp) != Some(self.session_id.as_str())
            {
                continue;
            }
            if message.kind == SapMessageKind::Deletion {
                return Ok(SessionChange::Ended);
            }
            self.expires = tokio::time::Instant::now() + SESSION_TIMEOUT;
            let media = session_media(&message.sdp, self.media.len())?;
            if media != self.media {
                return Ok(SessionChange::Updated(media));
            }
        }
    }
}

// gst's sapsrc names its pads by media line, so port N receives the session's Nth m= line
fn session_media(sdp: &str, outputs: usize) -> Result<Vec<SdpMedia>, G2gError> {
    let sections = scan_sections(sdp);
    (0..outputs)
        .map(|port| {
            let media = sections.get(port).and_then(SdpMedia::from_section);
            media.ok_or_else(|| unreceivable_media_line(port))
        })
        .collect()
}

fn unreceivable_media_line(port: usize) -> G2gError {
    g2g_error!(
        Target::category("sapsrc"),
        "media line {port} of the announced session is missing or not receivable"
    );
    G2gError::CapsMismatch
}

#[derive(Debug)]
pub struct SapSrc {
    outputs: usize,
    session_id: Option<String>,
    originating_source: Option<IpAddr>,
    multicast_ifaces: Vec<String>,
    latency_ms: u64,
    timeout_ns: u64,
    session: Option<AnnouncedSession>,
    // one receiver per output, bound once the announcement arrives
    pads: Vec<UdpSrc>,
    clock_sync: Option<ClockSync>,
    bus: Option<BusHandle>,
    instance_name: String,
}

impl SapSrc {
    pub fn new(outputs: usize) -> Self {
        Self {
            outputs,
            session_id: None,
            originating_source: None,
            multicast_ifaces: Vec::new(),
            latency_ms: DEFAULT_LATENCY_MS,
            timeout_ns: 0,
            session: None,
            pads: Vec::new(),
            clock_sync: None,
            bus: None,
            instance_name: String::from("sapsrc"),
        }
    }

    fn selects(&self, message: &SapMessage) -> bool {
        let session_matches = self
            .session_id
            .as_deref()
            .is_none_or(|wanted| sdp_session_id(&message.sdp) == Some(wanted));
        let origin_matches = self
            .originating_source
            .is_none_or(|wanted| message.origin == wanted);
        message.kind == SapMessageKind::Announcement && session_matches && origin_matches
    }

    fn media_pad(&self, media: &SdpMedia) -> Result<UdpSrc, G2gError> {
        let address: IpAddr = media.address.parse().map_err(|_| G2gError::CapsMismatch)?;
        let announced = SocketAddr::new(address, media.port);
        // a unicast connection address is this host's, so the port is bound on every interface
        let bind = if address.is_multicast() {
            announced
        } else {
            unspecified_address(announced, media.port)
        };
        // gst's sapsrc sends and receives no RTCP by default
        let mut pad = UdpSrc::new(bind).with_rtcp(0, false);
        if media.port == 0 || !pad.apply_sdp(media) {
            return Err(G2gError::CapsMismatch);
        }
        let forwarded = [
            (
                "multicast-iface",
                PropValue::Str(self.multicast_ifaces.join(",")),
            ),
            ("jitter-latency", PropValue::Uint(self.latency_ms)),
            ("timeout", PropValue::Uint(self.timeout_ns)),
        ];
        for (name, value) in forwarded {
            pad.set_property(name, value)
                .map_err(|_| G2gError::CapsMismatch)?;
        }
        let caps = pad.output_caps();
        pad.configure_pipeline(&caps)?;
        Ok(pad)
    }

    fn media_pads(&self, media: &[SdpMedia]) -> Result<Vec<UdpSrc>, G2gError> {
        media
            .iter()
            .enumerate()
            .map(|(port, media)| {
                self.media_pad(media)
                    .map_err(|_| unreceivable_media_line(port))
            })
            .collect()
    }

    async fn receive_pads(
        &self,
        pads: Vec<UdpSrc>,
        session: &mut AnnouncedSession,
        out: &mut dyn MultiOutputSink,
    ) -> Result<SessionChange, G2gError> {
        let (tx, rx) = bounded::<(usize, PipelinePacket)>(PAD_QUEUE * pads.len());
        let receivers: Vec<BoxFuture<'_, Result<u64, G2gError>>> = pads
            .into_iter()
            .enumerate()
            .map(|(port, mut pad)| {
                if let Some(sync) = self.clock_sync.clone() {
                    pad.set_clock_sync(sync);
                }
                if let Some(bus) = self.bus.clone() {
                    pad.set_bus(bus);
                }
                pad.set_instance_name(alloc::format!("{}.src_{port}", self.instance_name));
                let mut sink = PadSink::new(port, tx.clone());
                Box::pin(async move { pad.run(&mut sink).await }) as BoxFuture<'_, _>
            })
            .collect();
        drop(tx);
        let producers = async {
            tokio::select! {
                outcomes = join_all(receivers) => {
                    outcomes.into_iter().try_for_each(|outcome| outcome.map(|_| ()))?;
                    Ok(SessionChange::Ended)
                }
                change = session.next_change() => change,
            }
        };
        forward_pads(producers, &rx, out).await?
    }
}

// numbers the frames forwarded on each port, which the receivers of a rebuilt pad restart from zero
struct FrameCount<'o> {
    out: &'o mut dyn MultiOutputSink,
    frames: Vec<u64>,
    // whether the packet in the caller's slot was counted, so a re-poll under backpressure counts it once
    counted: bool,
}

impl MultiOutputSink for FrameCount<'_> {
    fn begin_push_to(&mut self, port: usize) {
        self.counted = false;
        self.out.begin_push_to(port);
    }

    fn poll_push_to(
        &mut self,
        cx: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if !self.counted {
            if let Some(PipelinePacket::DataFrame(frame)) = packet {
                frame.sequence = self.frames[port];
                self.frames[port] += 1;
            }
            self.counted = true;
        }
        self.out.poll_push_to(cx, port, packet)
    }

    fn port_count(&self) -> usize {
        self.out.port_count()
    }
}

impl MultiOutputSource for SapSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    fn output_count(&self) -> usize {
        self.outputs
    }

    fn output_caps(&self, output: usize) -> Result<Caps, G2gError> {
        let pad = self.pads.get(output).ok_or(G2gError::NotConfigured)?;
        Ok(pad.output_caps())
    }

    async fn resolve_output_caps(&mut self) -> Result<(), G2gError> {
        if self.session.is_some() {
            return Ok(());
        }
        if self.session_id.is_none() && self.originating_source.is_none() {
            g2g_error!(
                Target::category("sapsrc"),
                "set session-id or originating-source to pick the announced session"
            );
            return Err(G2gError::NotConfigured);
        }
        let listener = AnnouncementListener::bind(&self.multicast_ifaces)?;
        let announcement = loop {
            let message = listener.next_message().await?;
            if self.selects(&message) {
                break message;
            }
        };
        let media = session_media(&announcement.sdp, self.outputs)?;
        self.pads = self.media_pads(&media)?;
        self.session = Some(AnnouncedSession {
            origin: announcement.origin,
            session_id: sdp_session_id(&announcement.sdp)
                .unwrap_or_default()
                .to_string(),
            media,
            expires: tokio::time::Instant::now() + SESSION_TIMEOUT,
            listener,
        });
        Ok(())
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let mut session = self.session.take().ok_or(G2gError::NotConfigured)?;
            let mut pads = core::mem::take(&mut self.pads);
            let mut counted = FrameCount {
                out,
                frames: alloc::vec![0; self.outputs],
                counted: false,
            };
            loop {
                let caps: Vec<Caps> = pads.iter().map(UdpSrc::output_caps).collect();
                let change = self.receive_pads(pads, &mut session, &mut counted).await?;
                let SessionChange::Updated(media) = change else {
                    break;
                };
                g2g_info!(
                    Target::category("sapsrc"),
                    "the announcement of session {} changed, rebuilding its pads",
                    session.session_id
                );
                pads = self.media_pads(&media)?;
                session.media = media;
                for (port, (pad, previous)) in pads.iter().zip(&caps).enumerate() {
                    let caps = pad.output_caps();
                    if caps != *previous {
                        counted
                            .push_to(port, PipelinePacket::CapsChanged(caps))
                            .await?;
                    }
                }
            }
            for port in 0..self.outputs {
                counted.push_to(port, PipelinePacket::Eos).await?;
            }
            Ok(counted.frames.iter().sum())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SAPSRC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "session-id" => {
                self.session_id = Some(value.as_str().ok_or(PropError::Type)?.to_string());
            }
            "originating-source" => {
                let address = value.as_str().ok_or(PropError::Type)?;
                self.originating_source = Some(address.parse().map_err(|_| PropError::Value)?);
            }
            "multicast-iface" => {
                self.multicast_ifaces = comma_list(value.as_str().ok_or(PropError::Type)?);
            }
            "latency" => self.latency_ms = value.as_uint().ok_or(PropError::Type)?,
            "timeout" => self.timeout_ns = value.as_uint().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "session-id" => PropValue::Str(self.session_id.clone().unwrap_or_default()),
            "originating-source" => PropValue::Str(
                self.originating_source
                    .map(|address| address.to_string())
                    .unwrap_or_default(),
            ),
            "multicast-iface" => PropValue::Str(self.multicast_ifaces.join(",")),
            "latency" => PropValue::Uint(self.latency_ms),
            "timeout" => PropValue::Uint(self.timeout_ns),
            _ => return None,
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.instance_name = name;
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(self.latency_ms * 1_000_000, None)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }
}
