// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use std::net::{IpAddr, SocketAddr, UdpSocket as StdUdpSocket};

use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::filesink::io_err;
use crate::rist::random_u32;
use crate::sap::{announcement_group, message_id_hash, sap_packet, SapMessageKind, SAP_PORT};
use crate::sdp::{rtp_caps_media_section, session_description, SessionHeader};
use crate::udpsink::{udpsink_property_table, UdpSink};
use crate::udpsocket::{comma_list, unspecified_address};

const DEFAULT_SESSION_NAME: &str = "g2g";

// RFC 2974 section 3.1 randomizes the interval so announcers do not fall in step, gst picks 200 s to 400 s
fn announcement_interval_ns() -> u64 {
    const SHORTEST_NS: u64 = 200_000_000_000;
    const SPREAD_NS: u64 = 200_000_000_000;
    const STEPS: u64 = 1000;
    SHORTEST_NS + SPREAD_NS / STEPS * (u64::from(random_u32()) % STEPS)
}

// connecting a UDP socket sends nothing, it only picks the local address routed to the group
fn routed_source_address(group: SocketAddr) -> std::io::Result<IpAddr> {
    let probe = StdUdpSocket::bind(unspecified_address(group, 0))?;
    probe.connect(group)?;
    Ok(probe.local_addr()?.ip())
}

#[derive(Debug)]
struct SessionAnnouncement {
    media_section: String,
    announcement: Vec<u8>,
    deletion: Vec<u8>,
    sent: bool,
}

#[derive(Debug)]
pub struct SapSink {
    sink: UdpSink,
    session_name: String,
    session_id: u64,
    session_version: u64,
    source_address: Option<IpAddr>,
    sap_addresses: Vec<IpAddr>,
    groups: Vec<SocketAddr>,
    std_socket: Option<StdUdpSocket>,
    socket: Option<tokio::net::UdpSocket>,
    announcement: Option<SessionAnnouncement>,
    next_announcement_ns: u64,
}

impl SapSink {
    pub fn new(destination: SocketAddr) -> Self {
        Self {
            sink: UdpSink::new(destination),
            session_name: DEFAULT_SESSION_NAME.into(),
            session_id: 0,
            session_version: 0,
            source_address: None,
            sap_addresses: Vec::new(),
            groups: Vec::new(),
            std_socket: None,
            socket: None,
            announcement: None,
            next_announcement_ns: 0,
        }
    }

    fn bind_announcement_socket(&mut self, destination: SocketAddr) -> Result<(), G2gError> {
        let addresses = match self.sap_addresses.as_slice() {
            [] => Vec::from([announcement_group(destination.ip())]),
            addresses => addresses.to_vec(),
        };
        self.groups = addresses
            .into_iter()
            .map(|address| SocketAddr::new(address, SAP_PORT))
            .collect();
        let socket = self
            .sink
            .bind_sending_socket(self.groups[0], 0, &[])
            .map_err(io_err)?;
        self.std_socket = Some(socket.into());
        if self.source_address.is_none() {
            self.source_address = Some(routed_source_address(self.groups[0]).map_err(io_err)?);
        }
        if self.session_id == 0 {
            self.session_id = u64::from(random_u32());
        }
        Ok(())
    }

    async fn send_to_groups(&self, packet: &[u8]) -> Result<(), G2gError> {
        let socket = self.socket.as_ref().ok_or(G2gError::NotConfigured)?;
        for group in &self.groups {
            socket.send_to(packet, group).await.map_err(io_err)?;
        }
        Ok(())
    }

    fn ensure_socket(&mut self) -> Result<(), G2gError> {
        if self.socket.is_none() {
            let std = self.std_socket.take().ok_or(G2gError::NotConfigured)?;
            self.socket = Some(tokio::net::UdpSocket::from_std(std).map_err(io_err)?);
        }
        Ok(())
    }

    async fn announce_when_due(&mut self) -> Result<(), G2gError> {
        let now = g2g_core::metrics::monotonic_ns();
        if now < self.next_announcement_ns {
            return Ok(());
        }
        self.ensure_socket()?;
        let Some(announcement) = self.announcement.as_ref() else {
            return Ok(());
        };
        self.send_to_groups(&announcement.announcement).await?;
        self.next_announcement_ns = now + announcement_interval_ns();
        if let Some(announcement) = self.announcement.as_mut() {
            announcement.sent = true;
        }
        Ok(())
    }
}

impl AsyncElement for SapSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        self.sink.input_domains()
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::Rtp { .. } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(Caps::ANY_RTP))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.intercept_caps(absolute_caps)?;
        self.sink.configure_pipeline(absolute_caps)?;
        let destination = self.sink.destinations()[0];
        if self.std_socket.is_none() && self.socket.is_none() {
            self.bind_announcement_socket(destination)?;
        }
        // negotiation hands over the payloader's template caps, the stated ones follow as CapsChanged
        let Some(media_section) = rtp_caps_media_section(absolute_caps, destination.port()) else {
            return Ok(ConfigureOutcome::Accepted);
        };
        match &self.announcement {
            Some(previous) if previous.media_section == media_section => {
                return Ok(ConfigureOutcome::Accepted)
            }
            // RFC 4566 section 5.2 raises the version on every change to an announced session
            Some(previous) if previous.sent => self.session_version += 1,
            _ => {}
        }
        let origin_address = self
            .source_address
            .expect("the announcement socket bind sets the source address");
        let header = SessionHeader {
            session_id: self.session_id,
            session_version: self.session_version,
            origin_address,
            name: &self.session_name,
            connection_address: destination.ip(),
            multicast_ttl: self.sink.multicast_ttl,
        };
        let sdp = session_description(&header, core::slice::from_ref(&media_section));
        let hash = message_id_hash(&sdp);
        // RFC 2974 section 5 lets a deletion carry just the origin line of the session it ends
        let origin_line = sdp
            .split_inclusive("\r\n")
            .find(|line| line.starts_with("o="))
            .expect("session_description writes an o= line");
        self.announcement = Some(SessionAnnouncement {
            deletion: sap_packet(SapMessageKind::Deletion, origin_address, hash, origin_line),
            announcement: sap_packet(SapMessageKind::Announcement, origin_address, hash, &sdp),
            media_section,
            sent: false,
        });
        self.next_announcement_ns = 0;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SAP sink",
            "Sink/Network",
            "Sends RTP packets over UDP and announces the stream's SDP with SAP (RFC 2974)",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = udpsink_property_table![
            PropertySpec::new(
                "session-name",
                PropKind::Str,
                "name of the announced session, the SDP s= line"
            )
            .with_default(DEFAULT_SESSION_NAME),
            PropertySpec::new(
                "session-id",
                PropKind::Uint,
                "session id of the SDP o= line, 0 picks a random one"
            )
            .with_default("0"),
            PropertySpec::new(
                "session-version",
                PropKind::Uint,
                "session version of the SDP o= line, raised on each change to the stream"
            )
            .with_default("0"),
            PropertySpec::new(
                "source-address",
                PropKind::Str,
                "SDP origin address and SAP originating source, unset takes the local address routed to the SAP group"
            ),
            PropertySpec::new(
                "sap-addresses",
                PropKind::Str,
                "comma-separated addresses to announce on, unset takes the SAP group of the destination's multicast scope"
            ),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let parse_address = |text: &str| text.parse::<IpAddr>().map_err(|_| PropError::Value);
        match name {
            "session-name" => {
                self.session_name = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "session-id" => {
                self.session_id = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            "session-version" => {
                self.session_version = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            "source-address" => {
                self.source_address = Some(parse_address(value.as_str().ok_or(PropError::Type)?)?);
                Ok(())
            }
            "sap-addresses" => {
                self.sap_addresses = comma_list(value.as_str().ok_or(PropError::Type)?)
                    .iter()
                    .map(|address| parse_address(address))
                    .collect::<Result<_, _>>()?;
                Ok(())
            }
            _ => self.sink.set_property(name, value),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "session-name" => Some(PropValue::Str(self.session_name.clone())),
            "session-id" => Some(PropValue::Uint(self.session_id)),
            "session-version" => Some(PropValue::Uint(self.session_version)),
            "source-address" => Some(PropValue::Str(
                self.source_address
                    .map(|address| address.to_string())
                    .unwrap_or_default(),
            )),
            "sap-addresses" => Some(PropValue::Str(
                self.sap_addresses
                    .iter()
                    .map(IpAddr::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            )),
            _ => self.sink.get_property(name),
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match &packet {
                PipelinePacket::DataFrame(_) => self.announce_when_due().await?,
                PipelinePacket::Eos => {
                    let sent = self.announcement.as_ref().filter(|session| session.sent);
                    if let Some(session) = sent {
                        self.send_to_groups(&session.deletion).await?;
                    }
                }
                _ => {}
            }
            self.sink.process(packet, out).await
        })
    }
}

impl PadTemplates for SapSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(CapsSet::one(Caps::ANY_RTP))])
    }
}
