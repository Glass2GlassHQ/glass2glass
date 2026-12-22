// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::net::{IpAddr, SocketAddr};
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::log::Target;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    g2g_error, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::fetch::byte_frame;
use crate::filesink::io_err;
use crate::numbuffers::{finished_at_zero_limit, get_num_buffers, set_num_buffers};
use crate::route::{RouteFlow, RouteReceiver, MAX_DATAGRAM_LEN};
use crate::udpsocket::{bind_udp_socket, comma_list, unspecified_address, MulticastJoin, UdpBind};

// the port GPAC's routeout sends a ROUTE session to when its URL names none
const DEFAULT_PORT: u16 = 6000;

#[derive(Debug)]
pub struct RouteSrc {
    address: String,
    port: u16,
    multicast_ifaces: Vec<String>,
    // empty takes the first video representation
    representation: String,
    num_buffers: u64,
    socket: Option<std::net::UdpSocket>,
}

impl Default for RouteSrc {
    fn default() -> Self {
        Self {
            address: String::new(),
            port: DEFAULT_PORT,
            multicast_ifaces: Vec::new(),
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

impl RouteSrc {
    fn session(&self) -> Result<SocketAddr, G2gError> {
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

    fn selected<'a>(&self, flows: &'a [RouteFlow]) -> Option<&'a RouteFlow> {
        if !self.representation.is_empty() {
            return flows
                .iter()
                .find(|flow| flow.representation_id == self.representation);
        }
        flows
            .iter()
            .find(|flow| flow.content_type == "video")
            .or(flows.first())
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
            self.socket = Some(self.bind(self.session()?)?);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if finished_at_zero_limit(self.num_buffers, out).await? {
                return Ok(0);
            }
            let session = self.session()?;
            let socket = self.socket.take().ok_or(G2gError::NotConfigured)?;
            socket.set_nonblocking(true).map_err(io_err)?;
            let socket = tokio::net::UdpSocket::from_std(socket).map_err(io_err)?;
            let mut receiver = RouteReceiver::new(session);
            let mut datagram = alloc::vec![0; MAX_DATAGRAM_LEN];
            let mut streamed_tsi: Option<u32> = None;
            let mut pushed_init: Option<Vec<u8>> = None;
            let mut last_segment: Option<u32> = None;
            let mut sequence = 0u64;
            while sequence < self.num_buffers {
                let length = socket.recv(&mut datagram).await.map_err(io_err)?;
                let Some(object) = receiver.receive(&datagram[..length]) else {
                    continue;
                };
                let Some(flow) = self.selected(receiver.flows()) else {
                    continue;
                };
                if object.tsi != flow.tsi {
                    continue;
                }
                // a representation selected after an S-TSID update starts from its own init segment
                if streamed_tsi != Some(flow.tsi) {
                    streamed_tsi = Some(flow.tsi);
                    pushed_init = None;
                    last_segment = None;
                }
                // the init segment repeats before every segment, and goes downstream only when it changes
                if object.toi == flow.init_toi {
                    if pushed_init.as_ref() == Some(&object.bytes) {
                        continue;
                    }
                    pushed_init = Some(object.bytes.clone());
                } else if pushed_init.is_none() || last_segment >= Some(object.toi) {
                    continue;
                } else {
                    last_segment = Some(object.toi);
                }
                out.push(PipelinePacket::DataFrame(byte_frame(
                    object.bytes,
                    sequence,
                )))
                .await?;
                sequence += 1;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(sequence)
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
            "address" => self.address = value.as_str().ok_or(PropError::Type)?.into(),
            "port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                self.port = u16::try_from(port).map_err(|_| PropError::Value)?;
            }
            "multicast-iface" => {
                self.multicast_ifaces = comma_list(value.as_str().ok_or(PropError::Type)?);
            }
            "representation" => self.representation = value.as_str().ok_or(PropError::Type)?.into(),
            "num-buffers" => set_num_buffers(&mut self.num_buffers, &value)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "address" => PropValue::Str(self.address.clone()),
            "port" => PropValue::Uint(u64::from(self.port)),
            "multicast-iface" => PropValue::Str(self.multicast_ifaces.join(",")),
            "representation" => PropValue::Str(self.representation.clone()),
            "num-buffers" => get_num_buffers(self.num_buffers),
            _ => return None,
        })
    }
}

static ROUTESRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "address",
        PropKind::Str,
        "multicast group of the ROUTE session, or the local address unicast ROUTE arrives on",
    ),
    PropertySpec::new("port", PropKind::Uint, "UDP port of the ROUTE session")
        .with_default("6000")
        .with_range("1", "65535"),
    PropertySpec::new(
        "multicast-iface",
        PropKind::Str,
        "comma-separated network interfaces to join the multicast group on",
    ),
    PropertySpec::new(
        "representation",
        PropKind::Str,
        "DASH representation ID to stream (empty = the first video representation)",
    ),
    crate::numbuffers::num_buffers_property(
        "init and media segments to stream then EOS (-1 = forever)",
    ),
];
