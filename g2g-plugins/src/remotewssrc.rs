// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Remote WebSocket transport source (`remote-ws` feature): the WebSocket
//! receive half of the distributed-graph primitive, the inverse of
//! [`RemoteWsSink`](crate::remotewssink) and the sibling of the TCP
//! [`RemoteSrc`](crate::remotesrc).
//!
//! `RemoteWsSrc` is the WebSocket *server*: it listens on a TCP port, accepts one
//! client connection, performs the WebSocket handshake, and reconstructs the
//! `PipelinePacket` stream the sender serialized ([`g2g_core::wire`], one packet
//! per binary WebSocket message). It is media-agnostic: the stream's first binary
//! message is the sender's negotiated `CapsChanged`, so the source *discovers*
//! the media type from the wire in `intercept_caps` (the async caps-discovery
//! pattern `RtspSrc` / `RemoteSrc` use), then re-emits the leading `CapsChanged`
//! and every subsequent packet in `run`, ending on the sender's `Eos` (or a clean
//! WebSocket close).
//!
//! The client may be a native [`RemoteWsSink`](crate::remotewssink::RemoteWsSink) or a browser `g2g-web` element
//! (`WsWireSink`) speaking the identical wire codec: the server does not care
//! which, so a decoded-frame edge cut in a browser graph lands here and the
//! downstream native subgraph runs exactly as it would locally.
//!
//! The shared server machinery lives in [`RemoteSource`](crate::remotesource);
//! this file supplies only the WebSocket transport (`WsTransport`).

use alloc::boxed::Box;

use std::net::{SocketAddr, TcpListener as StdTcpListener};

use tokio_tungstenite::WebSocketStream;

use g2g_core::{Caps, G2gError, PipelinePacket, PropError, PropKind, PropValue, PropertySpec};

use crate::packetclient::TransportFuture;
use crate::remotecertificate::{CERTIFICATE_PROP, PRIVATE_KEY_PROP};
use crate::remotesource::{
    first_to_open, listen_tcp, PacketTransport, RemoteSource, CLIENTS_OPENING_AT_ONCE,
};
use crate::remotetcptls::{accept_tcp, RemoteStream};
use crate::remotewire::leading_caps;
use crate::remotewsio::{recv_wire, WsAcceptor, WsCredentials};

/// WebSocket `RemoteWsSrc`: a [`g2g_core::wire`] stream carried one packet per
/// binary WebSocket message, from a native `RemoteWsSink` or a browser
/// `WsWireSink`.
pub type RemoteWsSrc = RemoteSource<WsTransport>;

#[derive(Debug)]
pub struct WsConnection(WebSocketStream<RemoteStream>);

/// WebSocket transport for [`RemoteSource`].
#[derive(Debug, Default)]
pub struct WsTransport {
    credentials: WsCredentials,
    acceptor: Option<WsAcceptor>,
}

impl PacketTransport for WsTransport {
    type Conn = WsConnection;
    type Listener = tokio::net::TcpListener;
    const NAME: &'static str = "Remote WebSocket source";
    const DESCRIPTION: &'static str =
        "Receives a serialized PipelinePacket stream over a WebSocket from a remote RemoteWsSink";
    const PROPERTIES: &'static [PropertySpec] = &[
        PropertySpec::new(
            "address",
            PropKind::Str,
            "local bind address (IP to listen on)",
        )
        .with_default("127.0.0.1"),
        PropertySpec::new(
            "port",
            PropKind::Uint,
            "local TCP port to listen on for WebSocket clients",
        )
        .with_range("0", "65535"),
        PropertySpec::new(
            "keep-listening",
            PropKind::Bool,
            "accept a replacement client when one drops without Eos",
        )
        .with_default("false"),
        crate::remotepassphrase::PASSPHRASE_PROP,
        CERTIFICATE_PROP,
        PRIVATE_KEY_PROP,
    ];

    fn listen(
        &mut self,
        bind: SocketAddr,
        adopt: Option<StdTcpListener>,
    ) -> TransportFuture<'_, Self::Listener> {
        Box::pin(async move {
            self.acceptor = Some(WsAcceptor::new(bind, &self.credentials)?);
            listen_tcp(bind, adopt).await
        })
    }

    fn listen_addr(listener: &Self::Listener) -> Option<SocketAddr> {
        listener.local_addr().ok()
    }

    fn accept<'a>(
        &'a self,
        listener: &'a mut Self::Listener,
    ) -> TransportFuture<'a, (Self::Conn, Caps)> {
        Box::pin(async move {
            let acceptor = self.acceptor.as_ref().ok_or(G2gError::NotConfigured)?;
            let open = async |tcp| {
                let mut socket = acceptor.handshake(tcp).await?;
                let caps = leading_caps(recv_wire(&mut socket).await?)?;
                Ok((WsConnection(socket), caps))
            };
            first_to_open(CLIENTS_OPENING_AT_ONCE, || accept_tcp(listener), open).await
        })
    }

    fn recv(conn: &mut Self::Conn) -> TransportFuture<'_, Option<PipelinePacket>> {
        Box::pin(recv_wire(&mut conn.0))
    }

    fn stop_receiving(conn: &mut Self::Conn) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            // remotewssink waits for this close frame to know the stream reached this end
            let _ = conn.0.close(None).await;
            Ok(())
        })
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        self.credentials.set(name, value)
    }

    fn get_transport_prop(&self, name: &str) -> Option<PropValue> {
        self.credentials.get(name)
    }
}
