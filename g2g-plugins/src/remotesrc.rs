// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Remote transport source (`remote` feature): the receive half of the
//! distributed-graph primitive, the inverse of [`RemoteSink`](crate::remotesink).
//!
//! `RemoteSrc` is the TCP *server*: it listens, accepts one [`RemoteSink`]
//! connection, and reconstructs the `PipelinePacket` stream the sink serialized
//! ([`g2g_core::wire`], length-framed). It is media-agnostic: the stream's first
//! wire packet is the sender's negotiated `CapsChanged`, so the source
//! *discovers* the media type from the wire in `intercept_caps` (the async
//! caps-discovery pattern `RtspSrc` uses), then re-emits the leading
//! `CapsChanged` and every subsequent packet (`Segment`, `DataFrame`s,
//! mid-stream caps refinement, `Flush`) in `run`, ending on the sender's `Eos`
//! (or a clean connection close). The downstream half of a split graph runs
//! exactly as it would locally; only the edge crossed a machine boundary.
//!
//! The shared server machinery lives in [`RemoteSource`](crate::remotesource);
//! this file supplies only the TCP transport (`TcpTransport`).

use alloc::boxed::Box;

use std::net::{SocketAddr, TcpListener as StdTcpListener};

use g2g_core::{Caps, PipelinePacket, PropError, PropKind, PropValue, PropertySpec};

use crate::filesink::io_err;
use crate::remotepassphrase::{self, Passphrase, PassphraseServer, RemoteStream};
use crate::remotesource::{listen_tcp, PacketTransport, RemoteSource, TransportFuture};
use crate::remotewire::leading_caps;
use crate::remotewire::FramedRead;

/// TCP `RemoteSrc`: a length-framed [`g2g_core::wire`] stream over a plain TCP
/// connection, dialed by [`RemoteSink`](crate::remotesink).
pub type RemoteSrc = RemoteSource<TcpTransport>;

// the reader keeps its buffer across packets
#[derive(Debug)]
pub struct TcpConnection {
    stream: RemoteStream,
    reader: FramedRead,
}

/// TCP transport for [`RemoteSource`].
#[derive(Debug, Default)]
pub struct TcpTransport {
    passphrase: Option<Passphrase>,
    server: Option<PassphraseServer>,
}

impl PacketTransport for TcpTransport {
    type Conn = TcpConnection;
    type Listener = tokio::net::TcpListener;
    const NAME: &'static str = "Remote source";
    const DESCRIPTION: &'static str =
        "Receives a serialized PipelinePacket stream over TCP from a remote RemoteSink";
    const PROPERTIES: &'static [PropertySpec] = &[
        PropertySpec::new(
            "address",
            PropKind::Str,
            "local bind address (IP to listen on)",
        )
        .with_default("127.0.0.1"),
        PropertySpec::new("port", PropKind::Uint, "local TCP port to listen on")
            .with_range("0", "65535"),
        PropertySpec::new(
            "keep-listening",
            PropKind::Bool,
            "accept a replacement client when one drops without Eos",
        )
        .with_default("false"),
        remotepassphrase::PASSPHRASE_PROP,
    ];

    fn listen(
        &mut self,
        bind: SocketAddr,
        adopt: Option<StdTcpListener>,
    ) -> TransportFuture<'_, Self::Listener> {
        Box::pin(async move {
            remotepassphrase::check_listener(bind, self.passphrase.as_ref())?;
            self.server = self
                .passphrase
                .clone()
                .map(PassphraseServer::new)
                .transpose()?;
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
            let stream = match &self.server {
                Some(server) => server.accept(listener).await?,
                None => {
                    let (stream, _peer) = listener.accept().await.map_err(io_err)?;
                    stream.set_nodelay(true).map_err(io_err)?;
                    RemoteStream::Plain(stream)
                }
            };
            let mut conn = TcpConnection {
                stream,
                reader: FramedRead::default(),
            };
            let caps = leading_caps(conn.reader.recv(&mut conn.stream).await?)?;
            Ok((conn, caps))
        })
    }

    fn recv(conn: &mut Self::Conn) -> TransportFuture<'_, Option<PipelinePacket>> {
        Box::pin(async move { conn.reader.recv(&mut conn.stream).await })
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        remotepassphrase::set_passphrase(&mut self.passphrase, name, value)
    }

    fn get_transport_prop(&self, name: &str) -> Option<PropValue> {
        remotepassphrase::get_passphrase(&self.passphrase, name)
    }
}
