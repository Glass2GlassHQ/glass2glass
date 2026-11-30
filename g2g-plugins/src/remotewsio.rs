// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Native WebSocket <-> wire-codec I/O shared by the `remote-ws` elements
//! (`RemoteWsSink`, `RemoteWsSrc`, `RemoteWsTransform`): send one
//! [`PipelinePacket`] as a single binary WebSocket message, and read the next
//! packet back, skipping WebSocket control / text frames. WebSocket is already
//! message-framed, so one [`encode_packet`] body is one `Message::Binary` (no
//! `u32` length prefix, unlike the TCP pair). Generic over the underlying stream
//! so the client (`MaybeTlsStream<TcpStream>`) and server (`TcpStream`) sides
//! share the exact same framing.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::net::SocketAddr;

use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio_rustls::rustls::ServerConfig;
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use tokio_tungstenite::{accept_async, WebSocketStream};

use g2g_core::g2g_warn;
use g2g_core::log::Target;
use g2g_core::wire::{decode_packet, encode_packet};
use g2g_core::{G2gError, HardwareError, NetworkFailure, PipelinePacket, PropError, PropValue};

use crate::filesink::io_err;
use crate::remotecertificate::{
    accept_tls, accept_with_passphrase, load_certificate, receive_key_message, server_tls,
};
use crate::remotepassphrase::{self, Passphrase};
use crate::remotetcptls::{self, PassphraseServer, RemoteStream};
use crate::remotetls::{check_listener, HANDSHAKE_TIMEOUT, LOG_CATEGORY};
use crate::remotewire::map_wire;

/// Any WebSocket / transport failure ends the session.
pub(crate) fn ws_err(_: WsError) -> G2gError {
    G2gError::Network(NetworkFailure::Stream)
}

/// The address inside a `ws://host:port` URL, for the sink that listens instead
/// of dialing. Anything that is not an address (a hostname, a path) is a
/// property the element cannot bind.
pub(crate) fn bind_addr_of(url: &str) -> Result<core::net::SocketAddr, G2gError> {
    let authority = url
        .strip_prefix("ws://")
        .or_else(|| url.strip_prefix("wss://"))
        .unwrap_or(url);
    let authority = authority.split('/').next().unwrap_or(authority);
    authority
        .parse()
        .map_err(|_| G2gError::Hardware(HardwareError::Other))
}

/// Serialize `packet` with the wire codec and send it as one binary message.
pub(crate) async fn send_wire<S>(
    ws: &mut WebSocketStream<S>,
    packet: &PipelinePacket,
) -> Result<(), G2gError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let body: Vec<u8> = encode_packet(packet).map_err(map_wire)?;
    ws.send(Message::Binary(body)).await.map_err(ws_err)
}

/// Read the next wire packet, skipping WebSocket control / text frames (this
/// protocol only ever sends binary). `Ok(None)` on a clean WebSocket close (the
/// stream's natural end).
pub(crate) async fn recv_wire<S>(
    ws: &mut WebSocketStream<S>,
) -> Result<Option<PipelinePacket>, G2gError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    loop {
        match ws.next().await {
            Some(Ok(Message::Binary(bytes))) => {
                return Ok(Some(decode_packet(&bytes).map_err(map_wire)?));
            }
            // A clean close ends the stream; any non-binary frame (ping / pong /
            // text) is skipped (this protocol never sends them).
            Some(Ok(Message::Close(_))) | None => return Ok(None),
            Some(Ok(_)) => continue,
            Some(Err(e)) => return Err(ws_err(e)),
        }
    }
}

// the passphrase both roles prove, and the certificate and key files a listener serves wss from
#[derive(Debug, Default, Clone)]
pub struct WsCredentials {
    pub passphrase: Option<Passphrase>,
    pub certificate: String,
    pub private_key: String,
}

impl WsCredentials {
    pub(crate) fn set(&mut self, name: &str, value: &PropValue) -> Option<Result<(), PropError>> {
        let path = match name {
            "certificate" => &mut self.certificate,
            "private-key" => &mut self.private_key,
            _ => return remotepassphrase::set_passphrase(&mut self.passphrase, name, value),
        };
        Some(match value.as_str() {
            Some(text) => {
                *path = text.into();
                Ok(())
            }
            None => Err(PropError::Type),
        })
    }

    pub(crate) fn get(&self, name: &str) -> Option<PropValue> {
        match name {
            "certificate" => Some(PropValue::Str(self.certificate.clone())),
            "private-key" => Some(PropValue::Str(self.private_key.clone())),
            _ => remotepassphrase::get_passphrase(&self.passphrase, name),
        }
    }
}

#[derive(Debug)]
pub(crate) enum WsAcceptor {
    Tcp(Option<PassphraseServer>),
    Certificate {
        tls: Arc<ServerConfig>,
        passphrase: Option<Passphrase>,
    },
}

impl WsAcceptor {
    pub(crate) fn new(bind: SocketAddr, credentials: &WsCredentials) -> Result<Self, G2gError> {
        let passphrase = credentials.passphrase.as_ref();
        if credentials.certificate.is_empty() && credentials.private_key.is_empty() {
            return remotetcptls::listening_server(bind, passphrase).map(WsAcceptor::Tcp);
        }
        check_listener(bind, passphrase)?;
        let (chain, key) = load_certificate(&credentials.certificate, &credentials.private_key)?;
        Ok(WsAcceptor::Certificate {
            tls: server_tls(chain, key)?,
            passphrase: credentials.passphrase.clone(),
        })
    }

    pub(crate) async fn accept(
        &self,
        listener: &TcpListener,
    ) -> Result<WebSocketStream<RemoteStream>, G2gError> {
        match self {
            WsAcceptor::Tcp(server) => {
                let stream = remotetcptls::accept(listener, server.as_ref()).await?;
                accept_async(stream).await.map_err(ws_err)
            }
            WsAcceptor::Certificate { tls, passphrase } => {
                accept_with_passphrase(
                    passphrase.as_ref(),
                    async || accept_wss(listener, tls).await,
                    receive_key_message::<RemoteStream>,
                )
                .await
            }
        }
    }
}

async fn accept_wss(
    listener: &TcpListener,
    tls: &Arc<ServerConfig>,
) -> Result<WebSocketStream<RemoteStream>, G2gError> {
    loop {
        let (tcp, peer) = listener.accept().await.map_err(io_err)?;
        let handshake = async {
            let stream = accept_tls(tcp, tls).await?;
            accept_async(RemoteStream::Tls(Box::new(stream)))
                .await
                .map_err(ws_err)
        };
        match tokio::time::timeout(HANDSHAKE_TIMEOUT, handshake).await {
            Ok(Ok(websocket)) => return Ok(websocket),
            _ => g2g_warn!(
                Target::category(LOG_CATEGORY),
                "dropped {peer}, which did not finish the TLS and WebSocket handshake"
            ),
        }
    }
}
