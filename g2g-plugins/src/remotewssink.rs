// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Remote WebSocket transport sink (`remote-ws` feature): the WebSocket
//! send half of the distributed-graph primitive, the sibling of the TCP
//! [`RemoteSink`](crate::remotesink).
//!
//! `RemoteWsSink` accepts *any* caps and forwards the whole `PipelinePacket`
//! stream (the leading `CapsChanged`, `Segment`, every `DataFrame`, mid-stream
//! caps refinement, `Flush`, `Eos`) over a WebSocket connection, each packet
//! serialized by [`g2g_core::wire`] and sent as one binary WebSocket message.
//! WebSocket is already message-framed, so unlike the TCP sink there is no `u32`
//! length prefix: one `encode_packet` body == one `Message::Binary`. The
//! receiving half is [`RemoteWsSrc`](crate::remotewssrc).
//!
//! The point of the WebSocket variant is reach: a browser peer can speak only
//! WebSocket (not a raw TCP socket), so this is the transport that lets a
//! `g2g-web` graph ship an edge to a native subgraph over the same wire codec,
//! turning the bespoke browser->detect-server shim into an instance of the
//! media-agnostic primitive.
//!
//! `RemoteWsSink` is the WebSocket *client* (it dials the [`RemoteWsSrc`](crate::remotewssrc::RemoteWsSrc)
//! server). The WebSocket handshake is async, so unlike the TCP sink (which
//! connects synchronously in `configure_pipeline`) the connect is deferred to
//! the first `process` call, where a runtime context is guaranteed; the caps are
//! sent as the first wire message (so the server discovers the media type from
//! the stream), then each subsequent packet follows. Only CPU-memory frames
//! cross the wire; a device-resident frame yields
//! [`G2gError::UnsupportedDomain`](g2g_core::G2gError), exactly as any CPU sink
//! already requires.
//!
//! The shared client machinery (caps-dedup, the reconnect/retry `deliver` loop,
//! the `AsyncElement` glue) lives in [`RemoteClient`](crate::remoteclient); this
//! file supplies only the WebSocket transport (`WsClient`).

use alloc::boxed::Box;
use alloc::string::{String, ToString};

use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::{uri_mode, IntoClientRequest};
use tokio_tungstenite::tungstenite::stream::Mode;
use tokio_tungstenite::{client_async, WebSocketStream};

use futures_util::StreamExt;
use tokio_tungstenite::tungstenite::Message;

use g2g_core::g2g_error;
use g2g_core::log::Target;
use g2g_core::{
    G2gError, NetworkFailure, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::filesink::io_err;
use crate::packetclient::PacketClient;
use crate::packetclient::TransportFuture;
use crate::remotecertificate::{
    client_tls, dial_tls, parse_cert_hashes, prove_passphrase, send_key_message, CERTIFICATE_PROP,
    CERT_HASHES_PROP, PRIVATE_KEY_PROP,
};
use crate::remoteclient::{PacketSink, RemoteClient};
use crate::remotetcptls::{self, RemoteStream};
use crate::remotetls::HANDSHAKE_TIMEOUT;
use crate::remotewire::END_OF_STREAM_RECEIPT_TIMEOUT;
use crate::remotewsio::{bind_addr_of, send_wire, ws_err, WsAcceptor, WsCredentials};

const LOG_CATEGORY: &str = "remotews";

/// WebSocket `RemoteWsSink`: a [`g2g_core::wire`] stream carried one packet per
/// binary WebSocket message, received by [`RemoteWsSrc`](crate::remotewssrc).
pub type RemoteWsSink = RemoteClient<WsClient>;

impl RemoteWsSink {
    /// Send the packet stream to `url` (the [`RemoteWsSrc`](crate::remotewssrc)
    /// server, e.g. `ws://127.0.0.1:9601`).
    pub fn new(url: impl Into<String>) -> Self {
        RemoteClient::from_transport(WsClient::new(url))
    }
}

/// WebSocket transport for [`RemoteClient`] (and, read back, for the
/// [`RemoteWsTransform`](crate::remotewstransform) round trip).
#[derive(Debug)]
pub struct WsClient {
    /// WebSocket URL of the `RemoteWsSrc` server (e.g. `ws://127.0.0.1:9601`),
    /// or the address to bind when `listen` is set.
    url: String,
    /// Wait for a client to dial in rather than dialing out (the `listen`
    /// property): the receiving peer is then whoever connects, which is the only
    /// direction a browser can take.
    listen: bool,
    /// Opened lazily on the first send (the handshake is async).
    socket: Option<WebSocketStream<RemoteStream>>,
    credentials: WsCredentials,
    server_certificate_hashes: String,
}

impl WsClient {
    /// Dial `url` on first use.
    pub(crate) fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            listen: false,
            socket: None,
            credentials: WsCredentials::default(),
            server_certificate_hashes: String::new(),
        }
    }

    async fn dial(&self) -> Result<WebSocketStream<RemoteStream>, G2gError> {
        const WS_DEFAULT_PORT: u16 = 80;
        const WSS_DEFAULT_PORT: u16 = 443;
        let request = self.url.as_str().into_client_request().map_err(ws_err)?;
        let secure = matches!(uri_mode(request.uri()).map_err(ws_err)?, Mode::Tls);
        let host = request.uri().host().ok_or(G2gError::NotConfigured)?;
        let passphrase = self.credentials.passphrase.as_ref();
        if secure {
            let port = request.uri().port_u16().unwrap_or(WSS_DEFAULT_PORT);
            let tls = client_tls(parse_cert_hashes(&self.server_certificate_hashes)?)?;
            let stream = dial_tls(host, port, tls).await?;
            let (mut socket, _resp) = client_async(request, RemoteStream::Tls(Box::new(stream)))
                .await
                .map_err(ws_err)?;
            if let Some(passphrase) = passphrase {
                prove_passphrase(send_key_message(&mut socket, passphrase)).await?;
            }
            return Ok(socket);
        }
        let port = request.uri().port_u16().unwrap_or(WS_DEFAULT_PORT);
        let tcp = TcpStream::connect((host, port)).await.map_err(io_err)?;
        tcp.set_nodelay(true).map_err(io_err)?;
        let stream = remotetcptls::connect(tcp, passphrase).await?;
        let (socket, _resp) = client_async(request, stream).await.map_err(ws_err)?;
        Ok(socket)
    }

    /// The live socket, for the transform's reply read.
    pub(crate) fn socket_mut(&mut self) -> Option<&mut WebSocketStream<RemoteStream>> {
        self.socket.as_mut()
    }
}

impl PacketSink for WsClient {
    const NAME: &'static str = "Remote WebSocket sink";
    const DESCRIPTION: &'static str =
        "Serializes the PipelinePacket stream and sends it over a WebSocket to a remote RemoteWsSrc";
    const PROPERTIES: &'static [PropertySpec] = &[
        PropertySpec::new(
            "location",
            PropKind::Str,
            "WebSocket URL of the RemoteWsSrc server to connect to (e.g. ws://host:port)",
        )
        .with_default("ws://127.0.0.1:9601"),
        PropertySpec::new(
            "reconnect-attempts",
            PropKind::Uint,
            "retry a failed connect / send up to N times (0 = off)",
        )
        .with_default("0"),
        PropertySpec::new(
            "listen",
            PropKind::Bool,
            "serve the stream to a client that dials in, instead of dialing out",
        )
        .with_default("false"),
        crate::remotepassphrase::PASSPHRASE_PROP,
        CERT_HASHES_PROP,
        CERTIFICATE_PROP,
        PRIVATE_KEY_PROP,
    ];
}

async fn closed_by_receiver(sock: &mut WebSocketStream<RemoteStream>) -> bool {
    // receivers send a close frame once they read `Eos`, a refusing listener drops the connection without one
    while let Some(message) = sock.next().await {
        match message {
            Ok(Message::Close(_)) => return true,
            Ok(_) => continue,
            Err(_) => return false,
        }
    }
    false
}

impl PacketClient for WsClient {
    fn is_connected(&self) -> bool {
        self.socket.is_some()
    }

    fn connect(&mut self) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            if self.listen {
                let bind = bind_addr_of(&self.url)?;
                let acceptor = WsAcceptor::new(bind, &self.credentials)?;
                let listener = tokio::net::TcpListener::bind(bind).await.map_err(io_err)?;
                self.socket = Some(acceptor.accept(&listener).await?);
                return Ok(());
            }
            // a server that accepts the connection and never answers stalls the dial
            let dialed = tokio::time::timeout(HANDSHAKE_TIMEOUT, self.dial()).await;
            let Ok(socket) = dialed else {
                g2g_error!(
                    Target::category(LOG_CATEGORY),
                    "{} did not finish the WebSocket handshake within {HANDSHAKE_TIMEOUT:?}",
                    self.url
                );
                return Err(G2gError::Network(NetworkFailure::Connect));
            };
            self.socket = Some(socket?);
            Ok(())
        })
    }

    fn send<'a>(&'a mut self, packet: &'a PipelinePacket) -> TransportFuture<'a, ()> {
        Box::pin(async move {
            let sock = self.socket.as_mut().ok_or(G2gError::NotConfigured)?;
            send_wire(sock, packet).await
        })
    }

    fn reset(&mut self) {
        self.socket = None;
    }

    fn close(&mut self) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            let Some(sock) = self.socket.as_mut() else {
                return Ok(());
            };
            let _ = sock.close(None).await;
            match tokio::time::timeout(END_OF_STREAM_RECEIPT_TIMEOUT, closed_by_receiver(sock))
                .await
            {
                Ok(true) => Ok(()),
                Ok(false) => {
                    g2g_error!(
                        Target::category(LOG_CATEGORY),
                        "the receiver dropped the connection without a close frame, so it did not take the end of the stream"
                    );
                    Err(G2gError::Network(NetworkFailure::Stream))
                }
                Err(_) => {
                    g2g_error!(
                        Target::category(LOG_CATEGORY),
                        "the receiver sent no close frame within {END_OF_STREAM_RECEIPT_TIMEOUT:?} of the end of the stream"
                    );
                    Err(G2gError::Network(NetworkFailure::Stream))
                }
            }
        })
    }

    fn configure_connect(&mut self, _eager: bool) -> Result<(), G2gError> {
        // The WebSocket handshake is async and needs a runtime, so the connect is
        // always deferred to the first send (unlike the TCP sink's eager connect).
        Ok(())
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        match name {
            "location" => Some(match value.as_str() {
                Some(s) => {
                    self.url = s.to_string();
                    Ok(())
                }
                None => Err(PropError::Type),
            }),
            "listen" => Some(match value.as_bool() {
                Some(b) => {
                    self.listen = b;
                    Ok(())
                }
                None => Err(PropError::Type),
            }),
            "server-certificate-hashes" => Some(match value.as_str() {
                Some(hashes) => {
                    self.server_certificate_hashes = hashes.to_string();
                    Ok(())
                }
                None => Err(PropError::Type),
            }),
            _ => self.credentials.set(name, value),
        }
    }

    fn get_transport_prop(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.url.clone())),
            "listen" => Some(PropValue::Bool(self.listen)),
            "server-certificate-hashes" => {
                Some(PropValue::Str(self.server_certificate_hashes.clone()))
            }
            _ => self.credentials.get(name),
        }
    }
}
