// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Remote WebTransport source (`webtransport` feature): the WebTransport
//! receive half of the distributed-graph primitive, the inverse of
//! [`RemoteWtSink`](crate::remotewtsink) and the sibling of the TCP
//! [`RemoteSrc`](crate::remotesrc) / WebSocket [`RemoteWsSrc`](crate::remotewssrc).
//!
//! `RemoteWtSrc` is the server by default (`mode=caller` makes it dial a
//! listening sink at `location` instead): it binds a QUIC endpoint, accepts
//! one session (answering its HTTP/3 CONNECT with 200 whatever path it asks for,
//! since the element is media-agnostic), takes the client's main bidirectional
//! stream, and reconstructs the `PipelinePacket` stream the sender serialized
//! ([`g2g_core::wire`], `u32` length-framed as on TCP). The stream's first packet
//! is the sender's negotiated `CapsChanged`, so the source *discovers* the media
//! type from the wire in `intercept_caps` (the async caps-discovery pattern
//! `RtspSrc` / `RemoteSrc` use), then re-emits the leading `CapsChanged` and every
//! subsequent packet in `run`, ending on the sender's `Eos` (or the stream's end).
//!
//! QUIC is always TLS, so unlike the TCP and WebSocket servers this one cannot
//! start without a certificate: `certificate` / `private-key` are PEM file paths.
//! A browser peer that trusts a self-signed certificate by digest
//! (`serverCertificateHashes`) requires the certificate be ECDSA P-256 and valid
//! for at most 14 days, a peer-side constraint this element does not police.
//!
//! There is no receive-side carrier switch: whichever `video-mode` the
//! [`RemoteWtSink`](crate::remotewtsink) runs, this source takes its packets and
//! restores send order, so the two sides cannot be configured out of step. A
//! datagram frame still missing after `frame-timeout` is skipped, with the
//! frames after it up to the next keyframe, and the sender is asked for a
//! keyframe. A keyframe request from downstream, a decoder that lost its
//! reference, goes to the sender the same way.
//!
//! The shared server machinery lives in [`RemoteSource`](crate::remotesource);
//! this file supplies only the WebTransport transport (`WtTransport`).

use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::time::Duration;

use std::net::{SocketAddr, TcpListener as StdTcpListener};

use web_transport_quinn::quinn::Endpoint;

use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{Caps, G2gError, PipelinePacket, PropError, PropKind, PropValue, PropertySpec};

use crate::datachannel::DataChannelEnds;
use crate::packetclient::TransportFuture;
use crate::remotecertificate::{
    load_certificate, CERTIFICATE_PROP, CERT_HASHES_PROP, PRIVATE_KEY_PROP,
};
use crate::remotepassphrase::{self, Passphrase};
use crate::remotesource::{first_to_open, PacketTransport, RemoteSource};
use crate::remotewire::leading_caps;
use crate::remotewtcamera::{camera_source, RemoteWtCameraSrc};
use crate::remotewtcommand::OperatorCommandSender;
use crate::remotewtconnection::{
    ConnectionEnd, JoinedConnection, OwnedConnection, CONNECTION_NAME, CONNECTION_NAME_PROP,
    MAIN_CAMERA,
};
use crate::remotewtio::{
    self, set_congestion, Connected, ConnectionChannels, QuicMode, VideoSettings, WtLink, WtStream,
    CONGESTION_PROP,
};
use crate::remotewtsensor::SensorReceiver;
use crate::remotewttrack::{track_source, RemoteWtTrackSrc};
use crate::remotewtvideo::VideoMode;

/// WebTransport `RemoteWtSrc`: a length-framed [`g2g_core::wire`] stream over one
/// bidirectional WebTransport stream, from a [`RemoteWtSink`](crate::remotewtsink)
/// or any peer speaking the same codec (a browser `WebTransport` client included).
pub type RemoteWtSrc = RemoteSource<WtTransport>;

impl RemoteWtSrc {
    /// The TLS certificate chain and private key (PEM file paths) the QUIC server
    /// presents. Required: there is no plaintext WebTransport. The same knobs as
    /// the `certificate` / `private-key` properties, set through the same path so
    /// a builder and a launch line cannot drift.
    pub fn with_caller(mut self, location: impl Into<String>, hashes: impl Into<String>) -> Self {
        SourceLoop::set_property(&mut self, "mode", PropValue::Str("caller".into()))
            .expect("mode is a string");
        SourceLoop::set_property(&mut self, "location", PropValue::Str(location.into()))
            .expect("location is a string");
        SourceLoop::set_property(
            &mut self,
            "server-certificate-hashes",
            PropValue::Str(hashes.into()),
        )
        .expect("server-certificate-hashes is a string");
        self
    }

    pub fn with_fallback_location(mut self, location: impl Into<String>) -> Self {
        SourceLoop::set_property(
            &mut self,
            "fallback-location",
            PropValue::Str(location.into()),
        )
        .expect("fallback-location is a string");
        self
    }

    fn connection_before_listening(&mut self) -> &OwnedConnection {
        let transport = self.transport_mut();
        assert!(
            !transport.listened,
            "channels and tracks open before the source listens"
        );
        &transport.connection
    }

    pub fn open_data_channel(&mut self) -> DataChannelEnds {
        self.open_channel(None)
    }

    pub fn open_data_channel_with_greeting(&mut self, greeting: Vec<u8>) -> DataChannelEnds {
        self.open_channel(Some(greeting))
    }

    fn open_channel(&mut self, greeting: Option<Vec<u8>>) -> DataChannelEnds {
        self.connection_before_listening()
            .lock()
            .open_data_channel(greeting)
    }

    pub fn open_sensor_channel(&mut self) -> SensorReceiver {
        self.connection_before_listening().lock().sensor_receiver()
    }

    pub fn open_operator_command_channel(&mut self) -> OperatorCommandSender {
        self.connection_before_listening().lock().command_sender()
    }

    pub fn open_track(&mut self) -> RemoteWtTrackSrc {
        let connection = self.connection_before_listening();
        let track = connection.lock().claim_incoming_track();
        let track = track.expect("a connection carries one track");
        track_source(JoinedConnection::to(connection, Some(track)))
    }

    pub fn open_camera(&mut self, camera: u8) -> RemoteWtCameraSrc {
        camera_source(self.connection_before_listening(), camera)
    }

    pub fn with_certificate(mut self, cert: impl Into<String>, key: impl Into<String>) -> Self {
        SourceLoop::set_property(&mut self, "certificate", PropValue::Str(cert.into()))
            .expect("certificate is a string");
        SourceLoop::set_property(&mut self, "private-key", PropValue::Str(key.into()))
            .expect("private-key is a string");
        self
    }
}

/// WebTransport transport for [`RemoteSource`].
#[derive(Debug)]
pub struct WtTransport {
    mode: QuicMode,
    location: String,
    fallback_location: String,
    cert_hashes: String,
    cert: String,
    key: String,
    /// The `congestion-control` nick applied to accepted connections.
    congestion: String,
    frame_timeout_ms: u64,
    connection: OwnedConnection,
    listened: bool,
    passphrase: Option<Passphrase>,
}

impl Default for WtTransport {
    fn default() -> Self {
        Self {
            mode: QuicMode::Listener,
            location: String::new(),
            fallback_location: String::new(),
            cert_hashes: String::new(),
            cert: String::new(),
            key: String::new(),
            congestion: "default".to_string(),
            frame_timeout_ms: 0,
            connection: OwnedConnection::new(ConnectionEnd::VideoReceiver),
            listened: false,
            passphrase: None,
        }
    }
}

#[derive(Debug)]
pub struct WtListener {
    kind: ListenerKind,
    frame_timeout_ms: u64,
    cameras: BTreeSet<u8>,
    channels: ConnectionChannels,
}

#[derive(Debug)]
enum ListenerKind {
    Bound(Endpoint),
    Caller {
        location: String,
        fallback_location: String,
        cert_hashes: String,
        congestion: String,
    },
}

pub(crate) const MISSING_FRAME_TIMEOUT_PROP: PropertySpec = PropertySpec::new(
    "frame-timeout",
    PropKind::Uint,
    "milliseconds a missing datagram frame is waited for before it is skipped and a keyframe requested (0 = one frame period of the caps)",
)
.with_default("0");

pub(crate) fn missing_frame_settings(timeout: Duration) -> VideoSettings {
    VideoSettings {
        // receiving works for every mode, the sender's applies
        mode: VideoMode::Stream,
        stall_timeout: None,
        missing_frame_timeout: (!timeout.is_zero()).then_some(timeout),
        bitrate_limits: None,
    }
}

impl WtTransport {
    async fn main_camera(
        &self,
        connected: Connected,
        listener: &WtListener,
    ) -> Result<(WtStream, Caps), G2gError> {
        // a client that failed or was replaced here leaves its link behind
        self.connection.lock().abandon_link();
        // a command from before this connection can be seconds old
        if let Some(commands) = &listener.channels.command_outbox {
            commands.discard_unsent();
        }
        let link = WtLink::new(
            connected,
            ConnectionEnd::VideoReceiver,
            &listener.cameras,
            listener.channels.clone(),
        )
        .await;
        self.connection.lock().set_link(link.clone());
        let settings = missing_frame_settings(Duration::from_millis(listener.frame_timeout_ms));
        let mut conn = link.accept_camera(MAIN_CAMERA, settings).await?;
        let caps = leading_caps(conn.recv().await?)?;
        Ok((conn, caps))
    }
}

impl PacketTransport for WtTransport {
    type Conn = WtStream;
    type Listener = WtListener;
    const NAME: &'static str = "Remote WebTransport source";
    const DESCRIPTION: &'static str =
        "Receives a serialized PipelinePacket stream over WebTransport from a remote RemoteWtSink";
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
            "local UDP port to listen on for WebTransport (QUIC) clients",
        )
        .with_range("0", "65535"),
        PropertySpec::new(
            "keep-listening",
            PropKind::Bool,
            "accept a replacement client when one drops without Eos",
        )
        .with_default("false"),
        CERTIFICATE_PROP,
        PRIVATE_KEY_PROP,
        CONGESTION_PROP,
        PropertySpec::new(
            "mode",
            PropKind::Str,
            "listener binds address:port and waits for one sender, caller dials location",
        )
        .with_default("listener")
        .with_enum_values("caller | listener"),
        PropertySpec::new(
            "location",
            PropKind::Str,
            "in caller mode, the sender's URL: https:// for WebTransport, quic:// for raw QUIC, or wss:// for WebSocket over TLS",
        ),
        PropertySpec::new(
            "fallback-location",
            PropKind::Str,
            "in caller mode, a wss:// URL dialed when location has not connected after one second, for networks that block UDP",
        ),
        CERT_HASHES_PROP,
        MISSING_FRAME_TIMEOUT_PROP,
        CONNECTION_NAME_PROP,
        remotepassphrase::PASSPHRASE_PROP,
    ];

    fn listen(
        &mut self,
        bind: SocketAddr,
        // A QUIC endpoint binds its own UDP socket, so there is no pre-bound TCP
        // listener to adopt (`from_listener` is constrained to the TCP carriers);
        // `RemoteSource::listen` reports the ephemeral port instead.
        _adopt: Option<StdTcpListener>,
    ) -> TransportFuture<'_, Self::Listener> {
        Box::pin(async move {
            self.listened = true;
            let kind = match self.mode {
                QuicMode::Caller => ListenerKind::Caller {
                    location: self.location.clone(),
                    fallback_location: self.fallback_location.clone(),
                    cert_hashes: self.cert_hashes.clone(),
                    congestion: self.congestion.clone(),
                },
                QuicMode::Listener => {
                    crate::remotetls::check_listener(bind, self.passphrase.as_ref())?;
                    let (chain, key) = load_certificate(&self.cert, &self.key)?;
                    ListenerKind::Bound(remotewtio::listen(bind, chain, key, &self.congestion)?)
                }
            };
            let mut connection = self.connection.lock();
            Ok(WtListener {
                kind,
                frame_timeout_ms: self.frame_timeout_ms,
                cameras: connection.cameras(),
                channels: connection.channels_to_carry(),
            })
        })
    }

    fn listen_addr(listener: &Self::Listener) -> Option<SocketAddr> {
        match &listener.kind {
            ListenerKind::Bound(endpoint) => endpoint.local_addr().ok(),
            ListenerKind::Caller { .. } => None,
        }
    }

    fn accept<'a>(
        &'a self,
        listener: &'a mut Self::Listener,
    ) -> TransportFuture<'a, (Self::Conn, Caps)> {
        Box::pin(async move {
            self.connection.lock().abandon_link();
            let passphrase = self.passphrase.as_ref();
            match &listener.kind {
                ListenerKind::Bound(endpoint) => {
                    let accept = async || {
                        let (incoming, peer) = remotewtio::accept_quic(endpoint).await?;
                        Ok((remotewtio::accept(incoming).await?, peer))
                    };
                    let open = async |session| {
                        let mut connected = Connected::Quic(Box::new(session));
                        remotewtio::receive_key(&mut connected, passphrase).await?;
                        self.main_camera(connected, listener).await
                    };
                    // the cameras and channels of this source are on one connection at a time
                    first_to_open(1, accept, open).await
                }
                ListenerKind::Caller {
                    location,
                    fallback_location,
                    cert_hashes,
                    congestion,
                } => {
                    let mut connected = remotewtio::dial_with_fallback(
                        location,
                        fallback_location,
                        cert_hashes,
                        congestion,
                    )
                    .await?;
                    remotewtio::prove_passphrase(&mut connected, passphrase).await?;
                    self.main_camera(connected, listener).await
                }
            }
        })
    }

    fn dials(&self) -> bool {
        self.mode == QuicMode::Caller
    }

    fn recv(conn: &mut Self::Conn) -> TransportFuture<'_, Option<PipelinePacket>> {
        Box::pin(async move {
            conn.probe_round_trip().await?;
            conn.recv().await
        })
    }

    fn request_keyframe(conn: &mut Self::Conn) -> TransportFuture<'_, ()> {
        Box::pin(async move { conn.request_keyframe().await })
    }

    fn stop_receiving(conn: &mut Self::Conn) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            conn.stop_receiving().await;
            Ok(())
        })
    }

    fn latency(conn: &Self::Conn) -> LatencyReport {
        conn.latency()
    }

    fn timeline_offset_ns(&self, first_frame_offset_ns: i128) -> i128 {
        self.connection
            .lock()
            .timeline_offset_ns(first_frame_offset_ns)
    }

    fn stream_ended(&self) {
        self.connection.lock().end_camera(MAIN_CAMERA);
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        match name {
            "congestion-control" => return Some(set_congestion(&mut self.congestion, value)),
            "mode" => return Some(remotewtio::set_mode(&mut self.mode, value)),
            CONNECTION_NAME => return Some(self.connection.set_name(value)),
            "frame-timeout" => {
                return Some(match value.as_uint() {
                    Some(milliseconds) => {
                        self.frame_timeout_ms = milliseconds;
                        Ok(())
                    }
                    None => Err(PropError::Type),
                })
            }
            "passphrase" => {
                return remotepassphrase::set_passphrase(&mut self.passphrase, name, value)
            }
            _ => {}
        }
        let target = match name {
            "certificate" => &mut self.cert,
            "private-key" => &mut self.key,
            "location" => &mut self.location,
            "fallback-location" => &mut self.fallback_location,
            "server-certificate-hashes" => &mut self.cert_hashes,
            _ => return None,
        };
        Some(match value.as_str() {
            Some(s) => {
                *target = s.to_string();
                Ok(())
            }
            None => Err(PropError::Type),
        })
    }

    fn get_transport_prop(&self, name: &str) -> Option<PropValue> {
        match name {
            "certificate" => Some(PropValue::Str(self.cert.clone())),
            "private-key" => Some(PropValue::Str(self.key.clone())),
            "congestion-control" => Some(PropValue::Str(self.congestion.clone())),
            "mode" => Some(PropValue::Str(self.mode.name().to_string())),
            CONNECTION_NAME => Some(self.connection.name()),
            "frame-timeout" => Some(PropValue::Uint(self.frame_timeout_ms)),
            "location" => Some(PropValue::Str(self.location.clone())),
            "fallback-location" => Some(PropValue::Str(self.fallback_location.clone())),
            "server-certificate-hashes" => Some(PropValue::Str(self.cert_hashes.clone())),
            _ => remotepassphrase::get_passphrase(&self.passphrase, name),
        }
    }
}
