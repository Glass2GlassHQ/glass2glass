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
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::time::Duration;

use std::net::{SocketAddr, TcpListener as StdTcpListener};
use std::sync::Arc;

use tokio::sync::{mpsc, Mutex};

use web_transport_quinn::quinn::Endpoint;

use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{Caps, PipelinePacket, PropError, PropKind, PropValue, PropertySpec};

use crate::abortondrop::AbortOnDrop;
use crate::datachannel::{data_channel, DataChannelEnds};
use crate::packetclient::TransportFuture;
use crate::remotecertificate::{
    accept_with_passphrase, load_certificate, CERTIFICATE_PROP, CERT_HASHES_PROP, PRIVATE_KEY_PROP,
};
use crate::remotepassphrase::{self, Passphrase};
use crate::remotesource::{PacketTransport, RemoteSource};
use crate::remotewire::leading_caps;
use crate::remotewtio::{
    self, set_congestion, Connected, QuicMode, QuicStream, SharedDataChannel, VideoSettings,
    WtStream, CONGESTION_PROP,
};
use crate::remotewtsensor::{sensor_receiver, SensorInbox, SensorReceiver};
use crate::remotewttrack::{track_source, RemoteWtTrackSrc, TrackArrival};
use crate::remotewtvideo::VideoMode;
use crate::remotewtws::{WsChannels, WsLink};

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

    pub fn open_data_channel(&mut self) -> DataChannelEnds {
        self.open_channel(None)
    }

    pub fn open_data_channel_with_greeting(&mut self, greeting: Vec<u8>) -> DataChannelEnds {
        self.open_channel(Some(greeting))
    }

    fn open_channel(&mut self, greeting: Option<Vec<u8>>) -> DataChannelEnds {
        let transport = self.transport_mut();
        assert!(
            !transport.listened,
            "the data channel opens before the source listens"
        );
        let (application, mut transport_ends) = data_channel();
        transport_ends.greeting = greeting;
        transport.data_channel = Some(Arc::new(Mutex::new(transport_ends)));
        application
    }

    pub fn open_sensor_channel(&mut self) -> SensorReceiver {
        let transport = self.transport_mut();
        assert!(
            !transport.listened,
            "the sensor channel opens before the source listens"
        );
        let (receiver, inbox) = sensor_receiver();
        transport.sensors = Some(inbox);
        receiver
    }

    pub fn open_track(&mut self) -> RemoteWtTrackSrc {
        let transport = self.transport_mut();
        assert!(
            !transport.listened,
            "the track opens before the source listens"
        );
        let (source, incoming) = track_source();
        transport.track = Some(incoming);
        source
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
    data_channel: Option<SharedDataChannel>,
    track: Option<mpsc::Sender<TrackArrival>>,
    sensors: Option<Arc<SensorInbox>>,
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
            data_channel: None,
            track: None,
            sensors: None,
            listened: false,
            passphrase: None,
        }
    }
}

#[derive(Debug)]
pub struct WtListener {
    kind: ListenerKind,
    frame_timeout_ms: u64,
    data_channel: Option<SharedDataChannel>,
    track: Option<mpsc::Sender<TrackArrival>>,
    sensors: Option<Arc<SensorInbox>>,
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
        PropertySpec::new(
            "frame-timeout",
            PropKind::Uint,
            "milliseconds a missing datagram frame is waited for before it is skipped and a keyframe requested (0 = one frame period of the caps)",
        )
        .with_default("0"),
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
            Ok(WtListener {
                kind,
                frame_timeout_ms: self.frame_timeout_ms,
                data_channel: self.data_channel.clone(),
                track: self.track.clone(),
                sensors: self.sensors.clone(),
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
            let passphrase = self.passphrase.as_ref();
            let connected = match &listener.kind {
                ListenerKind::Bound(endpoint) => {
                    accept_with_passphrase(
                        passphrase,
                        async || {
                            Ok(Connected::Quic(Box::new(
                                remotewtio::accept(endpoint).await?,
                            )))
                        },
                        remotewtio::receive_key,
                    )
                    .await?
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
                    connected
                }
            };
            let session = match connected {
                Connected::Quic(session) => *session,
                Connected::WebSocket(websocket) => {
                    let link = WsLink::new(
                        *websocket,
                        WsChannels {
                            data_channel: listener.data_channel.clone(),
                            track_incoming: listener.track.clone(),
                            sensor_inbox: listener.sensors.clone(),
                            ..WsChannels::default()
                        },
                    )
                    .await;
                    let mut conn = WtStream::WebSocket(link);
                    let caps = leading_caps(conn.recv().await?)?;
                    return Ok((conn, caps));
                }
            };
            let mut channel_tasks: Vec<AbortOnDrop> = listener
                .data_channel
                .as_ref()
                .map(|channel| remotewtio::open_data_channel(&session, channel.clone()))
                .into_iter()
                .collect();
            let (tx, rx, streams) =
                remotewtio::accept_main_stream(&session, listener.track.clone()).await?;
            channel_tasks.push(streams);
            // Receiving is mode-free: `WtStream::recv` takes packets off the
            // stream or the datagram flow, whichever the sender used.
            let settings = VideoSettings {
                mode: VideoMode::Stream,
                stall_timeout: None,
                missing_frame_timeout: (listener.frame_timeout_ms != 0)
                    .then(|| Duration::from_millis(listener.frame_timeout_ms)),
                bitrate_limits: None,
            };
            let mut conn = WtStream::Quic(Box::new(QuicStream::new(
                session,
                tx,
                rx,
                settings,
                channel_tasks,
                listener.sensors.clone(),
            )));
            let caps = leading_caps(conn.recv().await?)?;
            Ok((conn, caps))
        })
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

    fn set_timeline_offset(&self, offset_ns: i128) {
        if let Some(inbox) = &self.sensors {
            inbox.set_timeline_offset(offset_ns);
        }
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        match name {
            "congestion-control" => return Some(set_congestion(&mut self.congestion, value)),
            "mode" => return Some(remotewtio::set_mode(&mut self.mode, value)),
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
            "frame-timeout" => Some(PropValue::Uint(self.frame_timeout_ms)),
            "location" => Some(PropValue::Str(self.location.clone())),
            "fallback-location" => Some(PropValue::Str(self.fallback_location.clone())),
            "server-certificate-hashes" => Some(PropValue::Str(self.cert_hashes.clone())),
            _ => remotepassphrase::get_passphrase(&self.passphrase, name),
        }
    }
}
