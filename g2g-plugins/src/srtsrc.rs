// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! SRT ingress source (SrtSrc, `srt` feature). Binds a UDP port, accepts an SRT
//! caller's HSv5 handshake or calls a listener, then receives the data packets,
//! reorders them, NAKs gaps for retransmission, and emits the reassembled
//! MPEG-TS byte stream downstream as `Caps::ByteStream{MpegTs}` (for `tsdemux`).
//! The sans-IO [`srt`] module does the protocol work; this element is
//! the tokio UDP I/O around it, the receive-side inverse of [`SrtSink`](crate::srtsink).
//!
//! Scope: one peer at a time, the listener and caller roles, NAK-based ARQ, and TSBPD delivery
//! timing (the advertised latency holds packets back into a steady output).
//! Congestion control is a follow-up.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};

use std::net::{SocketAddr, UdpSocket as StdUdpSocket};

use g2g_core::frame::Frame;
use g2g_core::log::Target;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, FrameTiming, G2gError,
    NetworkFailure, OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::bytestream::mpegts_caps;
use crate::filesink::io_err;
use crate::srt::{self, Control, SrtHandshake, SrtReceiver};
use crate::srtcrypto::{AesKeySize, SrtCrypto, KM_KK_EVEN};
use crate::srtsink::{
    accept_call, complete_handshake, unpredictable_cookie, unpredictable_socket_id,
    RECONNECT_INTERVAL_NS,
};
use crate::srturi::{bind_toward, parse_srt_uri, SrtMode, SrtPeer};

/// Default advertised target latency (ms).
const DEFAULT_LATENCY_MS: u16 = 120;
/// UDP receive buffer.
const RECV_BUF: usize = 2048;
/// The SRT full ACK period (the 10 ms SYN interval).
const ACK_INTERVAL_NS: u64 = 10_000_000;
/// Receive timeout (ms) so the TSBPD buffer still flushes due packets when no new
/// datagram arrives; bounds the extra delivery jitter a silent gap can add.
const TSBPD_WAKE_MS: u64 = 5;
const LOG_CATEGORY: &str = "srtsrc";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallerEnd {
    Shutdown,
    // the peer restarted and connected again from the same address
    Replaced,
    PeerIdle,
    FrameLimit,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::srtsrc::SrtSrc;
///
/// let source = SrtSrc::new("0.0.0.0:9000".parse().unwrap())
///     .with_passphrase("hunter2hunter2")
///     .with_frame_limit(100);
/// ```
#[derive(Debug)]
pub struct SrtSrc {
    bind: SocketAddr,
    latency_ms: u16,
    // `None` before the first connection
    negotiated_latency_ms: Option<u16>,
    frame_limit: u64,
    passphrase: Option<String>,
    keep_listening: bool,
    loss_max_ttl: u32,
    mode: SrtMode,
    // the listener a caller calls
    remote: Option<SrtPeer>,
    stream_id: Option<String>,
    // None keeps libsrt's default, AES-128 for a key this side makes, any length from a caller
    key_size: Option<AesKeySize>,
    auto_reconnect: bool,
    std_socket: Option<StdUdpSocket>,
    configured: bool,
}

impl SrtSrc {
    /// Listen for an SRT caller on `bind` (e.g. `0.0.0.0:9000`).
    pub fn new(bind: SocketAddr) -> Self {
        Self {
            bind,
            latency_ms: DEFAULT_LATENCY_MS,
            negotiated_latency_ms: None,
            frame_limit: u64::MAX,
            passphrase: None,
            keep_listening: false,
            loss_max_ttl: 0,
            mode: SrtMode::Listener,
            remote: None,
            stream_id: None,
            key_size: None,
            auto_reconnect: true,
            std_socket: None,
            configured: false,
        }
    }

    /// Use an already-bound socket (so a test can pick an ephemeral port).
    pub fn from_socket(socket: StdUdpSocket) -> Result<Self, G2gError> {
        let bind = socket.local_addr().map_err(io_err)?;
        socket.set_nonblocking(true).map_err(io_err)?;
        Ok(Self {
            std_socket: Some(socket),
            configured: true,
            ..Self::new(bind)
        })
    }

    /// Stop after `n` payloads and emit EOS (the bounded / test path). 0 emits
    /// EOS without receiving.
    pub fn with_frame_limit(mut self, n: u64) -> Self {
        self.frame_limit = n;
        self
    }

    /// Decrypt an encrypted stream using a key derived from `passphrase`. The
    /// caller's wrapped stream key arrives in the handshake KM extension; the
    /// passphrase must match the caller's or the connection fails.
    pub fn with_passphrase(mut self, passphrase: impl Into<String>) -> Self {
        self.passphrase = Some(passphrase.into());
        self
    }

    /// The bound port, once a socket exists.
    pub fn local_port(&self) -> Option<u16> {
        self.std_socket
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.port())
    }
}

struct SrtConnection {
    handshake: SrtHandshake,
    peer: SocketAddr,
    crypto: Option<SrtCrypto>,
}

impl SrtConnection {
    fn established(handshake: SrtHandshake, peer: SocketAddr) -> Result<Self, G2gError> {
        Ok(Self {
            crypto: handshake.stream_key()?,
            handshake,
            peer,
        })
    }
}

fn ts_frame(bytes: alloc::vec::Vec<u8>, sequence: u64) -> Frame {
    Frame::from_system_bytes(
        bytes,
        FrameTiming {
            arrival_ns: g2g_core::metrics::monotonic_ns(),
            ..FrameTiming::default()
        },
        sequence,
    )
}

impl SourceLoop for SrtSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn latency(&self) -> LatencyReport {
        let latency_ms = self.negotiated_latency_ms.unwrap_or(self.latency_ms);
        LatencyReport::live(u64::from(latency_ms) * 1_000_000, None)
    }

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(mpegts_caps()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(mpegts_caps()))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // a caller or rendezvous binds once its peer resolves
        if self.std_socket.is_none() && self.mode == SrtMode::Listener {
            let socket = StdUdpSocket::bind(self.bind).map_err(io_err)?;
            socket.set_nonblocking(true).map_err(io_err)?;
            self.std_socket = Some(socket);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SRT source",
            "Source/Network",
            "Receives an MPEG-TS byte stream over SRT (listener or caller), NAK-recovering loss",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new(
                "address",
                PropKind::Str,
                "local bind address (IP to listen on)",
            )
            .with_default("0.0.0.0"),
            PropertySpec::new("port", PropKind::Uint, "local SRT port to listen on")
                .with_range("0", "65535"),
            PropertySpec::new(
                "latency",
                PropKind::Uint,
                "SRT receiver latency, milliseconds",
            ),
            PropertySpec::new(
                "passphrase",
                PropKind::Str,
                "AES passphrase (empty = unencrypted)",
            ),
            crate::numbuffers::num_buffers_property("payloads to emit then EOS (-1 = until error/shutdown)"),
            PropertySpec::new(
                "keep-listening",
                PropKind::Bool,
                "wait for a new caller when the current one disconnects or goes idle",
            )
            .with_default("false"),
            PropertySpec::new(
                "lossmaxttl",
                PropKind::Uint,
                "most packets a gap waits for a reordered packet before its NAK (0 = NAK at once)",
            )
            .with_default("0")
            .with_range("0", "4294967295"),
            PropertySpec::new(
                "uri",
                PropKind::Str,
                "srt://host:port calls, srt://:port listens, with mode, localaddress, localport, latency, passphrase, pbkeylen, streamid and lossmaxttl query options",
            ),
            PropertySpec::new("mode", PropKind::Str, "SRT connection mode")
                .with_default("listener")
                .with_enum_values(SrtMode::NAMES),
            PropertySpec::new(
                "streamid",
                PropKind::Str,
                "stream id a caller sends, or the only one a listener accepts (empty = none)",
            ),
            PropertySpec::new(
                "pbkeylen",
                PropKind::Uint,
                "AES key length in bytes a caller makes, or the only one a listener accepts (0 = AES-128 / any)",
            )
            .with_default("0"),
            PropertySpec::new(
                "auto-reconnect",
                PropKind::Bool,
                "call the listener again when a call fails or the connection ends",
            )
            .with_default("true"),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(r) = crate::netprop::set_addr_prop(&mut self.bind, "address", name, &value) {
            return r;
        }
        match name {
            "latency" => {
                let ms = value.as_uint().ok_or(PropError::Type)?;
                self.latency_ms = ms.min(u16::MAX as u64) as u16;
                Ok(())
            }
            "passphrase" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.passphrase = (!s.is_empty()).then(|| s.to_string());
                Ok(())
            }
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.frame_limit, &value),
            "keep-listening" => {
                self.keep_listening = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "lossmaxttl" => {
                let packets = value.as_uint().ok_or(PropError::Type)?;
                self.loss_max_ttl = u32::try_from(packets).map_err(|_| PropError::Value)?;
                Ok(())
            }
            "uri" => self.set_uri(value.as_str().ok_or(PropError::Type)?),
            "mode" => {
                let name = value.as_str().ok_or(PropError::Type)?;
                self.mode = SrtMode::from_name(name).ok_or(PropError::Value)?;
                Ok(())
            }
            "streamid" => {
                let id = value.as_str().ok_or(PropError::Type)?;
                if id.len() > srt::MAX_STREAM_ID_BYTES {
                    return Err(PropError::Value);
                }
                self.stream_id = (!id.is_empty()).then(|| id.to_string());
                Ok(())
            }
            "pbkeylen" => {
                self.key_size = match value.as_uint().ok_or(PropError::Type)? {
                    0 => None,
                    bytes => Some(AesKeySize::from_bytes(bytes).ok_or(PropError::Value)?),
                };
                Ok(())
            }
            "auto-reconnect" => {
                self.auto_reconnect = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(v) = crate::netprop::get_addr_prop(&self.bind, "address", name) {
            return Some(v);
        }
        match name {
            "latency" => Some(PropValue::Uint(self.latency_ms as u64)),
            "passphrase" => Some(PropValue::Str(self.passphrase.clone().unwrap_or_default())),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.frame_limit)),
            "keep-listening" => Some(PropValue::Bool(self.keep_listening)),
            "lossmaxttl" => Some(PropValue::Uint(self.loss_max_ttl.into())),
            "uri" => Some(PropValue::Str(self.uri())),
            "mode" => Some(PropValue::Str(self.mode.name().to_string())),
            "streamid" => Some(PropValue::Str(self.stream_id.clone().unwrap_or_default())),
            "pbkeylen" => Some(PropValue::Uint(
                self.key_size.map_or(0, |size| size.bytes() as u64),
            )),
            "auto-reconnect" => Some(PropValue::Bool(self.auto_reconnect)),
            _ => None,
        }
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            if crate::numbuffers::finished_at_zero_limit(self.frame_limit, out).await? {
                return Ok(0);
            }
            // only a uri names the listener to call
            if self.mode != SrtMode::Listener && self.remote.is_none() {
                return Err(G2gError::NotConfigured);
            }
            let mut socket = match self.std_socket.take() {
                Some(std) => {
                    std.set_nonblocking(true).map_err(io_err)?;
                    Some(tokio::net::UdpSocket::from_std(std).map_err(io_err)?)
                }
                None => None,
            };

            let mut emitted = 0u64;
            let mut first_caller = true;
            let mut replacement = None;
            loop {
                let connection = match replacement.take() {
                    Some(connection) => Ok(connection),
                    None => self.connect(&mut socket).await,
                };
                let SrtConnection {
                    mut handshake,
                    peer,
                    crypto,
                } = match connection {
                    Ok(connection) => connection,
                    Err(error) if self.mode != SrtMode::Listener && self.auto_reconnect => {
                        g2g_core::g2g_debug!(
                            Target::category(LOG_CATEGORY),
                            "call failed ({error:?}), calling again"
                        );
                        tokio::time::sleep(core::time::Duration::from_nanos(RECONNECT_INTERVAL_NS))
                            .await;
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                if first_caller {
                    // The MPEG-TS byte stream the depayloaded packets reconstruct.
                    out.push(PipelinePacket::CapsChanged(mpegts_caps())).await?;
                    first_caller = false;
                }
                self.negotiated_latency_ms = Some(handshake.latency_ms());
                out.latency_changed(self.latency());
                let connected = socket.as_ref().ok_or(G2gError::NotConfigured)?;
                let end = self
                    .receive_caller(connected, &mut handshake, peer, crypto, out, &mut emitted)
                    .await?;
                // a listener already answered the new call, a rendezvous has to meet again
                if end == CallerEnd::Replaced && self.mode == SrtMode::Listener {
                    replacement = Some(SrtConnection::established(handshake, peer)?);
                }
                g2g_core::g2g_debug!(
                    Target::category(LOG_CATEGORY),
                    "caller {peer} ended: {end:?}"
                );
                match end {
                    CallerEnd::FrameLimit => break,
                    CallerEnd::Shutdown if !self.reconnects() => break,
                    CallerEnd::PeerIdle | CallerEnd::Replaced if !self.reconnects() => {
                        return Err(G2gError::Network(NetworkFailure::Stream));
                    }
                    // the next caller sends a new transport stream, a source restart downstream
                    CallerEnd::Shutdown | CallerEnd::PeerIdle | CallerEnd::Replaced => {
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(emitted)
        })
    }
}

impl SrtSrc {
    fn reconnects(&self) -> bool {
        match self.mode {
            SrtMode::Listener => self.keep_listening,
            SrtMode::Caller | SrtMode::Rendezvous => self.auto_reconnect,
        }
    }

    // gst reads the mode from the host: srt://host:port calls and srt://:port listens
    fn set_uri(&mut self, uri: &str) -> Result<(), PropError> {
        let uri = parse_srt_uri(uri)?;
        let (bind, remote) = uri.endpoints()?;
        if uri
            .stream_id
            .as_ref()
            .is_some_and(|id| id.len() > srt::MAX_STREAM_ID_BYTES)
        {
            return Err(PropError::Value);
        }
        self.mode = uri.mode;
        self.bind = bind;
        self.remote = remote;
        self.latency_ms = uri.latency_ms.unwrap_or(self.latency_ms);
        self.loss_max_ttl = uri.loss_max_ttl.unwrap_or(self.loss_max_ttl);
        if uri.key_size.is_some() {
            self.key_size = uri.key_size;
        }
        if uri.passphrase.is_some() {
            self.passphrase = uri.passphrase;
        }
        if uri.stream_id.is_some() {
            self.stream_id = uri.stream_id;
        }
        Ok(())
    }

    fn uri(&self) -> String {
        match (self.mode, &self.remote) {
            (SrtMode::Listener, _) => alloc::format!("srt://{}?mode=listener", self.bind),
            (_, Some(remote)) => alloc::format!("srt://{remote}?mode={}", self.mode.name()),
            (_, None) => String::new(),
        }
    }

    async fn connect(
        &self,
        socket: &mut Option<tokio::net::UdpSocket>,
    ) -> Result<SrtConnection, G2gError> {
        let remote = match (self.mode, &self.remote) {
            (SrtMode::Listener, _) => {
                let listening = socket.as_ref().ok_or(G2gError::NotConfigured)?;
                let (handshake, caller) = self.accept_caller(listening).await?;
                return SrtConnection::established(handshake, caller);
            }
            (_, Some(remote)) => remote.resolve().await?,
            (_, None) => return Err(G2gError::NotConfigured),
        };
        if socket.is_none() {
            let bound = tokio::net::UdpSocket::bind(bind_toward(self.bind, remote))
                .await
                .map_err(io_err)?;
            *socket = Some(bound);
        }
        let socket = socket.as_ref().ok_or(G2gError::NotConfigured)?;
        let handshake = if self.mode == SrtMode::Rendezvous {
            self.meet(socket, remote).await?
        } else {
            self.call(socket, remote).await?
        };
        SrtConnection::established(handshake, remote)
    }

    // a key this side makes, sent when it calls or wins the rendezvous contest
    fn key_material(&self) -> Option<alloc::vec::Vec<u8>> {
        let key_size = self.key_size.unwrap_or(AesKeySize::Aes128);
        self.passphrase
            .as_deref()
            .map(|pass| SrtCrypto::generate(key_size).build_km(pass, KM_KK_EVEN))
    }

    async fn call(
        &self,
        socket: &tokio::net::UdpSocket,
        remote: SocketAddr,
    ) -> Result<SrtHandshake, G2gError> {
        // a receiver sends no data, so its initial sequence number is never read
        let mut handshake = SrtHandshake::new_caller(
            unpredictable_socket_id(),
            0,
            self.latency_ms,
            self.stream_id.clone(),
            self.key_material(),
        );
        handshake.admit_key_from(self.passphrase.clone());
        handshake_with(socket, remote, handshake).await
    }

    async fn meet(
        &self,
        socket: &tokio::net::UdpSocket,
        remote: SocketAddr,
    ) -> Result<SrtHandshake, G2gError> {
        let mut handshake = SrtHandshake::new_rendezvous(
            unpredictable_socket_id(),
            0,
            self.latency_ms,
            self.stream_id.clone(),
            self.key_material(),
            unpredictable_cookie(),
        );
        handshake.admit_key_from(self.passphrase.clone());
        handshake_with(socket, remote, handshake).await
    }

    async fn accept_caller(
        &self,
        socket: &tokio::net::UdpSocket,
    ) -> Result<(SrtHandshake, SocketAddr), G2gError> {
        let mut handshake = SrtHandshake::new_listener(
            unpredictable_socket_id(),
            self.latency_ms,
            unpredictable_cookie(),
        );
        handshake.admit_only(self.stream_id.clone(), self.key_size.map(AesKeySize::bytes));
        handshake.admit_key_from(self.passphrase.clone());
        let caller = accept_call(socket, &mut handshake).await?;
        Ok((handshake, caller))
    }

    // pushes payloads downstream until the frame limit ends the run
    async fn deliver(
        &self,
        payloads: alloc::vec::Vec<alloc::vec::Vec<u8>>,
        out: &mut dyn OutputSink,
        emitted: &mut u64,
    ) -> Result<Option<CallerEnd>, G2gError> {
        for payload in payloads {
            out.push(PipelinePacket::DataFrame(ts_frame(payload, *emitted)))
                .await?;
            *emitted += 1;
            if *emitted >= self.frame_limit {
                return Ok(Some(CallerEnd::FrameLimit));
            }
        }
        Ok(None)
    }

    async fn receive_caller(
        &self,
        socket: &tokio::net::UdpSocket,
        handshake: &mut SrtHandshake,
        peer: SocketAddr,
        crypto: Option<SrtCrypto>,
        out: &mut dyn OutputSink,
        emitted: &mut u64,
    ) -> Result<CallerEnd, G2gError> {
        let peer_socket_id = handshake.peer_socket_id();
        let mut receiver = SrtReceiver::new();
        // Hold packets back to the advertised latency (TSBPD): the negotiated
        // delay smooths network jitter into a steady output stream.
        receiver.set_tsbpd(u32::from(handshake.latency_ms()) * 1000);
        if handshake.peer_marks_retransmissions() {
            receiver.set_loss_max_ttl(self.loss_max_ttl);
        }
        if let Some(crypto) = crypto {
            receiver.set_crypto(crypto);
        }
        let mut buf = [0u8; RECV_BUF];
        let mut next_nak_report_ns = 0u64;
        let mut last_ack_ns = 0u64;
        let mut last_peer_packet_ns = g2g_core::metrics::monotonic_ns();
        // Full ACK numbers start at 1 (0 marks a light ACK).
        let mut ack_no = 0u32;
        let mut round_trip = srt::AckRoundTrip::new();
        let latency_ns = u64::from(handshake.latency_ms()) * 1_000_000;
        let mut shutdown_ns = None;
        loop {
            // A short receive timeout so buffered packets still flush on their
            // TSBPD schedule when no new datagram arrives (a silent gap).
            let recv = tokio::time::timeout(
                core::time::Duration::from_millis(TSBPD_WAKE_MS),
                socket.recv_from(&mut buf),
            )
            .await;
            let now = g2g_core::metrics::monotonic_ns();
            let now_us = now / 1000;

            match recv {
                // Timer wake: no datagram, just drain due packets below.
                Err(_elapsed) => {}
                Ok(r) => {
                    let (n, from) = r.map_err(io_err)?;
                    if from == peer {
                        last_peer_packet_ns = now;
                        if srt::is_control(&buf[..n]) {
                            match srt::parse_control(&buf[..n]) {
                                Some(Control::Shutdown) => {
                                    shutdown_ns.get_or_insert(now);
                                }
                                // Mid-stream rekey (KMREQ): unwrap the new key
                                // and file it into the slot its parity names,
                                // so packets under the new key decrypt, then
                                // KMRSP so the sender stops retransmitting.
                                Some(Control::KeyMaterial { rsp: false, km }) => {
                                    if let Some(pass) = &self.passphrase {
                                        if let (Some(kk), Some(crypto)) =
                                            (SrtCrypto::km_kk(&km), SrtCrypto::from_km(&km, pass))
                                        {
                                            receiver.install_key(kk, crypto);
                                        }
                                    }
                                    let rsp = srt::build_control(
                                        &Control::KeyMaterial { rsp: true, km },
                                        0,
                                        peer_socket_id,
                                    );
                                    socket.send_to(&rsp, peer).await.map_err(io_err)?;
                                }
                                Some(Control::DropRequest {
                                    first_sequence,
                                    last_sequence,
                                    ..
                                }) => {
                                    g2g_core::g2g_debug!(
                                        Target::category(LOG_CATEGORY),
                                        "sender dropped seq {first_sequence}..={last_sequence}"
                                    );
                                    receiver.on_drop_request(first_sequence, last_sequence)
                                }
                                Some(Control::AckAck { ack_no }) => {
                                    let rtt_us = round_trip.on_ackack(ack_no, now_us);
                                    if let (Some(rtt_us), Some(timestamp)) =
                                        (rtt_us, srt::packet_timestamp(&buf[..n]))
                                    {
                                        receiver.add_drift_sample(timestamp, now_us, rtt_us);
                                    }
                                }
                                // a peer that missed our last handshake packet sends its own again
                                Some(Control::Handshake(_)) => {
                                    let reply = handshake.on_packet(&buf[..n]).reply;
                                    let replaced = handshake.peer_socket_id() != peer_socket_id;
                                    if let Some(reply) = reply
                                        .filter(|_| !replaced || self.mode == SrtMode::Listener)
                                    {
                                        socket.send_to(&reply, peer).await.map_err(io_err)?;
                                    }
                                    if replaced {
                                        return Ok(CallerEnd::Replaced);
                                    }
                                }
                                // Keepalive: ignored.
                                _ => {}
                            }
                        } else if let Some(pkt) = srt::parse_data_packet(&buf[..n]) {
                            let loss = receiver.on_data(pkt);
                            if !loss.is_empty() && shutdown_ns.is_none() {
                                let nak =
                                    srt::build_control(&Control::Nak { loss }, 0, peer_socket_id);
                                socket.send_to(&nak, peer).await.map_err(io_err)?;
                            }
                        }
                    }
                }
            }
            // Deliver packets whose TSBPD delivery time is due, in order.
            let due = receiver.take_ready_at(now_us);
            if let Some(end) = self.deliver(due, out, emitted).await? {
                return Ok(end);
            }

            if let Some(shutdown_ns) = shutdown_ns {
                // libsrt's SHUTDOWN can arrive ahead of its last packets
                if now - shutdown_ns < latency_ns {
                    continue;
                }
                let end = self
                    .deliver(receiver.take_remaining(), out, emitted)
                    .await?;
                return Ok(end.unwrap_or(CallerEnd::Shutdown));
            }

            if now.saturating_sub(last_peer_packet_ns) >= srt::PEER_IDLE_TIMEOUT_NS {
                return Ok(CallerEnd::PeerIdle);
            }

            // Re-request every open gap on libsrt's periodic NAK report schedule.
            if now >= next_nak_report_ns {
                next_nak_report_ns = now + round_trip.nak_report_interval_us() * 1000;
                let missing = receiver.missing();
                if !missing.is_empty() {
                    g2g_core::g2g_debug!(
                        Target::category(LOG_CATEGORY),
                        "requesting retransmission of {} lost packets",
                        missing.len()
                    );
                    let nak =
                        srt::build_control(&Control::Nak { loss: missing }, 0, peer_socket_id);
                    socket.send_to(&nak, peer).await.map_err(io_err)?;
                }
            }
            let ack_due = now.saturating_sub(last_ack_ns) >= ACK_INTERVAL_NS;
            if let Some(ack_seq) = receiver.ack_seq().filter(|_| ack_due) {
                last_ack_ns = now;
                ack_no = ack_no.wrapping_add(1);
                let ack = Control::Ack {
                    ack_no,
                    ack_seq,
                    rtt_us: round_trip.smoothed_rtt_us(),
                    rtt_variance_us: round_trip.rtt_variance_us(),
                    available_buffer: receiver.available_buffer(),
                };
                let ack = srt::build_control(&ack, 0, peer_socket_id);
                socket.send_to(&ack, peer).await.map_err(io_err)?;
                round_trip.on_ack_sent(ack_no, now_us);
            }
        }
    }
}

async fn handshake_with(
    socket: &tokio::net::UdpSocket,
    remote: SocketAddr,
    mut handshake: SrtHandshake,
) -> Result<SrtHandshake, G2gError> {
    if let Err(error) = complete_handshake(socket, remote, &mut handshake).await {
        if let Some(rejection) = handshake.rejection() {
            g2g_core::g2g_warn!(
                Target::category(LOG_CATEGORY),
                "{remote} rejected the call with handshake type {rejection}"
            );
        }
        return Err(error);
    }
    Ok(handshake)
}
