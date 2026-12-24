// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! SRT egress sink (SrtSink, `srt` feature). Calls an SRT listener, waits for a
//! caller, or meets a rendezvous peer over UDP, runs the HSv5 handshake, then carries an incoming
//! MPEG-TS byte stream (`Caps::ByteStream{MpegTs}`, as produced by `mpegtsmux`)
//! as SRT data packets, retransmitting on the receiver's NAK loss reports. The
//! sans-IO [`srt`](crate::srt) module does the protocol work; this element is the
//! tokio UDP I/O around it.
//!
//! Scope: one connection in the caller, listener or rendezvous role, NAK-based ARQ, AES-128/256 encryption
//! with optional mid-stream key rotation (`with_key_rotation`); a rekey KM is
//! retransmitted until the peer returns a KMRSP, so it survives packet loss.
//! Congestion control is a follow-up.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};

use g2g_core::log::Target;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    NetworkFailure, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec,
};

use crate::abortondrop::AbortOnDrop;
use crate::bytestream::{mpegts_caps, TS_DATAGRAM_PAYLOAD};
use crate::filesink::io_err;
use crate::mux::FirstSegmentTimeline;
use crate::srt::{self, LiveCc, SrtHandshake, SrtSender, CC_DEFAULT_OVERHEAD};
use crate::srtcrypto::{AesKeySize, SrtCrypto, KM_KK_EVEN};
use crate::srturi::{bind_toward, parse_host, parse_srt_uri, SrtMode, SrtPeer};

/// Initial data sequence number.
const INIT_SEQ: u32 = 1;
/// Send-buffer depth for retransmission.
const SEND_CAPACITY: usize = 8192;
/// Default target latency advertised in the handshake.
const DEFAULT_LATENCY_MS: u16 = 120;
/// Resend an unacknowledged mid-stream KM (rekey) this often until the peer
/// returns a KMRSP, so a rekey survives KM-packet loss on a lossy link.
const KM_RETRANSMIT_US: u64 = 5_000;
/// Stop retransmitting the KM after this many tries (a peer that never KMRSPs,
/// e.g. an older receiver); the new key is already active locally regardless.
const KM_MAX_RETRANSMITS: u32 = 20;
// libsrt resends an unanswered handshake packet this often
const HANDSHAKE_RESEND_NS: u64 = 250_000_000;
// a call that failed is not retried sooner, frames in between are dropped
pub(crate) const RECONNECT_INTERVAL_NS: u64 = 1_000_000_000;
const LOG_CATEGORY: &str = "srtsink";
// a receiver sends a full ACK every 10 ms
const ACK_POLL_NS: u64 = 5_000_000;
// libsrt sends a keepalive after this long without another packet
const KEEPALIVE_INTERVAL_NS: u64 = 1_000_000_000;

// the srt timestamps of a connection's frames, which count from its first frame
#[derive(Debug, Default)]
struct FrameClock {
    first_sent_at_ns: Option<u64>,
    // the pts of the first timed frame and the timestamp it was sent with
    first_pts_ns: Option<(u64, u64)>,
    timestamp_ns: u64,
    // how far the last timestamp is ahead of the clock, which delays its delivery
    ahead_ns: u64,
}

impl FrameClock {
    fn advance(&mut self, pts_ns: Option<u64>, now_ns: u64) {
        let since_first_ns = now_ns - *self.first_sent_at_ns.get_or_insert(now_ns);
        let from_pts_ns = pts_ns.map(|pts_ns| {
            let (first_pts_ns, first_timestamp_ns) =
                *self.first_pts_ns.get_or_insert((pts_ns, since_first_ns));
            first_timestamp_ns + pts_ns.saturating_sub(first_pts_ns)
        });
        // byte sources stamp every frame 0, and a receiver skips each gap whose next packet has an old timestamp
        self.timestamp_ns = from_pts_ns
            .filter(|&timestamp_ns| timestamp_ns > self.timestamp_ns)
            .unwrap_or(self.timestamp_ns.max(since_first_ns));
        self.ahead_ns = self.timestamp_ns.saturating_sub(since_first_ns);
    }
}

/// A mid-stream rekey KM awaiting the peer's KMRSP. Retransmitted on a timer
/// until acknowledged (or [`KM_MAX_RETRANSMITS`] is reached).
#[derive(Debug)]
struct PendingKm {
    /// The full KM control packet, resent verbatim on each retry.
    pkt: Vec<u8>,
    /// The KM blob (control CIF), matched against the KMRSP to confirm the ack.
    km: Vec<u8>,
    /// Earliest monotonic microsecond time for the next retransmit.
    next_at_us: u64,
    retries: u32,
}

#[derive(Debug)]
struct SrtLink {
    mode: SrtMode,
    handshake: SrtHandshake,
    sender: SrtSender,
    clock: FrameClock,
    pending_km: Option<PendingKm>,
    km_retransmits: u64,
    connected_at_ns: u64,
    last_peer_packet_ns: u64,
    last_sent_ns: u64,
    // what ended the connection while no frame was being sent
    failure: Option<G2gError>,
}

impl SrtLink {
    fn send(&mut self, payload: &[u8]) -> Vec<u8> {
        self.last_sent_ns = g2g_core::metrics::monotonic_ns();
        let timestamp = (self.clock.timestamp_ns / 1000) as u32;
        self.sender.send(payload, timestamp)
    }

    // drains the control packets the peer sent and returns the packets due to it
    fn answer_peer(&mut self, socket: &tokio::net::UdpSocket) -> Result<Vec<Vec<u8>>, G2gError> {
        if let Some(failure) = self.failure.take() {
            return Err(failure);
        }
        let mut answers = Vec::new();
        let mut buf = [0u8; 2048];
        loop {
            match socket.try_recv(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    self.last_peer_packet_ns = g2g_core::metrics::monotonic_ns();
                    if let Some(control) = srt::parse_control(&buf[..n]) {
                        answers.extend(self.on_control(control, &buf[..n])?);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                // the listener's port refused a datagram
                Err(e) => return Err(io_err(e)),
            }
        }
        let now_ns = g2g_core::metrics::monotonic_ns();
        answers.extend(self.retransmit_km(now_ns / 1000));
        if answers.is_empty() && now_ns - self.last_sent_ns >= KEEPALIVE_INTERVAL_NS {
            answers.push(srt::build_control(
                &srt::Control::Keepalive,
                self.control_timestamp(now_ns),
                self.handshake.peer_socket_id(),
            ));
        }
        if !answers.is_empty() {
            self.last_sent_ns = now_ns;
        }
        Ok(answers)
    }

    fn on_control(
        &mut self,
        control: srt::Control,
        packet: &[u8],
    ) -> Result<Vec<Vec<u8>>, G2gError> {
        match control {
            srt::Control::Shutdown => Err(G2gError::Network(NetworkFailure::Stream)),
            // a peer that missed our last handshake packet sends its own again
            srt::Control::Handshake(_) => {
                let peer_socket_id = self.handshake.peer_socket_id();
                let reply = self.handshake.on_packet(packet).reply;
                if self.handshake.peer_socket_id() != peer_socket_id {
                    self.start_over()?;
                }
                Ok(reply.into_iter().collect())
            }
            // A KMRSP acknowledges the outstanding rekey: stop
            // retransmitting the KM once its blob matches.
            srt::Control::KeyMaterial { rsp: true, km } => {
                self.pending_km.take_if(|pending| pending.km == km);
                Ok(Vec::new())
            }
            control => {
                let timestamp = self.control_timestamp(self.last_peer_packet_ns);
                Ok(self.sender.on_control(&control, timestamp))
            }
        }
    }

    // the peer restarted and connected again from the same address
    fn start_over(&mut self) -> Result<(), G2gError> {
        // only a listener is called, a rendezvous has to meet again
        if self.mode != SrtMode::Listener {
            return Err(G2gError::Network(NetworkFailure::Stream));
        }
        self.sender = new_sender(&self.handshake, self.handshake.stream_key()?);
        self.clock = FrameClock::default();
        self.pending_km = None;
        self.connected_at_ns = self.last_peer_packet_ns;
        Ok(())
    }

    // control packets carry the microseconds since the connection, wrapping at 32 bits
    fn control_timestamp(&self, now_ns: u64) -> u32 {
        ((now_ns - self.connected_at_ns) / 1000) as u32
    }

    // Retransmit an unacknowledged rekey KM until the peer KMRSPs (or we hit
    // the retry cap, at which point the new key is still active locally).
    fn retransmit_km(&mut self, now_us: u64) -> Option<Vec<u8>> {
        self.pending_km.take_if(|pending| {
            now_us >= pending.next_at_us && pending.retries >= KM_MAX_RETRANSMITS
        });
        let pending = self
            .pending_km
            .as_mut()
            .filter(|pending| now_us >= pending.next_at_us)?;
        pending.retries += 1;
        pending.next_at_us = now_us + KM_RETRANSMIT_US;
        self.km_retransmits += 1;
        Some(pending.pkt.clone())
    }

    fn peer_idle(&self) -> bool {
        g2g_core::metrics::monotonic_ns().saturating_sub(self.last_peer_packet_ns)
            >= srt::PEER_IDLE_TIMEOUT_NS
    }

    // how long the peer may stay silent before this side has a packet to send
    fn next_answer_in(&self) -> core::time::Duration {
        if self.pending_km.is_some() {
            return core::time::Duration::from_micros(KM_RETRANSMIT_US);
        }
        let silent_ns = g2g_core::metrics::monotonic_ns() - self.last_sent_ns;
        core::time::Duration::from_nanos(KEEPALIVE_INTERVAL_NS.saturating_sub(silent_ns))
    }
}

fn new_sender(handshake: &SrtHandshake, crypto: Option<SrtCrypto>) -> SrtSender {
    let mut sender = SrtSender::new(
        handshake.peer_socket_id(),
        handshake.init_seq(),
        SEND_CAPACITY,
    );
    if let Some(crypto) = crypto {
        sender.set_crypto(crypto);
    }
    sender
}

#[derive(Debug)]
struct SrtConnection {
    socket: Arc<tokio::net::UdpSocket>,
    link: Arc<Mutex<SrtLink>>,
    _between_frames: AbortOnDrop,
}

impl SrtConnection {
    fn new(socket: tokio::net::UdpSocket, link: SrtLink) -> Self {
        let socket = Arc::new(socket);
        let link = Arc::new(Mutex::new(link));
        let between_frames = tokio::spawn(answer_between_frames(socket.clone(), link.clone()));
        Self {
            socket,
            link,
            _between_frames: AbortOnDrop(between_frames),
        }
    }

    fn link(&self) -> std::sync::MutexGuard<'_, SrtLink> {
        self.link.lock().unwrap()
    }

    async fn send(&self, packet: &[u8]) -> Result<(), G2gError> {
        self.socket.send(packet).await.map_err(io_err)?;
        Ok(())
    }
}

async fn send_answers(
    socket: &tokio::net::UdpSocket,
    link: &Mutex<SrtLink>,
) -> Result<(), G2gError> {
    let answers = link.lock().unwrap().answer_peer(socket)?;
    for packet in &answers {
        socket.send(packet).await.map_err(io_err)?;
    }
    Ok(())
}

async fn answer_between_frames(socket: Arc<tokio::net::UdpSocket>, link: Arc<Mutex<SrtLink>>) {
    loop {
        let next_answer_in = link.lock().unwrap().next_answer_in();
        let _ = tokio::time::timeout(next_answer_in, socket.readable()).await;
        if let Err(failure) = send_answers(&socket, &link).await {
            link.lock().unwrap().failure = Some(failure);
            return;
        }
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::srtsink::SrtSink;
///
/// let element = SrtSink::new("127.0.0.1:9000".parse().unwrap())
///     .with_stream_id("live")
///     .with_latency(200);
/// ```
#[derive(Debug)]
pub struct SrtSink {
    // the listener a caller calls, or the peer a rendezvous meets
    remote: SrtPeer,
    mode: SrtMode,
    // set by a uri, which is the only way to name the port a listener binds
    bind: Option<SocketAddr>,
    latency_ms: u16,
    stream_id: Option<String>,
    passphrase: Option<String>,
    key_size: AesKeySize,
    /// Rekey the stream cipher every N data packets (encrypted streams only);
    /// `None` keeps one key for the whole session.
    rekey_interval: Option<u64>,
    packets_since_rekey: u64,
    rekeys: u64,
    /// Live-mode congestion control (output pacing); `None` sends as fast as the
    /// pipeline produces.
    cc: Option<LiveCc>,
    /// Earliest monotonic microsecond time the next packet may go (pacing cursor).
    next_send_us: u64,
    connection: Option<SrtConnection>,
    timeline: FirstSegmentTimeline,
    configured: bool,
    frames_sent: u64,
    packets_sent: u64,
    // of the connections that ended
    retransmits: u64,
    km_retransmits: u64,
    eos_seen: bool,
    auto_reconnect: bool,
    // monotonic time before which a failed connection is not called again
    reconnect_at_ns: u64,
}

impl SrtSink {
    /// Connect to an SRT listener at `dest` (e.g. `127.0.0.1:9000`).
    pub fn new(dest: SocketAddr) -> Self {
        Self {
            remote: dest.into(),
            mode: SrtMode::Caller,
            bind: None,
            latency_ms: DEFAULT_LATENCY_MS,
            stream_id: None,
            passphrase: None,
            key_size: AesKeySize::Aes128,
            rekey_interval: None,
            packets_since_rekey: 0,
            rekeys: 0,
            cc: None,
            next_send_us: 0,
            connection: None,
            timeline: FirstSegmentTimeline::default(),
            configured: false,
            frames_sent: 0,
            packets_sent: 0,
            retransmits: 0,
            km_retransmits: 0,
            eos_seen: false,
            auto_reconnect: true,
            reconnect_at_ns: 0,
        }
    }

    /// Set the SRT `streamid` carried in the handshake (the listener routes on it).
    pub fn with_stream_id(mut self, stream_id: impl Into<String>) -> Self {
        self.stream_id = Some(stream_id.into());
        self
    }

    /// Set the advertised target latency (ms).
    pub fn with_latency(mut self, latency_ms: u16) -> Self {
        self.latency_ms = latency_ms;
        self
    }

    /// Encrypt the stream with AES-CTR under a key derived from `passphrase`. A
    /// fresh random stream key is generated per connection and exchanged
    /// (wrapped) in the handshake KM extension; the listener needs the same
    /// passphrase to decrypt.
    pub fn with_passphrase(mut self, passphrase: impl Into<String>) -> Self {
        self.passphrase = Some(passphrase.into());
        self
    }

    /// Use AES-256 (instead of the default AES-128) for the stream cipher. The
    /// key size rides in the KM `KLen` field, so the listener picks it up from
    /// the handshake with no extra configuration. Only meaningful with a
    /// passphrase set.
    pub fn with_aes256(mut self) -> Self {
        self.key_size = AesKeySize::Aes256;
        self
    }

    /// Rekey the stream cipher every `every_packets` data packets: a fresh random
    /// key is generated in the other parity slot, announced to the receiver in a
    /// KM control packet, and made active, so no single key encrypts the whole
    /// session (limiting exposure if a key is ever recovered). Encrypted streams
    /// only (needs a passphrase); off by default.
    pub fn with_key_rotation(mut self, every_packets: u64) -> Self {
        self.rekey_interval = Some(every_packets.max(1));
        self
    }

    /// Number of mid-stream rekeys performed.
    pub fn rekeys(&self) -> u64 {
        self.rekeys
    }

    /// Number of KM retransmissions sent while awaiting a KMRSP.
    pub fn km_retransmits(&self) -> u64 {
        let current = self.connection.as_ref();
        self.km_retransmits + current.map_or(0, |connection| connection.link().km_retransmits)
    }

    /// Enable live-mode congestion control (output pacing). A positive
    /// `max_bytes_per_sec` caps the egress at that bandwidth; `0` follows the
    /// measured input rate plus a retransmit headroom, so SRT does not
    /// burst-flood the path. Off by default (the pipeline's own cadence paces
    /// the stream).
    pub fn with_max_bandwidth(mut self, max_bytes_per_sec: u64) -> Self {
        self.cc = Some(LiveCc::new(max_bytes_per_sec, CC_DEFAULT_OVERHEAD));
        self
    }

    pub fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    pub fn packets_sent(&self) -> u64 {
        self.packets_sent
    }

    pub fn retransmits(&self) -> u64 {
        let current = self.connection.as_ref();
        self.retransmits + current.map_or(0, |connection| connection.link().sender.retransmits())
    }

    pub fn eos_seen(&self) -> bool {
        self.eos_seen
    }

    fn set_uri(&mut self, uri: &str) -> Result<(), PropError> {
        let uri = parse_srt_uri(uri)?;
        let (bind, remote) = uri.endpoints()?;
        // lossmaxttl only tunes a receiver
        let too_long_stream_id = uri
            .stream_id
            .as_ref()
            .is_some_and(|id| id.len() > crate::srt::MAX_STREAM_ID_BYTES);
        if uri.loss_max_ttl.is_some() || too_long_stream_id {
            return Err(PropError::Value);
        }
        self.mode = uri.mode;
        self.bind = Some(bind);
        if let Some(remote) = remote {
            self.remote = remote;
        }
        self.latency_ms = uri.latency_ms.unwrap_or(self.latency_ms);
        self.key_size = uri.key_size.unwrap_or(self.key_size);
        if uri.passphrase.is_some() {
            self.passphrase = uri.passphrase;
        }
        if uri.stream_id.is_some() {
            self.stream_id = uri.stream_id;
        }
        Ok(())
    }

    fn uri(&self) -> String {
        match (self.mode, self.bind) {
            (SrtMode::Listener, Some(bind)) => alloc::format!("srt://{bind}?mode=listener"),
            (SrtMode::Listener, None) => String::new(),
            (mode, _) => alloc::format!("srt://{}?mode={}", self.remote, mode.name()),
        }
    }

    fn bind_address(&self, remote: Option<SocketAddr>) -> Result<SocketAddr, G2gError> {
        let any = IpAddr::V4(Ipv4Addr::UNSPECIFIED);
        // without a uri a caller binds any port, and a rendezvous the port it meets
        let bind = match (self.mode, self.bind) {
            (_, Some(bind)) => bind,
            (SrtMode::Caller, None) => SocketAddr::new(any, 0),
            (SrtMode::Rendezvous, None) => SocketAddr::new(any, self.remote.port),
            (SrtMode::Listener, None) => return Err(G2gError::NotConfigured),
        };
        Ok(remote.map_or(bind, |remote| bind_toward(bind, remote)))
    }

    fn new_handshake(&self, km: Option<Vec<u8>>) -> SrtHandshake {
        let stream_id = self.stream_id.clone();
        match self.mode {
            SrtMode::Caller => SrtHandshake::new_caller(
                unpredictable_socket_id(),
                INIT_SEQ,
                self.latency_ms,
                stream_id,
                km,
            ),
            SrtMode::Rendezvous => SrtHandshake::new_rendezvous(
                unpredictable_socket_id(),
                INIT_SEQ,
                self.latency_ms,
                stream_id,
                km,
                unpredictable_cookie(),
            ),
            SrtMode::Listener => {
                let mut handshake = SrtHandshake::new_listener(
                    unpredictable_socket_id(),
                    self.latency_ms,
                    unpredictable_cookie(),
                );
                handshake.admit_only(stream_id, None);
                handshake
            }
        }
    }

    /// Bind the UDP socket and run the handshake to established, arming the
    /// sender (its destination is the peer's socket id).
    async fn connect_and_handshake(&mut self) -> Result<(), G2gError> {
        let remote = match self.mode {
            SrtMode::Listener => None,
            SrtMode::Caller | SrtMode::Rendezvous => Some(self.remote.resolve().await?),
        };
        let socket = tokio::net::UdpSocket::bind(self.bind_address(remote)?)
            .await
            .map_err(io_err)?;

        // For an encrypted stream, generate a fresh key + salt, advertise the
        // wrapped key in the handshake KM extension, and arm the sender's cipher.
        let crypto = self
            .passphrase
            .as_ref()
            .map(|_| SrtCrypto::generate(self.key_size));
        let km = crypto
            .as_ref()
            .zip(self.passphrase.as_ref())
            .map(|(c, pass)| c.build_km(pass, KM_KK_EVEN));

        let mut hs = self.new_handshake(km);
        hs.admit_key_from(self.passphrase.clone());
        // a caller fails at once on a refused port, a rendezvous peer may come up later
        if let (SrtMode::Caller, Some(remote)) = (self.mode, remote) {
            socket.connect(remote).await.map_err(io_err)?;
        }
        let peer = match remote {
            None => accept_call(&socket, &mut hs, self.auto_reconnect).await?,
            Some(remote) => {
                if let Err(error) = complete_handshake(&socket, remote, &mut hs).await {
                    if let Some(rejection) = hs.rejection() {
                        g2g_core::g2g_warn!(
                            Target::category(LOG_CATEGORY),
                            "{remote} rejected the call with handshake type {rejection}"
                        );
                    }
                    return Err(error);
                }
                remote
            }
        };
        socket.connect(peer).await.map_err(io_err)?;
        // the peer's KM carries the key of the caller, or of the rendezvous initiator
        let crypto = match self.mode {
            SrtMode::Caller => crypto,
            SrtMode::Listener | SrtMode::Rendezvous => hs.stream_key()?,
        };
        let connected_at_ns = g2g_core::metrics::monotonic_ns();
        let link = SrtLink {
            mode: self.mode,
            sender: new_sender(&hs, crypto),
            handshake: hs,
            clock: FrameClock::default(),
            pending_km: None,
            km_retransmits: 0,
            connected_at_ns,
            last_peer_packet_ns: connected_at_ns,
            last_sent_ns: connected_at_ns,
            failure: None,
        };
        self.connection = Some(SrtConnection::new(socket, link));
        Ok(())
    }

    fn connection(&self) -> Result<&SrtConnection, G2gError> {
        self.connection.as_ref().ok_or(G2gError::NotConfigured)
    }

    async fn service_control(&self) -> Result<(), G2gError> {
        let connection = self.connection()?;
        send_answers(&connection.socket, &connection.link).await
    }

    async fn send_frame(&mut self, bytes: &[u8], pts_ns: Option<u64>) -> Result<(), G2gError> {
        let now_ns = g2g_core::metrics::monotonic_ns();
        self.connection()?.link().clock.advance(pts_ns, now_ns);
        // Fragment the TS byte stream into SRT payloads (7 TS packets).
        for payload in bytes.chunks(TS_DATAGRAM_PAYLOAD) {
            let connection = self.connection.as_ref().ok_or(G2gError::NotConfigured)?;
            let pkt = connection.link().send(payload);
            // Congestion control: pace each packet to the target rate
            // so the egress does not burst-flood the path.
            if let Some(cc) = self.cc.as_mut() {
                let now = g2g_core::metrics::monotonic_ns() / 1000;
                if now < self.next_send_us {
                    tokio::time::sleep(core::time::Duration::from_micros(self.next_send_us - now))
                        .await;
                }
                let sent_at = g2g_core::metrics::monotonic_ns() / 1000;
                cc.on_packet(pkt.len(), sent_at);
                let period = cc.snd_period_us(pkt.len());
                self.next_send_us = sent_at.max(self.next_send_us).saturating_add(period);
            }
            connection.send(&pkt).await?;
            self.packets_sent += 1;
        }
        self.frames_sent += 1;
        self.service_control().await?;

        // Mid-stream rekey when due (encrypted streams only): roll the
        // cipher to a fresh key in the other parity slot, announce it,
        // and make it active for the next packets. The KM goes out
        // before any packet under the new key so the receiver installs
        // it first; the previous key stays live for retransmits.
        if let Some(interval) = self.rekey_interval {
            self.packets_since_rekey += bytes.len().div_ceil(TS_DATAGRAM_PAYLOAD) as u64;
            if self.packets_since_rekey >= interval {
                self.packets_since_rekey = 0;
                if let Some(pass) = self.passphrase.clone() {
                    let new = SrtCrypto::generate(self.key_size);
                    let connection = self.connection()?;
                    let km_pkt = connection.link().sender.rekey(new, &pass);
                    connection.send(&km_pkt).await?;
                    // Track it for KMRSP-acked retransmission so the
                    // rekey survives KM-packet loss.
                    let km_blob = match srt::parse_control(&km_pkt) {
                        Some(srt::Control::KeyMaterial { km, .. }) => km,
                        _ => Vec::new(),
                    };
                    let now_us = g2g_core::metrics::monotonic_ns() / 1000;
                    connection.link().pending_km = Some(PendingKm {
                        pkt: km_pkt,
                        km: km_blob,
                        next_at_us: now_us + KM_RETRANSMIT_US,
                        retries: 0,
                    });
                    self.rekeys += 1;
                }
            }
        }

        Ok(())
    }

    // a libsrt receiver drops the packets TSBPD still holds when a SHUTDOWN arrives
    async fn deliver_tail(&mut self) -> Result<(), G2gError> {
        let deadline = g2g_core::metrics::monotonic_ns() + srt::PEER_IDLE_TIMEOUT_NS;
        while !self.connection()?.link().sender.all_acknowledged() {
            if g2g_core::metrics::monotonic_ns() >= deadline {
                return Err(G2gError::Network(NetworkFailure::Stream));
            }
            tokio::time::sleep(core::time::Duration::from_nanos(ACK_POLL_NS)).await;
            self.service_control().await?;
        }
        // the receiver releases the last packet one latency after its timestamp comes due
        let held = {
            let connection = self.connection()?;
            let link = connection.link();
            core::time::Duration::from_millis(link.handshake.latency_ms().into())
                + core::time::Duration::from_nanos(link.clock.ahead_ns)
        };
        tokio::time::sleep(held).await;
        Ok(())
    }

    fn disconnect(&mut self) {
        self.retransmits = self.retransmits();
        self.km_retransmits = self.km_retransmits();
        self.connection = None;
    }

    fn connection_failed(&mut self, error: G2gError) -> Result<(), G2gError> {
        if !self.auto_reconnect {
            return Err(error);
        }
        g2g_core::g2g_warn!(
            Target::category(LOG_CATEGORY),
            "connection to {} failed ({error:?}), calling again",
            self.remote
        );
        self.disconnect();
        Ok(())
    }
}

// Seeded from the monotonic clock so an off-path attacker can't predict it
// from the public socket id (anti-spoof).
pub(crate) fn unpredictable_cookie() -> u32 {
    let t = g2g_core::metrics::monotonic_ns();
    ((t ^ (t >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32 | 1
}

// libsrt uses the bit above these 30 for its socket groups
pub(crate) fn unpredictable_socket_id() -> u32 {
    unpredictable_cookie() & 0x3FFF_FFFF
}

// answers callers until one completes the handshake, returning its address
pub(crate) async fn accept_call(
    socket: &tokio::net::UdpSocket,
    handshake: &mut SrtHandshake,
    waits_after_refused_key: bool,
) -> Result<SocketAddr, G2gError> {
    let mut buf = [0u8; 2048];
    loop {
        let (n, from) = socket.recv_from(&mut buf).await.map_err(io_err)?;
        let step = handshake.on_packet(&buf[..n]);
        if let Some(reply) = step.reply {
            socket.send_to(&reply, from).await.map_err(io_err)?;
        }
        if step.established {
            return Ok(from);
        }
        if handshake.refused_key() && !waits_after_refused_key {
            return Err(G2gError::Network(NetworkFailure::Connect));
        }
    }
}

// sends the handshake's packets to `peer` until it is established, resending the
// last one every HANDSHAKE_RESEND_NS since a lost packet otherwise stalls the call
pub(crate) async fn complete_handshake(
    socket: &tokio::net::UdpSocket,
    peer: SocketAddr,
    hs: &mut SrtHandshake,
) -> Result<(), G2gError> {
    let mut last_sent = hs.start();
    if let Some(first) = &last_sent {
        socket.send_to(first, peer).await.map_err(io_err)?;
    }
    let mut buf = [0u8; 2048];
    // Bound the *whole* handshake, not each recv: a peer that keeps sending
    // non-converging packets (a handshake mismatch, a flood) must not reset
    // the deadline every datagram and hang the pipeline forever.
    let deadline = tokio::time::Instant::now() + core::time::Duration::from_secs(8);
    let resend = core::time::Duration::from_nanos(HANDSHAKE_RESEND_NS);
    while !hs.is_established() {
        if tokio::time::Instant::now() >= deadline {
            return Err(G2gError::Network(NetworkFailure::Connect));
        }
        let (n, from) = match tokio::time::timeout(resend, socket.recv_from(&mut buf)).await {
            Ok(r) => r.map_err(io_err)?,
            Err(_) => {
                if let Some(packet) = &last_sent {
                    socket.send_to(packet, peer).await.map_err(io_err)?;
                }
                continue;
            }
        };
        if from != peer {
            continue;
        }
        let step = hs.on_packet(&buf[..n]);
        if hs.rejection().is_some() {
            return Err(G2gError::Network(NetworkFailure::Connect));
        }
        if let Some(reply) = step.reply {
            socket.send_to(&reply, peer).await.map_err(io_err)?;
            last_sent = Some(reply);
        }
    }
    Ok(())
}

impl AsyncElement for SrtSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&mpegts_caps())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(mpegts_caps()))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SRT sink",
            "Sink/Network",
            "Sends an MPEG-TS byte stream over SRT (caller, listener or rendezvous), NAK-retransmitting",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new(
                "host",
                PropKind::Str,
                "host name or IP of the listener a caller calls, or of the rendezvous peer",
            )
            .with_default("127.0.0.1"),
            PropertySpec::new(
                "port",
                PropKind::Uint,
                "SRT port a caller calls, or the rendezvous peer's",
            )
                .with_range("0", "65535"),
            PropertySpec::new(
                "latency",
                PropKind::Uint,
                "advertised target latency, milliseconds",
            ),
            PropertySpec::new(
                "passphrase",
                PropKind::Str,
                "AES passphrase (empty = unencrypted)",
            ),
            PropertySpec::new(
                "streamid",
                PropKind::Str,
                "stream id a caller sends, or the only one a listener accepts (empty = none)",
            ),
            PropertySpec::new(
                "auto-reconnect",
                PropKind::Bool,
                "connect again when the connection fails, ends or goes silent, dropping frames until the peer answers (a listener waits for the next caller)",
            )
            .with_default("true"),
            PropertySpec::new(
                "pbkeylen",
                PropKind::Uint,
                "AES key length in bytes of the key a caller or rendezvous peer makes, 16, 24 or 32",
            )
            .with_default("16"),
            PropertySpec::new(
                "uri",
                PropKind::Str,
                "srt://host:port calls, srt://:port listens, with mode, localaddress, localport, latency, passphrase, pbkeylen and streamid query options",
            ),
            PropertySpec::new("mode", PropKind::Str, "SRT connection mode")
                .with_default("caller")
                .with_enum_values(SrtMode::NAMES),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "host" => {
                self.remote.host = parse_host(value.as_str().ok_or(PropError::Type)?)?;
                Ok(())
            }
            "port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                self.remote.port = u16::try_from(port).map_err(|_| PropError::Value)?;
                Ok(())
            }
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
            "streamid" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                if s.len() > crate::srt::MAX_STREAM_ID_BYTES {
                    return Err(PropError::Value);
                }
                self.stream_id = (!s.is_empty()).then(|| s.to_string());
                Ok(())
            }
            "auto-reconnect" => {
                self.auto_reconnect = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "pbkeylen" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                self.key_size = AesKeySize::from_bytes(bytes).ok_or(PropError::Value)?;
                Ok(())
            }
            "uri" => self.set_uri(value.as_str().ok_or(PropError::Type)?),
            "mode" => {
                let name = value.as_str().ok_or(PropError::Type)?;
                self.mode = SrtMode::from_name(name).ok_or(PropError::Value)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "host" => Some(PropValue::Str(self.remote.host.clone())),
            "port" => Some(PropValue::Uint(self.remote.port.into())),
            "latency" => Some(PropValue::Uint(self.latency_ms as u64)),
            "passphrase" => Some(PropValue::Str(self.passphrase.clone().unwrap_or_default())),
            "streamid" => Some(PropValue::Str(self.stream_id.clone().unwrap_or_default())),
            "auto-reconnect" => Some(PropValue::Bool(self.auto_reconnect)),
            "pbkeylen" => Some(PropValue::Uint(self.key_size.bytes() as u64)),
            "uri" => Some(PropValue::Str(self.uri())),
            "mode" => Some(PropValue::Str(self.mode.name().to_string())),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    if !self.configured {
                        return Err(G2gError::NotConfigured);
                    }
                    self.timeline.move_to_first_segment(&mut frame.timing);
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self.connection.is_some() {
                        // acks queued while the pipeline stalled are not silence
                        if let Err(error) = self.service_control().await {
                            self.connection_failed(error)?;
                        }
                    }
                    let peer_idle = self
                        .connection
                        .as_ref()
                        .is_some_and(|connection| connection.link().peer_idle());
                    if peer_idle {
                        self.connection_failed(G2gError::Network(NetworkFailure::Stream))?;
                    }
                    if self.connection.is_none() {
                        if g2g_core::metrics::monotonic_ns() < self.reconnect_at_ns {
                            return Ok(());
                        }
                        if let Err(error) = self.connect_and_handshake().await {
                            self.connection_failed(error)?;
                            self.reconnect_at_ns =
                                g2g_core::metrics::monotonic_ns() + RECONNECT_INTERVAL_NS;
                            return Ok(());
                        }
                    }
                    if let Err(error) = self.send_frame(slice, frame.timing.pts()).await {
                        self.connection_failed(error)?;
                    }
                }
                PipelinePacket::Eos => {
                    if self.connection.is_some() {
                        if let Err(error) = self.deliver_tail().await {
                            self.connection_failed(error)?;
                        }
                    }
                    // Signal the peer to close cleanly (RTP-style flows have no
                    // in-band end; SRT has SHUTDOWN).
                    if let Some(connection) = &self.connection {
                        let peer_socket_id = connection.link().handshake.peer_socket_id();
                        let shutdown =
                            srt::build_control(&srt::Control::Shutdown, 0, peer_socket_id);
                        let _ = connection.send(&shutdown).await;
                        self.disconnect();
                    }
                    self.eos_seen = true;
                }
                PipelinePacket::Segment(segment) => self.timeline.note_segment(segment),
                PipelinePacket::Flush | PipelinePacket::CapsChanged(_) => {}
                // future PipelinePacket variants: no-op (terminal sink).
                _ => {}
            }
            Ok(())
        })
    }
}

impl PadTemplates for SrtSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(CapsSet::one(mpegts_caps()))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_timestamps_follow_the_pts_or_the_clock_when_it_stands_still() {
        const MS: u64 = 1_000_000;
        const CONNECTED_AT_MS: u64 = 5_000;
        let timestamps_ms = |frames: &[(Option<u64>, u64)]| -> Vec<u64> {
            let mut clock = FrameClock::default();
            frames
                .iter()
                .map(|&(pts_ms, sent_ms)| {
                    clock.advance(pts_ms.map(|ms| ms * MS), (CONNECTED_AT_MS + sent_ms) * MS);
                    clock.timestamp_ns / MS
                })
                .collect()
        };
        let untimed = [(Some(0), 0), (Some(0), 30), (None, 50)];
        assert_eq!(timestamps_ms(&untimed), [0, 30, 50]);
        let faster_than_real_time = [(Some(700), 0), (Some(740), 1), (Some(780), 2)];
        assert_eq!(timestamps_ms(&faster_than_real_time), [0, 40, 80]);
        // pts 40 is a frame shown before the reference frame sent ahead of it
        let reordered = [
            (Some(0), 0),
            (Some(120), 40),
            (Some(40), 80),
            (Some(160), 120),
        ];
        assert_eq!(timestamps_ms(&reordered), [0, 120, 120, 160]);
        let timed_after_untimed = [(None, 0), (Some(9_000), 20), (Some(9_040), 60)];
        assert_eq!(timestamps_ms(&timed_after_untimed), [0, 20, 60]);
    }
}
