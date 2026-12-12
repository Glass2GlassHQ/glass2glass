// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! UDP egress sink for H.264 or Opus over RTP. The I/O half of the live-egress
//! path whose Sans-IO half is `rtppay::RtpH264Packetizer` /
//! `rtppay::RtpOpusPacketizer`: this sink drives the packetizer over each
//! Annex-B access unit or Opus packet and sends the resulting RTP packets to a
//! destination on a UDP socket, the send-side inverse of `RtspSrc`'s receive
//! path.
//!
//! The RTP timestamp is derived from `FrameTiming::pts_ns` at the 90 kHz H.264
//! or 48 kHz Opus media clock; sequence numbers and the per-AU marker bit come
//! from the packetizer. Opt-in RFC 3550 sender reports
//! (`with_rtcp_sender_reports`) let a receiver sync the RTP clock to wall time,
//! and with them on, EOS sends a final sender report plus a BYE. The RTSP `ANNOUNCE`/`RECORD`
//! handshake for Wowza-style ingest is the remaining live-egress follow-up (it
//! needs the network port the sandbox blocks).
//!
//! An incoming `Caps::ByteStream` selects raw mode instead, the
//! broadcast `mpegtsmux ! udpsink host=... port=...` case: the bytes go out as
//! plain datagrams of at most `max-payload`, an MPEG-TS stream cut on whole
//! 188-byte packets. `clients` (gst `multiudpsink` syntax) replaces the single
//! `host`:`port` destination with a list, in either mode.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use std::net::{SocketAddr, ToSocketAddrs, UdpSocket as StdUdpSocket};

use g2g_core::rtp::CaptureTimeExtensionIds;
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    Dim, ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, Rate, VideoCodec, ANY_CHANNELS, ANY_SAMPLE_RATE,
};

use crate::bytestream::{carried_bytestream_caps, datagram_chunk, is_packet_encoding};
use crate::filesink::io_err;
use crate::flexfec::FlexFecEncoder;
use crate::opusparse::is_opus_config;
use crate::rtcp::{self, RtcpPacket};
use crate::rtpcapturetime::{
    get_capture_time_prop, set_capture_time_prop, CaptureClock, ABS_CAPTURE_TIME_ID_PROPERTY,
    NTP_64_ID_PROPERTY,
};
use crate::rtpdepay::RtpEncoding;
use crate::rtpklv::rtp_timestamp_at_clock;
use crate::rtppay::{RtpH264Packetizer, RtpOpusPacketizer};
use crate::rtx::{self, SentPackets};
#[cfg(not(windows))]
use crate::udpsocket::set_multicast_loop;
use crate::udpsocket::{
    bind_udp_socket, comma_list, set_multicast_ttl, unspecified_address, MulticastJoin, UdpBind,
};
use crate::ulpfec::{FecEncoder, InterleavedFecEncoder};

#[derive(Debug)]
enum RtpPacketizer {
    H264(RtpH264Packetizer),
    Opus(RtpOpusPacketizer),
}

impl RtpPacketizer {
    fn encoding(&self) -> RtpEncoding {
        match self {
            RtpPacketizer::H264(_) => RtpEncoding::H264,
            RtpPacketizer::Opus(_) => RtpEncoding::Opus,
        }
    }

    // wraps the u32 RTP field as the protocol expects
    fn rtp_timestamp(&self, pts_ns: u64) -> u32 {
        rtp_timestamp_at_clock(pts_ns, u64::from(self.encoding().clock_rate_hz()))
    }

    fn packetize(
        &mut self,
        unit: &[u8],
        rtp_timestamp: u32,
        capture_time_ids: CaptureTimeExtensionIds,
        capture_ntp: u64,
    ) -> Vec<Vec<u8>> {
        match self {
            RtpPacketizer::H264(packetizer) => packetizer.packetize_with_capture_time(
                unit,
                rtp_timestamp,
                capture_time_ids,
                capture_ntp,
            ),
            // a demuxer's OpusHead / OpusTags frames describe the stream, they are not audio
            RtpPacketizer::Opus(_) if is_opus_config(unit) => Vec::new(),
            RtpPacketizer::Opus(packetizer) => packetizer.packetize_with_capture_time(
                unit,
                rtp_timestamp,
                capture_time_ids,
                capture_ntp,
            ),
        }
    }
}

/// FEC mode for the sink: off, single-level ULPFEC (one repair per contiguous
/// group, recovers one loss per group), interleaved ULPFEC (column repairs
/// recovering a burst), or FlexFEC (RFC 8627, a wide-mask repair on a dedicated
/// FEC SSRC protecting more than 16 packets).
#[derive(Debug)]
enum FecMode {
    None,
    Single(FecEncoder),
    Interleaved(InterleavedFecEncoder),
    FlexFec(FlexFecEncoder),
}

/// Which FEC scheme the sink runs, chosen by the `fec-mode` property (or a
/// builder). `columns`/`rows` describe the protection block: `columns` is the
/// row length L (ULPFEC/FlexFEC group, or the interleave stride); `rows` is the
/// depth D (`1` = 1-D, no column repairs). The remaining knobs are the FEC
/// stream's payload type and SSRC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FecKind {
    None,
    Ulpfec,
    UlpfecInterleaved,
    FlexFec,
}

#[derive(Debug, Clone, Copy)]
struct FecConfig {
    kind: FecKind,
    columns: usize,
    rows: usize,
    pt: u8,
    ssrc: u32,
}

/// Default protection block width (ULPFEC/FlexFEC group / interleave stride).
const DEFAULT_FEC_COLUMNS: usize = 4;

impl Default for FecConfig {
    fn default() -> Self {
        Self {
            kind: FecKind::None,
            columns: DEFAULT_FEC_COLUMNS,
            rows: 1,
            pt: 0,
            ssrc: 0,
        }
    }
}

impl FecConfig {
    /// Build the encoder for the configured scheme (called at `configure_pipeline`
    /// once all knobs are set, in any order). The per-scheme clamps live in the
    /// encoders (`FlexFecEncoder` bounds the group / rows to the mask width).
    fn build(&self) -> FecMode {
        match self.kind {
            FecKind::None => FecMode::None,
            FecKind::Ulpfec => FecMode::Single(FecEncoder::new(self.columns, self.pt, self.ssrc)),
            FecKind::UlpfecInterleaved => FecMode::Interleaved(InterleavedFecEncoder::new(
                self.rows,
                self.columns,
                self.pt,
                self.ssrc,
            )),
            FecKind::FlexFec => {
                let enc = FlexFecEncoder::new(self.columns, self.pt, self.ssrc);
                let enc = if self.rows > 1 {
                    enc.with_rows(self.rows)
                } else {
                    enc
                };
                FecMode::FlexFec(enc)
            }
        }
    }

    fn mode_str(&self) -> &'static str {
        match self.kind {
            FecKind::None => "none",
            FecKind::Ulpfec => "ulpfec",
            FecKind::UlpfecInterleaved => "ulpfec-interleaved",
            FecKind::FlexFec => "flexfec",
        }
    }
}

/// Default dynamic RTP payload type for H.264.
const DEFAULT_PAYLOAD_TYPE: u8 = 96;
/// Default max RTP payload bytes, leaving headroom under a 1500-byte MTU.
const DEFAULT_MAX_PAYLOAD: usize = 1400;
/// Default depth of the retransmission history (recently sent packets kept for
/// NACK-triggered resend).
const DEFAULT_RETX_CAPACITY: usize = 1024;
/// gst `udpsink ttl-mc` default: a multicast datagram stays on the local link.
const DEFAULT_MULTICAST_TTL: u32 = 1;
/// gst `udpsink auto-multicast` default: join a multicast destination group.
const DEFAULT_AUTO_MULTICAST: bool = true;
/// gst `udpsink loop` default: other sockets on this host get the sent multicast.
#[cfg(not(windows))]
const DEFAULT_MULTICAST_LOOP: bool = true;
/// Separator between the `host:port` entries of the `clients` property.
const CLIENTS_SEPARATOR: &str = ",";

/// The H.264-at-any-geometry caps the sink accepts. Geometry rides in-band in
/// the SPS, so the sink imposes no concrete dimensions.
fn h264_any() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

fn opus_any() -> Caps {
    Caps::Audio {
        format: AudioFormat::Opus,
        channels: ANY_CHANNELS,
        sample_rate: ANY_SAMPLE_RATE,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

/// Everything the sink takes: H.264 or Opus to RTP-payload, or a byte stream to
/// send as raw datagrams. H.264 leads, so an ambiguous solve keeps the RTP path.
fn accepted_caps() -> CapsSet {
    let mut alternatives = Vec::from([h264_any(), opus_any()]);
    alternatives.extend(carried_bytestream_caps());
    CapsSet::from_alternatives(alternatives)
}

/// Parse the gst `multiudpsink clients` syntax, `host:port,host:port`. A name is
/// resolved here rather than at send time, so a bad entry fails the property set.
fn parse_clients(text: &str) -> Result<Vec<SocketAddr>, PropError> {
    let mut clients = Vec::new();
    for entry in text
        .split(CLIENTS_SEPARATOR)
        .map(str::trim)
        .filter(|e| !e.is_empty())
    {
        let addr = entry
            .to_socket_addrs()
            .map_err(|_| PropError::Value)?
            .next()
            .ok_or(PropError::Value)?;
        clients.push(addr);
    }
    Ok(clients)
}

fn render_clients(clients: &[SocketAddr]) -> String {
    clients
        .iter()
        .map(|c| c.to_string())
        .collect::<Vec<_>>()
        .join(CLIENTS_SEPARATOR)
}

/// # Example
///
/// ```no_run
/// use std::net::SocketAddr;
///
/// use g2g_plugins::udpsink::UdpSink;
///
/// let sink = UdpSink::new("127.0.0.1:5004".parse::<SocketAddr>().unwrap())
///     .with_rtp(96, 0x1234_5678)
///     .with_max_payload(1200);
/// ```
#[derive(Debug)]
pub struct UdpSink {
    dest: SocketAddr,
    payload_type: u8,
    ssrc: u32,
    max_payload: usize,
    packetizer: Option<RtpPacketizer>,
    // Bound synchronously in `configure_pipeline` (no runtime needed); wrapped
    // into the tokio socket lazily on first `process`, where a runtime context
    // is guaranteed (`UdpSocket::from_std` requires one).
    std_socket: Option<StdUdpSocket>,
    socket: Option<tokio::net::UdpSocket>,
    /// Honor RTPFB NACK by resending from the retransmission history.
    retransmit: bool,
    /// RFC 4588 RTX: when set, NACK resends are wrapped in this `(payload type,
    /// SSRC)` with the original sequence prepended, instead of a plain resend.
    rtx: Option<(u8, u32)>,
    /// Sequence counter for the RTX stream (its own numbering space).
    rtx_seq: u16,
    /// FEC scheme + block geometry, settable via builders or the `fec-*`
    /// properties. The encoder ([`fec`](Self::fec)) is built from this at
    /// `configure_pipeline`, so properties set in any order all take effect.
    fec_config: FecConfig,
    /// RFC 5109 ULPFEC / RFC 8627 FlexFEC encoder, built from
    /// [`fec_config`](Self::fec_config): emits repair packets for latency-free
    /// loss recovery (independent of NACK/RTX). Single-level recovers one loss per
    /// group; interleaved / 2-D recovers a burst of consecutive losses.
    fec: FecMode,
    /// Recently sent packets by sequence, capped at
    /// [`retx_cap`](Self::retx_cap). Resent on a matching NACK.
    retx_buf: SentPackets<Vec<u8>>,
    retx_cap: usize,
    /// RFC 3550 sender reports: emit an RTCP SR at most this often (ns) on the
    /// RTP/RTCP-muxed socket, so a receiver can sync this SSRC's RTP clock to
    /// wall time. `None` disables them (the default; SR is a session concern a
    /// caller opts into via [`with_rtcp_sender_reports`](Self::with_rtcp_sender_reports)).
    rtcp_sr_interval_ns: Option<u64>,
    last_sr_ns: u64,
    /// Media packets / payload octets sent on `ssrc` (the SR sender counters;
    /// FEC and RTX ride other SSRCs and do not count here). Wrap as RFC fields.
    sender_counters: rtcp::SenderCounters,
    /// The most recent media RTP timestamp, reported in the SR alongside NTP now.
    last_rtp_ts: Option<u32>,
    /// Extra destinations from the `clients` property. Non-empty replaces the
    /// single `dest`, the way gst `multiudpsink` works.
    clients: Vec<SocketAddr>,
    /// Join a multicast destination group.
    auto_multicast: bool,
    /// `ttl-mc`, the hop count a multicast datagram gets.
    multicast_ttl: u32,
    #[cfg(not(windows))]
    multicast_loop: bool,
    multicast_ifaces: Vec<String>,
    bind_port: u16,
    /// Set from the negotiated caps: raw datagram mode carrying this container.
    /// `None` is the RTP payloader path.
    bytestream: Option<ByteStreamEncoding>,
    packets_sent: u64,
    bytes_sent: u64,
    frames_sent: u64,
    retransmits_sent: u64,
    sender_reports_sent: u64,
    eos_seen: bool,
    capture_time_ids: CaptureTimeExtensionIds,
    capture_clock: CaptureClock,
}

impl UdpSink {
    pub fn new(dest: SocketAddr) -> Self {
        Self {
            dest,
            payload_type: DEFAULT_PAYLOAD_TYPE,
            ssrc: 0,
            max_payload: DEFAULT_MAX_PAYLOAD,
            packetizer: None,
            std_socket: None,
            socket: None,
            retransmit: true,
            rtx: None,
            rtx_seq: 0,
            fec_config: FecConfig::default(),
            fec: FecMode::None,
            retx_buf: SentPackets::default(),
            retx_cap: DEFAULT_RETX_CAPACITY,
            clients: Vec::new(),
            auto_multicast: DEFAULT_AUTO_MULTICAST,
            multicast_ttl: DEFAULT_MULTICAST_TTL,
            #[cfg(not(windows))]
            multicast_loop: DEFAULT_MULTICAST_LOOP,
            multicast_ifaces: Vec::new(),
            bind_port: 0,
            bytestream: None,
            rtcp_sr_interval_ns: None,
            last_sr_ns: 0,
            sender_counters: rtcp::SenderCounters::default(),
            last_rtp_ts: None,
            packets_sent: 0,
            bytes_sent: 0,
            frames_sent: 0,
            retransmits_sent: 0,
            sender_reports_sent: 0,
            eos_seen: false,
            capture_time_ids: CaptureTimeExtensionIds::default(),
            capture_clock: CaptureClock::default(),
        }
    }

    pub fn with_capture_time_extensions(mut self, ids: CaptureTimeExtensionIds) -> Self {
        self.capture_time_ids = ids;
        self
    }

    /// Set the RTP payload type (commonly 96..=127) and the synchronization
    /// source identifier carried in every packet.
    pub fn with_rtp(mut self, payload_type: u8, ssrc: u32) -> Self {
        self.payload_type = payload_type;
        self.ssrc = ssrc;
        self
    }

    /// Max payload bytes per datagram; larger H.264 NALs fragment into FU-A, and
    /// a raw byte stream is split (MPEG-TS on whole 188-byte packets).
    pub fn with_max_payload(mut self, bytes: usize) -> Self {
        self.max_payload = bytes;
        self
    }

    /// Send every datagram to each of these destinations instead of the single
    /// `host`:`port`, the gst `multiudpsink` fan-out. An empty list restores it.
    pub fn with_clients(mut self, clients: Vec<SocketAddr>) -> Self {
        self.clients = clients;
        self
    }

    /// Join a multicast destination group (default on) and set the multicast hop
    /// count sent datagrams get (gst `ttl-mc`, default 1).
    pub fn with_multicast(mut self, auto_join: bool, ttl: u32) -> Self {
        self.auto_multicast = auto_join;
        self.multicast_ttl = ttl;
        self
    }

    /// Enable/disable NACK-triggered retransmission and size the history of
    /// recently sent packets kept for resend. Default: on, 1024 packets.
    pub fn with_retransmit(mut self, enabled: bool, capacity: usize) -> Self {
        self.retransmit = enabled;
        self.retx_cap = capacity.max(1);
        self
    }

    /// Send NACK resends as RFC 4588 RTX packets on `rtx_payload_type` /
    /// `rtx_ssrc` (the original sequence is prepended) instead of a plain
    /// same-stream resend. The receiver must be told the same `apt` mapping.
    pub fn with_rtx(mut self, rtx_payload_type: u8, rtx_ssrc: u32) -> Self {
        self.rtx = Some((rtx_payload_type & 0x7F, rtx_ssrc));
        self
    }

    /// Emit an RFC 5109 ULPFEC repair packet every `group` media packets on
    /// `fec_payload_type` / `fec_ssrc`, recovering a single per-group loss at the
    /// receiver with no round trip. Complements (does not replace) NACK/RTX.
    pub fn with_fec(mut self, group: usize, fec_payload_type: u8, fec_ssrc: u32) -> Self {
        self.fec_config = FecConfig {
            kind: FecKind::Ulpfec,
            columns: group,
            rows: 1,
            pt: fec_payload_type & 0x7F,
            ssrc: fec_ssrc,
        };
        self
    }

    /// Emit interleaved (column) ULPFEC over a `rows * stride` block on
    /// `fec_payload_type` / `fec_ssrc`: `stride` repair packets per block,
    /// recovering a burst of up to `stride` consecutive losses (`rows * stride`
    /// is capped at 16). The burst-loss counterpart of [`with_fec`](Self::with_fec).
    pub fn with_interleaved_fec(
        mut self,
        rows: usize,
        stride: usize,
        fec_payload_type: u8,
        fec_ssrc: u32,
    ) -> Self {
        self.fec_config = FecConfig {
            kind: FecKind::UlpfecInterleaved,
            columns: stride,
            rows,
            pt: fec_payload_type & 0x7F,
            ssrc: fec_ssrc,
        };
        self
    }

    /// Emit an RFC 8627 FlexFEC repair every `group` media packets on
    /// `fec_payload_type` / `fec_ssrc` (a dedicated FEC stream). One repair
    /// protects up to 109 packets via the variable-length mask, beyond ULPFEC's
    /// 16; recovers a single loss per group at the receiver with no round trip.
    pub fn with_flexfec(mut self, group: usize, fec_payload_type: u8, fec_ssrc: u32) -> Self {
        self.fec_config = FecConfig {
            kind: FecKind::FlexFec,
            columns: group,
            rows: 1,
            pt: fec_payload_type & 0x7F,
            ssrc: fec_ssrc,
        };
        self
    }

    /// Two-dimensional FlexFEC: row repairs every `group` packets plus
    /// column repairs at stride `group` over a `group` x `rows` block, so a burst
    /// of up to `group` consecutive losses is recoverable (the multi-level burst
    /// counterpart of [`with_flexfec`](Self::with_flexfec)).
    pub fn with_flexfec_2d(
        mut self,
        group: usize,
        rows: usize,
        fec_payload_type: u8,
        fec_ssrc: u32,
    ) -> Self {
        self.fec_config = FecConfig {
            kind: FecKind::FlexFec,
            columns: group,
            rows,
            pt: fec_payload_type & 0x7F,
            ssrc: fec_ssrc,
        };
        self
    }

    /// Emit an RFC 3550 RTCP sender report every `interval_ms` on the RTP socket
    /// (RTP/RTCP-muxed): it carries the NTP wall time, the matching RTP timestamp,
    /// and this SSRC's packet / octet counts, so a receiver can map the RTP clock
    /// to wall time (the basis of inter-stream, e.g. A/V, synchronization). Off by
    /// default. A receiver disambiguates SR from media by RTCP payload type.
    pub fn with_rtcp_sender_reports(mut self, interval_ms: u64) -> Self {
        self.rtcp_sr_interval_ns = Some(interval_ms.saturating_mul(1_000_000));
        self
    }

    /// RTCP sender reports emitted so far.
    pub fn sender_reports_sent(&self) -> u64 {
        self.sender_reports_sent
    }

    /// Retransmitted packets sent in response to NACK feedback.
    pub fn retransmits_sent(&self) -> u64 {
        self.retransmits_sent
    }

    pub fn packets_sent(&self) -> u64 {
        self.packets_sent
    }

    pub fn bytes_sent(&self) -> u64 {
        self.bytes_sent
    }

    pub fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    pub fn eos_seen(&self) -> bool {
        self.eos_seen
    }

    /// Where each datagram goes: the `clients` list when set, else `host`:`port`.
    fn destinations(&self) -> &[SocketAddr] {
        if self.clients.is_empty() {
            core::slice::from_ref(&self.dest)
        } else {
            &self.clients
        }
    }

    /// Send one datagram to every destination, returning how many it reached.
    /// The single-destination socket is connected, so it uses `send`.
    async fn send_datagram(&self, bytes: &[u8]) -> Result<u64, G2gError> {
        let socket = self.socket.as_ref().ok_or(G2gError::NotConfigured)?;
        if self.clients.is_empty() {
            return match socket.send(bytes).await {
                Ok(_) => Ok(1),
                // linux fails the connected socket's next send with an earlier ICMP port unreachable, without sending it
                Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
                    socket.send(bytes).await.map_err(io_err)?;
                    Ok(1)
                }
                Err(error) => Err(io_err(error)),
            };
        }
        for client in &self.clients {
            socket.send_to(bytes, client).await.map_err(io_err)?;
        }
        Ok(self.clients.len() as u64)
    }

    fn ensure_socket(&mut self) -> Result<(), G2gError> {
        if self.socket.is_none() {
            let std = self.std_socket.take().ok_or(G2gError::NotConfigured)?;
            self.socket = Some(tokio::net::UdpSocket::from_std(std).map_err(io_err)?);
        }
        Ok(())
    }

    /// Drain any pending RTCP (RTP/RTCP-muxed on the send socket) without
    /// blocking, and retransmit every requested-and-still-buffered packet.
    /// Returns the number of packets resent.
    async fn service_nacks(&mut self) -> Result<u64, G2gError> {
        let mut requested: Vec<u16> = Vec::new();
        let mut rb = [0u8; 1500];
        let socket = self.socket.as_ref().ok_or(G2gError::NotConfigured)?;
        loop {
            match socket.try_recv_from(&mut rb) {
                Ok((0, _)) => break,
                // linux delivers only the peer's datagrams to the connected single-destination socket
                Ok((_, from)) if !self.clients.is_empty() && !self.clients.contains(&from) => {}
                Ok((n, _)) => {
                    for p in rtcp::parse_compound(&rb[..n]) {
                        if let RtcpPacket::Nack {
                            media_ssrc,
                            missing,
                            ..
                        } = p
                        {
                            if media_ssrc == self.ssrc {
                                requested.extend(missing);
                            }
                        }
                    }
                }
                // WouldBlock (no more datagrams) or a transient error: stop.
                Err(_) => break,
            }
        }
        requested.sort_unstable();
        requested.dedup();
        // taken out so the resend loop can send while reading it
        let history = core::mem::take(&mut self.retx_buf);
        let resent = self.resend(&history, &requested).await;
        self.retx_buf = history;
        resent
    }

    async fn resend(
        &mut self,
        history: &SentPackets<Vec<u8>>,
        requested: &[u16],
    ) -> Result<u64, G2gError> {
        let mut resent = 0u64;
        for pkt in requested.iter().filter_map(|seq| history.get(*seq)) {
            resent += 1;
            // RFC 4588: wrap the resend in an RTX packet (own sequence space),
            // else resend the original packet verbatim.
            // PT 0 means "not configured" (the property half-set state), never
            // a real RTX stream.
            if let Some((rtx_pt, rtx_ssrc)) = self.rtx.filter(|(pt, _)| *pt != 0) {
                if let Some(wrapped) = rtx::build_rtx_packet(pkt, rtx_pt, rtx_ssrc, self.rtx_seq) {
                    self.rtx_seq = self.rtx_seq.wrapping_add(1);
                    self.send_datagram(&wrapped).await?;
                    continue;
                }
            }
            self.send_datagram(pkt).await?;
        }
        Ok(resent)
    }
}

impl AsyncElement for UdpSink {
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
        // A byte stream goes out verbatim; everything else is RTP-payloaded
        // H.264 or Opus.
        if matches!(upstream_caps, Caps::ByteStream { .. }) {
            return Ok(upstream_caps.clone());
        }
        upstream_caps
            .intersect(&h264_any())
            .or_else(|_| upstream_caps.intersect(&opus_any()))
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(accepted_caps())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.intercept_caps(absolute_caps)?;
        // receivers drop rtp packets whose sequence number restarts under the same ssrc
        if self.std_socket.is_some() || self.socket.is_some() {
            return Ok(ConfigureOutcome::Accepted);
        }
        match absolute_caps {
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            } => {
                self.bytestream = None;
                self.packetizer = Some(RtpPacketizer::H264(
                    RtpH264Packetizer::new(self.payload_type, self.ssrc)
                        .with_max_payload(self.max_payload),
                ));
                self.fec = self.fec_config.build();
            }
            Caps::Audio {
                format: AudioFormat::Opus,
                ..
            } => {
                self.bytestream = None;
                self.packetizer = Some(RtpPacketizer::Opus(RtpOpusPacketizer::new(
                    self.payload_type,
                    self.ssrc,
                )));
                self.fec = self.fec_config.build();
            }
            Caps::ByteStream { encoding } => self.bytestream = Some(*encoding),
            _ => return Err(G2gError::CapsMismatch),
        }
        // a fixed bind-port is free again only once its last socket closes
        self.std_socket = None;
        self.socket = None;
        let joins: Vec<MulticastJoin> = self
            .destinations()
            .iter()
            .filter(|dest| self.auto_multicast && dest.ip().is_multicast())
            .map(|dest| MulticastJoin {
                group: dest.ip(),
                sources: &[],
            })
            .collect();
        let first_destination = self.destinations()[0];
        let socket = bind_udp_socket(UdpBind {
            local: unspecified_address(first_destination, self.bind_port),
            ifaces: &self.multicast_ifaces,
            multicast: &joins,
            reuse: false,
        })
        .map_err(io_err)?;
        set_multicast_ttl(&socket, first_destination.ip(), self.multicast_ttl).map_err(io_err)?;
        // windows applies IP_MULTICAST_LOOP to the receiving socket, so udpsrc has `loop` there
        #[cfg(not(windows))]
        set_multicast_loop(&socket, first_destination.ip(), self.multicast_loop).map_err(io_err)?;
        socket.set_nonblocking(true).map_err(io_err)?;
        // One destination gets a connected socket, so the RTP path can read the
        // peer's RTCP back off it; a client list has no single peer.
        if self.clients.is_empty() {
            socket.connect(&self.dest.into()).map_err(io_err)?;
        }
        self.std_socket = Some(socket.into());
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "UDP sink",
            "Sink/Network",
            "Sends RTP H.264 or Opus over UDP honoring NACK retransmit, or a byte stream as raw datagrams",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new("host", PropKind::Str, "destination host (IP to send to)")
                .with_default("127.0.0.1"),
            PropertySpec::new("port", PropKind::Uint, "destination UDP port")
                .with_range("0", "65535"),
            PropertySpec::new(
                "payload-type",
                PropKind::Uint,
                "RTP payload type (96..=127)",
            )
            .with_range("0", "127"),
            PropertySpec::new("ssrc", PropKind::Uint, "RTP synchronization source id"),
            PropertySpec::new("fec-mode", PropKind::Str, "forward error correction scheme")
                .with_default("none")
                .with_enum_values("none | off | ulpfec | ulpfec-interleaved | flexfec"),
            PropertySpec::new(
                "fec-columns",
                PropKind::Uint,
                "FEC block row length L (ULPFEC/FlexFEC group, or interleave stride)",
            )
            .with_default("4")
            .with_range("1", "109"),
            PropertySpec::new(
                "fec-rows",
                PropKind::Uint,
                "FEC block depth D (1 = 1-D row repairs only; >1 adds column repairs)",
            )
            .with_default("1")
            .with_range("1", "109"),
            PropertySpec::new(
                "fec-payload-type",
                PropKind::Uint,
                "RTP payload type of the FEC repair stream (0..=127)",
            )
            .with_range("0", "127"),
            PropertySpec::new("fec-ssrc", PropKind::Uint, "SSRC of the FEC repair stream"),
            PropertySpec::new(
                "max-payload",
                PropKind::Uint,
                "max payload bytes per datagram; larger NALs fragment into FU-A, a byte stream is split (MPEG-TS on whole 188-byte packets)",
            )
            .with_default("1400")
            .with_range("1", "65507"),
            PropertySpec::new(
                "clients",
                PropKind::Str,
                "comma separated host:port destinations; when set it replaces host/port",
            )
            .with_default(""),
            PropertySpec::new(
                "auto-multicast",
                PropKind::Bool,
                "join the group of a multicast destination",
            )
            .with_default("true"),
            PropertySpec::new(
                "ttl-mc",
                PropKind::Uint,
                "multicast time-to-live of the sent datagrams",
            )
            .with_default("1")
            .with_range("0", "255"),
            #[cfg(not(windows))]
            PropertySpec::new(
                "loop",
                PropKind::Bool,
                "deliver the sent multicast to sockets on this host",
            )
            .with_default("true"),
            PropertySpec::new(
                "multicast-iface",
                PropKind::Str,
                "comma-separated network interfaces to join the multicast group on",
            ),
            PropertySpec::new(
                "bind-port",
                PropKind::Uint,
                "local UDP port to send from, 0 for any",
            )
            .with_default("0")
            .with_range("0", "65535"),
            PropertySpec::new(
                "retransmit",
                PropKind::Bool,
                "honor RTPFB Generic NACK by resending from the packet history",
            )
            .with_default("true"),
            PropertySpec::new(
                "retx-capacity",
                PropKind::Uint,
                "recently sent packets kept for NACK resend",
            )
            .with_default("1024")
            .with_range("1", "1048576"),
            PropertySpec::new(
                "rtcp-sr-interval",
                PropKind::Uint,
                "RTCP sender-report interval in milliseconds (0 = off)",
            )
            .with_default("0"),
            PropertySpec::new(
                "rtx-payload-type",
                PropKind::Uint,
                "RFC 4588 RTX stream payload type for NACK resends (0 = plain resend)",
            )
            .with_default("0")
            .with_range("0", "127"),
            PropertySpec::new("rtx-ssrc", PropKind::Uint, "SSRC of the RTX stream"),
            ABS_CAPTURE_TIME_ID_PROPERTY,
            NTP_64_ID_PROPERTY,
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(r) = crate::netprop::set_addr_prop(&mut self.dest, "host", name, &value) {
            return r;
        }
        if let Some(r) = set_capture_time_prop(&mut self.capture_time_ids, name, &value) {
            return r;
        }
        match name {
            "payload-type" => {
                let pt = value.as_uint().ok_or(PropError::Type)?;
                if pt > 127 {
                    return Err(PropError::Value);
                }
                self.payload_type = pt as u8;
                Ok(())
            }
            "ssrc" => {
                self.ssrc = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "clients" => {
                self.clients = parse_clients(value.as_str().ok_or(PropError::Type)?)?;
                Ok(())
            }
            "auto-multicast" => {
                self.auto_multicast = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            #[cfg(not(windows))]
            "loop" => {
                self.multicast_loop = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "multicast-iface" => {
                self.multicast_ifaces = comma_list(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "bind-port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                self.bind_port = u16::try_from(port).map_err(|_| PropError::Value)?;
                Ok(())
            }
            "ttl-mc" => {
                let ttl = value.as_uint().ok_or(PropError::Type)?;
                if ttl > u8::MAX as u64 {
                    return Err(PropError::Value);
                }
                self.multicast_ttl = ttl as u32;
                Ok(())
            }
            "fec-mode" => {
                self.fec_config.kind = match value.as_str().ok_or(PropError::Type)? {
                    "none" | "off" => FecKind::None,
                    "ulpfec" => FecKind::Ulpfec,
                    "ulpfec-interleaved" => FecKind::UlpfecInterleaved,
                    "flexfec" => FecKind::FlexFec,
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            "fec-columns" => {
                let c = value.as_uint().ok_or(PropError::Type)?;
                if !(1..=109).contains(&c) {
                    return Err(PropError::Value);
                }
                self.fec_config.columns = c as usize;
                Ok(())
            }
            "fec-rows" => {
                let r = value.as_uint().ok_or(PropError::Type)?;
                if !(1..=109).contains(&r) {
                    return Err(PropError::Value);
                }
                self.fec_config.rows = r as usize;
                Ok(())
            }
            "fec-payload-type" => {
                let pt = value.as_uint().ok_or(PropError::Type)?;
                if pt > 127 {
                    return Err(PropError::Value);
                }
                self.fec_config.pt = pt as u8;
                Ok(())
            }
            "fec-ssrc" => {
                self.fec_config.ssrc = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "max-payload" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                if !(1..=65_507).contains(&bytes) {
                    return Err(PropError::Value);
                }
                self.max_payload = bytes as usize;
                Ok(())
            }
            "retransmit" => {
                self.retransmit = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "retx-capacity" => {
                let cap = value.as_uint().ok_or(PropError::Type)?;
                if cap == 0 {
                    return Err(PropError::Value);
                }
                self.retx_cap = cap.min(1 << 20) as usize;
                Ok(())
            }
            "rtcp-sr-interval" => {
                let ms = value.as_uint().ok_or(PropError::Type)?;
                self.rtcp_sr_interval_ns = (ms != 0).then(|| ms * 1_000_000);
                Ok(())
            }
            // rtx needs both legs; either may be set first (the other leg keeps
            // its current value), and rtx-payload-type=0 disables RTX.
            "rtx-payload-type" => {
                let pt = value.as_uint().ok_or(PropError::Type)?;
                if pt > 127 {
                    return Err(PropError::Value);
                }
                self.rtx = match pt {
                    0 => None,
                    _ => Some((pt as u8, self.rtx.map(|(_, s)| s).unwrap_or(0))),
                };
                Ok(())
            }
            "rtx-ssrc" => {
                let ssrc = value.as_uint().ok_or(PropError::Type)? as u32;
                let pt = self.rtx.map(|(p, _)| p).unwrap_or(0);
                self.rtx = Some((pt, ssrc));
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(v) = crate::netprop::get_addr_prop(&self.dest, "host", name) {
            return Some(v);
        }
        if let Some(v) = get_capture_time_prop(&self.capture_time_ids, name) {
            return Some(v);
        }
        match name {
            "payload-type" => Some(PropValue::Uint(self.payload_type as u64)),
            "ssrc" => Some(PropValue::Uint(self.ssrc as u64)),
            "clients" => Some(PropValue::Str(render_clients(&self.clients))),
            "auto-multicast" => Some(PropValue::Bool(self.auto_multicast)),
            "ttl-mc" => Some(PropValue::Uint(self.multicast_ttl as u64)),
            #[cfg(not(windows))]
            "loop" => Some(PropValue::Bool(self.multicast_loop)),
            "multicast-iface" => Some(PropValue::Str(self.multicast_ifaces.join(","))),
            "bind-port" => Some(PropValue::Uint(u64::from(self.bind_port))),
            "fec-mode" => Some(PropValue::Str(self.fec_config.mode_str().into())),
            "fec-columns" => Some(PropValue::Uint(self.fec_config.columns as u64)),
            "fec-rows" => Some(PropValue::Uint(self.fec_config.rows as u64)),
            "fec-payload-type" => Some(PropValue::Uint(self.fec_config.pt as u64)),
            "fec-ssrc" => Some(PropValue::Uint(self.fec_config.ssrc as u64)),
            "max-payload" => Some(PropValue::Uint(self.max_payload as u64)),
            "retransmit" => Some(PropValue::Bool(self.retransmit)),
            "retx-capacity" => Some(PropValue::Uint(self.retx_cap as u64)),
            "rtcp-sr-interval" => Some(PropValue::Uint(
                self.rtcp_sr_interval_ns.unwrap_or(0) / 1_000_000,
            )),
            "rtx-payload-type" => {
                Some(PropValue::Uint(self.rtx.map(|(p, _)| p).unwrap_or(0) as u64))
            }
            "rtx-ssrc" => Some(PropValue::Uint(self.rtx.map(|(_, s)| s).unwrap_or(0) as u64)),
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
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if let Some(encoding) = self.bytestream {
                        self.ensure_socket()?;
                        if is_packet_encoding(encoding) {
                            let reached = self.send_datagram(slice).await?;
                            self.packets_sent += reached;
                            self.bytes_sent += reached * slice.len() as u64;
                            self.frames_sent += 1;
                            return Ok(());
                        }
                        let chunk = datagram_chunk(encoding, self.max_payload);
                        let mut sent = 0u64;
                        let mut bytes = 0u64;
                        for datagram in slice.chunks(chunk) {
                            let reached = self.send_datagram(datagram).await?;
                            sent += reached;
                            bytes += reached * datagram.len() as u64;
                        }
                        self.packets_sent += sent;
                        self.bytes_sent += bytes;
                        self.frames_sent += 1;
                        return Ok(());
                    }
                    let capture_ntp = if self.capture_time_ids.is_empty() {
                        0
                    } else {
                        self.capture_clock.capture_ntp(&frame)
                    };
                    let packetizer = self.packetizer.as_mut().ok_or(G2gError::NotConfigured)?;
                    let timestamp = packetizer.rtp_timestamp(frame.timing.pts_ns);
                    let packets =
                        packetizer.packetize(slice, timestamp, self.capture_time_ids, capture_ntp);
                    if packets.is_empty() {
                        return Ok(());
                    }
                    self.last_rtp_ts = Some(timestamp);
                    self.ensure_socket()?;
                    // Generate any ULPFEC repair packets for the just-built media
                    // (before the borrow of `self.socket` below).
                    let mut fec_packets = Vec::new();
                    match &mut self.fec {
                        FecMode::None => {}
                        FecMode::Single(enc) => {
                            for pkt in &packets {
                                if let Some(repair) = enc.push(pkt) {
                                    fec_packets.push(repair);
                                }
                            }
                        }
                        // Interleaved emits a batch of column repairs per block.
                        FecMode::Interleaved(enc) => {
                            for pkt in &packets {
                                fec_packets.extend(enc.push(pkt));
                            }
                        }
                        // FlexFec emits the due row repair, plus a batch of
                        // column repairs when a 2-D block completes.
                        FecMode::FlexFec(enc) => {
                            for pkt in &packets {
                                fec_packets.extend(enc.push(pkt));
                            }
                        }
                    }
                    let mut sent = 0u64;
                    let mut bytes = 0u64;
                    for pkt in &packets {
                        let reached = self.send_datagram(pkt).await?;
                        sent += reached;
                        bytes += reached * pkt.len() as u64;
                        self.sender_counters.count(pkt);
                    }
                    // Repair packets follow the media they protect.
                    for repair in &fec_packets {
                        let reached = self.send_datagram(repair).await?;
                        sent += reached;
                        bytes += reached * repair.len() as u64;
                    }
                    // Keep each sent packet in the bounded retransmission history,
                    // keyed by its RTP sequence, for NACK-triggered resend.
                    if self.retransmit {
                        for pkt in packets {
                            let s = u16::from_be_bytes([pkt[2], pkt[3]]);
                            if self.retx_buf.len() >= self.retx_cap {
                                self.retx_buf.pop_oldest();
                            }
                            self.retx_buf.push(s, pkt);
                        }
                    }
                    self.packets_sent += sent;
                    self.bytes_sent += bytes;
                    self.frames_sent += 1;

                    // Service any NACK feedback that arrived (non-blocking),
                    // resending the requested sequences from the history.
                    if self.retransmit {
                        let resent = self.service_nacks().await?;
                        self.retransmits_sent += resent;
                    }

                    // Emit an RTCP sender report when due (rate-limited): NTP now
                    // paired with the last RTP timestamp lets a receiver map this
                    // SSRC's clock to wall time.
                    if let (Some(interval), Some(last_rtp_ts)) =
                        (self.rtcp_sr_interval_ns, self.last_rtp_ts)
                    {
                        let now = g2g_core::metrics::monotonic_ns();
                        if now.saturating_sub(self.last_sr_ns) >= interval {
                            let sr = self.sender_counters.sender_report(
                                self.ssrc,
                                rtcp::ntp_now(),
                                last_rtp_ts,
                            );
                            self.send_datagram(&sr).await?;
                            self.last_sr_ns = now;
                            self.sender_reports_sent += 1;
                        }
                    }
                }
                // RFC 3550 requires every compound RTCP packet, BYE included, to start with an SR or RR
                PipelinePacket::Eos => {
                    self.eos_seen = true;
                    let rtp_mode = self.bytestream.is_none() && self.packetizer.is_some();
                    if rtp_mode && self.rtcp_sr_interval_ns.is_some() {
                        self.ensure_socket()?;
                        // a sink that sent no RTP has no RTP time to pair with the wall clock
                        let mut goodbye = match self.last_rtp_ts {
                            Some(last_rtp_ts) => {
                                self.sender_reports_sent += 1;
                                self.sender_counters.sender_report(
                                    self.ssrc,
                                    rtcp::ntp_now(),
                                    last_rtp_ts,
                                )
                            }
                            None => rtcp::build_receiver_report(self.ssrc, &[]),
                        };
                        goodbye.extend(rtcp::build_bye(self.ssrc));
                        self.send_datagram(&goodbye).await?;
                    }
                }
                // A seek does not reset the RTP sequence: a receiver tracks loss
                // by gaps, so the numbering continues across the flush.
                PipelinePacket::Flush => self.capture_clock.restart(),
                // Geometry refinement lives in the in-band SPS, not in RTP.
                PipelinePacket::CapsChanged(_) => {}
                // Segment is control: ignored at sink.
                PipelinePacket::Segment(_) => {}
                // future PipelinePacket variants: no-op (terminal sink).
                _ => {}
            }
            Ok(())
        })
    }
}

impl PadTemplates for UdpSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(accepted_caps())])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h264(w: u32, h: u32) -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn rgba(w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format: g2g_core::RawVideoFormat::Rgba8,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    fn sink() -> UdpSink {
        UdpSink::new("127.0.0.1:5004".parse().unwrap())
    }

    #[test]
    fn intercept_narrows_h264_and_rejects_raw() {
        let s = sink();
        assert!(s.intercept_caps(&h264(640, 480)).is_ok());
        assert_eq!(
            s.intercept_caps(&rgba(640, 480)),
            Err(G2gError::CapsMismatch),
            "an RTP H.264 packetizer cannot take raw video"
        );
    }

    #[test]
    fn configure_rejects_non_h264_before_binding() {
        let mut s = sink();
        let err = s
            .configure_pipeline(&rgba(640, 480))
            .expect_err("non-h264 caps must be rejected");
        assert_eq!(err, G2gError::CapsMismatch);
        assert!(s.std_socket.is_none(), "no socket bound on a rejected caps");
    }

    #[tokio::test]
    async fn a_datagram_frame_leaves_whole_from_the_bind_port() {
        let receiver = StdUdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let bind_port = StdUdpSocket::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut s = UdpSink::new(receiver.local_addr().unwrap());
        s.set_property("bind-port", PropValue::Uint(u64::from(bind_port)))
            .unwrap();
        let datagram_caps = Caps::ByteStream {
            encoding: ByteStreamEncoding::Datagram,
        };
        s.configure_pipeline(&datagram_caps).unwrap();
        s.configure_pipeline(&datagram_caps)
            .expect("a second configure keeps the bound socket");
        let datagram: Vec<u8> = (0..DEFAULT_MAX_PAYLOAD * 2).map(|i| i as u8).collect();
        let frame = crate::testutil::frame(datagram.clone());
        s.process(
            PipelinePacket::DataFrame(frame),
            &mut crate::testutil::CollectSink::default(),
        )
        .await
        .unwrap();
        let mut received = alloc::vec![0u8; datagram.len() + 1];
        let (length, from) = receiver.recv_from(&mut received).unwrap();
        assert_eq!(from.port(), bind_port);
        assert_eq!(received[..length], datagram[..]);
    }

    #[tokio::test]
    async fn a_mid_stream_caps_change_keeps_the_rtp_sequence_going() {
        let receiver = StdUdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut s = UdpSink::new(receiver.local_addr().unwrap());
        let mut sequences = Vec::new();
        for caps in [h264(640, 480), h264(1280, 720)] {
            s.configure_pipeline(&caps).unwrap();
            let access_unit = alloc::vec![0, 0, 0, 1, 0x65, 0x88, 0x84];
            s.process(
                PipelinePacket::DataFrame(crate::testutil::frame(access_unit)),
                &mut crate::testutil::CollectSink::default(),
            )
            .await
            .unwrap();
            let mut packet = [0u8; 1500];
            let length = receiver.recv(&mut packet).unwrap();
            assert!(length > 4, "an RTP packet arrived");
            sequences.push(u16::from_be_bytes([packet[2], packet[3]]));
        }
        assert_eq!(sequences[1], sequences[0].wrapping_add(1));
    }

    #[test]
    fn rtp_timestamp_is_90khz_of_pts() {
        let h264 = RtpPacketizer::H264(RtpH264Packetizer::new(96, 0));
        assert_eq!(h264.rtp_timestamp(0), 0);
        // 1 second of pts -> 90000 ticks.
        assert_eq!(h264.rtp_timestamp(1_000_000_000), 90_000);
        // 1/30 s -> 3000 ticks, though the ns PTS is truncated just under it.
        assert_eq!(h264.rtp_timestamp(33_333_333), 3000);
    }

    #[test]
    fn opus_rtp_timestamp_is_48khz_of_pts() {
        let opus = RtpPacketizer::Opus(RtpOpusPacketizer::new(96, 0));
        // one 20 ms Opus frame -> 960 ticks
        assert_eq!(opus.rtp_timestamp(20_000_000), 960);
    }
}
