// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! UDP egress sink for RTP packets, one per frame, as `rtph264pay` /
//! `rtpopuspay` emit them, the send-side inverse of `RtspSrc`'s receive path.
//! Opt-in RFC 3550 sender reports (`with_rtcp_sender_reports`) let a receiver
//! sync the RTP clock to wall time, and with them on, EOS sends a final sender
//! report plus a BYE.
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

use g2g_core::rtp::RtpHeader;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropValue, PropertySpec,
};

use crate::bytestream::{carried_bytestream_caps, datagram_chunk, is_packet_encoding};
use crate::filesink::io_err;
use crate::flexfec::FlexFecEncoder;
use crate::rtcp::{self, RtcpPacket};
use crate::rtx::{self, SentPackets};
#[cfg(not(windows))]
use crate::udpsocket::set_multicast_loop;
use crate::udpsocket::{
    bind_udp_socket, comma_list, set_multicast_ttl, unspecified_address, MulticastJoin, UdpBind,
};
use crate::ulpfec::{FecEncoder, InterleavedFecEncoder};

// how the negotiated input maps onto datagrams
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatagramMapping {
    // one RTP packet per frame, with NACK resends, FEC and sender reports
    Rtp,
    OnePerFrame,
    Split(ByteStreamEncoding),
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

impl FecMode {
    // the repair packets due once `packet` joins its protection block
    fn protect(&mut self, packet: &[u8]) -> Vec<Vec<u8>> {
        match self {
            FecMode::None => Vec::new(),
            FecMode::Single(encoder) => encoder.push(packet).into_iter().collect(),
            FecMode::Interleaved(encoder) => encoder.push(packet),
            FecMode::FlexFec(encoder) => encoder.push(packet),
        }
    }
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

/// Default max datagram payload a byte stream is split to, leaving headroom under a 1500-byte MTU.
const DEFAULT_MAX_PAYLOAD: usize = 1400;
// checking the socket for NACK feedback after every packet costs a system call per packet
const NACK_POLL_INTERVAL_NS: u64 = 1_000_000;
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

/// Everything the sink takes: RTP packets, or a byte stream to send as raw datagrams.
fn accepted_caps() -> CapsSet {
    CapsSet::from_alternatives(carried_bytestream_caps())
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
///     .with_max_payload(1200);
/// ```
// the udpsink properties `UdpSink::set_property` handles, followed by the element's own entries
macro_rules! udpsink_property_table {
    ($($own:expr),* $(,)?) => {
        &[
            g2g_core::PropertySpec::new("host", g2g_core::PropKind::Str, "destination host (IP to send to)")
                .with_default("127.0.0.1"),
            g2g_core::PropertySpec::new("port", g2g_core::PropKind::Uint, "destination UDP port")
                .with_range("0", "65535"),
            g2g_core::PropertySpec::new(
                "uri",
                g2g_core::PropKind::Str,
                "destination as udp://host:port, the same setting as host and port",
            ),
            g2g_core::PropertySpec::new("fec-mode", g2g_core::PropKind::Str, "forward error correction scheme")
                .with_default("none")
                .with_enum_values("none | off | ulpfec | ulpfec-interleaved | flexfec"),
            g2g_core::PropertySpec::new(
                "fec-columns",
                g2g_core::PropKind::Uint,
                "FEC block row length L (ULPFEC/FlexFEC group, or interleave stride)",
            )
            .with_default("4")
            .with_range("1", "109"),
            g2g_core::PropertySpec::new(
                "fec-rows",
                g2g_core::PropKind::Uint,
                "FEC block depth D (1 = 1-D row repairs only; >1 adds column repairs)",
            )
            .with_default("1")
            .with_range("1", "109"),
            g2g_core::PropertySpec::new(
                "fec-payload-type",
                g2g_core::PropKind::Uint,
                "RTP payload type of the FEC repair stream (0..=127)",
            )
            .with_range("0", "127"),
            g2g_core::PropertySpec::new("fec-ssrc", g2g_core::PropKind::Uint, "SSRC of the FEC repair stream"),
            g2g_core::PropertySpec::new(
                "max-payload",
                g2g_core::PropKind::Uint,
                "max payload bytes per datagram a byte stream is split to (MPEG-TS on whole 188-byte packets)",
            )
            .with_default("1400")
            .with_range("1", "65507"),
            g2g_core::PropertySpec::new(
                "clients",
                g2g_core::PropKind::Str,
                "comma separated host:port destinations; when set it replaces host/port",
            )
            .with_default(""),
            g2g_core::PropertySpec::new(
                "auto-multicast",
                g2g_core::PropKind::Bool,
                "join the group of a multicast destination",
            )
            .with_default("true"),
            g2g_core::PropertySpec::new(
                "ttl-mc",
                g2g_core::PropKind::Uint,
                "multicast time-to-live of the sent datagrams",
            )
            .with_default("1")
            .with_range("0", "255"),
            #[cfg(not(windows))]
            g2g_core::PropertySpec::new(
                "loop",
                g2g_core::PropKind::Bool,
                "deliver the sent multicast to sockets on this host",
            )
            .with_default("true"),
            g2g_core::PropertySpec::new(
                "multicast-iface",
                g2g_core::PropKind::Str,
                "comma-separated network interfaces to join the multicast group on",
            ),
            g2g_core::PropertySpec::new(
                "bind-port",
                g2g_core::PropKind::Uint,
                "local UDP port to send from, 0 for any",
            )
            .with_default("0")
            .with_range("0", "65535"),
            g2g_core::PropertySpec::new(
                "retransmit",
                g2g_core::PropKind::Bool,
                "honor RTPFB Generic NACK by resending from the packet history",
            )
            .with_default("true"),
            g2g_core::PropertySpec::new(
                "retx-capacity",
                g2g_core::PropKind::Uint,
                "recently sent packets kept for NACK resend",
            )
            .with_default("1024")
            .with_range("1", "1048576"),
            g2g_core::PropertySpec::new(
                "rtcp-sr-interval",
                g2g_core::PropKind::Uint,
                "RTCP sender-report interval in milliseconds (0 = off)",
            )
            .with_default("0"),
            g2g_core::PropertySpec::new(
                "rtx-payload-type",
                g2g_core::PropKind::Uint,
                "RFC 4588 RTX stream payload type for NACK resends (0 = plain resend)",
            )
            .with_default("0")
            .with_range("0", "127"),
            g2g_core::PropertySpec::new("rtx-ssrc", g2g_core::PropKind::Uint, "SSRC of the RTX stream"),
            $($own),*
        ]
    };
}
pub(crate) use udpsink_property_table;

#[derive(Debug)]
pub struct UdpSink {
    dest: SocketAddr,
    max_payload: usize,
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
    /// Media packets / payload octets sent on the media SSRC (the SR sender counters;
    /// FEC and RTX ride other SSRCs and do not count here). Wrap as RFC fields.
    sender_counters: rtcp::SenderCounters,
    /// The most recent media packet's header: its SSRC and RTP timestamp go in the SR.
    last_rtp: Option<RtpHeader>,
    last_nack_poll_ns: u64,
    /// Extra destinations from the `clients` property. Non-empty replaces the
    /// single `dest`, the way gst `multiudpsink` works.
    clients: Vec<SocketAddr>,
    /// Join a multicast destination group.
    auto_multicast: bool,
    /// `ttl-mc`, the hop count a multicast datagram gets.
    pub(crate) multicast_ttl: u32,
    #[cfg(not(windows))]
    multicast_loop: bool,
    multicast_ifaces: Vec<String>,
    bind_port: u16,
    /// Set from the negotiated caps.
    datagrams: Option<DatagramMapping>,
    packets_sent: u64,
    bytes_sent: u64,
    frames_sent: u64,
    retransmits_sent: u64,
    sender_reports_sent: u64,
    eos_seen: bool,
}

impl UdpSink {
    pub fn new(dest: SocketAddr) -> Self {
        Self {
            dest,
            max_payload: DEFAULT_MAX_PAYLOAD,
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
            datagrams: None,
            rtcp_sr_interval_ns: None,
            last_sr_ns: 0,
            sender_counters: rtcp::SenderCounters::default(),
            last_rtp: None,
            last_nack_poll_ns: 0,
            packets_sent: 0,
            bytes_sent: 0,
            frames_sent: 0,
            retransmits_sent: 0,
            sender_reports_sent: 0,
            eos_seen: false,
        }
    }

    /// Max payload bytes per datagram a byte stream is split to (MPEG-TS on whole
    /// 188-byte packets).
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
    pub(crate) fn destinations(&self) -> &[SocketAddr] {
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

    pub(crate) fn bind_sending_socket(
        &self,
        destination: SocketAddr,
        local_port: u16,
        joins: &[MulticastJoin<'_>],
    ) -> std::io::Result<socket2::Socket> {
        let socket = bind_udp_socket(UdpBind {
            local: unspecified_address(destination, local_port),
            ifaces: &self.multicast_ifaces,
            multicast: joins,
            reuse: false,
        })?;
        set_multicast_ttl(&socket, destination.ip(), self.multicast_ttl)?;
        // windows applies IP_MULTICAST_LOOP to the receiving socket, so udpsrc has `loop` there
        #[cfg(not(windows))]
        set_multicast_loop(&socket, destination.ip(), self.multicast_loop)?;
        socket.set_nonblocking(true)?;
        Ok(socket)
    }

    fn ensure_socket(&mut self) -> Result<(), G2gError> {
        if self.socket.is_none() {
            let std = self.std_socket.take().ok_or(G2gError::NotConfigured)?;
            self.socket = Some(tokio::net::UdpSocket::from_std(std).map_err(io_err)?);
        }
        Ok(())
    }

    async fn send_counted(&mut self, datagram: &[u8]) -> Result<(), G2gError> {
        let reached = self.send_datagram(datagram).await?;
        self.packets_sent += reached;
        self.bytes_sent += reached * datagram.len() as u64;
        Ok(())
    }

    async fn send_rtp(&mut self, packet: &[u8]) -> Result<(), G2gError> {
        let header = RtpHeader::parse(packet)
            .ok_or(G2gError::InputRefused)?
            .header;
        self.last_rtp = Some(header);
        // repair packets follow the media they protect
        let repairs = self.fec.protect(packet);
        self.send_counted(packet).await?;
        self.sender_counters.count(packet);
        for repair in &repairs {
            self.send_counted(repair).await?;
        }
        let now = g2g_core::metrics::monotonic_ns();
        if self.retransmit {
            if self.retx_buf.len() >= self.retx_cap {
                self.retx_buf.pop_oldest();
            }
            self.retx_buf.push(header.sequence, packet.to_vec());
            if now.saturating_sub(self.last_nack_poll_ns) >= NACK_POLL_INTERVAL_NS {
                self.last_nack_poll_ns = now;
                self.retransmits_sent += self.service_nacks().await?;
            }
        }
        // NTP now paired with the last RTP timestamp lets a receiver map this SSRC's clock to wall time
        if let Some(interval) = self.rtcp_sr_interval_ns {
            if now.saturating_sub(self.last_sr_ns) >= interval {
                let report = self.sender_counters.sender_report(
                    header.ssrc,
                    rtcp::ntp_now(),
                    header.timestamp,
                );
                self.send_datagram(&report).await?;
                self.last_sr_ns = now;
                self.sender_reports_sent += 1;
            }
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
                            if Some(media_ssrc) == self.last_rtp.map(|header| header.ssrc) {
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
        match upstream_caps {
            Caps::Rtp { .. } | Caps::ByteStream { .. } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(accepted_caps())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.intercept_caps(absolute_caps)?;
        // the socket, the retransmit history and the FEC blocks survive a mid-stream caps change
        if self.std_socket.is_some() || self.socket.is_some() {
            return Ok(ConfigureOutcome::Accepted);
        }
        self.datagrams = Some(match absolute_caps {
            Caps::Rtp { .. } => {
                self.fec = self.fec_config.build();
                DatagramMapping::Rtp
            }
            Caps::ByteStream { encoding } if is_packet_encoding(*encoding) => {
                DatagramMapping::OnePerFrame
            }
            Caps::ByteStream { encoding } => DatagramMapping::Split(*encoding),
            _ => return Err(G2gError::CapsMismatch),
        });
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
        let socket = self
            .bind_sending_socket(self.destinations()[0], self.bind_port, &joins)
            .map_err(io_err)?;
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
            "Sends RTP packets over UDP honoring NACK retransmit, or a byte stream as raw datagrams",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = udpsink_property_table![];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(r) = crate::netprop::set_addr_prop(&mut self.dest, "host", name, &value) {
            return r;
        }
        match name {
            "uri" => crate::netprop::set_udp_uri(&mut self.dest, &value),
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
        match name {
            "uri" => Some(crate::netprop::udp_uri(&self.dest)),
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
                    self.ensure_socket()?;
                    match self.datagrams.ok_or(G2gError::NotConfigured)? {
                        DatagramMapping::Rtp => self.send_rtp(slice).await?,
                        DatagramMapping::OnePerFrame => self.send_counted(slice).await?,
                        DatagramMapping::Split(encoding) => {
                            for datagram in slice.chunks(datagram_chunk(encoding, self.max_payload))
                            {
                                self.send_counted(datagram).await?;
                            }
                        }
                    }
                    self.frames_sent += 1;
                }
                // RFC 3550 requires every compound RTCP packet, BYE included, to start with an SR or RR
                PipelinePacket::Eos => {
                    self.eos_seen = true;
                    // a sink that sent no RTP has no SSRC to say goodbye from
                    if let (Some(_), Some(last_rtp)) = (self.rtcp_sr_interval_ns, self.last_rtp) {
                        self.ensure_socket()?;
                        self.sender_reports_sent += 1;
                        let mut goodbye = self.sender_counters.sender_report(
                            last_rtp.ssrc,
                            rtcp::ntp_now(),
                            last_rtp.timestamp,
                        );
                        goodbye.extend(rtcp::build_bye(last_rtp.ssrc));
                        self.send_datagram(&goodbye).await?;
                    }
                }
                PipelinePacket::Flush => {}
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

    fn rgba(w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format: g2g_core::RawVideoFormat::Rgba8,
            width: g2g_core::Dim::Fixed(w),
            height: g2g_core::Dim::Fixed(h),
            framerate: g2g_core::Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    fn sink() -> UdpSink {
        UdpSink::new("127.0.0.1:5004".parse().unwrap())
    }

    #[test]
    fn intercept_takes_rtp_and_refuses_encoded_and_raw_media() {
        let s = sink();
        assert!(s.intercept_caps(&Caps::ANY_RTP).is_ok());
        assert_eq!(
            s.intercept_caps(&Caps::any_compressed_video(g2g_core::VideoCodec::H264)),
            Err(G2gError::CapsMismatch),
            "H.264 needs rtph264pay in front"
        );
        assert_eq!(
            s.intercept_caps(&rgba(640, 480)),
            Err(G2gError::CapsMismatch)
        );
    }

    #[test]
    fn configure_rejects_raw_video_before_binding() {
        let mut s = sink();
        let err = s
            .configure_pipeline(&rgba(640, 480))
            .expect_err("raw video caps must be rejected");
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
    async fn a_frame_that_is_not_rtp_fails_the_rtp_input() {
        let receiver = StdUdpSocket::bind("127.0.0.1:0").unwrap();
        let mut s = UdpSink::new(receiver.local_addr().unwrap());
        s.configure_pipeline(&Caps::ANY_RTP).unwrap();
        let result = s
            .process(
                PipelinePacket::DataFrame(crate::testutil::frame(alloc::vec![0x47; 188])),
                &mut crate::testutil::CollectSink::default(),
            )
            .await;
        assert_eq!(result, Err(G2gError::InputRefused));
    }
}
