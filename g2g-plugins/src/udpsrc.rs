// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! UDP ingress source for H.264, H.265, VP8, VP9, AV1, JPEG, Opus and AAC over RTP.
//! It binds a UDP socket and depayloads each codec's access units via
//! [`rtpdepay`](crate::rtpdepay). H.26x is Annex-B, VP8 is one coded frame per
//! buffer, and VP9 is one picture per buffer. AV1 carries low-overhead temporal
//! units, and JPEG carries complete images.
//! `encoding-name=OPUS`, or an SDP with an `opus` rtpmap, selects Opus instead:
//! each RTP payload goes downstream as one Opus packet, PTS from the 48 kHz RTP
//! timestamp. An SDP with an `mpeg4-generic` rtpmap in AAC-hbr or AAC-lbr mode
//! selects AAC (RFC 3640): each access unit goes downstream ADTS-framed.
//!
//! Caps come from three places. The `sdp` property takes the description a
//! sender publishes (`ffmpeg -sdp_file`, an RTSP `DESCRIBE` body) and sets the
//! codec, geometry, frame rate and receive port from it ([`crate::sdp`]), so
//! negotiation runs on real values. The stream's video headers then supply the
//! actual geometry in a `CapsChanged` before the frame they describe. The declared hint
//! (`with_video_size` / `with_framerate`, default 1280x720@30) is the fallback
//! until one of those lands, and stays in force for the fields neither supplies.
//!
//! Setting `bytestream-format` switches the source to raw datagram mode,
//! the broadcast `udpsrc port=5000 ! tsdemux` case: every datagram becomes one
//! `DataFrame` of `Caps::ByteStream` with no RTP header, no depayloading and no
//! jitter buffer (with `preserve-packetization` off, one per read batch). The
//! RTP-only properties are rejected in that mode rather than silently ignored.
//! A multicast `address` is joined on every interface when `auto-multicast` is
//! left on.

use core::cell::Cell;
use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use std::net::{IpAddr, SocketAddr, ToSocketAddrs, UdpSocket as StdUdpSocket};

use g2g_core::bus::BusHandle;
use g2g_core::clock::ClockSync;
use g2g_core::log::LogSource;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim,
    ElementMetadata, G2gError, LatencyReport, OutputSink, PadTemplate, PadTemplates,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Rate, VideoCodec,
};

use crate::bytestream::{byte_frame, DeclaredSourceCaps, CAPS_PROPERTY};
use crate::filesink::io_err;
use crate::rtpcapturetime::{
    get_capture_time_prop, set_capture_time_prop, ABS_CAPTURE_TIME_ID_PROPERTY, NTP_64_ID_PROPERTY,
};
use crate::rtpdepay::RtpEncoding;
use crate::rtpjitter::JitterConfig;
use crate::rtprecv::{RtcpSocket, RtpRecvConfig, RtpSocketOptions, SessionTimeline, TrackTimeline};
use crate::sdp::SdpMedia;
use crate::udprecv::{IdleReport, UdpReceiveConfig, UdpReceiver, MAX_DATAGRAM};
#[cfg(windows)]
use crate::udpsocket::set_multicast_loop;
use crate::udpsocket::{bind_udp_socket, comma_list, unspecified_address, MulticastJoin, UdpBind};

/// Resolve an `sdp` value: a document starts with its RFC 4566 `v=` version
/// line, anything else is a path to read it from.
fn read_sdp(value: &str) -> Result<String, G2gError> {
    let trimmed = value.trim_start();
    if trimmed.starts_with("v=") {
        return Ok(trimmed.to_string());
    }
    std::fs::read_to_string(value).map_err(io_err)
}

const DEFAULT_WIDTH: u32 = 1280;
const DEFAULT_HEIGHT: u32 = 720;
const DEFAULT_FPS: u32 = 30;
const RTP_VIDEO_ENCODINGS: [RtpEncoding; 6] = [
    RtpEncoding::H264,
    RtpEncoding::H265,
    RtpEncoding::Vp8,
    RtpEncoding::Vp9,
    RtpEncoding::Av1,
    RtpEncoding::Jpeg,
];
/// gst `udpsrc auto-multicast` default: join the group named by `address`.
const DEFAULT_AUTO_MULTICAST: bool = true;
// gst udpsrc2's batch-size maximum
const MAX_BATCH_SIZE: usize = 1024;

/// # Example
///
/// ```no_run
/// use g2g_plugins::udpsrc::UdpSrc;
///
/// let src = UdpSrc::new("0.0.0.0:5004".parse().unwrap())
///     .with_video_size(1920, 1080)
///     .with_framerate(30);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RtcpPort {
    AfterRtp,
    Muxed,
    Port(u16),
}

#[derive(Debug)]
pub struct UdpSrc {
    bind: SocketAddr,
    width: u32,
    height: u32,
    fps: u32,
    /// `u64::MAX` means run until error / downstream shutdown; otherwise stop
    /// after this many access units and emit EOS (the test / bounded path).
    frame_limit: u64,
    /// Receive-path tuning (jitter reorder, RTCP RR/NACK, RTX, ULPFEC/FlexFEC),
    /// the shared-path config handed to [`crate::rtprecv::receive_rtp`]. Its
    /// `encoding` is the payload format this source depayloads.
    recv: RtpRecvConfig,
    red_pt: Option<u8>,
    /// The `sdp` property as set (inline text or a file path), kept only so the
    /// property reads back; its effect is already folded into the fields above.
    sdp: Option<String>,
    /// Bound synchronously in `configure_pipeline` (or supplied pre-bound via
    /// `from_socket`); promoted to a tokio socket in `run`, where a runtime
    /// context is guaranteed.
    std_socket: Option<StdUdpSocket>,
    rtcp_port: RtcpPort,
    rtcp_std_socket: Option<StdUdpSocket>,
    clock_sync: Option<ClockSync>,
    configured: bool,
    /// Set by `bytestream-format` or `caps`: each datagram is pushed as it
    /// arrived, typed with these caps. `None` is RTP mode, the default.
    bytestream: Option<DeclaredSourceCaps>,
    /// Join the group when `bind` names a multicast address.
    auto_multicast: bool,
    udp: UdpReceiveConfig,
    multicast_ifaces: Vec<String>,
    // as set, host names resolve when the socket binds
    source_filter: Vec<String>,
    #[cfg(windows)]
    multicast_loop: bool,
    reuse: bool,
    receive_buffer_size: u32,
    preserve_packetization: bool,
    receive_timeout_ns: u64,
    bus: Option<BusHandle>,
    instance_name: String,
}

impl UdpSrc {
    /// Receive RTP on `bind` (e.g. `0.0.0.0:5004`).
    pub fn new(bind: SocketAddr) -> Self {
        Self {
            bind,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            fps: DEFAULT_FPS,
            frame_limit: u64::MAX,
            recv: RtpRecvConfig::default(),
            red_pt: None,
            sdp: None,
            std_socket: None,
            rtcp_port: RtcpPort::AfterRtp,
            rtcp_std_socket: None,
            clock_sync: None,
            configured: false,
            bytestream: None,
            auto_multicast: DEFAULT_AUTO_MULTICAST,
            udp: UdpReceiveConfig::default(),
            multicast_ifaces: Vec::new(),
            source_filter: Vec::new(),
            // gst udpsrc2 defaults
            #[cfg(windows)]
            multicast_loop: true,
            reuse: true,
            receive_buffer_size: 0,
            preserve_packetization: true,
            receive_timeout_ns: 0,
            bus: None,
            instance_name: String::from("udpsrc"),
        }
    }

    /// Use an already-bound socket instead of binding `bind` ourselves. Lets a
    /// caller (e.g. a test) pick an ephemeral port and learn it up front. RTCP
    /// stays muxed on that socket unless `rtcp-port` names a port.
    pub fn from_socket(socket: StdUdpSocket) -> Result<Self, G2gError> {
        let bind = socket.local_addr().map_err(io_err)?;
        socket.set_nonblocking(true).map_err(io_err)?;
        Ok(Self {
            std_socket: Some(socket),
            rtcp_port: RtcpPort::Muxed,
            ..Self::new(bind)
        })
    }

    /// Declared output geometry (a negotiation hint; SPS is authoritative).
    pub fn with_video_size(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Declared output frame rate (a negotiation hint).
    pub fn with_framerate(mut self, fps: u32) -> Self {
        self.fps = fps;
        self
    }

    pub fn with_encoding(mut self, encoding: RtpEncoding) -> Self {
        self.recv.encoding = encoding;
        self
    }

    /// Configure from an SDP: either the document text or the path to a `.sdp`
    /// file. The first mappable media section sets the codec and the receive
    /// port. Video sections also supply the output geometry and frame rate
    /// when present in `fmtp` parameter sets or `a=framerate`. An
    /// `a=source-filter` sets the senders it accepts or drops. So a
    /// published description is all a receiver needs. Fields the SDP leaves out
    /// keep their declared values.
    pub fn with_sdp(mut self, sdp: &str) -> Result<Self, G2gError> {
        let text = read_sdp(sdp)?;
        let media = SdpMedia::parse(&text).ok_or(G2gError::CapsMismatch)?;
        if !self.apply_sdp(&media) {
            return Err(G2gError::CapsMismatch);
        }
        self.sdp = Some(sdp.to_string());
        Ok(self)
    }

    /// Apply one parsed media description. Returns `false` (changing nothing)
    /// for a description this source cannot receive.
    pub fn apply_sdp(&mut self, media: &SdpMedia) -> bool {
        match &media.caps {
            Caps::CompressedVideo {
                codec,
                width,
                height,
                framerate,
                ..
            } => {
                let Some(encoding) = RTP_VIDEO_ENCODINGS
                    .into_iter()
                    .find(|encoding| encoding.video_codec() == Some(*codec))
                else {
                    return false;
                };
                self.recv.encoding = encoding;
                self.recv.parameter_sets = media.parameter_sets.clone();
                if let (Dim::Fixed(w), Dim::Fixed(h)) = (width, height) {
                    self.width = *w;
                    self.height = *h;
                }
                if let Rate::Fixed(q16) = framerate {
                    self.fps = (q16 >> 16).max(1);
                }
            }
            Caps::Audio {
                format: AudioFormat::Opus,
                ..
            } => self.recv.encoding = RtpEncoding::Opus,
            Caps::Audio {
                format: AudioFormat::Aac,
                ..
            } => {
                let Some(encoding) = media.aac_encoding() else {
                    return false;
                };
                self.recv.encoding = encoding;
            }
            _ => return false,
        }
        // The m= port is where the sender is sending; 0 means the SDP pins none.
        if media.port != 0 {
            self.bind.set_port(media.port);
        }
        for &(id, ref uri) in &media.extmap {
            self.recv.capture_time_ids.assign_extmap(id, uri);
        }
        if let Some(filter) = &media.source_filter {
            self.source_filter = filter.sources.clone();
            self.udp.source_filter_exclusive = filter.exclusive;
        }
        true
    }

    /// Stop after `n` access units and emit EOS (0 emits EOS without
    /// receiving). Without this the source runs until a socket error (RTP has
    /// no in-band end marker).
    pub fn with_frame_limit(mut self, n: u64) -> Self {
        self.frame_limit = n;
        self
    }

    /// Tune the receive-side jitter buffer: hold a gap up to `max_hold_ms`
    /// before declaring it lost, and buffer at most `max_depth` packets. A
    /// `max_depth` of 0 disables reordering (in-order passthrough). Default is
    /// [`JitterConfig::default`] (50 ms / 64 packets).
    pub fn with_jitter(mut self, max_hold_ms: u64, max_depth: usize) -> Self {
        self.recv.jitter = JitterConfig::new(max_hold_ms, max_depth);
        self
    }

    /// Configure RTCP feedback (RTP/RTCP-muxed on the same socket, RFC 5761):
    /// send a receiver report every `rr_interval_ms` (0 disables RTCP), and emit
    /// a Generic NACK for each detected gap when `nack` is set. Default is on
    /// (1 s reports, NACK enabled).
    pub fn with_rtcp(mut self, rr_interval_ms: u64, nack: bool) -> Self {
        self.recv.rtcp_rr_interval_ms = rr_interval_ms;
        self.recv.nack_enabled = nack;
        self
    }

    /// Reconstruct RFC 4588 RTX packets: those whose payload type is
    /// `rtx_payload_type` carry an original packet (sequence prepended) of
    /// payload type `apt`. The rebuilt original is fed to the jitter buffer like
    /// any other packet, so a retransmission fills its gap.
    pub fn with_rtx(mut self, rtx_payload_type: u8, apt: u8) -> Self {
        self.recv.rtx = Some((rtx_payload_type & 0x7F, apt & 0x7F));
        self
    }

    /// Decode RFC 5109 ULPFEC repair packets (this payload type) and inject any
    /// recovered media into the jitter buffer, filling a single per-group loss
    /// with no retransmission round trip.
    pub fn with_fec(mut self, fec_payload_type: u8) -> Self {
        self.recv.fec_pt = Some(fec_payload_type & 0x7F);
        self
    }

    /// Decode RFC 8627 FlexFEC repair packets (this payload type) and inject any
    /// recovered media into the jitter buffer. FlexFEC's wide mask protects more
    /// than ULPFEC's 16 packets per repair (the sender's `with_flexfec`).
    pub fn with_flexfec(mut self, fec_payload_type: u8) -> Self {
        self.recv.flexfec_pt = Some(fec_payload_type & 0x7F);
        self
    }

    /// Unwrap RFC 2198 RED at dynamic RTP payload type `payload_type` (0 disables RED).
    /// A redundant block of the primary's type can fill a gap in an audio stream.
    pub fn with_red(mut self, payload_type: u8) -> Self {
        self.red_pt = (payload_type != 0).then_some(payload_type);
        self
    }

    /// The port actually bound, once a socket exists (ephemeral-port lookup).
    pub fn local_port(&self) -> Option<u16> {
        self.std_socket
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.port())
    }

    /// Receive raw datagrams instead of RTP: each one becomes a `DataFrame` of
    /// `Caps::ByteStream { encoding }`, the `udpsrc ! tsdemux` broadcast case.
    pub fn with_bytestream(mut self, encoding: ByteStreamEncoding) -> Self {
        self.bytestream = Some(DeclaredSourceCaps::of(Caps::ByteStream { encoding }));
        self
    }

    /// Join the multicast group named by the bind address (default on). Off
    /// leaves the join to whoever set the socket up.
    pub fn with_auto_multicast(mut self, enabled: bool) -> Self {
        self.auto_multicast = enabled;
        self
    }

    fn caps(&self) -> Caps {
        let Some(codec) = self.recv.encoding.video_codec() else {
            return self.recv.encoding.output_caps();
        };
        video_caps(
            codec,
            Dim::Fixed(self.width),
            Dim::Fixed(self.height),
            Rate::Fixed(self.fps << 16),
        )
    }

    /// What this source puts on its pad: the raw container in datagram mode, the
    /// selected codec's caps in RTP mode.
    pub(crate) fn output_caps(&self) -> Caps {
        match &self.bytestream {
            Some(declared) => declared.caps().clone(),
            None => self.caps(),
        }
    }

    /// Names that do nothing outside RTP mode: the receive-path tuning, the SDP,
    /// and the geometry hints (a byte stream carries no geometry). `framerate`
    /// is not one of them, it still sets the live latency report.
    fn is_rtp_only(&self, name: &str) -> bool {
        matches!(
            name,
            "sdp" | "width" | "height" | "encoding-name" | "rtcp-port" | "red-payload-type"
        ) || crate::rtprecv::get_recv_prop(&self.recv, name).is_some()
            || get_capture_time_prop(&self.recv.capture_time_ids, name).is_some()
    }

    /// The multicast group to join, when the bind address names one and
    /// `auto-multicast` is on.
    fn multicast_group(&self) -> Option<IpAddr> {
        let ip = self.bind.ip();
        (self.auto_multicast && ip.is_multicast()).then_some(ip)
    }

    fn bind_socket(&self, port: u16) -> Result<StdUdpSocket, G2gError> {
        let group = self.multicast_group();
        // gst joins only the listed senders when the filter is inclusive, and filters the rest per packet
        let ssm_sources: &[IpAddr] = if self.udp.source_filter_exclusive {
            &[]
        } else {
            &self.udp.source_filter
        };
        // A multicast receiver binds the port on every interface and then joins
        // the group; binding the group address itself drops unicast to the port.
        let local = match group {
            Some(_) => unspecified_address(self.bind, port),
            None => SocketAddr::new(self.bind.ip(), port),
        };
        let join = group.map(|group| MulticastJoin {
            group,
            sources: ssm_sources,
        });
        let socket = bind_udp_socket(UdpBind {
            local,
            ifaces: &self.multicast_ifaces,
            multicast: join.as_slice(),
            reuse: self.reuse,
        })
        .map_err(io_err)?;
        // windows applies IP_MULTICAST_LOOP to the receiving socket, other systems to the sender
        #[cfg(windows)]
        if let Some(group) = group {
            set_multicast_loop(&socket, group, self.multicast_loop).map_err(io_err)?;
        }
        if self.receive_buffer_size > 0 {
            socket
                .set_recv_buffer_size(self.receive_buffer_size as usize)
                .map_err(io_err)?;
        }
        socket.set_nonblocking(true).map_err(io_err)?;
        Ok(socket.into())
    }
}

fn resolve_source_filter(hosts: &[String]) -> Result<Vec<IpAddr>, G2gError> {
    let mut addresses = Vec::new();
    for host in hosts {
        let resolved = (host.as_str(), 0).to_socket_addrs().map_err(io_err)?;
        addresses.extend(resolved.map(|address| address.ip()));
    }
    Ok(addresses)
}

impl LogSource for UdpSrc {
    fn log_category(&self) -> &'static str {
        "udpsrc"
    }
}

/// Push the datagrams as they arrived, one `DataFrame` each, or with
/// `preserve_packetization` off one per received batch, until `limit` frames
/// have been emitted. Raw UDP has no in-band end, so EOS comes only from that
/// limit (`num-buffers`).
async fn receive_datagrams(
    receiver: &mut UdpReceiver,
    limit: u64,
    preserve_packetization: bool,
    out: &mut dyn OutputSink,
) -> Result<u64, G2gError> {
    let mut sequence = 0u64;
    while sequence < limit {
        let datagram = receiver.recv().await.map_err(io_err)?;
        let arrival_ns = datagram.arrival_ns;
        let mut bytes = datagram.payload.to_vec();
        if !preserve_packetization {
            while let Some(next) = receiver.next_buffered() {
                bytes.extend_from_slice(next.payload);
            }
        }
        let mut frame = byte_frame(bytes, sequence);
        frame.timing.arrival_ns = arrival_ns;
        sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
    }
    out.push(PipelinePacket::Eos).await?;
    Ok(sequence)
}

impl SourceLoop for UdpSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(self.output_caps()))
    }

    /// Produces the declared H.264 hint caps or the Opus caps in RTP mode, or the
    /// container `bytestream-format` names in raw mode (no I/O at negotiation; the
    /// socket binds in `configure_pipeline`). For H.264 a downstream decoder
    /// corrects the real geometry from the in-band SPS via a mid-stream
    /// `CapsChanged`.
    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(
            self.output_caps(),
        ))))
    }

    /// The container and the RTP encoding are properties, so the auto-plug parser
    /// can read the output type without negotiating. H.264 keeps the registry's
    /// declared caps.
    fn configured_output_caps(&self) -> Option<Caps> {
        match (&self.bytestream, &self.recv.encoding) {
            (Some(declared), _) => Some(declared.caps().clone()),
            (None, RtpEncoding::H264) => None,
            (None, _) => Some(self.caps()),
        }
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.red_pt.is_some_and(|pt| {
            self.bytestream.is_some()
                || !(96..=127).contains(&pt)
                || self.recv.fec_pt == Some(pt)
                || self.recv.flexfec_pt == Some(pt)
                || self.recv.rtx.is_some_and(|(rtx, _)| rtx == pt)
        }) {
            return Err(G2gError::CapsMismatch);
        }
        self.udp.source_filter = resolve_source_filter(&self.source_filter)?;
        if self.std_socket.is_none() {
            self.std_socket = Some(self.bind_socket(self.bind.port())?);
        }
        let rtcp_on = self.bytestream.is_none() && self.recv.rtcp_rr_interval_ms > 0;
        let rtcp_port = match self.rtcp_port {
            RtcpPort::Muxed => None,
            RtcpPort::Port(port) => Some(port),
            RtcpPort::AfterRtp => {
                let rtp_port = self.local_port().ok_or(G2gError::NotConfigured)?;
                Some(rtp_port.checked_add(1).ok_or(G2gError::NotConfigured)?)
            }
        };
        if let (true, Some(port), None) = (rtcp_on, rtcp_port, &self.rtcp_std_socket) {
            self.rtcp_std_socket = Some(self.bind_socket(port)?);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "UDP source",
            "Source/Network",
            "Receives RTP video or audio over UDP with a jitter buffer, or raw datagrams as a byte stream",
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
            PropertySpec::new("port", PropKind::Uint, "local UDP port to receive on")
                .with_range("0", "65535"),
            PropertySpec::new(
                "uri",
                PropKind::Str,
                "bind address as udp://address:port, the same setting as address and port",
            ),
            PropertySpec::new(
                "width",
                PropKind::Uint,
                "declared frame width hint (the in-band SPS corrects it)",
            )
            .with_default("1280"),
            PropertySpec::new(
                "height",
                PropKind::Uint,
                "declared frame height hint (the in-band SPS corrects it)",
            )
            .with_default("720"),
            PropertySpec::new("framerate", PropKind::Uint, "declared frame rate hint, fps")
                .with_default("30"),
            PropertySpec::new(
                "sdp",
                PropKind::Str,
                "SDP describing the stream (document text or a .sdp file path): sets codec, geometry, frame rate, port, and source filter",
            ),
            PropertySpec::new(
                "encoding-name",
                PropKind::Str,
                "RTP payload format to depayload, as in gst application/x-rtp caps",
            )
            .with_default("H264")
            .with_enum_values("H264 | H265 | VP8 | VP9 | AV1 | JPEG | OPUS"),
            PropertySpec::new(
                "bytestream-format",
                PropKind::Str,
                "receive raw datagrams in this format instead of depayloading RTP: mpegts | matroska | ogg | flv | mp4 | rtp | srtp | rtcp | srtcp | dtls (unset = RTP, see encoding-name)",
            ),
            CAPS_PROPERTY,
            PropertySpec::new(
                "multicast-group",
                PropKind::Str,
                "multicast group to join, the same setting as address",
            )
            .with_default("0.0.0.0"),
            PropertySpec::new(
                "auto-multicast",
                PropKind::Bool,
                "join the multicast group named by address",
            )
            .with_default("true"),
            PropertySpec::new(
                "current-port",
                PropKind::Uint,
                "the port the socket is actually bound to (port=0 picks one)",
            )
            .with_range("0", "65535")
            .read_only(),
            crate::numbuffers::num_buffers_property("buffers (raw) or access units (RTP) to emit then EOS (-1 = until error/shutdown)"),
            PropertySpec::new(
                "jitter-latency",
                PropKind::Uint,
                "max time to hold a sequence gap before declaring it lost, milliseconds",
            )
            .with_default("50"),
            PropertySpec::new(
                "jitter-depth",
                PropKind::Uint,
                "max packets buffered for reorder (0 = in-order passthrough)",
            )
            .with_default("64"),
            PropertySpec::new(
                "rtcp-rr-interval",
                PropKind::Uint,
                "RTCP receiver-report interval in milliseconds (0 = RTCP off)",
            )
            .with_default("1000"),
            PropertySpec::new(
                "rtcp-port",
                PropKind::Uint,
                "local port RTCP is read on and sent from, default the port after port (0 = RTCP only muxed on the RTP port)",
            ),
            PropertySpec::new(
                "nack",
                PropKind::Bool,
                "request retransmission of detected gaps via RTPFB Generic NACK",
            )
            .with_default("true"),
            PropertySpec::new(
                "rtx-payload-type",
                PropKind::Uint,
                "RFC 4588 RTX stream payload type (0 = off; set rtx-apt too)",
            )
            .with_default("0")
            .with_range("0", "127"),
            PropertySpec::new(
                "rtx-apt",
                PropKind::Uint,
                "original (associated) payload type RTX packets rebuild to",
            )
            .with_default("0")
            .with_range("0", "127"),
            PropertySpec::new(
                "fec-payload-type",
                PropKind::Uint,
                "RFC 5109 ULPFEC repair-stream payload type (0 = off)",
            )
            .with_default("0")
            .with_range("0", "127"),
            PropertySpec::new(
                "flexfec-payload-type",
                PropKind::Uint,
                "RFC 8627 FlexFEC repair-stream payload type (0 = off)",
            )
            .with_default("0")
            .with_range("0", "127"),
            PropertySpec::new(
                "red-payload-type",
                PropKind::Uint,
                "RFC 2198 RED wrapper payload type (96..127, 0 = off)",
            )
            .with_default("0")
            .with_range("0", "127"),
            crate::rtprecv::WAIT_FOR_KEYFRAME_PROPERTY,
            crate::rtprecv::REQUEST_KEYFRAME_PROPERTY,
            PropertySpec::new(
                "buffer-size",
                PropKind::Uint,
                "kernel receive buffer size in bytes (0 = system default)",
            )
            .with_default("0")
            .with_range("0", "2147483647"),
            PropertySpec::new(
                "mtu",
                PropKind::Uint,
                "largest datagram expected, bytes; a longer one is truncated",
            )
            .with_default("65507")
            .with_range("1", "65507"),
            PropertySpec::new(
                "multicast-iface",
                PropKind::Str,
                "comma-separated network interfaces to join the multicast group on",
            ),
            PropertySpec::new(
                "source-filter",
                PropKind::Str,
                "comma-separated sender addresses or host names to accept (to drop, with source-filter-exclusive)",
            ),
            PropertySpec::new(
                "source-filter-exclusive",
                PropKind::Bool,
                "drop the senders in source-filter instead of accepting only them",
            )
            .with_default("false"),
            #[cfg(windows)]
            PropertySpec::new(
                "loop",
                PropKind::Bool,
                "accept multicast sent from this host",
            )
            .with_default("true"),
            PropertySpec::new(
                "reuse",
                PropKind::Bool,
                "share the port with other sockets (SO_REUSEADDR and SO_REUSEPORT)",
            )
            .with_default("true"),
            PropertySpec::new(
                "batch-size",
                PropKind::Uint,
                "most datagrams read from the socket at once",
            )
            .with_default("16")
            .with_range("1", "1024"),
            PropertySpec::new(
                "allow-gro",
                PropKind::Bool,
                "let the kernel merge consecutive datagrams into one read (UDP GRO); receive buffers grow 64 times",
            )
            .with_default("false"),
            PropertySpec::new(
                "preserve-packetization",
                PropKind::Bool,
                "one buffer per datagram; off joins each read batch into one buffer (bytestream-format only)",
            )
            .with_default("true"),
            PropertySpec::new(
                "timeout",
                PropKind::Uint,
                "post a receive-timeout bus message after this many nanoseconds without data (0 = off)",
            )
            .with_default("0"),
            PropertySpec::new(
                "skip-first-bytes",
                PropKind::Uint,
                "bytes to drop from the start of every datagram",
            )
            .with_default("0"),
            ABS_CAPTURE_TIME_ID_PROPERTY,
            NTP_64_ID_PROPERTY,
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if self.bytestream.is_some() && self.is_rtp_only(name) {
            g2g_core::g2g_warn!(self, "`{name}` needs RTP mode, not bytestream-format");
            return Err(PropError::Value);
        }
        if self.bytestream.is_none() && name == "preserve-packetization" {
            g2g_core::g2g_warn!(
                self,
                "`{name}` needs bytestream-format, RTP packets stay apart"
            );
            return Err(PropError::Value);
        }
        let is_geometry = matches!(name, "width" | "height");
        if self.recv.encoding.video_codec().is_none() && is_geometry {
            g2g_core::g2g_warn!(
                self,
                "`{name}` needs a video encoding; encoding-name={}",
                self.recv.encoding.name()
            );
            return Err(PropError::Value);
        }
        if name == "multicast-group" {
            return crate::netprop::set_addr_prop(&mut self.bind, name, name, &value)
                .unwrap_or(Err(PropError::Unknown));
        }
        if let Some(r) = crate::netprop::set_addr_prop(&mut self.bind, "address", name, &value) {
            return r;
        }
        if name == "uri" {
            return crate::netprop::set_udp_uri(&mut self.bind, &value);
        }
        if let Some(r) = crate::rtprecv::set_recv_prop(&mut self.recv, name, &value) {
            return r;
        }
        if let Some(r) = set_capture_time_prop(&mut self.recv.capture_time_ids, name, &value) {
            return r;
        }
        match name {
            "width" => {
                self.width = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "height" => {
                self.height = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "framerate" => {
                self.fps = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "sdp" => {
                let raw = value.as_str().ok_or(PropError::Type)?;
                let text = read_sdp(raw).map_err(|_| PropError::Value)?;
                let media = SdpMedia::parse(&text).ok_or(PropError::Value)?;
                if !self.apply_sdp(&media) {
                    return Err(PropError::Value);
                }
                self.sdp = Some(raw.to_string());
                Ok(())
            }
            "encoding-name" => {
                let text = value.as_str().ok_or(PropError::Type)?;
                self.recv.encoding = RtpEncoding::from_name(text).ok_or(PropError::Value)?;
                Ok(())
            }
            "red-payload-type" => {
                let pt = value.as_uint().ok_or(PropError::Type)?;
                self.red_pt = match pt {
                    0 => None,
                    96..=127 => Some(pt as u8),
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            "rtcp-port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                self.rtcp_port = match u16::try_from(port).map_err(|_| PropError::Value)? {
                    0 => RtcpPort::Muxed,
                    port => RtcpPort::Port(port),
                };
                Ok(())
            }
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.frame_limit, &value),
            "bytestream-format" | "caps" => {
                let mut declared = self.bytestream.clone().unwrap_or_default();
                declared
                    .set_property(name, &value)
                    .unwrap_or(Err(PropError::Unknown))?;
                self.bytestream = Some(declared);
                Ok(())
            }
            "auto-multicast" => {
                self.auto_multicast = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "current-port" => Err(PropError::ReadOnly),
            "buffer-size" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                self.receive_buffer_size =
                    i32::try_from(bytes).map_err(|_| PropError::Value)? as u32;
                Ok(())
            }
            "mtu" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                if bytes == 0 || bytes > MAX_DATAGRAM as u64 {
                    return Err(PropError::Value);
                }
                self.udp.mtu = bytes as usize;
                Ok(())
            }
            "multicast-iface" => {
                self.multicast_ifaces = comma_list(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "source-filter" => {
                self.source_filter = comma_list(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "timeout" => {
                self.receive_timeout_ns = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            "source-filter-exclusive" => {
                self.udp.source_filter_exclusive = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            #[cfg(windows)]
            "loop" => {
                self.multicast_loop = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "reuse" => {
                self.reuse = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "batch-size" => {
                let size = value.as_uint().ok_or(PropError::Type)?;
                if size == 0 || size > MAX_BATCH_SIZE as u64 {
                    return Err(PropError::Value);
                }
                self.udp.batch_size = size as usize;
                Ok(())
            }
            "allow-gro" => {
                self.udp.allow_gro = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "preserve-packetization" => {
                self.preserve_packetization = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "skip-first-bytes" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                self.udp.skip_first_bytes = usize::try_from(bytes).map_err(|_| PropError::Value)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(v) = crate::netprop::get_addr_prop(&self.bind, "address", name) {
            return Some(v);
        }
        if let Some(v) = crate::netprop::get_addr_prop(&self.bind, "multicast-group", name) {
            return Some(v);
        }
        if name == "uri" {
            return Some(crate::netprop::udp_uri(&self.bind));
        }
        if let Some(v) = crate::rtprecv::get_recv_prop(&self.recv, name) {
            return Some(v);
        }
        if let Some(v) = get_capture_time_prop(&self.recv.capture_time_ids, name) {
            return Some(v);
        }
        match name {
            "red-payload-type" => Some(PropValue::Uint(u64::from(self.red_pt.unwrap_or(0)))),
            "rtcp-port" => Some(PropValue::Uint(match self.rtcp_port {
                RtcpPort::AfterRtp => u64::from(self.bind.port()) + 1,
                RtcpPort::Muxed => 0,
                RtcpPort::Port(port) => u64::from(port),
            })),
            "width" => Some(PropValue::Uint(self.width as u64)),
            "height" => Some(PropValue::Uint(self.height as u64)),
            "framerate" => Some(PropValue::Uint(self.fps as u64)),
            "sdp" => Some(PropValue::Str(self.sdp.clone().unwrap_or_default())),
            "encoding-name" => Some(PropValue::Str(self.recv.encoding.name().into())),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.frame_limit)),
            "bytestream-format" => Some(
                self.bytestream
                    .as_ref()
                    .and_then(|declared| declared.get_property(name))
                    .unwrap_or_else(|| PropValue::Str(String::new())),
            ),
            "caps" => self
                .bytestream
                .as_ref()
                .and_then(|declared| declared.get_property(name)),
            "auto-multicast" => Some(PropValue::Bool(self.auto_multicast)),
            "current-port" => Some(PropValue::Uint(self.local_port().unwrap_or(0) as u64)),
            "buffer-size" => Some(PropValue::Uint(u64::from(self.receive_buffer_size))),
            "mtu" => Some(PropValue::Uint(self.udp.mtu as u64)),
            "multicast-iface" => Some(PropValue::Str(self.multicast_ifaces.join(","))),
            "source-filter" => Some(PropValue::Str(self.source_filter.join(","))),
            "timeout" => Some(PropValue::Uint(self.receive_timeout_ns)),
            "source-filter-exclusive" => Some(PropValue::Bool(self.udp.source_filter_exclusive)),
            #[cfg(windows)]
            "loop" => Some(PropValue::Bool(self.multicast_loop)),
            "reuse" => Some(PropValue::Bool(self.reuse)),
            "batch-size" => Some(PropValue::Uint(self.udp.batch_size as u64)),
            "allow-gro" => Some(PropValue::Bool(self.udp.allow_gro)),
            "preserve-packetization" => Some(PropValue::Bool(self.preserve_packetization)),
            "skip-first-bytes" => Some(PropValue::Uint(self.udp.skip_first_bytes as u64)),
            _ => None,
        }
    }

    /// Live source: contributes one frame period so the sink keeps a frame in
    /// hand and never runs dry waiting on the network.
    fn latency(&self) -> LatencyReport {
        LatencyReport::live(g2g_core::caps::fps_period_ns(self.fps), None)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn set_instance_name(&mut self, name: String) {
        self.instance_name = name;
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let std = self.std_socket.take().ok_or(G2gError::NotConfigured)?;
            let socket = tokio::net::UdpSocket::from_std(std).map_err(io_err)?;
            let mut receiver = UdpReceiver::new(socket, self.udp.clone()).map_err(io_err)?;
            if self.receive_timeout_ns > 0 {
                match self.bus.clone() {
                    Some(bus) => {
                        receiver = receiver.with_idle_report(IdleReport {
                            timeout_ns: self.receive_timeout_ns,
                            bus,
                            element: self.instance_name.clone(),
                        });
                    }
                    None => g2g_core::g2g_warn!(self, "`timeout` has no bus to post to"),
                }
            }

            if self.bytestream.is_some() {
                return receive_datagrams(
                    &mut receiver,
                    self.frame_limit,
                    self.preserve_packetization,
                    out,
                )
                .await;
            }

            // The jitter + RTCP RR/NACK + FEC/RTX + depayload receive path is
            // shared with RtspServerSrc; the caps in force ride along so an
            // video bitstream can refine them mid-flight.
            let mut recv = self.recv.clone();
            recv.declared_caps = Some(self.caps());
            let rtcp_socket = match self.rtcp_std_socket.take() {
                Some(std) => Some(tokio::net::UdpSocket::from_std(std).map_err(io_err)?),
                None => None,
            };
            let session = self
                .clock_sync
                .clone()
                .map(SessionTimeline::on_pipeline_clock);
            let sender_clock = Cell::new(None);
            let timeline = session.as_ref().map(|session| TrackTimeline {
                session,
                sender_clock: &sender_clock,
            });
            crate::rtprecv::receive_rtp(
                &mut receiver,
                RtpSocketOptions {
                    rtcp: rtcp_socket.as_ref().map(|socket| RtcpSocket {
                        socket,
                        activity: None,
                    }),
                    red_pt: self.red_pt,
                },
                &recv,
                self.frame_limit,
                0,
                timeline,
                out,
            )
            .await
        })
    }
}

fn video_caps(codec: VideoCodec, width: Dim, height: Dim, framerate: Rate) -> Caps {
    Caps::CompressedVideo {
        codec,
        width,
        height,
        framerate,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

impl PadTemplates for UdpSrc {
    /// The RTP codecs and raw datagram containers this source can carry.
    fn pad_templates() -> alloc::vec::Vec<PadTemplate> {
        let mut alternatives: Vec<_> = RTP_VIDEO_ENCODINGS
            .iter()
            .filter_map(RtpEncoding::video_codec)
            .map(|codec| video_caps(codec, Dim::Any, Dim::Any, Rate::Any))
            .collect();
        alternatives.extend([
            crate::rtpdepay::OPUS_RTP_CAPS,
            crate::rtpdepay::ADTS_AAC_CAPS,
        ]);
        alternatives.extend(crate::bytestream::carried_bytestream_caps());
        alloc::vec::Vec::from([PadTemplate::source(CapsSet::from_alternatives(
            alternatives,
        ))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::PipelinePacket;

    #[test]
    fn builders_set_hint_and_limit() {
        let src = UdpSrc::new("127.0.0.1:5004".parse().unwrap())
            .with_video_size(640, 480)
            .with_framerate(25)
            .with_frame_limit(5);
        assert_eq!((src.width, src.height, src.fps), (640, 480, 25));
        assert_eq!(src.frame_limit, 5);
        assert!(matches!(
            src.caps(),
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            }
        ));
    }

    #[test]
    fn source_filter_resolves_host_names_and_keeps_addresses() {
        let resolved =
            resolve_source_filter(&comma_list("localhost, 192.0.2.7")).expect("both resolve");
        assert!(resolved.iter().any(IpAddr::is_loopback), "{resolved:?}");
        assert!(
            resolved.contains(&"192.0.2.7".parse().unwrap()),
            "{resolved:?}"
        );
    }

    #[test]
    fn sdp_source_filter_sets_the_sender_filter() {
        let sdp = "v=0\r\n\
            c=IN IP4 232.0.0.1\r\n\
            m=video 5000 RTP/AVP 96\r\n\
            a=rtpmap:96 H264/90000\r\n\
            a=source-filter: excl IN IP4 232.0.0.1 192.0.2.7\r\n";
        let src = UdpSrc::new("0.0.0.0:5000".parse().unwrap())
            .with_sdp(sdp)
            .expect("sdp applies");
        assert_eq!(src.source_filter, ["192.0.2.7"]);
        assert!(
            src.udp.source_filter_exclusive,
            "excl drops the listed sender"
        );
    }

    #[test]
    fn from_socket_adopts_the_bound_port() {
        let sock = StdUdpSocket::bind("127.0.0.1:0").unwrap();
        let port = sock.local_addr().unwrap().port();
        let src = UdpSrc::from_socket(sock).unwrap();
        assert_eq!(src.local_port(), Some(port), "adopts the pre-bound port");
    }

    #[tokio::test]
    async fn caps_constraint_is_produces_declared_h264() {
        let mut src = UdpSrc::new("127.0.0.1:5004".parse().unwrap())
            .with_video_size(640, 480)
            .with_framerate(25);
        let expected = src.caps();
        match src.caps_constraint().await.unwrap() {
            CapsConstraint::Produces(set) => assert_eq!(set.alternatives(), &[expected]),
            other => panic!("expected Produces, got {other:?}"),
        };
    }

    #[tokio::test]
    async fn run_before_configure_is_not_configured() {
        // Drive run() directly with a throwaway sink to assert the guard fires
        // before any socket work.
        struct NullSink;
        impl OutputSink for NullSink {
            fn poll_push(
                &mut self,
                _cx: &mut core::task::Context<'_>,
                packet_slot: &mut Option<PipelinePacket>,
            ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
                packet_slot.take();
                core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
            }
        }
        let mut src = UdpSrc::new("127.0.0.1:0".parse().unwrap());
        let mut sink = NullSink;
        let res = src.run(&mut sink).await;
        assert_eq!(res, Err(G2gError::NotConfigured));
    }
}
