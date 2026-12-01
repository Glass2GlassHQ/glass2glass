// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! ST 2110-20 uncompressed video network elements: a sink and source that
//! put the sans-IO `g2g_core::st2110video` core (RFC 4175) on the wire over UDP, with RTP
//! timestamps from the PTP media clock.
//!
//! [`St2110VideoSink`] takes packed raw-video `DataFrame`s (RGBA 8-bit or YUYV
//! 4:2:2), maps each frame's PTS through the elected clock to a PTP/TAI sampling
//! instant, slices the frame into RFC 4175 SRD line runs, and sends the RTP
//! packets to a UDP destination. [`St2110VideoSrc`] binds a UDP socket, reassembles
//! received -20 packets into whole frames (the geometry from its properties, since
//! -20 carries it out of band in SDP), and reconstructs each frame's PTS from the
//! RTP timestamp. Because the timestamp is the shared 90 kHz media clock, a
//! receiver on the same grandmaster stays frame-locked to the source.
//!
//! Uncompressed HD is multi-Gbps, so this is bandwidth-heavy; the loopback CI test
//! uses a tiny frame. 10-bit 4:2:2 (the broadcast norm) follows the wider sampling
//! in the core. The blocking recv in the source runs with a read timeout so it
//! stays cooperative and ends cleanly on a gap.

use core::future::{ready, Future, Ready};
use core::num::NonZeroU8;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use std::net::UdpSocket;

use g2g_core::caps::{framerate_q16_from_fraction, framerate_q16_period_ns};
use g2g_core::frame::Frame;
use g2g_core::meta::AnalyticsMeta;
use g2g_core::query::LatencyReport;
use g2g_core::rtp::RtpAnalyticsExtensions;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ClockSync, ConfigureOutcome, Dim, ElementMetadata,
    FrameTiming, G2gError, MediaClock, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, Rate, RawVideoFormat,
};

use crate::arrivalstamp::RtpArrivalTimeline;
use crate::filesink::io_err;
use crate::st2110dup::{spawn_rtp_receiver, IDLE_TIMEOUT_PROPERTY};
use crate::st2110pacing::{PacedSender, Pacer, PacingProfile};
use crate::st2110sdp::{St2110Essence, St2110Sdp};
#[cfg(unix)]
use crate::st2110serial::{SerialRtpInput, LOG_CATEGORY as SERIAL_LOG_CATEGORY};
use g2g_core::caps_parse::parse_raw_format;
use g2g_core::st2110video::{
    Sampling, St2110VideoDepacketizer, St2110VideoFrame, St2110VideoPacketizer,
};

/// The frame period from a `Caps::RawVideo` framerate, or 0 if not fixed (do
/// not pace).
fn caps_frame_period_ns(caps: &Caps) -> u64 {
    match caps {
        Caps::RawVideo {
            framerate: Rate::Fixed(q16),
            ..
        } => framerate_q16_period_ns(*q16).unwrap_or(0),
        _ => 0,
    }
}

fn any_geometry_sampling_formats() -> CapsSet {
    let alternatives = [
        RawVideoFormat::Rgba8,
        RawVideoFormat::Yuyv,
        RawVideoFormat::I422p10,
    ]
    .map(|format| Caps::RawVideo {
        format,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    })
    .to_vec();
    CapsSet::from_alternatives(alternatives)
}

/// Extract the geometry from an absolute `Caps::RawVideo` with a -20-mappable
/// format: returns (format, width, height). Errors on a non-raw caps, an unmapped
/// format, or a non-fixed dimension.
fn video_geometry(caps: &Caps) -> Result<(RawVideoFormat, usize, usize), G2gError> {
    match caps {
        Caps::RawVideo {
            format,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            ..
        } if Sampling::from_format(*format).is_some() => Ok((*format, *w as usize, *h as usize)),
        _ => Err(G2gError::CapsMismatch),
    }
}

// ================================================================
// Sink
// ================================================================

/// ST 2110-20 video sink: packed raw-video `DataFrame`s -> RFC 4175 RTP over UDP.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::st2110videortp::St2110VideoSink;
///
/// let sink = St2110VideoSink::new();
/// assert!(sink.sdp((60, 1)).is_none());
/// ```
pub struct St2110VideoSink {
    host: String,
    port: u16,
    payload_type: u8,
    ssrc: u32,
    max_packet: usize,
    width: usize,
    height: usize,
    sampling: Option<Sampling>,
    packetizer: Option<St2110VideoPacketizer>,
    sender: Option<PacedSender>,
    clock_sync: Option<ClockSync>,
    /// ST 2110-21 sender pacing profile (None = burst all packets, the default).
    pacing: Option<PacingProfile>,
    /// Frame period in ns (from the negotiated framerate), for the -21 schedule.
    frame_period_ns: u64,
}

impl core::fmt::Debug for St2110VideoSink {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("St2110VideoSink")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl Default for St2110VideoSink {
    fn default() -> Self {
        Self::new()
    }
}

impl St2110VideoSink {
    /// A sink to `127.0.0.1:5008` (RTP), dynamic PT 96, 1460-octet packets.
    pub fn new() -> Self {
        Self {
            host: String::from("127.0.0.1"),
            port: 5008,
            payload_type: 96,
            ssrc: 0x3273_3230, // "s2 0"
            max_packet: 1460,
            width: 0,
            height: 0,
            sampling: None,
            packetizer: None,
            sender: None,
            clock_sync: None,
            pacing: None,
            frame_period_ns: 0,
        }
    }

    /// Build the ST 2110-20 SDP advertising this sink's stream, given the source
    /// `exact_fps` (numerator, denominator; the sink does not observe the frame
    /// rate itself). `None` until the sink is configured. A publisher hands this
    /// SDP to receivers, whose [`St2110VideoSrc::apply_sdp`] auto-configures them.
    pub fn sdp(&self, exact_fps: (u32, u32)) -> Option<St2110Sdp> {
        let sampling = self.sampling?;
        Some(St2110Sdp {
            essence: St2110Essence::Video {
                sampling,
                width: self.width as u32,
                height: self.height as u32,
                exact_fps,
            },
            payload_type: self.payload_type,
            address: self.host.clone(),
            port: self.port,
            ptp: None,
        })
    }
}

impl AsyncElement for St2110VideoSink {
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
        video_geometry(upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    // fixed geometry is left to `video_geometry` in configure
    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(any_geometry_sampling_formats())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let (format, width, height) = video_geometry(absolute_caps)?;
        let sampling = Sampling::from_format(format).ok_or(G2gError::CapsMismatch)?;
        self.width = width;
        self.height = height;
        self.sampling = Some(sampling);
        self.frame_period_ns = caps_frame_period_ns(absolute_caps);
        // receivers drop rtp packets whose sequence number restarts under the same ssrc
        if let Some(packetizer) = self.packetizer.as_mut() {
            packetizer.set_sampling(sampling);
            return Ok(ConfigureOutcome::Accepted);
        }
        self.packetizer = Some(St2110VideoPacketizer::new(
            self.payload_type,
            self.ssrc,
            sampling,
            self.max_packet,
        ));
        let sock = UdpSocket::bind(("0.0.0.0", 0)).map_err(io_err)?;
        sock.connect((self.host.as_str(), self.port))
            .map_err(io_err)?;
        self.sender = Some(PacedSender::spawn(sock).map_err(io_err)?);
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "ST 2110-20 video sink",
            "Sink/Network",
            "Sends uncompressed video as ST 2110-20 (RFC 4175) RTP over UDP",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new("host", PropKind::Str, "Destination host / multicast group")
                .with_default("127.0.0.1"),
            PropertySpec::new("port", PropKind::Uint, "Destination UDP port").with_default("5008"),
            PropertySpec::new("payload-type", PropKind::Uint, "Dynamic RTP payload type")
                .with_default("96"),
            PropertySpec::new("ssrc", PropKind::Uint, "RTP SSRC"),
            PropertySpec::new(
                "max-packet",
                PropKind::Uint,
                "Max RTP packet size in octets",
            )
            .with_default("1460"),
            PropertySpec::new(
                "pacing",
                PropKind::Str,
                "ST 2110-21 sender pacing: off / linear / gapped",
            )
            .with_default("off"),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "host" => {
                self.host = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "port" => {
                self.port = u16::try_from(value.as_uint().ok_or(PropError::Type)?)
                    .map_err(|_| PropError::Value)?;
                Ok(())
            }
            "payload-type" => {
                self.payload_type = (value.as_uint().ok_or(PropError::Type)? as u8) & 0x7f;
                Ok(())
            }
            "ssrc" => {
                self.ssrc = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "max-packet" => {
                self.max_packet = value.as_uint().ok_or(PropError::Type)? as usize;
                Ok(())
            }
            "pacing" => {
                self.pacing = match value.as_str().ok_or(PropError::Type)? {
                    "off" => None,
                    "linear" => Some(PacingProfile::Linear),
                    "gapped" => Some(PacingProfile::Gapped),
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "host" => Some(PropValue::Str(self.host.clone())),
            "port" => Some(PropValue::Uint(u64::from(self.port))),
            "payload-type" => Some(PropValue::Uint(u64::from(self.payload_type))),
            "ssrc" => Some(PropValue::Uint(u64::from(self.ssrc))),
            "max-packet" => Some(PropValue::Uint(self.max_packet as u64)),
            "pacing" => Some(PropValue::Str(
                match self.pacing {
                    None => "off",
                    Some(PacingProfile::Linear) => "linear",
                    Some(PacingProfile::Gapped) => "gapped",
                }
                .into(),
            )),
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
                    let pkt = self.packetizer.as_mut().ok_or(G2gError::NotConfigured)?;
                    let sender = self.sender.as_ref().ok_or(G2gError::NotConfigured)?;
                    // The frame's sampling instant on the PTP timeline: base + PTS.
                    let base = self.clock_sync.as_ref().map_or(0, ClockSync::base_time);
                    let tai = base.saturating_add(frame.timing.pts_ns);
                    let packets = pkt
                        .packetize(slice, self.width, self.height, tai)
                        .ok_or(G2gError::CapsMismatch)?;
                    // ST 2110-21 pacing, a burst when it is off or the period unknown
                    let pacer = self
                        .pacing
                        .filter(|_| self.frame_period_ns > 0)
                        .map(|profile| Pacer::new(profile, packets.len(), self.frame_period_ns));
                    sender.send(packets, pacer).await.map_err(io_err)
                }
                PipelinePacket::CapsChanged(c) => {
                    video_geometry(&c)?;
                    Ok(())
                }
                _ => Ok(()),
            }
        })
    }
}

impl PadTemplates for St2110VideoSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(any_geometry_sampling_formats())])
    }
}

// ================================================================
// Source
// ================================================================

/// ST 2110-20 video source: RFC 4175 RTP over UDP -> packed raw-video `DataFrame`s.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::st2110videortp::St2110VideoSrc;
///
/// let src = St2110VideoSrc::new();
/// assert_eq!(src.local_port(), None);
/// ```
pub struct St2110VideoSrc {
    address: String,
    port: u16,
    format: RawVideoFormat,
    width: usize,
    height: usize,
    framerate_fps: u32,
    idle_timeout_ns: u64,
    analytics_extensions: RtpAnalyticsExtensions,
    #[cfg(unix)]
    serial_device: String,
    #[cfg(unix)]
    serial: Option<SerialRtpInput>,
    socket: Option<UdpSocket>,
    /// ST 2110-7 seamless protection: when set, a second ("blue") path is bound and
    /// the two streams are merged by RTP sequence number (see [`RedundantRtpReceiver`]).
    redundant: bool,
    redundant_address: String,
    redundant_port: u16,
    socket2: Option<UdpSocket>,
    clock_sync: Option<ClockSync>,
}

enum ReceivedUnit {
    Frame {
        video: St2110VideoFrame,
        analytics: Option<AnalyticsMeta>,
    },
    #[cfg(unix)]
    SenderRestarted,
}

/// Build one output `Frame` from a reassembled -20 frame's bytes and RTP timestamp,
/// reconstructing the PTS as the media-clock offset from the first frame. Shared by
/// the single-path and redundant (-7) receive loops.
fn build_frame(
    bytes: Vec<u8>,
    rtp_timestamp: u32,
    clock: &MediaClock,
    timeline: &mut RtpArrivalTimeline,
    count: u64,
) -> Frame {
    let pts_ns = timeline.pts_ns(rtp_timestamp, clock.rate_hz());
    Frame::from_system_bytes(
        bytes,
        FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        },
        count,
    )
}

impl core::fmt::Debug for St2110VideoSrc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("St2110VideoSrc")
            .field("address", &self.address)
            .field("port", &self.port)
            .field("format", &self.format)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl Default for St2110VideoSrc {
    fn default() -> Self {
        Self::new()
    }
}

impl St2110VideoSrc {
    /// A source binding `0.0.0.0:5008`, 1280x720 YUYV at 60 fps, waiting for packets until stopped.
    pub fn new() -> Self {
        Self {
            address: String::from("0.0.0.0"),
            port: 5008,
            format: RawVideoFormat::Yuyv,
            width: 1280,
            height: 720,
            framerate_fps: 60,
            idle_timeout_ns: 0,
            analytics_extensions: RtpAnalyticsExtensions::default(),
            #[cfg(unix)]
            serial_device: String::new(),
            #[cfg(unix)]
            serial: None,
            socket: None,
            redundant: false,
            redundant_address: String::from("0.0.0.0"),
            redundant_port: 5009,
            socket2: None,
            clock_sync: None,
        }
    }

    /// The bound local UDP port of the primary ("red") path after
    /// `configure_pipeline` (for tests binding an ephemeral port with `port = 0`).
    pub fn local_port(&self) -> Option<u16> {
        self.socket
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.port())
    }

    /// The bound local UDP port of the redundant ("blue") path, or `None` if
    /// redundancy is off or unbound.
    pub fn redundant_local_port(&self) -> Option<u16> {
        self.socket2
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.port())
    }

    /// Auto-configure this source's geometry from a parsed video [`St2110Sdp`] (the
    /// receiver path: a publisher's SDP names the format / size / rate / group /
    /// port). Returns false, leaving the source unchanged, if the SDP is not a video
    /// essence. Call before `configure_pipeline`. The bind address stays as
    /// configured (a receiver joins the group on its chosen interface); the group
    /// address is available on the SDP for a caller that wants to bind it directly.
    pub fn apply_sdp(&mut self, sdp: &St2110Sdp) -> bool {
        let St2110Essence::Video {
            sampling,
            width,
            height,
            exact_fps,
        } = &sdp.essence
        else {
            return false;
        };
        self.format = sampling.raw_format();
        self.width = *width as usize;
        self.height = *height as usize;
        // exactframerate (num/den) rounded to whole fps for the emitted caps Rate.
        self.framerate_fps = match exact_fps.1 {
            0 | 1 => exact_fps.0,
            den => (exact_fps.0 + den / 2) / den,
        };
        self.port = sdp.port;
        true
    }

    fn caps(&self) -> Result<Caps, G2gError> {
        let framerate_q16 =
            framerate_q16_from_fraction(self.framerate_fps, 1).ok_or(G2gError::CapsMismatch)?;
        Ok(Caps::RawVideo {
            format: self.format,
            width: Dim::Fixed(self.width as u32),
            height: Dim::Fixed(self.height as u32),
            framerate: Rate::Fixed(framerate_q16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        })
    }

    fn receive<D>(
        &mut self,
        depacketize: D,
    ) -> Result<tokio::sync::mpsc::Receiver<std::io::Result<ReceivedUnit>>, G2gError>
    where
        D: FnMut(&[u8]) -> Option<ReceivedUnit> + Send + 'static,
    {
        #[cfg(unix)]
        if let Some(serial) = self.serial.take() {
            return serial
                .receive(self.idle_timeout_ns, depacketize, || {
                    ReceivedUnit::SenderRestarted
                })
                .map_err(io_err);
        }
        let socket = self.socket.as_ref().ok_or(G2gError::NotConfigured)?;
        let mut paths = alloc::vec![socket.try_clone().map_err(io_err)?];
        // ST 2110-7: a packet lost on one path arrives on the other
        if self.redundant {
            let redundant_socket = self.socket2.as_ref().ok_or(G2gError::NotConfigured)?;
            paths.push(redundant_socket.try_clone().map_err(io_err)?);
        }
        spawn_rtp_receiver(paths, self.idle_timeout_ns, depacketize).map_err(io_err)
    }
}

impl SourceLoop for St2110VideoSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(self.caps())
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // Validate the geometry maps to a -20 sampling before binding.
        St2110VideoDepacketizer::new(self.format, self.width, self.height)
            .ok_or(G2gError::CapsMismatch)?;
        #[cfg(unix)]
        {
            self.serial = None;
            if !self.serial_device.is_empty() {
                self.socket = None;
                self.socket2 = None;
                let serial = SerialRtpInput::open(&self.serial_device).map_err(|error| {
                    g2g_core::log::path_io_err(
                        SERIAL_LOG_CATEGORY,
                        "open",
                        &self.serial_device,
                        error,
                    )
                })?;
                self.serial = Some(serial);
                return Ok(ConfigureOutcome::Accepted);
            }
        }
        let sock = UdpSocket::bind((self.address.as_str(), self.port)).map_err(io_err)?;
        self.socket = Some(sock);
        // ST 2110-7: bind the redundant ("blue") path too.
        if self.redundant {
            let sock2 = UdpSocket::bind((self.redundant_address.as_str(), self.redundant_port))
                .map_err(io_err)?;
            self.socket2 = Some(sock2);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ST2110_VIDEO_SRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "ST 2110-20 video source",
            "Source/Network",
            "Receives RFC 4175 raw video over RTP into frames",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            #[cfg(unix)]
            "serial-device" => {
                let device = value.as_str().ok_or(PropError::Type)?;
                if self.redundant && !device.is_empty() {
                    return Err(PropError::Value);
                }
                self.serial_device = device.into();
                Ok(())
            }
            "address" => {
                self.address = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "port" => {
                self.port = u16::try_from(value.as_uint().ok_or(PropError::Type)?)
                    .map_err(|_| PropError::Value)?;
                Ok(())
            }
            "format" => {
                let f = parse_raw_format(value.as_str().ok_or(PropError::Type)?)
                    .filter(|f| Sampling::from_format(*f).is_some())
                    .ok_or(PropError::Value)?;
                self.format = f;
                Ok(())
            }
            "width" => {
                self.width = value.as_uint().ok_or(PropError::Type)? as usize;
                Ok(())
            }
            "height" => {
                self.height = value.as_uint().ok_or(PropError::Type)? as usize;
                Ok(())
            }
            "framerate" => {
                self.framerate_fps = value.as_uint().ok_or(PropError::Type)? as u32;
                Ok(())
            }
            "redundant" => {
                let redundant = value.as_bool().ok_or(PropError::Type)?;
                #[cfg(unix)]
                if redundant && !self.serial_device.is_empty() {
                    return Err(PropError::Value);
                }
                self.redundant = redundant;
                Ok(())
            }
            "redundant-address" => {
                self.redundant_address = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "redundant-port" => {
                self.redundant_port = u16::try_from(value.as_uint().ok_or(PropError::Type)?)
                    .map_err(|_| PropError::Value)?;
                Ok(())
            }
            "idle-timeout" => {
                self.idle_timeout_ns = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            "classification-extension-id" | "detection-extension-id" => {
                let id = value.as_uint().ok_or(PropError::Type)?;
                let id = NonZeroU8::new(u8::try_from(id).map_err(|_| PropError::Value)?);
                if name == "classification-extension-id" {
                    self.analytics_extensions.classification = id;
                } else {
                    self.analytics_extensions.detection = id;
                }
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            #[cfg(unix)]
            "serial-device" => Some(PropValue::Str(self.serial_device.clone())),
            "address" => Some(PropValue::Str(self.address.clone())),
            "port" => Some(PropValue::Uint(u64::from(self.port))),
            "format" => Some(PropValue::Str(self.format.gst_name().into())),
            "width" => Some(PropValue::Uint(self.width as u64)),
            "height" => Some(PropValue::Uint(self.height as u64)),
            "framerate" => Some(PropValue::Uint(u64::from(self.framerate_fps))),
            "redundant" => Some(PropValue::Bool(self.redundant)),
            "redundant-address" => Some(PropValue::Str(self.redundant_address.clone())),
            "redundant-port" => Some(PropValue::Uint(u64::from(self.redundant_port))),
            "idle-timeout" => Some(PropValue::Uint(self.idle_timeout_ns)),
            "classification-extension-id" => Some(PropValue::Uint(
                self.analytics_extensions
                    .classification
                    .map_or(0, |id| u64::from(id.get())),
            )),
            "detection-extension-id" => Some(PropValue::Uint(
                self.analytics_extensions
                    .detection
                    .map_or(0, |id| u64::from(id.get())),
            )),
            _ => None,
        }
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let mut depack = St2110VideoDepacketizer::new(self.format, self.width, self.height)
                .ok_or(G2gError::CapsMismatch)?;
            let clock = MediaClock::video();
            let mut timeline = RtpArrivalTimeline::new(self.clock_sync.clone());
            let mut count = 0u64;
            let analytics_extensions = self.analytics_extensions;
            let mut frames = self.receive(move |datagram| {
                Some(ReceivedUnit::Frame {
                    video: depack.depacketize(datagram)?,
                    analytics: analytics_extensions.extract(datagram),
                })
            })?;
            while let Some(received) = frames.recv().await {
                let (vframe, analytics) = match received.map_err(io_err)? {
                    ReceivedUnit::Frame { video, analytics } => (video, analytics),
                    #[cfg(unix)]
                    ReceivedUnit::SenderRestarted => {
                        timeline.start_new_sender_timeline();
                        continue;
                    }
                };
                let mut frame = build_frame(
                    vframe.bytes,
                    vframe.rtp_timestamp,
                    &clock,
                    &mut timeline,
                    count,
                );
                if let Some(meta) = analytics {
                    frame.meta.attach(meta);
                }
                out.push(PipelinePacket::DataFrame(frame)).await?;
                count += 1;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(count)
        })
    }
}

// The source's geometry is set via properties (the -20 stream description is out
// of band); expose them so `gst-launch`-style config works.
static ST2110_VIDEO_SRC_PROPS: &[PropertySpec] = &[
    #[cfg(unix)]
    PropertySpec::new(
        "serial-device",
        PropKind::Str,
        "Serial device carrying length-prefixed SLIP RTP (empty uses UDP)",
    )
    .with_default(""),
    PropertySpec::new("address", PropKind::Str, "Local bind address").with_default("0.0.0.0"),
    PropertySpec::new("port", PropKind::Uint, "Local UDP port").with_default("5008"),
    PropertySpec::new(
        "format",
        PropKind::Str,
        "Raw video format (rgba / yuyv / i422_10le / gray8)",
    )
    .with_default("yuyv"),
    PropertySpec::new("width", PropKind::Uint, "Frame width in pixels").with_default("1280"),
    PropertySpec::new("height", PropKind::Uint, "Frame height in pixels").with_default("720"),
    PropertySpec::new("framerate", PropKind::Uint, "Frame rate in fps").with_default("60"),
    PropertySpec::new(
        "redundant",
        PropKind::Bool,
        "ST 2110-7 seamless protection: join a second (blue) path",
    )
    .with_default("false"),
    PropertySpec::new("redundant-address", PropKind::Str, "Blue-path bind address")
        .with_default("0.0.0.0"),
    PropertySpec::new("redundant-port", PropKind::Uint, "Blue-path UDP port").with_default("5009"),
    IDLE_TIMEOUT_PROPERTY,
    PropertySpec::new(
        "classification-extension-id",
        PropKind::Uint,
        "RFC 8285 id carrying a frame's classification as a confidence byte and a class name (0 = off)",
    )
    .with_default("0")
    .with_range("0", "255"),
    PropertySpec::new(
        "detection-extension-id",
        PropKind::Uint,
        "RFC 8285 id carrying a class name and normalized detection boxes with confidence (0 = off)",
    )
    .with_default("0")
    .with_range("0", "255"),
];

impl PadTemplates for St2110VideoSrc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::source(any_geometry_sampling_formats())])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::meta::{AnalyticsMeta, AnalyticsNode};
    use g2g_core::rtp::{
        ClassificationExtension, DetectionBox, DetectionExtension, RtpHeader, RTP_HEADER_LEN,
    };
    use g2g_core::runtime::block_on;
    use g2g_core::{MonotonicClock, PushOutcome, StaticTransform};
    use g2g_mcu::{PacketSender, RawVideoRtpSend};
    use std::sync::Arc;

    /// Collects the packed bytes of every DataFrame the source emits.
    #[derive(Default)]
    struct Capture {
        frames: Vec<Vec<u8>>,
        pts_ns: Vec<u64>,
        metas: Vec<g2g_core::meta::FrameMetaSet>,
        eos: bool,
    }
    impl OutputSink for Capture {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                match packet {
                    PipelinePacket::DataFrame(f) => {
                        if let Some(s) = f.domain.as_system_slice() {
                            self.frames.push(s.to_vec());
                        }
                        self.pts_ns.push(f.timing.pts_ns);
                        self.metas.push(f.meta);
                    }
                    PipelinePacket::Eos => self.eos = true,
                    _ => {}
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    fn raw_frame(bytes: Vec<u8>, pts_ns: u64) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            bytes,
            FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            },
            0,
        ))
    }

    #[test]
    fn a_mid_stream_caps_change_keeps_the_rtp_sequence_going() {
        let video = |format, width: usize, height: usize| Caps::RawVideo {
            format,
            width: Dim::Fixed(width as u32),
            height: Dim::Fixed(height as u32),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let receiver = crate::testutil::rtp_receiver();
        let mut sink = St2110VideoSink::new();
        sink.host = String::from("127.0.0.1");
        sink.port = receiver.local_addr().unwrap().port();
        sink.max_packet = 80;
        let clock: Arc<dyn g2g_core::PipelineClock + Send + Sync> = Arc::new(MonotonicClock);
        sink.set_clock_sync(ClockSync::new(clock, 1_700_000_000_000_000_000));
        let mut sequences = Vec::new();
        for (format, width, height, bytes_per_pixel) in [
            (RawVideoFormat::Rgba8, 16, 8, 4),
            (RawVideoFormat::Gray8, 8, 8, 1),
        ] {
            sink.configure_pipeline(&video(format, width, height))
                .expect("sink configures");
            let frame = alloc::vec![0x5a; width * height * bytes_per_pixel];
            block_on(sink.process(raw_frame(frame, 0), &mut Capture::default()))
                .expect("sink sends");
            sequences.extend(crate::testutil::received_rtp_sequences(&receiver));
        }
        crate::testutil::assert_consecutive(&sequences);
    }

    #[test]
    fn video_sink_to_src_over_udp_loopback() {
        // End to end on real UDP (localhost): sink -> UDP -> src. A small frame with
        // a small MTU exercises SRD splitting; UDP buffers the packets so we send
        // then receive sequentially, no threads.
        let (w, h) = (16usize, 8usize);
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(w as u32),
            height: Dim::Fixed(h as u32),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };

        let mut src = St2110VideoSrc::new();
        src.set_property("address", PropValue::Str("127.0.0.1".into()))
            .unwrap();
        src.set_property("port", PropValue::Uint(0)).unwrap();
        src.set_property("format", PropValue::Str("rgba".into()))
            .unwrap();
        src.set_property("width", PropValue::Uint(w as u64))
            .unwrap();
        src.set_property("height", PropValue::Uint(h as u64))
            .unwrap();
        src.set_property("idle-timeout", PropValue::Uint(300_000_000))
            .unwrap();
        src.configure_pipeline(&caps).expect("src binds");
        let port = src.local_port().expect("bound port");

        let mut sink = St2110VideoSink::new();
        sink.host = String::from("127.0.0.1");
        sink.port = port;
        sink.max_packet = 80; // force many SRD-split packets across the frame
        sink.configure_pipeline(&caps).expect("sink configures");
        let clock: Arc<dyn g2g_core::PipelineClock + Send + Sync> = Arc::new(MonotonicClock);
        sink.set_clock_sync(ClockSync::new(clock, 1_700_000_000_000_000_000));

        // A distinct RGBA test frame.
        let input: Vec<u8> = (0..w * 4 * h).map(|i| (i * 11 + 5) as u8).collect();
        let mut null = Capture::default();
        block_on(sink.process(raw_frame(input.clone(), 0), &mut null)).expect("sink sends");

        let mut cap = Capture::default();
        let n = block_on(src.run(&mut cap)).expect("src runs");

        assert_eq!(n, 1, "one frame reassembled");
        assert!(cap.eos, "source emitted EOS on the gap");
        assert_eq!(cap.frames.len(), 1);
        assert_eq!(
            cap.frames[0], input,
            "RGBA frame survives sink -> UDP -> src"
        );
    }

    #[test]
    fn udp_reassembles_video_and_analytics() {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        assert_analytics(St2110VideoSrc::new(), |src, packet| {
            socket
                .send_to(packet, ("127.0.0.1", src.local_port().expect("bound port")))
                .unwrap();
        });
    }

    #[cfg(target_os = "linux")]
    struct Pty {
        master: std::fs::File,
        slave: std::fs::File,
        path: String,
    }

    #[cfg(target_os = "linux")]
    fn open_pty() -> Pty {
        use core::ffi::CStr;
        use core::ptr::null_mut;
        use std::fs::File;
        use std::os::fd::FromRawFd;

        // ptys start in cooked mode, which rewrites bytes written before the source sets raw mode
        // SAFETY: an all-zero termios is valid storage for cfmakeraw to fill.
        let mut raw: libc::termios = unsafe { core::mem::zeroed() };
        // SAFETY: `raw` is a valid termios structure.
        unsafe { libc::cfmakeraw(&mut raw) };
        let (mut master, mut slave) = (-1, -1);
        // SAFETY: the fds are writable, `raw` outlives the call, and null keeps the default size.
        let opened =
            unsafe { libc::openpty(&mut master, &mut slave, null_mut(), &raw, null_mut()) };
        assert_eq!(opened, 0);
        let mut path = [0; 128];
        // SAFETY: `slave` is open and `path` has room for at most its length.
        let named = unsafe { libc::ttyname_r(slave, path.as_mut_ptr(), path.len()) };
        assert_eq!(named, 0);
        // SAFETY: a successful ttyname_r writes a NUL-terminated path.
        let path = unsafe { CStr::from_ptr(path.as_ptr()) }
            .to_str()
            .unwrap()
            .into();
        // SAFETY: openpty returned two newly owned, distinct descriptors.
        let (master, slave) = unsafe { (File::from_raw_fd(master), File::from_raw_fd(slave)) };
        Pty {
            master,
            slave,
            path,
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn serial_device_reassembles_video_and_analytics() {
        use std::io::Write;

        let Pty {
            mut master,
            slave: _slave,
            path,
        } = open_pty();
        let mut src = St2110VideoSrc::new();
        src.set_property("serial-device", PropValue::Str(path))
            .unwrap();
        assert_analytics(src, |src, packet| {
            assert_eq!(src.local_port(), None, "the wired path uses no socket");
            let mut encoded = [0; 2810];
            let (header, payload) = packet.split_at(g2g_core::rtp::RTP_HEADER_LEN);
            let length =
                g2g_core::rtpserial::encode(header.try_into().unwrap(), payload, &mut encoded)
                    .unwrap();
            master.write_all(b"boot log\n").unwrap();
            master.write_all(&encoded[..length - 3]).unwrap();
            master.write_all(&encoded[..length]).unwrap();
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn serial_device_survives_an_unplugged_board_that_restarts_its_stream() {
        use std::io::Write;

        const SIDE: usize = 8;
        const SECOND_NS: u64 = 1_000_000_000;
        // the board's media clock before it was unplugged, and again from its restart
        const BEFORE_UNPLUG_NS: u64 = 100 * SECOND_NS;
        const AFTER_RESTART_NS: u64 = SECOND_NS;
        const FRAME_NS: u64 = SECOND_NS / 10;
        // long enough to read what the board sent before its pty closes
        const READ_TIME: std::time::Duration = std::time::Duration::from_millis(300);

        fn serial_frame(packetizer: &mut St2110VideoPacketizer, value: u8, tai_ns: u64) -> Vec<u8> {
            let picture = alloc::vec![value; SIDE * SIDE];
            let mut bytes = Vec::new();
            for packet in packetizer.packetize(&picture, SIDE, SIDE, tai_ns).unwrap() {
                let (header, payload) = packet.split_at(RTP_HEADER_LEN);
                let mut encoded = [0; 512];
                let length =
                    g2g_core::rtpserial::encode(header.try_into().unwrap(), payload, &mut encoded)
                        .unwrap();
                bytes.extend_from_slice(&encoded[..length]);
            }
            bytes
        }
        let board = || St2110VideoPacketizer::new(96, 1, Sampling::Gray8, 256);

        let link =
            std::env::temp_dir().join(alloc::format!("g2g-serial-board-{}", std::process::id()));
        let _ = std::fs::remove_file(&link);
        let first = open_pty();
        std::os::unix::fs::symlink(&first.path, &link).unwrap();

        let mut src = St2110VideoSrc::new();
        for (name, value) in [
            (
                "serial-device",
                PropValue::Str(link.to_str().unwrap().into()),
            ),
            ("format", PropValue::Str("gray8".into())),
            ("width", PropValue::Uint(SIDE as u64)),
            ("height", PropValue::Uint(SIDE as u64)),
            ("idle-timeout", PropValue::Uint(2 * SECOND_NS)),
        ] {
            src.set_property(name, value).unwrap();
        }
        src.configure_pipeline(&src.caps().unwrap())
            .expect("src opens the board");
        let running = std::thread::spawn(move || {
            let mut cap = Capture::default();
            block_on(src.run(&mut cap)).expect("src runs");
            cap
        });

        let mut packetizer = board();
        for (value, tai_ns) in [(10, BEFORE_UNPLUG_NS), (11, BEFORE_UNPLUG_NS + FRAME_NS)] {
            (&first.master)
                .write_all(&serial_frame(&mut packetizer, value, tai_ns))
                .unwrap();
        }
        std::thread::sleep(READ_TIME);
        let first_path = first.path.clone();
        drop(first);
        std::thread::sleep(READ_TIME);
        let still_open = std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
            .any(|target| target.to_string_lossy().starts_with(first_path.as_str()));
        assert!(
            !still_open,
            "the source closed the unplugged device while it waits"
        );

        let second = open_pty();
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&second.path, &link).unwrap();
        // the source discards what reached the device before it opened it
        std::thread::sleep(READ_TIME);
        let mut packetizer = board();
        for (value, tai_ns) in [(12, AFTER_RESTART_NS), (13, AFTER_RESTART_NS + FRAME_NS)] {
            (&second.master)
                .write_all(&serial_frame(&mut packetizer, value, tai_ns))
                .unwrap();
        }

        let cap = running.join().unwrap();
        std::fs::remove_file(&link).unwrap();
        let values: Vec<u8> = cap.frames.iter().map(|frame| frame[0]).collect();
        assert_eq!(
            values,
            [10, 11, 12, 13],
            "frames from before and after the unplug"
        );
        assert!(
            cap.pts_ns.windows(2).all(|pair| pair[0] < pair[1]),
            "the restarted board's timestamps continue the timeline: {:?}",
            cap.pts_ns
        );
        assert!(cap.eos);
    }

    fn assert_analytics(mut src: St2110VideoSrc, mut send: impl FnMut(&St2110VideoSrc, &[u8])) {
        const CLASSIFICATION_ID: u8 = 1;
        const DETECTION_ID: u8 = 2;
        const SIDE: usize = 8;
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Gray8,
            width: Dim::Fixed(SIDE as u32),
            height: Dim::Fixed(SIDE as u32),
            framerate: Rate::Fixed(10 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        src.set_property("address", PropValue::Str("127.0.0.1".into()))
            .unwrap();
        src.set_property("port", PropValue::Uint(0)).unwrap();
        src.set_property("format", PropValue::Str("gray8".into()))
            .unwrap();
        src.set_property("width", PropValue::Uint(SIDE as u64))
            .unwrap();
        src.set_property("height", PropValue::Uint(SIDE as u64))
            .unwrap();
        src.set_property("idle-timeout", PropValue::Uint(300_000_000))
            .unwrap();
        src.set_property(
            "classification-extension-id",
            PropValue::Uint(u64::from(CLASSIFICATION_ID)),
        )
        .unwrap();
        src.set_property(
            "detection-extension-id",
            PropValue::Uint(u64::from(DETECTION_ID)),
        )
        .unwrap();
        src.configure_pipeline(&caps).expect("src binds");

        let mut label = [0u8; 16];
        let label_len = ClassificationExtension {
            confidence: 0.9,
            name: "person",
        }
        .write(&mut label)
        .unwrap();
        let mut detection = [0; 32];
        let len = DetectionExtension::write(
            &[
                (
                    "person",
                    DetectionBox::new([0.25, 0.125, 0.75, 0.75], 0.8).unwrap(),
                ),
                (
                    "cart",
                    DetectionBox::new([0.0, 0.0, 0.125, 0.5], 0.6).unwrap(),
                ),
            ],
            &mut detection,
        )
        .unwrap();

        struct SendPackets<F>(F);
        impl<F: FnMut(&[u8])> PacketSender for SendPackets<F> {
            async fn send(
                &mut self,
                header: &[u8; RTP_HEADER_LEN],
                payload: &[u8],
            ) -> Result<(), G2gError> {
                (self.0)(&[header.as_slice(), payload].concat());
                Ok(())
            }
        }
        let tx = SendPackets(|packet: &[u8]| {
            if !RtpHeader::parse(packet).unwrap().header.marker {
                assert!(RtpHeader::find_extension(packet, DETECTION_ID).is_none());
            }
            send(&src, packet);
        });
        let mut tx = RawVideoRtpSend::<_, 128>::new(tx, Sampling::Gray8, SIDE, SIDE, 96, 1)
            .unwrap()
            .with_trailer_extension(CLASSIFICATION_ID)
            .with_prefixed_trailer_extension(DETECTION_ID);
        let picture = alloc::vec![77u8; SIDE * SIDE];
        for (seq, boxes) in [&detection[..len], &[], &detection[..len - 1]]
            .into_iter()
            .enumerate()
        {
            let bytes = [
                picture.as_slice(),
                &[boxes.len() as u8],
                boxes,
                &label[..label_len],
            ]
            .concat();
            let frame = Frame::from_system_bytes(
                bytes,
                FrameTiming {
                    pts_ns: seq as u64 * 100_000_000,
                    ..FrameTiming::default()
                },
                seq as u64,
            );
            drop(block_on(tx.process(frame)).unwrap());
        }

        let mut cap = Capture::default();
        block_on(src.run(&mut cap)).expect("src runs");
        assert_eq!(cap.frames, [picture.clone(), picture.clone(), picture]);
        for (index, meta) in cap.metas.iter().enumerate() {
            let meta = meta
                .get::<AnalyticsMeta>()
                .expect("the frame carries the classification");
            let Some(AnalyticsNode::Classification(classification)) = meta.nodes.first() else {
                panic!("expected a classification node, got {:?}", meta.nodes);
            };
            assert_eq!(meta.class_name(classification.label), Some("person"));
            assert!((classification.confidence - 0.9).abs() < 0.01);
            let mut boxes = meta.detections();
            if index == 0 {
                let person = boxes.next().expect("the frame carries the person box");
                assert_eq!(person.label, classification.label);
                assert!((person.confidence - 0.8).abs() < 0.01);
                for (actual, expected) in
                    [person.bbox.x, person.bbox.y, person.bbox.w, person.bbox.h]
                        .into_iter()
                        .zip([0.25, 0.125, 0.5, 0.625])
                {
                    assert!((actual - expected).abs() < 0.0001);
                }
                let cart = boxes.next().expect("the second class has its own box");
                assert_eq!(meta.class_name(cart.label), Some("cart"));
            }
            assert!(boxes.next().is_none());
        }
    }

    #[test]
    fn video_10bit_422_sink_to_src_over_udp_loopback() {
        // The planar I422p10 path end to end: sink bit-packs to 10-bit pgroups on
        // the wire, src unpacks back to the three planes.
        let (w, h) = (4usize, 4usize);
        let caps = Caps::RawVideo {
            format: RawVideoFormat::I422p10,
            width: Dim::Fixed(w as u32),
            height: Dim::Fixed(h as u32),
            framerate: Rate::Fixed(60 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };

        let mut src = St2110VideoSrc::new();
        src.set_property("address", PropValue::Str("127.0.0.1".into()))
            .unwrap();
        src.set_property("port", PropValue::Uint(0)).unwrap();
        src.set_property("format", PropValue::Str("i422_10le".into()))
            .unwrap();
        src.set_property("width", PropValue::Uint(w as u64))
            .unwrap();
        src.set_property("height", PropValue::Uint(h as u64))
            .unwrap();
        src.set_property("idle-timeout", PropValue::Uint(300_000_000))
            .unwrap();
        src.configure_pipeline(&caps).expect("src binds");
        let port = src.local_port().expect("bound port");

        let mut sink = St2110VideoSink::new();
        sink.host = String::from("127.0.0.1");
        sink.port = port;
        sink.configure_pipeline(&caps).expect("sink configures");

        // A planar I422p10 buffer of distinct 10-bit samples.
        let mut input = alloc::vec![0u8; w * h * 4];
        for (i, word) in input.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            word.copy_from_slice(&(((i * 17 + 3) as u16) & 0x03FF).to_le_bytes());
        }
        let mut null = Capture::default();
        block_on(sink.process(raw_frame(input.clone(), 0), &mut null)).expect("sink sends");

        let mut cap = Capture::default();
        let n = block_on(src.run(&mut cap)).expect("src runs");
        assert_eq!(n, 1);
        assert_eq!(
            cap.frames[0], input,
            "10-bit 4:2:2 frame survives sink -> UDP -> src"
        );
    }

    #[test]
    fn redundant_src_reconstructs_a_frame_from_two_lossy_paths() {
        // ST 2110-7: the source binds two paths (red + blue). We packetize one frame
        // with the -20 packetizer and split its packets across the paths so each drops
        // a different third (and one third arrives on both, a real duplicate the dedup
        // must discard), with no packet lost on both. The frame must still complete
        // byte-exact.
        let (w, h) = (16usize, 8usize);
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(w as u32),
            height: Dim::Fixed(h as u32),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };

        let mut src = St2110VideoSrc::new();
        src.set_property("address", PropValue::Str("127.0.0.1".into()))
            .unwrap();
        src.set_property("port", PropValue::Uint(0)).unwrap();
        src.set_property("redundant", PropValue::Bool(true))
            .unwrap();
        src.set_property("redundant-address", PropValue::Str("127.0.0.1".into()))
            .unwrap();
        src.set_property("redundant-port", PropValue::Uint(0))
            .unwrap();
        src.set_property("format", PropValue::Str("rgba".into()))
            .unwrap();
        src.set_property("width", PropValue::Uint(w as u64))
            .unwrap();
        src.set_property("height", PropValue::Uint(h as u64))
            .unwrap();
        src.set_property("idle-timeout", PropValue::Uint(300_000_000))
            .unwrap();
        src.configure_pipeline(&caps).expect("src binds both paths");
        let red = src.local_port().expect("red bound");
        let blue = src.redundant_local_port().expect("blue bound");
        assert_ne!(red, blue, "the two paths bind distinct ports");

        // Packetize the frame ourselves (as the sink would). Both paths carry the
        // complete stream (that is what -7 redundancy is); we simulate a little loss by
        // dropping a few different mid-stream packets on each path. No packet is lost on
        // both, and the marker (last) packet is never dropped, so -7 recovers the frame.
        let input: Vec<u8> = (0..w * 4 * h).map(|i| (i * 11 + 5) as u8).collect();
        let mut tx = St2110VideoPacketizer::new(96, 0xABCD, Sampling::Rgba8, 60);
        let packets = tx
            .packetize(&input, w, h, 1_000_000_000)
            .expect("packetizes");
        assert!(packets.len() > 6, "frame split into several packets");
        let last = packets.len() - 1;
        let red_drops = [2usize];
        let blue_drops = [3usize, 5usize];

        let sender = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        // Interleave sends per sequence, as two concurrent in-order paths would arrive.
        for (i, p) in packets.iter().enumerate() {
            let on_red = i == last || !red_drops.contains(&i);
            let on_blue = i == last || !blue_drops.contains(&i);
            assert!(on_red || on_blue, "no packet lost on both paths");
            if on_red {
                sender.send_to(p, ("127.0.0.1", red)).unwrap();
            }
            if on_blue {
                sender.send_to(p, ("127.0.0.1", blue)).unwrap();
            }
        }

        let mut cap = Capture::default();
        let n = block_on(src.run(&mut cap)).expect("src runs");
        assert_eq!(n, 1, "one frame reassembled from the merged paths");
        assert!(cap.eos, "source emitted EOS on the gap");
        assert_eq!(
            cap.frames[0], input,
            "the RGBA frame is reconstructed byte-exact via -7 merge"
        );
    }

    #[test]
    fn redundant_properties_round_trip() {
        let mut src = St2110VideoSrc::new();
        assert_eq!(src.get_property("redundant"), Some(PropValue::Bool(false)));
        src.set_property("redundant", PropValue::Bool(true))
            .unwrap();
        src.set_property("redundant-address", PropValue::Str("239.0.0.2".into()))
            .unwrap();
        src.set_property("redundant-port", PropValue::Uint(5009))
            .unwrap();
        assert_eq!(src.get_property("redundant"), Some(PropValue::Bool(true)));
        #[cfg(unix)]
        assert_eq!(
            src.set_property("serial-device", PropValue::Str("/dev/ttyACM0".into())),
            Err(PropError::Value)
        );
        assert_eq!(
            src.get_property("redundant-address"),
            Some(PropValue::Str("239.0.0.2".into()))
        );
        assert_eq!(
            src.get_property("redundant-port"),
            Some(PropValue::Uint(5009))
        );
    }

    #[test]
    fn sink_properties_round_trip() {
        let mut sink = St2110VideoSink::new();
        sink.set_property("host", PropValue::Str("239.0.0.9".into()))
            .unwrap();
        sink.set_property("max-packet", PropValue::Uint(9000))
            .unwrap();
        assert_eq!(
            sink.get_property("host"),
            Some(PropValue::Str("239.0.0.9".into()))
        );
        assert_eq!(sink.get_property("max-packet"), Some(PropValue::Uint(9000)));
        assert_eq!(
            sink.set_property("port", PropValue::Uint(70_000)),
            Err(PropError::Value),
            "a port past u16 is rejected"
        );
    }

    #[test]
    fn sdp_generated_by_sink_configures_a_src() {
        // The full out-of-band loop: a sink's SDP -> text -> parse -> a receiver's
        // St2110VideoSrc auto-configured from it, no sockets.
        let caps = Caps::RawVideo {
            format: RawVideoFormat::I422p10,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(60 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut sink = St2110VideoSink::new();
        sink.host = String::from("239.20.30.40");
        sink.port = 5008;
        sink.configure_pipeline(&caps).expect("configures");

        // Publish, serialize, parse (as a receiver would).
        let sdp = sink.sdp((60000, 1001)).expect("sink is configured");
        let text = sdp.to_sdp();
        let parsed = St2110Sdp::parse(&text).expect("parses");

        let mut src = St2110VideoSrc::new();
        assert!(src.apply_sdp(&parsed), "video SDP configures the src");
        assert_eq!(
            src.get_property("format"),
            Some(PropValue::Str("I422_10LE".into()))
        );
        assert_eq!(src.get_property("width"), Some(PropValue::Uint(1920)));
        assert_eq!(src.get_property("height"), Some(PropValue::Uint(1080)));
        assert_eq!(src.get_property("framerate"), Some(PropValue::Uint(60))); // 59.94 -> 60
        assert_eq!(src.get_property("port"), Some(PropValue::Uint(5008)));
        // A non-video SDP leaves the src unchanged.
        let audio = St2110Sdp {
            essence: St2110Essence::Ancillary,
            payload_type: 100,
            address: "239.1.1.1".into(),
            port: 6000,
            ptp: None,
        };
        assert!(!src.apply_sdp(&audio), "non-video SDP is rejected");
        assert_eq!(
            src.get_property("port"),
            Some(PropValue::Uint(5008)),
            "unchanged"
        );
    }

    #[test]
    fn src_rejects_unmapped_format_property() {
        let mut src = St2110VideoSrc::new();
        assert_eq!(
            src.set_property("format", PropValue::Str("nv12".into())),
            Err(PropError::Value),
            "NV12 has no -20 sampling"
        );
        src.set_property("format", PropValue::Str("rgba".into()))
            .unwrap();
        assert_eq!(
            src.get_property("format"),
            Some(PropValue::Str("RGBA".into()))
        );
    }

    #[test]
    fn pacing_property_round_trips_and_rejects_unknown() {
        let mut sink = St2110VideoSink::new();
        assert_eq!(
            sink.get_property("pacing"),
            Some(PropValue::Str("off".into()))
        );
        sink.set_property("pacing", PropValue::Str("gapped".into()))
            .unwrap();
        assert_eq!(
            sink.get_property("pacing"),
            Some(PropValue::Str("gapped".into()))
        );
        assert_eq!(sink.pacing, Some(PacingProfile::Gapped));
        assert_eq!(
            sink.set_property("pacing", PropValue::Str("bogus".into())),
            Err(PropError::Value)
        );
    }

    #[tokio::test]
    async fn linear_pacing_spreads_a_frame_over_its_period() {
        // Linear pacing sleeps between packets so a frame's packets are emitted
        // across (most of) the frame period instead of at once.
        let (w, h) = (16usize, 8usize);
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(w as u32),
            height: Dim::Fixed(h as u32),
            framerate: Rate::Fixed(50 << 16), // 20 ms period
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        // A receiver to count the packets that actually arrive.
        let rx = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        rx.set_nonblocking(true).unwrap();
        let port = rx.local_addr().unwrap().port();

        let mut sink = St2110VideoSink::new();
        sink.host = String::from("127.0.0.1");
        sink.port = port;
        sink.max_packet = 60; // force several packets across the frame
        sink.set_property("pacing", PropValue::Str("linear".into()))
            .unwrap();
        sink.configure_pipeline(&caps).expect("configures");
        assert_eq!(sink.frame_period_ns, 20_000_000, "50 fps -> 20 ms period");

        let input: Vec<u8> = (0..w * 4 * h).map(|i| (i * 7) as u8).collect();
        let start = std::time::Instant::now();
        let mut null = Capture::default();
        sink.process(raw_frame(input, 0), &mut null)
            .await
            .expect("sink sends");
        let elapsed = start.elapsed();

        // The frame was paced: sending took a meaningful fraction of the 20 ms period
        // (a burst would finish in microseconds).
        assert!(
            elapsed.as_millis() >= 10,
            "linear pacing spread the frame: {elapsed:?}"
        );

        let mut count = 0;
        let mut buf = [0u8; 2048];
        while rx.recv_from(&mut buf).is_ok() {
            count += 1;
        }
        assert!(count > 1, "several paced packets arrived: {count}");
    }
}
