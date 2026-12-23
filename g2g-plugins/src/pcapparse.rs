// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! libpcap file reader (`pcapparse`): the UDP and TCP payloads of a capture, one
//! frame each, stamped with the time the packet was captured.
//!
//! ```text
//! filesrc location=a.pcap ! pcapparse dst-port=5004 ! rtph264depay ! h264parse ! filesink location=a.h264
//! filesrc location=a.pcap ! pcapparse caps=video/mpegts ! tsdemux ! fakesink
//! ```

use core::future::Future;
use core::net::Ipv4Addr;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogLevel, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadCaps, PadDirection, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::bytestream::{DeclaredSourceCaps, CAPS_PROPERTY};
use crate::capsmismatch::caps_mismatch;
use crate::demuxseek::segment_from;
use crate::fifobuffer::FifoBuffer;

const FILE_HEADER_LEN: usize = 24;
const RECORD_HEADER_LEN: usize = 16;
const SUPPORTED_MAJOR_VERSION: u16 = 2;
// libpcap's MAXIMUM_SNAPLEN, no capture tool writes a longer record
const MAX_RECORD_LEN: usize = 256 * 1024;

const ETHERTYPE_IPV4: u16 = 0x0800;
const ETHERTYPE_VLAN: u16 = 0x8100;
const PROTOCOL_TCP: u8 = 6;
const PROTOCOL_UDP: u8 = 17;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkType {
    Ethernet,
    RawIp,
    // the header `tcpdump -i any` writes, and its second version
    LinuxCooked,
    LinuxCooked2,
}

impl LinkType {
    fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            1 => Self::Ethernet,
            101 => Self::RawIp,
            113 => Self::LinuxCooked,
            276 => Self::LinuxCooked2,
            _ => return None,
        })
    }

    fn ipv4_packet(self, record: &[u8]) -> Option<&[u8]> {
        let (ether_type_at, header_len) = match self {
            Self::Ethernet => (12, 14),
            Self::RawIp => return Some(record),
            Self::LinuxCooked => (14, 16),
            Self::LinuxCooked2 => (0, 20),
        };
        let packet = record.get(header_len..)?;
        match be16(record, ether_type_at)? {
            ETHERTYPE_IPV4 => Some(packet),
            ETHERTYPE_VLAN if self == Self::Ethernet => {
                let (tag, packet) = packet.split_first_chunk::<4>()?;
                (tag[2..] == ETHERTYPE_IPV4.to_be_bytes()).then_some(packet)
            }
            _ => None,
        }
    }
}

fn be16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(*bytes.get(at..)?.first_chunk()?))
}

#[derive(Debug, Clone, Copy)]
struct CaptureFormat {
    little_endian: bool,
    ns_per_fraction: u64,
    link_type: LinkType,
}

impl CaptureFormat {
    // the error text is the reason the file is refused
    fn parse(header: &[u8; FILE_HEADER_LEN]) -> Result<Self, alloc::string::String> {
        const MICROSECOND_MAGIC: u32 = 0xA1B2_C3D4;
        const NANOSECOND_MAGIC: u32 = 0xA1B2_3C4D;
        let magic: [u8; 4] = *header.first_chunk().expect("a whole header");
        let (little_endian, ns_per_fraction) =
            match (u32::from_le_bytes(magic), u32::from_be_bytes(magic)) {
                (MICROSECOND_MAGIC, _) => (true, 1_000),
                (NANOSECOND_MAGIC, _) => (true, 1),
                (_, MICROSECOND_MAGIC) => (false, 1_000),
                (_, NANOSECOND_MAGIC) => (false, 1),
                _ => return Err(alloc::format!("{magic:02x?} opens no libpcap file")),
            };
        let version = [header[4], header[5]];
        let major_version = if little_endian {
            u16::from_le_bytes(version)
        } else {
            u16::from_be_bytes(version)
        };
        if major_version != SUPPORTED_MAJOR_VERSION {
            return Err(alloc::format!("libpcap version {major_version}"));
        }
        let code = read_u32(little_endian, header, 20);
        let link_type = LinkType::from_code(code).ok_or_else(|| {
            alloc::format!("link type {code}, not Ethernet, raw IP or Linux cooked")
        })?;
        Ok(Self {
            little_endian,
            ns_per_fraction,
            link_type,
        })
    }
}

fn read_u32(little_endian: bool, header: &[u8], at: usize) -> u32 {
    let bytes = *header[at..].first_chunk().expect("inside the header");
    if little_endian {
        u32::from_le_bytes(bytes)
    } else {
        u32::from_be_bytes(bytes)
    }
}

#[derive(Debug, Default)]
struct EndpointFilter {
    ip: Option<Ipv4Addr>,
    port: Option<u16>,
}

impl EndpointFilter {
    fn admits(&self, ip: Ipv4Addr, port: u16) -> bool {
        self.ip.is_none_or(|wanted| wanted == ip) && self.port.is_none_or(|wanted| wanted == port)
    }

    fn set_ip(&mut self, value: &PropValue) -> Result<(), PropError> {
        self.ip = match value.as_str().ok_or(PropError::Type)? {
            "" => None,
            text => Some(text.parse().map_err(|_| PropError::Value)?),
        };
        Ok(())
    }

    fn set_port(&mut self, value: &PropValue) -> Result<(), PropError> {
        self.port = match value.as_int().ok_or(PropError::Type)? {
            -1 => None,
            port => Some(u16::try_from(port).map_err(|_| PropError::Value)?),
        };
        Ok(())
    }

    fn ip_property(&self) -> PropValue {
        PropValue::Str(self.ip.map_or_else(Default::default, |ip| ip.to_string()))
    }

    fn port_property(&self) -> PropValue {
        PropValue::Int(self.port.map_or(-1, i64::from))
    }
}

#[derive(Debug)]
struct Payload<'a> {
    source: (Ipv4Addr, u16),
    destination: (Ipv4Addr, u16),
    data: &'a [u8],
}

// `None` for a fragment, another protocol, or a packet the capture cut short
fn transport_payload(packet: &[u8]) -> Option<Payload<'_>> {
    const MIN_HEADER_LEN: usize = 20;
    const FRAGMENT_BITS: u16 = 0x3FFF;
    const UDP_HEADER_LEN: usize = 8;
    let version_and_length = *packet.first()?;
    let header_len = usize::from(version_and_length & 0x0F) * 4;
    if version_and_length >> 4 != 4 || header_len < MIN_HEADER_LEN {
        return None;
    }
    // Ethernet pads a short packet, so the end is the one IP declares
    let segment = packet.get(header_len..usize::from(be16(packet, 2)?))?;
    if be16(packet, 6)? & FRAGMENT_BITS != 0 {
        return None;
    }
    let address = |at: usize| Some(Ipv4Addr::from(*packet.get(at..)?.first_chunk::<4>()?));
    let data = match packet[9] {
        PROTOCOL_UDP => segment.get(UDP_HEADER_LEN..usize::from(be16(segment, 4)?))?,
        PROTOCOL_TCP => {
            let header_len = usize::from(segment.get(12)? >> 4) * 4;
            segment.get(header_len.max(MIN_HEADER_LEN)..)?
        }
        _ => return None,
    };
    Some(Payload {
        source: (address(12)?, be16(segment, 0)?),
        destination: (address(16)?, be16(segment, 2)?),
        data,
    })
}

#[derive(Debug)]
pub struct PcapParse {
    source: EndpointFilter,
    destination: EndpointFilter,
    // of the first payload, `None` to keep the capture times
    ts_offset_ns: Option<u64>,
    output: DeclaredSourceCaps,
    buffered: FifoBuffer<u8>,
    format: Option<CaptureFormat>,
    first_capture_ns: Option<u64>,
    sequence: u64,
}

impl Default for PcapParse {
    fn default() -> Self {
        Self {
            source: EndpointFilter::default(),
            destination: EndpointFilter::default(),
            ts_offset_ns: None,
            output: DeclaredSourceCaps::of(Caps::ANY_RTP),
            buffered: FifoBuffer::default(),
            format: None,
            first_capture_ns: None,
            sequence: 0,
        }
    }
}

fn input_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::Raw,
    }
}

impl PcapParse {
    pub fn new() -> Self {
        Self::default()
    }

    fn refuse(reason: &str) -> G2gError {
        let category = short_type_name::<Self>();
        caps_mismatch(&Target::category(category), LogLevel::Error, reason)
    }

    // the next record's capture time and bytes, `None` until it has arrived whole
    fn take_record(&mut self, format: CaptureFormat) -> Result<Option<(u64, Vec<u8>)>, G2gError> {
        let Some(header) = self.buffered.as_slice().get(..RECORD_HEADER_LEN) else {
            return Ok(None);
        };
        let field = |at| read_u32(format.little_endian, header, at);
        let captured_len = field(8) as usize;
        if captured_len > MAX_RECORD_LEN {
            let reason = alloc::format!("a record of {captured_len} bytes");
            return Err(Self::refuse(&reason));
        }
        let capture_ns =
            u64::from(field(0)) * 1_000_000_000 + u64::from(field(4)) * format.ns_per_fraction;
        if self.buffered.len() < RECORD_HEADER_LEN + captured_len {
            return Ok(None);
        }
        self.buffered.discard(RECORD_HEADER_LEN);
        Ok(Some((capture_ns, self.buffered.take_front(captured_len))))
    }

    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let format = match self.format {
            Some(format) => format,
            None => {
                let Some(header) = self.buffered.as_slice().first_chunk() else {
                    return Ok(());
                };
                let format = CaptureFormat::parse(header).map_err(|e| Self::refuse(&e))?;
                self.buffered.discard(FILE_HEADER_LEN);
                *self.format.insert(format)
            }
        };
        while let Some((capture_ns, record)) = self.take_record(format)? {
            let payload = format
                .link_type
                .ipv4_packet(&record)
                .and_then(transport_payload)
                .filter(|payload| {
                    let (source_ip, source_port) = payload.source;
                    let (destination_ip, destination_port) = payload.destination;
                    self.source.admits(source_ip, source_port)
                        && self.destination.admits(destination_ip, destination_port)
                        && !payload.data.is_empty()
                });
            if let Some(payload) = payload {
                self.emit(capture_ns, payload.data.to_vec(), out).await?;
            }
        }
        Ok(())
    }

    async fn emit(
        &mut self,
        capture_ns: u64,
        data: Vec<u8>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let is_first = self.first_capture_ns.is_none();
        let first_capture_ns = *self.first_capture_ns.get_or_insert(capture_ns);
        let pts_ns = match self.ts_offset_ns {
            Some(offset_ns) => capture_ns
                .saturating_sub(first_capture_ns)
                .saturating_add(offset_ns),
            None => capture_ns,
        };
        if is_first {
            out.push(PipelinePacket::Segment(segment_from(pts_ns, pts_ns)))
                .await?;
        }
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            capture_ns: pts_ns,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(data, timing, self.sequence);
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await.map(|_| ())
    }

    fn restart(&mut self) {
        self.buffered.clear();
        self.format = None;
        self.first_capture_ns = None;
    }
}

static PCAPPARSE_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "src-ip",
        PropKind::Str,
        "IPv4 address packets must come from, empty for any",
    )
    .with_default(""),
    PropertySpec::new(
        "dst-ip",
        PropKind::Str,
        "IPv4 address packets must go to, empty for any",
    )
    .with_default(""),
    PropertySpec::new(
        "src-port",
        PropKind::Int,
        "port packets must come from, -1 for any",
    )
    .with_default("-1")
    .with_range("-1", "65535"),
    PropertySpec::new(
        "dst-port",
        PropKind::Int,
        "port packets must go to, -1 for any",
    )
    .with_default("-1")
    .with_range("-1", "65535"),
    CAPS_PROPERTY,
    PropertySpec::new(
        "ts-offset",
        PropKind::Int,
        "timestamp of the first payload in nanoseconds, -1 to keep the capture times",
    )
    .with_default("-1")
    .with_range("-1", "9223372036854775807"),
];

impl AsyncElement for PcapParse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&input_caps())?;
        Ok(self.output.caps().clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Mapping(Vec::from([(
            CapsSet::one(input_caps()),
            CapsSet::one(self.output.caps().clone()),
        )]))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        absolute_caps.intersect(&input_caps())?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "PCAP parser",
            "Raw/Parser",
            "Extracts the UDP and TCP payloads of a libpcap capture",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let element = short_type_name::<Self>();
                    self.buffered
                        .extend_from_slice(frame.domain.require_system_slice(element)?);
                    self.drain(out).await
                }
                // the capture times start a segment of their own
                PipelinePacket::Segment(_) | PipelinePacket::CapsChanged(_) => Ok(()),
                PipelinePacket::Eos if self.format.is_none() => {
                    Err(Self::refuse("the stream ended inside the file header"))
                }
                PipelinePacket::Eos => Ok(()),
                PipelinePacket::Flush => {
                    self.restart();
                    out.push(PipelinePacket::Flush).await.map(|_| ())
                }
                other => out.push(other).await.map(|_| ()),
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        PCAPPARSE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "src-ip" => self.source.set_ip(&value),
            "dst-ip" => self.destination.set_ip(&value),
            "src-port" => self.source.set_port(&value),
            "dst-port" => self.destination.set_port(&value),
            "caps" => self
                .output
                .set_property(name, &value)
                .ok_or(PropError::Unknown)?,
            "ts-offset" => {
                self.ts_offset_ns = match value.as_int().ok_or(PropError::Type)? {
                    -1 => None,
                    offset => Some(u64::try_from(offset).map_err(|_| PropError::Value)?),
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "src-ip" => self.source.ip_property(),
            "dst-ip" => self.destination.ip_property(),
            "src-port" => self.source.port_property(),
            "dst-port" => self.destination.port_property(),
            "caps" => return self.output.get_property(name),
            "ts-offset" => PropValue::Int(self.ts_offset_ns.map_or(-1, |offset| offset as i64)),
            _ => return None,
        })
    }
}

impl PadTemplates for PcapParse {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(input_caps())),
            PadTemplate {
                direction: PadDirection::Source,
                caps: PadCaps::Any,
            },
        ])
    }
}
