// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::fmt::Write;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::G2gError;

use crate::fetch::MAX_SEGMENT_BYTES;
use crate::filesink::io_err;
use crate::losslesscompress::inflate_gzip;
use crate::xmlutil::xml_escape;

// RFC 5651 first byte: LCT version 1, no congestion control field, and PSI b10, which A/331 uses for source packets
const LCT_VERSION_1_SOURCE: u8 = 0x12;
// S=1 and O=01 select a 32-bit TSI and TOI, H=0
const LCT_TSI_TOI_32_BIT: u8 = 0xA0;
const LCT_TSI_TOI_MASK: u8 = 0xF0;
const LCT_CLOSE_OBJECT: u8 = 0x01;
// the first word, then CCI, TSI and TOI
const LCT_FIXED_HEADER_WORDS: usize = 4;
const LCT_WORD_LEN: usize = 4;
// RFC 6726 EXT_TOL: a 24-bit transfer length in a one-word extension, or 48 bits in a two-word one
const EXT_TOL24: u8 = 194;
const EXT_TOL48: u8 = 67;
const TOL24_MAX: u64 = 0xFF_FFFF;
// header extension types up to 127 carry their length in words in the second byte
const LAST_VARIABLE_LENGTH_EXTENSION: u8 = 127;
// A/331 compact no-code FEC: the FEC payload ID is the 32-bit start offset of the payload
const START_OFFSET_LEN: usize = 4;
// an Ethernet MTU less the IPv4 and UDP headers, the datagram size GPAC's routeout sends
const SEND_DATAGRAM_LEN: usize = 1472;
pub(crate) const MAX_DATAGRAM_LEN: usize = 65_507;

pub(crate) const SIGNALLING_TSI: u32 = 0;
// GPAC's routeout and routein give the init segment the last TOI, out of reach of segment numbers
pub(crate) const INIT_TOI: u32 = u32::MAX;
// A/331 codepoints: an unsigned signalling package, an init segment with a new timeline, a media segment in file mode
const CODEPOINT_SIGNALLING_PACKAGE: u8 = 3;
const CODEPOINT_INIT_SEGMENT: u8 = 5;
const CODEPOINT_MEDIA_SEGMENT: u8 = 8;
// A/331 signalling TOI: bit 31 marks a gzipped package, bits 18 and 17 an MPD and an S-TSID in it, the low byte is the version
const SIGNALLING_GZIPPED: u32 = 1 << 31;
const SIGNALLING_HAS_MPD: u32 = 1 << 18;
const SIGNALLING_HAS_STSID: u32 = 1 << 17;

const STSID_CONTENT_TYPE: &str = "application/route-s-tsid+xml";
// A/331 2016 spelling of the S-TSID content type, which Korean ATSC 3.0 broadcasts send
const STSID_CONTENT_TYPE_2016: &str = "application/s-tsid";
const MPD_CONTENT_TYPE: &str = "application/dash+xml";
const STSID_LOCATION: &str = "stsid.xml";
const PACKAGE_BOUNDARY: &str = "g2g-route-signalling";
const MAX_SIGNALLING_LEN: usize = crate::fetch::MAX_MANIFEST_BYTES;
// a file transfer whose packets stop arriving is dropped once this many newer ones start
const MAX_OBJECTS_IN_FLIGHT: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RouteFlow {
    pub(crate) tsi: u32,
    pub(crate) representation_id: String,
    // MediaInfo@contentType: video, audio or text
    pub(crate) content_type: String,
    pub(crate) init_name: String,
    pub(crate) init_toi: u32,
    // the segment file name with $TOI$ standing for the segment number
    pub(crate) file_template: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlcPacket<'a> {
    pub(crate) tsi: u32,
    pub(crate) toi: u32,
    pub(crate) transfer_length: u64,
    pub(crate) start_offset: u32,
    pub(crate) payload: &'a [u8],
}

fn transfer_length_extension(transfer_length: u64) -> Vec<u8> {
    if transfer_length <= TOL24_MAX {
        let mut extension = alloc::vec![EXT_TOL24];
        extension.extend_from_slice(&transfer_length.to_be_bytes()[5..]);
        return extension;
    }
    let mut extension = alloc::vec![EXT_TOL48, 2];
    extension.extend_from_slice(&transfer_length.to_be_bytes()[2..]);
    extension
}

pub(crate) fn alc_packets(
    tsi: u32,
    toi: u32,
    codepoint: u8,
    object: &[u8],
) -> Result<Vec<Vec<u8>>, G2gError> {
    // start offsets are 32 bits
    u32::try_from(object.len()).map_err(|_| G2gError::CapsMismatch)?;
    let extension = transfer_length_extension(object.len() as u64);
    let header_words = LCT_FIXED_HEADER_WORDS + extension.len() / LCT_WORD_LEN;
    let header_len = header_words * LCT_WORD_LEN;
    let payload_len = SEND_DATAGRAM_LEN - header_len - START_OFFSET_LEN;
    let packet_count = object.len().div_ceil(payload_len).max(1);
    let packets = (0..packet_count)
        .map(|index| {
            let start = index * payload_len;
            let end = (start + payload_len).min(object.len());
            let last = index + 1 == packet_count;
            let flags = LCT_TSI_TOI_32_BIT | if last { LCT_CLOSE_OBJECT } else { 0 };
            let mut packet = Vec::with_capacity(header_len + START_OFFSET_LEN + end - start);
            packet.extend_from_slice(&[LCT_VERSION_1_SOURCE, flags, header_words as u8, codepoint]);
            // congestion control information, unused by ROUTE
            packet.extend_from_slice(&0u32.to_be_bytes());
            packet.extend_from_slice(&tsi.to_be_bytes());
            packet.extend_from_slice(&toi.to_be_bytes());
            packet.extend_from_slice(&extension);
            packet.extend_from_slice(&(start as u32).to_be_bytes());
            packet.extend_from_slice(&object[start..end]);
            packet
        })
        .collect();
    Ok(packets)
}

fn be_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let word = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([word[0], word[1], word[2], word[3]]))
}

fn be_uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0u64, |value, &byte| (value << 8) | u64::from(byte))
}

// RFC 6726 header extensions: types up to 127 carry their length in words, the others are one word long
fn header_extension(extensions: &[u8]) -> Option<(u8, &[u8])> {
    let kind = *extensions.first()?;
    let len = if kind <= LAST_VARIABLE_LENGTH_EXTENSION {
        usize::from(*extensions.get(1)?) * LCT_WORD_LEN
    } else {
        LCT_WORD_LEN
    };
    if len == 0 {
        return None;
    }
    Some((kind, extensions.get(..len)?))
}

pub(crate) fn parse_alc_packet(datagram: &[u8]) -> Option<AlcPacket<'_>> {
    let [first, flags, header_words, _codepoint, ..] = *datagram else {
        return None;
    };
    if first != LCT_VERSION_1_SOURCE || flags & LCT_TSI_TOI_MASK != LCT_TSI_TOI_32_BIT {
        return None;
    }
    let header_len = usize::from(header_words) * LCT_WORD_LEN;
    if header_len < LCT_FIXED_HEADER_WORDS * LCT_WORD_LEN {
        return None;
    }
    let tsi = be_u32(datagram, 8)?;
    let toi = be_u32(datagram, 12)?;
    let mut extensions = datagram.get(LCT_FIXED_HEADER_WORDS * LCT_WORD_LEN..header_len)?;
    let mut transfer_length = None;
    while !extensions.is_empty() {
        let (kind, extension) = header_extension(extensions)?;
        match (kind, extension.len()) {
            (EXT_TOL24, 4) => transfer_length = Some(be_uint(&extension[1..])),
            (EXT_TOL48, 8) => transfer_length = Some(be_uint(&extension[2..])),
            _ => {}
        }
        extensions = &extensions[extension.len()..];
    }
    let start_offset = be_u32(datagram, header_len)?;
    let payload = datagram.get(header_len + START_OFFSET_LEN..)?;
    let transfer_length = transfer_length?;
    let end = u64::from(start_offset).checked_add(payload.len() as u64)?;
    if end > transfer_length {
        return None;
    }
    Some(AlcPacket {
        tsi,
        toi,
        transfer_length,
        start_offset,
        payload,
    })
}

fn write_stsid(session: SocketAddr, flows: &[RouteFlow]) -> String {
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str(concat!(
        "<S-TSID xmlns=\"tag:atsc.org,2016:XMLSchemas/ATSC3/Delivery/S-TSID/1.0/\"",
        " xmlns:afdt=\"tag:atsc.org,2016:XMLSchemas/ATSC3/Delivery/ATSC-FDT/1.0/\"",
        " xmlns:fdt=\"urn:ietf:params:xml:ns:fdt\">\n"
    ));
    let _ = writeln!(
        out,
        " <RS dIpAddr=\"{}\" dPort=\"{}\">",
        session.ip(),
        session.port()
    );
    for flow in flows {
        let _ = write!(
            out,
            concat!(
                "  <LS tsi=\"{tsi}\">\n",
                "   <SrcFlow rt=\"true\">\n",
                "    <EFDT>\n",
                // FDT-Instance@Expires is an NTP time, the latest one never expires during the session
                "     <FDT-Instance afdt:efdtVersion=\"0\" afdt:fileTemplate=\"{template}\" Expires=\"4294967295\">\n",
                "      <fdt:File Content-Location=\"{init}\" TOI=\"{init_toi}\"/>\n",
                "     </FDT-Instance>\n",
                "    </EFDT>\n",
                "    <ContentInfo>\n",
                "     <MediaInfo repId=\"{representation}\" contentType=\"{content_type}\"/>\n",
                "    </ContentInfo>\n",
                "    <Payload codePoint=\"{codepoint}\" formatId=\"1\" frag=\"0\" order=\"true\"/>\n",
                "   </SrcFlow>\n",
                "  </LS>\n",
            ),
            tsi = flow.tsi,
            template = xml_escape(&flow.file_template),
            init = xml_escape(&flow.init_name),
            init_toi = flow.init_toi,
            representation = xml_escape(&flow.representation_id),
            content_type = xml_escape(&flow.content_type),
            codepoint = CODEPOINT_MEDIA_SEGMENT,
        );
    }
    out.push_str(" </RS>\n</S-TSID>\n");
    out
}

fn child<'a, 'input>(
    node: roxmltree::Node<'a, 'input>,
    name: &str,
) -> Option<roxmltree::Node<'a, 'input>> {
    node.children().find(|n| n.tag_name().name() == name)
}

fn local_attribute<'a>(node: roxmltree::Node<'a, '_>, name: &str) -> Option<&'a str> {
    node.attributes()
        .find(|attribute| attribute.name() == name)
        .map(|attribute| attribute.value())
}

// an RS naming another address or port is a session this socket does not receive
fn carries_session(rs: roxmltree::Node, session: SocketAddr) -> bool {
    let port_matches = rs
        .attribute("dPort")
        .is_none_or(|port| port.parse::<u16>() == Ok(session.port()));
    let address_matches = !session.ip().is_multicast()
        || rs
            .attribute("dIpAddr")
            .is_none_or(|address| address.parse::<IpAddr>() == Ok(session.ip()));
    port_matches && address_matches
}

fn parse_flow(ls: roxmltree::Node) -> Option<RouteFlow> {
    let tsi = ls.attribute("tsi")?.parse::<u32>().ok()?;
    if tsi == SIGNALLING_TSI {
        return None;
    }
    let source_flow = child(ls, "SrcFlow")?;
    let instance = child(child(source_flow, "EFDT")?, "FDT-Instance")?;
    let file_template = local_attribute(instance, "fileTemplate")?;
    if !file_template.contains("$TOI") {
        return None;
    }
    let init = child(instance, "File")?;
    let media_info = child(source_flow, "ContentInfo").and_then(|info| child(info, "MediaInfo"));
    Some(RouteFlow {
        tsi,
        representation_id: media_info
            .and_then(|info| info.attribute("repId"))
            .unwrap_or_default()
            .into(),
        content_type: media_info
            .and_then(|info| info.attribute("contentType"))
            .unwrap_or_default()
            .into(),
        init_name: init.attribute("Content-Location")?.into(),
        init_toi: init.attribute("TOI")?.parse().ok()?,
        file_template: file_template.into(),
    })
}

pub(crate) fn parse_stsid(xml: &str, session: SocketAddr) -> Option<Vec<RouteFlow>> {
    let document = roxmltree::Document::parse(xml).ok()?;
    let root = document.root_element();
    if root.tag_name().name() != "S-TSID" {
        return None;
    }
    Some(
        root.children()
            .filter(|rs| rs.tag_name().name() == "RS" && carries_session(*rs, session))
            .flat_map(|rs| rs.children().filter(|ls| ls.tag_name().name() == "LS"))
            .filter_map(parse_flow)
            .collect(),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackagePart<'a> {
    content_type: &'a str,
    location: &'a str,
    body: &'a str,
}

fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    headers.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim()
            .eq_ignore_ascii_case(name)
            .then_some(value.trim())
    })
}

// RFC 2046 boundary parameter, quoted or a bare token
fn boundary(content_type: &str) -> Option<&str> {
    content_type.split(';').find_map(|parameter| {
        let value = parameter.trim().strip_prefix("boundary=")?;
        Some(value.trim_matches('"'))
    })
}

fn package_part(entity: &str) -> Option<PackagePart<'_>> {
    let entity = entity.strip_prefix("\r\n").unwrap_or(entity);
    let (headers, body) = entity.split_once("\r\n\r\n")?;
    Some(PackagePart {
        content_type: header_value(headers, "Content-Type")?,
        location: header_value(headers, "Content-Location").unwrap_or_default(),
        // RFC 2046: the CRLF before a delimiter belongs to the delimiter
        body: body.strip_suffix("\r\n").unwrap_or(body),
    })
}

fn package_parts(package: &str) -> Option<Vec<PackagePart<'_>>> {
    let (headers, rest) = package.split_once("\r\n\r\n")?;
    let content_type = header_value(headers, "Content-Type")?;
    if !content_type.starts_with("multipart/") {
        return None;
    }
    let delimiter = alloc::format!("--{}", boundary(content_type)?);
    let mut parts = Vec::new();
    // what precedes the first delimiter is the preamble
    for entity in rest.split(delimiter.as_str()).skip(1) {
        if entity.starts_with("--") {
            return Some(parts);
        }
        parts.push(package_part(entity)?);
    }
    None
}

fn signalling_package(stsid: &str, manifest: Option<&RouteManifest>) -> String {
    let mut out = alloc::format!(
        "Content-Type: multipart/related; type=\"{MPD_CONTENT_TYPE}\"; boundary=\"{PACKAGE_BOUNDARY}\"\r\n\r\n"
    );
    let mut part = |content_type: &str, location: &str, body: &str| {
        let _ = write!(
            out,
            "--{PACKAGE_BOUNDARY}\r\nContent-Type: {content_type}\r\nContent-Location: {location}\r\n\r\n{body}\r\n"
        );
    };
    if let Some(manifest) = manifest {
        part(MPD_CONTENT_TYPE, &manifest.name, &manifest.xml);
    }
    part(STSID_CONTENT_TYPE, STSID_LOCATION, stsid);
    // GPAC's routein drops a package with more than one byte after the close delimiter
    let _ = write!(out, "--{PACKAGE_BOUNDARY}--");
    out
}

#[derive(Debug)]
struct RouteManifest {
    name: String,
    xml: String,
}

#[derive(Debug)]
struct SenderFlow {
    flow: RouteFlow,
    init: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct RouteSender {
    socket: std::net::UdpSocket,
    session: SocketAddr,
    flows: Vec<Option<SenderFlow>>,
    manifest: Option<RouteManifest>,
    signalling_version: u8,
}

impl RouteSender {
    pub(crate) fn bind(session: SocketAddr, representations: usize) -> Result<Self, G2gError> {
        let local: SocketAddr = match session.ip() {
            IpAddr::V4(_) => (Ipv4Addr::UNSPECIFIED, 0).into(),
            IpAddr::V6(_) => (Ipv6Addr::UNSPECIFIED, 0).into(),
        };
        let socket = std::net::UdpSocket::bind(local).map_err(io_err)?;
        Ok(Self {
            socket,
            session,
            flows: (0..representations).map(|_| None).collect(),
            manifest: None,
            signalling_version: 0,
        })
    }

    fn send_object(
        &self,
        tsi: u32,
        toi: u32,
        codepoint: u8,
        object: &[u8],
    ) -> Result<(), G2gError> {
        for packet in alc_packets(tsi, toi, codepoint, object)? {
            self.socket.send_to(&packet, self.session).map_err(io_err)?;
        }
        Ok(())
    }

    fn send_signalling(&self) -> Result<(), G2gError> {
        let flows: Vec<RouteFlow> = self
            .flows
            .iter()
            .flatten()
            .map(|sender_flow| sender_flow.flow.clone())
            .collect();
        let stsid = write_stsid(self.session, &flows);
        let package = signalling_package(&stsid, self.manifest.as_ref());
        let mpd_flag = if self.manifest.is_some() {
            SIGNALLING_HAS_MPD
        } else {
            0
        };
        let toi = SIGNALLING_HAS_STSID | mpd_flag | u32::from(self.signalling_version);
        self.send_object(
            SIGNALLING_TSI,
            toi,
            CODEPOINT_SIGNALLING_PACKAGE,
            package.as_bytes(),
        )
    }

    fn sender_flow(&self, representation: usize) -> Result<&SenderFlow, G2gError> {
        self.flows
            .get(representation)
            .and_then(Option::as_ref)
            .ok_or(G2gError::NotConfigured)
    }

    pub(crate) fn start_flow(
        &mut self,
        representation: usize,
        flow: RouteFlow,
        init: &[u8],
    ) -> Result<(), G2gError> {
        let slot = self
            .flows
            .get_mut(representation)
            .ok_or(G2gError::NotConfigured)?;
        *slot = Some(SenderFlow {
            flow,
            init: init.to_vec(),
        });
        self.signalling_version = self.signalling_version.wrapping_add(1);
        self.send_signalling()?;
        let sender_flow = self.sender_flow(representation)?;
        self.send_object(
            sender_flow.flow.tsi,
            sender_flow.flow.init_toi,
            CODEPOINT_INIT_SEGMENT,
            &sender_flow.init,
        )
    }

    pub(crate) fn send_segment(
        &mut self,
        representation: usize,
        number: u64,
        segment: &[u8],
    ) -> Result<(), G2gError> {
        let toi = u32::try_from(number)
            .ok()
            .filter(|&toi| toi != INIT_TOI)
            .ok_or(G2gError::CapsMismatch)?;
        // receivers tuning in mid-session get the signalling and init segment before the segment
        self.send_signalling()?;
        let sender_flow = self.sender_flow(representation)?;
        self.send_object(
            sender_flow.flow.tsi,
            sender_flow.flow.init_toi,
            CODEPOINT_INIT_SEGMENT,
            &sender_flow.init,
        )?;
        self.send_object(sender_flow.flow.tsi, toi, CODEPOINT_MEDIA_SEGMENT, segment)
    }

    pub(crate) fn send_manifest(&mut self, name: &str, xml: &str) -> Result<(), G2gError> {
        self.manifest = Some(RouteManifest {
            name: name.into(),
            xml: xml.into(),
        });
        self.signalling_version = self.signalling_version.wrapping_add(1);
        self.send_signalling()
    }
}

#[derive(Debug)]
struct PartialObject {
    tsi: u32,
    toi: u32,
    transfer_length: usize,
    bytes: Vec<u8>,
    // received byte ranges, sorted and merged
    received: Vec<(usize, usize)>,
}

impl PartialObject {
    fn add(&mut self, start: usize, payload: &[u8]) {
        let end = start + payload.len();
        if self.bytes.len() < end {
            self.bytes.resize(end, 0);
        }
        self.bytes[start..end].copy_from_slice(payload);
        self.received.push((start, end));
        self.received.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.received.len());
        for &(start, end) in &self.received {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        self.received = merged;
    }

    fn complete(&self) -> bool {
        self.received.as_slice() == [(0, self.transfer_length)]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReceivedObject {
    pub(crate) tsi: u32,
    pub(crate) toi: u32,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct RouteReceiver {
    session: SocketAddr,
    // oldest first
    objects: VecDeque<PartialObject>,
    signalling_toi: Option<u32>,
    flows: Vec<RouteFlow>,
}

impl RouteReceiver {
    pub(crate) fn new(session: SocketAddr) -> Self {
        Self {
            session,
            objects: VecDeque::new(),
            signalling_toi: None,
            flows: Vec::new(),
        }
    }

    pub(crate) fn flows(&self) -> &[RouteFlow] {
        &self.flows
    }

    fn wanted(&self, packet: &AlcPacket) -> bool {
        if packet.tsi == SIGNALLING_TSI {
            // a repeated package keeps its TOI, so only a new version is parsed
            return packet.toi & SIGNALLING_HAS_STSID != 0
                && self.signalling_toi != Some(packet.toi);
        }
        self.flows.iter().any(|flow| flow.tsi == packet.tsi)
    }

    fn object_for(&mut self, packet: &AlcPacket) -> Option<&mut PartialObject> {
        let transfer_length = usize::try_from(packet.transfer_length)
            .ok()
            .filter(|&length| length <= MAX_SEGMENT_BYTES)?;
        let found = self
            .objects
            .iter()
            .position(|object| object.tsi == packet.tsi && object.toi == packet.toi);
        let index = match found {
            Some(index) if self.objects[index].transfer_length == transfer_length => index,
            // a sender reusing a TOI for a file of another length restarts it
            Some(index) => {
                self.objects.remove(index);
                self.start_object(packet, transfer_length)
            }
            None => self.start_object(packet, transfer_length),
        };
        self.objects.get_mut(index)
    }

    fn start_object(&mut self, packet: &AlcPacket, transfer_length: usize) -> usize {
        let mut buffered: usize = self.objects.iter().map(|o| o.transfer_length).sum();
        while self.objects.len() >= MAX_OBJECTS_IN_FLIGHT
            || buffered.saturating_add(transfer_length) > MAX_SEGMENT_BYTES
        {
            let Some(oldest) = self.objects.pop_front() else {
                break;
            };
            buffered -= oldest.transfer_length;
        }
        self.objects.push_back(PartialObject {
            tsi: packet.tsi,
            toi: packet.toi,
            transfer_length,
            bytes: Vec::new(),
            received: Vec::new(),
        });
        self.objects.len() - 1
    }

    fn take_complete(&mut self, tsi: u32, toi: u32) -> Option<Vec<u8>> {
        let index = self
            .objects
            .iter()
            .position(|object| object.tsi == tsi && object.toi == toi && object.complete())?;
        self.objects.remove(index).map(|object| object.bytes)
    }

    fn apply_signalling(&mut self, toi: u32, package: &[u8]) {
        let unpacked;
        let package = if toi & SIGNALLING_GZIPPED != 0 {
            let Some(inflated) = inflate_gzip(package, MAX_SIGNALLING_LEN) else {
                return;
            };
            unpacked = inflated;
            unpacked.as_slice()
        } else {
            package
        };
        let Ok(package) = core::str::from_utf8(package) else {
            return;
        };
        let Some(parts) = package_parts(package) else {
            return;
        };
        let stsid = parts.iter().find(|part| {
            part.content_type == STSID_CONTENT_TYPE || part.content_type == STSID_CONTENT_TYPE_2016
        });
        let Some(flows) = stsid.and_then(|part| parse_stsid(part.body, self.session)) else {
            return;
        };
        self.flows = flows;
        self.signalling_toi = Some(toi);
    }

    pub(crate) fn receive(&mut self, datagram: &[u8]) -> Option<ReceivedObject> {
        let packet = parse_alc_packet(datagram)?;
        if !self.wanted(&packet) {
            return None;
        }
        let object = self.object_for(&packet)?;
        object.add(packet.start_offset as usize, packet.payload);
        let bytes = self.take_complete(packet.tsi, packet.toi)?;
        if packet.tsi == SIGNALLING_TSI {
            self.apply_signalling(packet.toi, &bytes);
            return None;
        }
        Some(ReceivedObject {
            tsi: packet.tsi,
            toi: packet.toi,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_flow() -> RouteFlow {
        RouteFlow {
            tsi: 1,
            representation_id: "video_0".into(),
            content_type: "video".into(),
            init_name: "video_0_init.mp4".into(),
            init_toi: INIT_TOI,
            file_template: "video_0_$TOI%05d$.m4s".into(),
        }
    }

    #[test]
    fn packets_rebuild_the_object_whatever_their_order() {
        let object: Vec<u8> = (0..5000u32).map(|i| i as u8).collect();
        let mut packets = alc_packets(1, 7, CODEPOINT_MEDIA_SEGMENT, &object).unwrap();
        assert!(packets.len() > 1);
        assert!(packets
            .iter()
            .all(|packet| packet.len() <= SEND_DATAGRAM_LEN));
        packets.reverse();
        let duplicate = packets[0].clone();
        packets.insert(1, duplicate);
        let mut receiver = RouteReceiver::new("127.0.0.1:6000".parse().unwrap());
        receiver.flows = alloc::vec![video_flow()];
        let (last, rest) = packets.split_last().unwrap();
        for packet in rest {
            assert_eq!(receiver.receive(packet), None);
        }
        let received = receiver.receive(last).unwrap();
        assert_eq!((received.tsi, received.toi), (1, 7));
        assert_eq!(received.bytes, object);
    }

    #[test]
    fn transfer_lengths_past_24_bits_take_the_48_bit_extension() {
        let header = transfer_length_extension(TOL24_MAX + 1);
        assert_eq!(header[..2], [EXT_TOL48, 2]);
        assert_eq!(be_uint(&header[2..]), TOL24_MAX + 1);
    }

    #[test]
    fn a_payload_past_the_transfer_length_is_refused() {
        let mut packet = alc_packets(1, 7, CODEPOINT_MEDIA_SEGMENT, &[1, 2, 3]).unwrap()[0].clone();
        packet.push(4);
        assert_eq!(parse_alc_packet(&packet), None);
        assert_eq!(parse_alc_packet(&packet[..10]), None);
    }

    #[test]
    fn signalling_package_carries_the_flows_and_manifest() {
        let session: SocketAddr = "239.255.1.1:6000".parse().unwrap();
        let stsid = write_stsid(session, &[video_flow()]);
        let manifest = RouteManifest {
            name: "dash.mpd".into(),
            xml: "<MPD/>\n".into(),
        };
        let package = signalling_package(&stsid, Some(&manifest));
        let parts = package_parts(&package).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(
            (parts[0].content_type, parts[0].location, parts[0].body),
            (MPD_CONTENT_TYPE, "dash.mpd", "<MPD/>\n")
        );
        assert_eq!(
            parse_stsid(parts[1].body, session),
            Some(alloc::vec![video_flow()])
        );
        let elsewhere: SocketAddr = "239.255.1.2:6000".parse().unwrap();
        assert_eq!(parse_stsid(parts[1].body, elsewhere), Some(Vec::new()));
    }
}
