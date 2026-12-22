// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::fmt::Write;
use core::net::{IpAddr, SocketAddr};

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::fetch::MAX_SEGMENT_BYTES;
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
pub(crate) const CODEPOINT_SIGNALLING_PACKAGE: u8 = 3;
pub(crate) const CODEPOINT_INIT_SEGMENT: u8 = 5;
pub(crate) const CODEPOINT_MEDIA_SEGMENT: u8 = 8;
// A/331 signalling TOI: bit 31 marks a gzipped package, bits 18 and 17 an MPD and an S-TSID in it, the low byte is the version
const SIGNALLING_GZIPPED: u32 = 1 << 31;
pub(crate) const SIGNALLING_HAS_MPD: u32 = 1 << 18;
pub(crate) const SIGNALLING_HAS_STSID: u32 = 1 << 17;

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
    // absent while the sender of a growing segment does not know its length yet
    pub(crate) transfer_length: Option<u64>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ObjectHeader {
    pub(crate) tsi: u32,
    pub(crate) toi: u32,
    pub(crate) codepoint: u8,
    // absent in the packets of a growing segment sent before its length is known
    pub(crate) transfer_length: Option<u64>,
}

impl ObjectHeader {
    fn extensions(&self) -> Vec<u8> {
        self.transfer_length
            .map(transfer_length_extension)
            .unwrap_or_default()
    }

    fn header_words(&self) -> usize {
        LCT_FIXED_HEADER_WORDS + self.extensions().len() / LCT_WORD_LEN
    }

    pub(crate) fn max_payload_len(&self) -> usize {
        SEND_DATAGRAM_LEN - self.header_words() * LCT_WORD_LEN - START_OFFSET_LEN
    }

    // close_object marks the object's last packet
    pub(crate) fn packet(&self, start_offset: u32, payload: &[u8], close_object: bool) -> Vec<u8> {
        let flags = LCT_TSI_TOI_32_BIT | if close_object { LCT_CLOSE_OBJECT } else { 0 };
        let mut packet = Vec::with_capacity(SEND_DATAGRAM_LEN);
        packet.extend_from_slice(&[
            LCT_VERSION_1_SOURCE,
            flags,
            self.header_words() as u8,
            self.codepoint,
        ]);
        // congestion control information, unused by ROUTE
        packet.extend_from_slice(&0u32.to_be_bytes());
        packet.extend_from_slice(&self.tsi.to_be_bytes());
        packet.extend_from_slice(&self.toi.to_be_bytes());
        packet.extend_from_slice(&self.extensions());
        packet.extend_from_slice(&start_offset.to_be_bytes());
        packet.extend_from_slice(payload);
        packet
    }
}

// object is at most u32::MAX bytes, the range of a start offset
pub(crate) fn alc_packets<'a>(
    header: ObjectHeader,
    object: &'a [u8],
) -> impl Iterator<Item = Vec<u8>> + 'a {
    let payload_len = header.max_payload_len();
    let packet_count = object.len().div_ceil(payload_len).max(1);
    (0..packet_count).map(move |index| {
        let start = index * payload_len;
        let end = (start + payload_len).min(object.len());
        header.packet(start as u32, &object[start..end], index + 1 == packet_count)
    })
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
    let end = u64::from(start_offset).checked_add(payload.len() as u64)?;
    if transfer_length.is_some_and(|length| end > length) {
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

pub(crate) fn write_stsid(session: SocketAddr, flows: &[RouteFlow]) -> String {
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

pub(crate) fn signalling_package(stsid: &str, manifest: Option<&RouteManifest>) -> String {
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
pub(crate) struct RouteManifest {
    pub(crate) name: String,
    pub(crate) xml: String,
}

#[derive(Debug)]
struct PartialObject {
    tsi: u32,
    toi: u32,
    transfer_length: Option<usize>,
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
        self.transfer_length
            .is_some_and(|length| self.received.as_slice() == [(0, length)])
    }

    // the bytes from the start of the object up to its first gap
    fn leading_bytes(&self) -> &[u8] {
        match self.received.first() {
            Some(&(0, end)) => &self.bytes[..end],
            _ => &[],
        }
    }

    fn reserved_len(&self) -> usize {
        self.transfer_length.unwrap_or(0).max(self.bytes.len())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReceivedObject {
    pub(crate) tsi: u32,
    pub(crate) toi: u32,
    // `None` while packets are missing, `leading_bytes` has what arrived
    pub(crate) complete_bytes: Option<Vec<u8>>,
}

#[derive(Debug)]
pub(crate) struct RouteReceiver {
    session: SocketAddr,
    // the one a packet last arrived for is at the back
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
        let within_cap = |length: u64| {
            usize::try_from(length)
                .ok()
                .filter(|&length| length <= MAX_SEGMENT_BYTES)
        };
        let end = within_cap(u64::from(packet.start_offset) + packet.payload.len() as u64)?;
        let transfer_length = match packet.transfer_length {
            Some(length) => Some(within_cap(length)?),
            None => None,
        };
        let found = self
            .objects
            .iter()
            .position(|object| object.tsi == packet.tsi && object.toi == packet.toi);
        let past_known_length = found
            .and_then(|index| self.objects[index].transfer_length)
            .is_some_and(|length| transfer_length.is_none() && end > length);
        if past_known_length {
            return None;
        }
        let known = found.and_then(|index| self.objects.remove(index));
        // a sender reusing a TOI for a file of another length restarts it
        let same_file = known.filter(|object| match (object.transfer_length, transfer_length) {
            (Some(known), Some(length)) => known == length,
            (None, Some(length)) => object.bytes.len() <= length,
            (_, None) => true,
        });
        let mut object = same_file.unwrap_or_else(|| PartialObject {
            tsi: packet.tsi,
            toi: packet.toi,
            transfer_length: None,
            bytes: Vec::new(),
            received: Vec::new(),
        });
        object.transfer_length = object.transfer_length.or(transfer_length);
        self.make_room(object.reserved_len().max(end));
        // the object that packets still arrive for is the last one dropped
        self.objects.push_back(object);
        self.objects.back_mut()
    }

    fn make_room(&mut self, length: usize) {
        let mut buffered: usize = self.objects.iter().map(PartialObject::reserved_len).sum();
        while self.objects.len() >= MAX_OBJECTS_IN_FLIGHT
            || buffered.saturating_add(length) > MAX_SEGMENT_BYTES
        {
            let Some(oldest) = self.objects.pop_front() else {
                break;
            };
            buffered -= oldest.reserved_len();
        }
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

    // the media object `datagram` belongs to, whole or as much of it as has arrived
    pub(crate) fn receive(&mut self, datagram: &[u8]) -> Option<ReceivedObject> {
        let packet = parse_alc_packet(datagram)?;
        if !self.wanted(&packet) {
            return None;
        }
        let (tsi, toi) = (packet.tsi, packet.toi);
        let object = self.object_for(&packet)?;
        object.add(packet.start_offset as usize, packet.payload);
        let Some(bytes) = self.take_complete(tsi, toi) else {
            return (tsi != SIGNALLING_TSI).then_some(ReceivedObject {
                tsi,
                toi,
                complete_bytes: None,
            });
        };
        if tsi == SIGNALLING_TSI {
            self.apply_signalling(toi, &bytes);
            return None;
        }
        Some(ReceivedObject {
            tsi,
            toi,
            complete_bytes: Some(bytes),
        })
    }

    pub(crate) fn leading_bytes(&self, tsi: u32, toi: u32) -> &[u8] {
        self.objects
            .iter()
            .find(|object| object.tsi == tsi && object.toi == toi)
            .map_or(&[], PartialObject::leading_bytes)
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

    fn segment_header(object: &[u8]) -> ObjectHeader {
        ObjectHeader {
            tsi: 1,
            toi: 7,
            codepoint: CODEPOINT_MEDIA_SEGMENT,
            transfer_length: Some(object.len() as u64),
        }
    }

    #[test]
    fn packets_rebuild_the_object_whatever_their_order() {
        let object: Vec<u8> = (0..5000u32).map(|i| i as u8).collect();
        let mut packets: Vec<Vec<u8>> = alc_packets(segment_header(&object), &object).collect();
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
            assert_eq!(receiver.receive(packet).unwrap().complete_bytes, None);
        }
        let received = receiver.receive(last).unwrap();
        assert_eq!((received.tsi, received.toi), (1, 7));
        assert_eq!(received.complete_bytes, Some(object));
    }

    #[test]
    fn transfer_lengths_past_24_bits_take_the_48_bit_extension() {
        let header = transfer_length_extension(TOL24_MAX + 1);
        assert_eq!(header[..2], [EXT_TOL48, 2]);
        assert_eq!(be_uint(&header[2..]), TOL24_MAX + 1);
    }

    #[test]
    fn a_payload_past_the_transfer_length_is_refused() {
        let object = [1, 2, 3];
        let mut packet = alc_packets(segment_header(&object), &object)
            .next()
            .unwrap();
        packet.push(4);
        assert_eq!(parse_alc_packet(&packet), None);
        assert_eq!(parse_alc_packet(&packet[..10]), None);
    }

    #[test]
    fn an_object_grows_until_a_packet_states_its_length() {
        let mut receiver = RouteReceiver::new("127.0.0.1:6000".parse().unwrap());
        receiver.flows = alloc::vec![video_flow()];
        let growing = ObjectHeader {
            transfer_length: None,
            ..segment_header(&[])
        };
        let first = receiver.receive(&growing.packet(0, b"abc", false)).unwrap();
        assert_eq!(first.complete_bytes, None);
        receiver.receive(&growing.packet(6, b"ghi", false)).unwrap();
        assert_eq!(receiver.leading_bytes(1, 7), b"abc", "up to the gap");
        receiver.receive(&growing.packet(3, b"def", false)).unwrap();
        assert_eq!(receiver.leading_bytes(1, 7), b"abcdefghi");
        let last = segment_header(b"abcdefghi").packet(9, &[], true);
        assert_eq!(
            receiver.receive(&last).unwrap().complete_bytes,
            Some(b"abcdefghi".to_vec())
        );
    }

    #[test]
    fn growing_objects_stay_under_the_segment_cap() {
        let mut receiver = RouteReceiver::new("127.0.0.1:6000".parse().unwrap());
        receiver.flows = alloc::vec![video_flow()];
        for toi in 0..4 {
            let header = ObjectHeader {
                toi,
                transfer_length: None,
                ..segment_header(&[])
            };
            let far = MAX_SEGMENT_BYTES as u32 / 2;
            receiver.receive(&header.packet(far, b"x", false)).unwrap();
            assert!(receiver.objects.len() <= 1);
            let past = MAX_SEGMENT_BYTES as u32;
            assert_eq!(receiver.receive(&header.packet(past, b"x", false)), None);
        }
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
