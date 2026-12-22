// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::{IpAddr, SocketAddr};

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::fetch::MAX_SEGMENT_BYTES;
use crate::losslesscompress::inflate_gzip;

// RFC 5651 first byte: LCT version 1, no congestion control field, and PSI b10, which A/331 uses for source packets
const LCT_VERSION_1_SOURCE: u8 = 0x12;
// S=1 and O=01 select a 32-bit TSI and TOI, H=0
const LCT_TSI_TOI_32_BIT: u8 = 0xA0;
const LCT_TSI_TOI_MASK: u8 = 0xF0;
// the first word, then CCI, TSI and TOI
const LCT_FIXED_HEADER_WORDS: usize = 4;
const LCT_WORD_LEN: usize = 4;
// RFC 6726 EXT_TOL: a 24-bit transfer length in a one-word extension, or 48 bits in a two-word one
const EXT_TOL24: u8 = 194;
const EXT_TOL48: u8 = 67;
// header extension types up to 127 carry their length in words in the second byte
const LAST_VARIABLE_LENGTH_EXTENSION: u8 = 127;
// A/331 compact no-code FEC: the FEC payload ID is the 32-bit start offset of the payload
const START_OFFSET_LEN: usize = 4;
pub(crate) const MAX_DATAGRAM_LEN: usize = 65_507;

pub(crate) const SIGNALLING_TSI: u32 = 0;
// A/331 signalling TOI: bit 31 marks a gzipped package, bits 18 and 17 an MPD and an S-TSID in it, the low byte is the version
const SIGNALLING_GZIPPED: u32 = 1 << 31;
const SIGNALLING_HAS_STSID: u32 = 1 << 17;

const STSID_CONTENT_TYPE: &str = "application/route-s-tsid+xml";
// A/331 2016 spelling of the S-TSID content type, which Korean ATSC 3.0 broadcasts send
const STSID_CONTENT_TYPE_2016: &str = "application/s-tsid";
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
