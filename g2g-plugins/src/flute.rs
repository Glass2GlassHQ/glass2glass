// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use std::time::Instant;

use crate::fetch::MAX_SEGMENT_BYTES;
use crate::losslesscompress::inflate_gzip;
use crate::objectassembly::{Assembled, ObjectAssembly};
use crate::route::{
    be_u32, be_uint, header_extension, AlcPacket, LCT_WORD_LEN, MAX_SIGNALLING_LEN,
};

const LCT_VERSION: u8 = 1;
// RFC 5651 second byte: S and O count 32-bit words of the TSI and TOI, H adds 16 bits to both
const LCT_TSI_WORD: u8 = 0x80;
const LCT_TOI_WORDS_SHIFT: u8 = 5;
const LCT_TOI_WORDS_MASK: u8 = 0x03;
pub(crate) const LCT_HALF_WORDS: u8 = 0x10;
// RFC 6726: the FDT is the object with TOI 0, and EXT_FDT carries its instance id in the low 20 bits
pub(crate) const FDT_TOI: u32 = 0;
pub(crate) const EXT_FDT: u8 = 192;
pub(crate) const FDT_INSTANCE_ID_MASK: u64 = 0xF_FFFF;
const EXT_CENC: u8 = 193;
const CENC_GZIP: u8 = 3;
// RFC 5445 EXT_FTI of the compact no-code FEC scheme, whose encoding id 0 is the codepoint
pub(crate) const EXT_FTI: u8 = 64;
pub(crate) const EXT_FTI_LEN: usize = 16;
const COMPACT_NO_CODE_FEC: u8 = 0;
pub(crate) const FEC_PAYLOAD_ID_LEN: usize = 4;
const DEFAULT_MAX_SOURCE_BLOCK_LEN: u64 = u16::MAX as u64;
const MAX_FILES_LISTED: usize = 1024;
const MAX_TRANSPORT_SESSIONS: usize = 64;
const MAX_UNFINISHED_FILES: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Transmission {
    transfer_length: u64,
    symbol_len: u64,
    max_source_block_len: u64,
}

impl Transmission {
    // RFC 5052 9.1: the symbols split into blocks whose sizes differ by one at most, the larger ones first
    fn start_offset(&self, source_block: u16, symbol: u16) -> Option<u32> {
        let (source_block, symbol) = (u64::from(source_block), u64::from(symbol));
        let symbols = self.transfer_length.div_ceil(self.symbol_len);
        let blocks = symbols.div_ceil(self.max_source_block_len);
        let small = symbols.checked_div(blocks)?;
        let larger_blocks = symbols - small * blocks;
        let before = source_block * small + source_block.min(larger_blocks);
        u32::try_from((before + symbol).checked_mul(self.symbol_len)?).ok()
    }

    fn within_caps(self) -> Option<Self> {
        let valid = self.transfer_length <= MAX_SEGMENT_BYTES as u64
            && self.symbol_len > 0
            && self.max_source_block_len > 0;
        valid.then_some(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ListedFile {
    toi: u32,
    location: String,
    content_type: String,
    gzipped: bool,
    transmission: Transmission,
}

// RFC 6726 3.4.2: the FDT-Instance states what its files have in common
fn file_attribute<'a>(file: roxmltree::Node<'a, '_>, name: &str) -> Option<&'a str> {
    let instance = file.parent_element();
    file.attribute(name)
        .or_else(|| instance.and_then(|instance| instance.attribute(name)))
}

fn file_number(file: roxmltree::Node, name: &str) -> Option<u64> {
    file_attribute(file, name)?.parse().ok()
}

fn parse_fdt(xml: &str) -> Option<Vec<ListedFile>> {
    let document = roxmltree::Document::parse(xml).ok()?;
    let root = document.root_element();
    if root.tag_name().name() != "FDT-Instance" {
        return None;
    }
    let listed = root
        .children()
        .filter(|node| node.tag_name().name() == "File")
        .filter_map(|file| {
            let number = |name| file_number(file, name);
            let toi = file.attribute("TOI")?.parse().ok()?;
            let transmission = Transmission {
                transfer_length: number("Transfer-Length").or(number("Content-Length"))?,
                symbol_len: number("FEC-OTI-Encoding-Symbol-Length")?,
                max_source_block_len: number("FEC-OTI-Maximum-Source-Block-Length")
                    .unwrap_or(DEFAULT_MAX_SOURCE_BLOCK_LEN),
            }
            .within_caps()?;
            (toi != FDT_TOI).then(|| ListedFile {
                toi,
                location: file
                    .attribute("Content-Location")
                    .unwrap_or_default()
                    .into(),
                content_type: file_attribute(file, "Content-Type")
                    .unwrap_or_default()
                    .into(),
                gzipped: file_attribute(file, "Content-Encoding") == Some("gzip"),
                transmission,
            })
        })
        .take(MAX_FILES_LISTED)
        .collect();
    Some(listed)
}

#[derive(Debug, Clone, Copy)]
struct FlutePacket<'a> {
    tsi: u32,
    toi: u32,
    fdt_instance: Option<u32>,
    gzipped: bool,
    transmission: Option<Transmission>,
    source_block: u16,
    symbol: u16,
    payload: &'a [u8],
}

fn parse_flute_packet(datagram: &[u8]) -> Option<FlutePacket<'_>> {
    let [first, flags, header_words, codepoint, ..] = *datagram else {
        return None;
    };
    if first >> 4 != LCT_VERSION || codepoint != COMPACT_NO_CODE_FEC {
        return None;
    }
    let congestion_control_words = usize::from((first >> 2) & 0x03) + 1;
    let half_word = if flags & LCT_HALF_WORDS != 0 { 2 } else { 0 };
    let tsi_len = if flags & LCT_TSI_WORD != 0 { 4 } else { 0 } + half_word;
    let toi_words = usize::from((flags >> LCT_TOI_WORDS_SHIFT) & LCT_TOI_WORDS_MASK);
    let toi_len = toi_words * LCT_WORD_LEN + half_word;
    let tsi_at = LCT_WORD_LEN * (1 + congestion_control_words);
    let toi_at = tsi_at + tsi_len;
    let extensions_at = toi_at + toi_len;
    let header_len = usize::from(header_words) * LCT_WORD_LEN;
    // a TOI longer than 64 bits would be cut
    if toi_len > 8 {
        return None;
    }
    let tsi = u32::try_from(be_uint(datagram.get(tsi_at..toi_at)?)).ok()?;
    let toi = u32::try_from(be_uint(datagram.get(toi_at..extensions_at)?)).ok()?;
    let mut extensions = datagram.get(extensions_at..header_len)?;
    let mut packet = FlutePacket {
        tsi,
        toi,
        fdt_instance: None,
        gzipped: false,
        transmission: None,
        source_block: 0,
        symbol: 0,
        payload: datagram.get(header_len + FEC_PAYLOAD_ID_LEN..)?,
    };
    while !extensions.is_empty() {
        let (kind, extension) = header_extension(extensions)?;
        match (kind, extension.len()) {
            (EXT_FDT, _) => {
                packet.fdt_instance = Some((be_uint(extension) & FDT_INSTANCE_ID_MASK) as u32);
            }
            (EXT_CENC, _) => packet.gzipped = extension[1] == CENC_GZIP,
            (EXT_FTI, EXT_FTI_LEN) => {
                packet.transmission = Transmission {
                    transfer_length: be_uint(&extension[2..8]),
                    symbol_len: be_uint(&extension[10..12]),
                    max_source_block_len: be_uint(&extension[12..16]),
                }
                .within_caps();
            }
            _ => {}
        }
        extensions = &extensions[extension.len()..];
    }
    let payload_id = be_u32(datagram, header_len)?;
    packet.source_block = (payload_id >> 16) as u16;
    packet.symbol = payload_id as u16;
    Some(packet)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FluteFile {
    pub(crate) tsi: u32,
    // counts the files the transport session has listed, where the TOI wraps
    pub(crate) number: u32,
    pub(crate) location: String,
    pub(crate) content_type: String,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Debug)]
struct TransportSession {
    tsi: u32,
    receiving_fdt: Option<u32>,
    applied_fdt: Option<u32>,
    // each with its number, in the order they were listed
    files: VecDeque<(u32, ListedFile)>,
    listed_count: u32,
    newest_started: Option<u32>,
    unfinished: VecDeque<UnfinishedNumber>,
}

#[derive(Debug, Clone, Copy)]
struct UnfinishedNumber {
    number: u32,
    last_packet: Instant,
}

// a listed file that lacks bytes, once a packet of it or of a later one has arrived
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IncompleteFile {
    pub(crate) number: u32,
    pub(crate) location: String,
    pub(crate) length: usize,
    pub(crate) missing: Vec<Range<usize>>,
    pub(crate) last_packet: Instant,
}

impl TransportSession {
    fn packet_arrived(&mut self, number: u32) {
        let last_packet = Instant::now();
        if let Some(known) = self
            .unfinished
            .iter_mut()
            .find(|known| known.number == number)
        {
            known.last_packet = last_packet;
            return;
        }
        // the files listed before the first one received are not missed
        let first_new = self.newest_started.map_or(number, |newest| newest + 1);
        let started = self
            .files
            .iter()
            // an empty file has no packets to wait for
            .filter(|(_, file)| file.transmission.transfer_length > 0)
            .map(|(listed, _)| *listed)
            .filter(|listed| (first_new..=number).contains(listed))
            .map(|number| UnfinishedNumber {
                number,
                last_packet,
            });
        self.unfinished.extend(started);
        let surplus = self.unfinished.len().saturating_sub(MAX_UNFINISHED_FILES);
        self.unfinished.drain(..surplus);
        self.newest_started = self.newest_started.max(Some(number));
    }

    fn finished(&mut self, number: u32) {
        self.unfinished
            .retain(|unfinished| unfinished.number != number);
    }
}

#[derive(Debug, Default)]
pub(crate) struct FluteReceiver {
    objects: ObjectAssembly,
    sessions: Vec<TransportSession>,
}

fn unpacked(bytes: Vec<u8>, gzipped: bool) -> Option<Vec<u8>> {
    if gzipped {
        inflate_gzip(&bytes, MAX_SIGNALLING_LEN)
    } else {
        Some(bytes)
    }
}

impl FluteReceiver {
    fn session(&mut self, tsi: u32) -> Option<&mut TransportSession> {
        let index = match self.sessions.iter().position(|session| session.tsi == tsi) {
            Some(index) => index,
            None if self.sessions.len() == MAX_TRANSPORT_SESSIONS => return None,
            None => {
                self.sessions.push(TransportSession {
                    tsi,
                    receiving_fdt: None,
                    applied_fdt: None,
                    files: VecDeque::new(),
                    listed_count: 0,
                    newest_started: None,
                    unfinished: VecDeque::new(),
                });
                self.sessions.len() - 1
            }
        };
        self.sessions.get_mut(index)
    }

    fn assemble(
        &mut self,
        (tsi, toi): (u32, u32),
        transfer_length: u64,
        start_offset: u32,
        payload: &[u8],
    ) -> Option<Vec<u8>> {
        let assembled = self.objects.add(&AlcPacket {
            tsi,
            toi,
            transfer_length: Some(transfer_length),
            start_offset,
            payload,
        })?;
        match assembled {
            Assembled::Whole(bytes) => Some(bytes),
            Assembled::Partly => None,
        }
    }

    // the first empty file a new FDT lists, as no packet follows for it
    fn receive_fdt(&mut self, packet: &FlutePacket) -> Option<FluteFile> {
        let instance = packet.fdt_instance?;
        let session = self.session(packet.tsi)?;
        if session.applied_fdt == Some(instance) {
            return None;
        }
        if session.receiving_fdt != Some(instance) {
            session.receiving_fdt = Some(instance);
            self.objects.discard(packet.tsi, FDT_TOI);
        }
        let transmission = packet
            .transmission
            .filter(|fdt| fdt.transfer_length <= MAX_SIGNALLING_LEN as u64)?;
        let fdt = self.assemble(
            (packet.tsi, FDT_TOI),
            transmission.transfer_length,
            transmission.start_offset(packet.source_block, packet.symbol)?,
            packet.payload,
        )?;
        let bytes = unpacked(fdt, packet.gzipped)?;
        let listed = parse_fdt(core::str::from_utf8(&bytes).ok()?)?;
        self.session(packet.tsi)?.applied_fdt = Some(instance);
        let mut empty_file = None;
        for file in listed {
            let (location, content_type) = (file.location.clone(), file.content_type.clone());
            let is_empty = file.transmission.transfer_length == 0;
            let number = self.list(packet.tsi, file);
            if let (None, true, Some(number)) = (&empty_file, is_empty, number) {
                empty_file = Some(FluteFile {
                    tsi: packet.tsi,
                    number,
                    location,
                    content_type,
                    bytes: Vec::new(),
                });
            }
        }
        empty_file
    }

    // the number of a file that was not listed yet
    fn list(&mut self, tsi: u32, file: ListedFile) -> Option<u32> {
        let session = self.session(tsi)?;
        if session.files.iter().any(|(_, known)| *known == file) {
            return None;
        }
        let toi = file.toi;
        session.files.retain(|(_, known)| known.toi != toi);
        if session.files.len() == MAX_FILES_LISTED {
            session.files.pop_front();
        }
        session.listed_count = session.listed_count.saturating_add(1);
        let number = session.listed_count;
        session.files.push_back((number, file));
        self.objects.discard(tsi, toi);
        Some(number)
    }

    pub(crate) fn receive(&mut self, datagram: &[u8]) -> Option<FluteFile> {
        let packet = parse_flute_packet(datagram)?;
        if packet.toi == FDT_TOI {
            return self.receive_fdt(&packet);
        }
        let session = self.session(packet.tsi)?;
        let (number, file) = session
            .files
            .iter()
            .find(|(_, file)| file.toi == packet.toi)
            .cloned()?;
        session.packet_arrived(number);
        let start_offset = file
            .transmission
            .start_offset(packet.source_block, packet.symbol)?;
        self.add_bytes(packet.tsi, number, file, start_offset, packet.payload)
    }

    // the file, once these bytes complete it
    fn add_bytes(
        &mut self,
        tsi: u32,
        number: u32,
        file: ListedFile,
        start_offset: u32,
        payload: &[u8],
    ) -> Option<FluteFile> {
        let transfer_length = file.transmission.transfer_length;
        let bytes = self.assemble((tsi, file.toi), transfer_length, start_offset, payload)?;
        self.session(tsi)?.finished(number);
        Some(FluteFile {
            tsi,
            number,
            location: file.location,
            content_type: file.content_type,
            bytes: unpacked(bytes, file.gzipped)?,
        })
    }

    // bytes of a file that came another way than by multicast
    pub(crate) fn patch(
        &mut self,
        tsi: u32,
        number: u32,
        start: usize,
        bytes: &[u8],
    ) -> Option<FluteFile> {
        let (_, file) = self
            .session(tsi)?
            .files
            .iter()
            .find(|(listed, _)| *listed == number)
            .cloned()?;
        self.add_bytes(tsi, number, file, u32::try_from(start).ok()?, bytes)
    }

    pub(crate) fn give_up(&mut self, tsi: u32, number: u32) {
        if let Some(session) = self.session(tsi) {
            session.finished(number);
        }
    }

    fn unfinished_numbers(&self, tsi: u32) -> impl Iterator<Item = (u32, Instant, &ListedFile)> {
        self.sessions
            .iter()
            .filter(move |session| session.tsi == tsi)
            .flat_map(|session| {
                session.unfinished.iter().filter_map(|unfinished| {
                    let (_, file) = session
                        .files
                        .iter()
                        .find(|(number, _)| *number == unfinished.number)?;
                    // an HTTP server's byte positions are not those of the compressed file
                    (!file.gzipped).then_some((unfinished.number, unfinished.last_packet, file))
                })
            })
    }

    pub(crate) fn has_unfinished_before(&self, tsi: u32, number: u32) -> bool {
        self.unfinished_numbers(tsi)
            .any(|(unfinished, ..)| unfinished < number)
    }

    pub(crate) fn unfinished(&self, tsi: u32) -> impl Iterator<Item = IncompleteFile> + '_ {
        self.unfinished_numbers(tsi)
            .map(move |(number, last_packet, file)| {
                // within MAX_SEGMENT_BYTES
                let length = file.transmission.transfer_length as usize;
                IncompleteFile {
                    number,
                    location: file.location.clone(),
                    length,
                    missing: self.objects.missing(tsi, file.toi, length),
                    last_packet,
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flutewrite::{fdt_packets, FdtEntry, FluteObject};

    #[test]
    fn symbols_split_into_blocks_larger_ones_first() {
        // 7 symbols in blocks of at most 3: sizes 3, 2 and 2
        let transmission = Transmission {
            transfer_length: 61,
            symbol_len: 10,
            max_source_block_len: 3,
        };
        let offset = |block, symbol| transmission.start_offset(block, symbol).unwrap();
        assert_eq!([offset(0, 0), offset(0, 2)], [0, 20]);
        assert_eq!([offset(1, 0), offset(1, 1)], [30, 40]);
        assert_eq!([offset(2, 0), offset(2, 1)], [50, 60]);
    }

    #[test]
    fn a_file_over_the_segment_cap_or_without_symbols_is_not_listed() {
        let listing = |length: u64, symbol: u64| {
            alloc::format!(
                "<FDT-Instance Expires=\"0\" FEC-OTI-Encoding-Symbol-Length=\"{symbol}\"><File TOI=\"1\" Content-Location=\"a\" Content-Length=\"{length}\"/></FDT-Instance>"
            )
        };
        assert_eq!(parse_fdt(&listing(100, 10)).unwrap().len(), 1);
        assert_eq!(parse_fdt(&listing(100, 0)).unwrap(), []);
        assert_eq!(
            parse_fdt(&listing(MAX_SEGMENT_BYTES as u64 + 1, 10)).unwrap(),
            []
        );
    }

    #[test]
    fn listed_files_ahead_of_a_received_one_are_unfinished() {
        const TSI: u16 = 5;
        let file = [7u8; 2 * FluteObject::MAX_PAYLOAD_LEN];
        let names = ["received", "lost", "started"];
        let tois = 1u16..;
        let entries: Vec<FdtEntry> = tois
            .zip(names)
            .map(|(toi, location)| FdtEntry {
                toi,
                location,
                content_type: "video/mp4",
                length: file.len(),
            })
            .collect();
        let mut receiver = FluteReceiver::default();
        for packet in fdt_packets(TSI, 1, &entries) {
            assert_eq!(receiver.receive(&packet), None);
        }
        let packets = |toi| FluteObject { tsi: TSI, toi }.packets(&file);
        let received: Vec<FluteFile> = packets(1)
            .filter_map(|packet| receiver.receive(&packet))
            .collect();
        assert_eq!(received.len(), 1);
        assert_eq!(receiver.receive(&packets(3).next().unwrap()), None);

        let tsi = u32::from(TSI);
        let unfinished: Vec<(String, Vec<Range<usize>>)> = receiver
            .unfinished(tsi)
            .map(|file| (file.location, file.missing))
            .collect();
        let half = FluteObject::MAX_PAYLOAD_LEN;
        assert_eq!(
            unfinished,
            [
                ("lost".into(), core::iter::once(0..2 * half).collect()),
                ("started".into(), core::iter::once(half..2 * half).collect()),
            ]
        );
        assert!(receiver.has_unfinished_before(tsi, 3));
        let patched = receiver.patch(tsi, 2, 0, &file).unwrap();
        assert_eq!(patched.location, "lost");
        assert!(!receiver.has_unfinished_before(tsi, 3));
    }
}
