// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::fmt::Write;

use alloc::string::String;
use alloc::vec::Vec;

use crate::flute::{
    EXT_FDT, EXT_FTI, EXT_FTI_LEN, FDT_INSTANCE_ID_MASK, FDT_TOI, FEC_PAYLOAD_ID_LEN,
    LCT_HALF_WORDS,
};
use crate::route::{LCT_CLOSE_OBJECT, LCT_WORD_LEN, SEND_DATAGRAM_LEN};
use crate::xmlutil::xml_escape;

// version 1, no congestion control field and no protocol specific bits
const LCT_VERSION_1: u8 = 0x10;
// the first word, the congestion control word, and a 16-bit TSI and TOI
const LCT_FIXED_HEADER_LEN: usize = 3 * LCT_WORD_LEN;
const EXT_FDT_LEN: usize = LCT_WORD_LEN;
// 3GPP TS 26.346, which DVB-MABR profiles, has version 1 of FLUTE and its FDT namespace
const FLUTE_VERSION: u32 = 1;
// one size for every packet, so it leaves room for the extensions the FDT packets have
const SYMBOL_LEN: usize =
    SEND_DATAGRAM_LEN - LCT_FIXED_HEADER_LEN - EXT_FDT_LEN - EXT_FTI_LEN - FEC_PAYLOAD_ID_LEN;
// symbols are numbered with 16 bits, and files are sent as one source block
const MAX_SOURCE_BLOCK_LEN: u32 = u16::MAX as u32;
pub(crate) const MAX_FILE_LEN: usize = SYMBOL_LEN * MAX_SOURCE_BLOCK_LEN as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FluteObject {
    pub(crate) tsi: u16,
    pub(crate) toi: u16,
}

impl FluteObject {
    pub(crate) const MAX_PAYLOAD_LEN: usize = SYMBOL_LEN;

    fn packet_with_extensions(
        self,
        extensions: &[u8],
        start_offset: usize,
        payload: &[u8],
        close_object: bool,
    ) -> Vec<u8> {
        let flags = LCT_HALF_WORDS | if close_object { LCT_CLOSE_OBJECT } else { 0 };
        let header_words = (LCT_FIXED_HEADER_LEN + extensions.len()) / LCT_WORD_LEN;
        let mut packet = Vec::with_capacity(SEND_DATAGRAM_LEN);
        packet.extend_from_slice(&[LCT_VERSION_1, flags, header_words as u8, 0]);
        packet.extend_from_slice(&0u32.to_be_bytes());
        packet.extend_from_slice(&self.tsi.to_be_bytes());
        packet.extend_from_slice(&self.toi.to_be_bytes());
        packet.extend_from_slice(extensions);
        let symbol = (start_offset / SYMBOL_LEN) as u32;
        packet.extend_from_slice(&symbol.to_be_bytes());
        packet.extend_from_slice(payload);
        packet
    }

    // start_offset is a whole number of payloads, and at most MAX_FILE_LEN
    pub(crate) fn packet(self, start_offset: usize, payload: &[u8], close_object: bool) -> Vec<u8> {
        self.packet_with_extensions(&[], start_offset, payload, close_object)
    }

    pub(crate) fn packets(self, file: &[u8]) -> impl Iterator<Item = Vec<u8>> + '_ {
        file.chunks(SYMBOL_LEN)
            .enumerate()
            .map(move |(symbol, payload)| self.packet(symbol * SYMBOL_LEN, payload, false))
    }
}

pub(crate) fn next_fdt_instance(instance: u32) -> u32 {
    (instance + 1) & FDT_INSTANCE_ID_MASK as u32
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FdtEntry<'a> {
    pub(crate) toi: u16,
    pub(crate) location: &'a str,
    pub(crate) content_type: &'a str,
    pub(crate) length: usize,
}

fn write_fdt(files: &[FdtEntry]) -> String {
    // the latest NTP time, so the FDT does not expire during the session
    let mut out = alloc::format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<FDT-Instance xmlns=\"urn:IETF:metadata:2005:FLUTE:FDT\" Expires=\"{}\">\n",
        u32::MAX
    );
    for file in files {
        let _ = writeln!(
            out,
            concat!(
                " <File TOI=\"{toi}\" Content-Location=\"{location}\" Content-Type=\"{content_type}\"",
                " Content-Length=\"{length}\" Transfer-Length=\"{length}\" FEC-OTI-FEC-Encoding-ID=\"0\"",
                " FEC-OTI-Maximum-Source-Block-Length=\"{block}\" FEC-OTI-Encoding-Symbol-Length=\"{symbol}\"/>",
            ),
            toi = file.toi,
            location = xml_escape(file.location),
            content_type = xml_escape(file.content_type),
            length = file.length,
            block = MAX_SOURCE_BLOCK_LEN,
            symbol = SYMBOL_LEN,
        );
    }
    out.push_str("</FDT-Instance>\n");
    out
}

pub(crate) fn fdt_packets(tsi: u16, instance: u32, files: &[FdtEntry]) -> Vec<Vec<u8>> {
    let fdt = write_fdt(files);
    let mut extensions = Vec::with_capacity(EXT_FDT_LEN + EXT_FTI_LEN);
    let instance_word = u32::from(EXT_FDT) << 24 | FLUTE_VERSION << 20 | instance;
    extensions.extend_from_slice(&instance_word.to_be_bytes());
    extensions.extend_from_slice(&[EXT_FTI, (EXT_FTI_LEN / LCT_WORD_LEN) as u8]);
    extensions.extend_from_slice(&(fdt.len() as u64).to_be_bytes()[2..]);
    // the FEC instance id, unused by the compact no-code scheme
    extensions.extend_from_slice(&0u16.to_be_bytes());
    extensions.extend_from_slice(&(SYMBOL_LEN as u16).to_be_bytes());
    extensions.extend_from_slice(&MAX_SOURCE_BLOCK_LEN.to_be_bytes());
    let object = FluteObject {
        tsi,
        toi: FDT_TOI as u16,
    };
    fdt.as_bytes()
        .chunks(SYMBOL_LEN)
        .enumerate()
        .map(|(symbol, payload)| {
            object.packet_with_extensions(&extensions, symbol * SYMBOL_LEN, payload, false)
        })
        .collect()
}
