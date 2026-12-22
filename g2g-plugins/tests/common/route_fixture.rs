// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

const PCAP_MAGIC: u32 = 0xA1B2_C3D4;
const PCAP_HEADER_LEN: usize = 24;
const PCAP_RECORD_HEADER_LEN: usize = 16;
// GPAC's netcap writes DLT_NULL frames: a 4-byte address family, then the IPv4 packet
const DLT_NULL: u32 = 0;
const DLT_NULL_HEADER_LEN: usize = 4;
const UDP_HEADER_LEN: usize = 8;

pub(crate) fn udp_payloads(pcap: &[u8]) -> Vec<&[u8]> {
    let word = |at: usize, big_endian: bool| {
        let bytes: [u8; 4] = pcap[at..at + 4].try_into().unwrap();
        if big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        }
    };
    let big_endian = word(0, true) == PCAP_MAGIC;
    assert!(big_endian || word(0, false) == PCAP_MAGIC, "a pcap file");
    assert_eq!(word(20, big_endian), DLT_NULL);
    let mut payloads = Vec::new();
    let mut at = PCAP_HEADER_LEN;
    while at < pcap.len() {
        let captured = word(at + 8, big_endian) as usize;
        let frame = &pcap[at + PCAP_RECORD_HEADER_LEN..at + PCAP_RECORD_HEADER_LEN + captured];
        let ip = &frame[DLT_NULL_HEADER_LEN..];
        let ip_header_len = usize::from(ip[0] & 0x0F) * 4;
        payloads.push(&ip[ip_header_len + UDP_HEADER_LEN..]);
        at += PCAP_RECORD_HEADER_LEN + captured;
    }
    payloads
}
