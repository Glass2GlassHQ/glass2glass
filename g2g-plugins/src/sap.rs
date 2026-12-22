// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use alloc::string::String;
use alloc::vec::Vec;

pub const SAP_PORT: u16 = 9875;

const GLOBAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(224, 2, 127, 254);
const ORGANIZATION_LOCAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(239, 195, 255, 255);
const SITE_LOCAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(239, 255, 255, 255);
const LINK_LOCAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 255);
const GLOBAL_V6_SCOPE: u16 = 0xe;

const VERSION_1: u8 = 0b0010_0000;
const VERSION_MASK: u8 = 0b1110_0000;
const IPV6_ORIGIN: u8 = 0b0001_0000;
const DELETION: u8 = 0b0000_0100;
const ENCRYPTED: u8 = 0b0000_0010;
const COMPRESSED: u8 = 0b0000_0001;
const SDP_PAYLOAD_TYPE: &[u8] = b"application/sdp\0";
const AUTHENTICATION_WORD_LEN: usize = 4;
// RFC 2974 section 3 recommends an announcement stays under 1 KB, so an inflated payload past this is not SDP
const MAX_INFLATED_PAYLOAD_LEN: usize = 64 * 1024;

// the listen groups gst's sapsrc joins: the global group and the administratively scoped ones
pub const ANNOUNCEMENT_GROUPS: [Ipv4Addr; 4] = [
    GLOBAL_V4_GROUP,
    ORGANIZATION_LOCAL_V4_GROUP,
    SITE_LOCAL_V4_GROUP,
    LINK_LOCAL_V4_GROUP,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SapMessageKind {
    Announcement,
    Deletion,
}

// RFC 2974 section 3: the highest address of the stream's multicast scope, with gst sapsink's mapping
pub fn announcement_group(stream_destination: IpAddr) -> IpAddr {
    match stream_destination {
        IpAddr::V4(v4) => IpAddr::V4(match v4.octets() {
            [224, 0, 0, _] => LINK_LOCAL_V4_GROUP,
            [239, 192..=195, _, _] => ORGANIZATION_LOCAL_V4_GROUP,
            [239, _, _, _] => SITE_LOCAL_V4_GROUP,
            _ => GLOBAL_V4_GROUP,
        }),
        IpAddr::V6(v6) => {
            let scope = if v6.is_multicast() {
                v6.segments()[0] & 0xf
            } else {
                GLOBAL_V6_SCOPE
            };
            IpAddr::V6(announcement_group_v6(scope))
        }
    }
}

// RFC 2974 section 3: FF0X:0:0:0:0:0:2:7FFE
fn announcement_group_v6(scope: u16) -> Ipv6Addr {
    Ipv6Addr::new(0xff00 | scope, 0, 0, 0, 0, 0, 2, 0x7ffe)
}

// gst's sapsrc joins the group of every scope but the reserved zero
pub fn announcement_groups_v6() -> impl Iterator<Item = Ipv6Addr> {
    (1..=0xf).map(announcement_group_v6)
}

// RFC 2974 leaves the hash open, and zero means the sender gave none
pub fn message_id_hash(sdp: &str) -> u16 {
    match crate::conformance::fnv1a_64(sdp.as_bytes()) as u16 {
        0 => 1,
        hash => hash,
    }
}

pub fn sap_packet(kind: SapMessageKind, origin: IpAddr, hash: u16, payload: &str) -> Vec<u8> {
    let mut flags = VERSION_1;
    if origin.is_ipv6() {
        flags |= IPV6_ORIGIN;
    }
    if kind == SapMessageKind::Deletion {
        flags |= DELETION;
    }
    let authentication_words = 0;
    let mut packet = Vec::from([flags, authentication_words]);
    packet.extend_from_slice(&hash.to_be_bytes());
    match origin {
        IpAddr::V4(v4) => packet.extend_from_slice(&v4.octets()),
        IpAddr::V6(v6) => packet.extend_from_slice(&v6.octets()),
    }
    packet.extend_from_slice(SDP_PAYLOAD_TYPE);
    packet.extend_from_slice(payload.as_bytes());
    packet
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SapMessage {
    pub kind: SapMessageKind,
    pub origin: IpAddr,
    pub hash: u16,
    pub sdp: String,
}

// the message in an RFC 2974 packet, `None` for one that is malformed, encrypted, a version other than 1, or not SDP
pub fn parse_sap_packet(packet: &[u8]) -> Option<SapMessage> {
    let (&flags, rest) = packet.split_first()?;
    if flags & VERSION_MASK != VERSION_1 || flags & ENCRYPTED != 0 {
        return None;
    }
    let (&authentication_words, rest) = rest.split_first()?;
    let (hash, rest) = rest.split_at_checked(2)?;
    let (origin, rest) = if flags & IPV6_ORIGIN != 0 {
        let (octets, rest) = rest.split_first_chunk::<16>()?;
        (IpAddr::V6(Ipv6Addr::from(*octets)), rest)
    } else {
        let (octets, rest) = rest.split_first_chunk::<4>()?;
        (IpAddr::V4(Ipv4Addr::from(*octets)), rest)
    };
    let authentication_len = usize::from(authentication_words) * AUTHENTICATION_WORD_LEN;
    let payload = rest.get(authentication_len..)?;
    let inflated;
    let payload = if flags & COMPRESSED != 0 {
        inflated =
            crate::losslesscompress::inflate_bounded(payload, true, MAX_INFLATED_PAYLOAD_LEN)?;
        inflated.as_slice()
    } else {
        payload
    };
    Some(SapMessage {
        kind: if flags & DELETION != 0 {
            SapMessageKind::Deletion
        } else {
            SapMessageKind::Announcement
        },
        origin,
        hash: u16::from_be_bytes([hash[0], hash[1]]),
        sdp: String::from_utf8(sdp_payload(payload)?.to_vec()).ok()?,
    })
}

// RFC 2974 section 3: the payload type is optional, and a payload without one starts with the SDP's `v=0`
fn sdp_payload(payload: &[u8]) -> Option<&[u8]> {
    if payload.starts_with(b"v=0") {
        return Some(payload);
    }
    payload.strip_prefix(SDP_PAYLOAD_TYPE)
}

// the session id of an SDP's `o=` line, `o=<username> <session id> <version> ...`
pub fn sdp_session_id(sdp: &str) -> Option<&str> {
    sdp.lines()
        .find_map(|line| line.strip_prefix("o="))?
        .split_whitespace()
        .nth(1)
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    #[test]
    fn announcement_group_follows_the_stream_scope() {
        let group = |text: &str| announcement_group(text.parse().unwrap()).to_string();
        assert_eq!(group("224.0.0.9"), "224.0.0.255");
        assert_eq!(group("239.193.1.1"), "239.195.255.255");
        assert_eq!(group("239.1.2.1"), "239.255.255.255");
        assert_eq!(group("232.1.1.1"), "224.2.127.254");
        assert_eq!(group("192.0.2.10"), "224.2.127.254");
        assert_eq!(group("ff05::1234"), "ff05::2:7ffe");
        assert_eq!(group("2001:db8::1"), "ff0e::2:7ffe");
    }

    #[test]
    fn packet_carries_the_rfc_2974_header() {
        let packet = sap_packet(
            SapMessageKind::Deletion,
            "192.0.2.1".parse().unwrap(),
            0xabcd,
            "o=- 1 0 IN IP4 192.0.2.1\r\n",
        );
        assert_eq!(packet[0], VERSION_1 | DELETION);
        assert_eq!(packet[1], 0, "no authentication data");
        assert_eq!(&packet[2..4], &[0xab, 0xcd]);
        assert_eq!(&packet[4..8], &[192, 0, 2, 1]);
        assert_eq!(&packet[8..24], SDP_PAYLOAD_TYPE);
        assert_eq!(&packet[24..], b"o=- 1 0 IN IP4 192.0.2.1\r\n");
        let v6 = sap_packet(
            SapMessageKind::Announcement,
            "2001:db8::1".parse().unwrap(),
            1,
            "",
        );
        assert_eq!(v6[0], VERSION_1 | IPV6_ORIGIN);
        assert_eq!(v6.len(), 4 + 16 + SDP_PAYLOAD_TYPE.len());
    }

    const SDP: &str = "v=0\r\no=- 42 3 IN IP4 192.0.2.1\r\ns=talk\r\n";

    #[test]
    fn packets_round_trip_through_the_parser() {
        let origin: IpAddr = "2001:db8::1".parse().unwrap();
        let message = parse_sap_packet(&sap_packet(SapMessageKind::Deletion, origin, 7, SDP))
            .expect("a SAP message");
        assert_eq!(
            message,
            SapMessage {
                kind: SapMessageKind::Deletion,
                origin,
                hash: 7,
                sdp: SDP.to_string(),
            }
        );
        assert_eq!(sdp_session_id(&message.sdp), Some("42"));
    }

    #[test]
    fn authentication_data_is_skipped_and_compressed_payloads_inflate() {
        let deflated = miniz_oxide::deflate::compress_to_vec_zlib(SDP.as_bytes(), 6);
        let mut packet = alloc::vec![VERSION_1 | COMPRESSED, 1, 0, 9, 192, 0, 2, 1];
        packet.extend_from_slice(&[0xaa; AUTHENTICATION_WORD_LEN]);
        packet.extend_from_slice(&deflated);
        let message = parse_sap_packet(&packet).expect("a compressed SAP message");
        assert_eq!(message.kind, SapMessageKind::Announcement);
        assert_eq!(
            message.sdp, SDP,
            "no payload type, the SDP starts the payload"
        );
    }

    #[test]
    fn encrypted_truncated_and_foreign_packets_are_refused() {
        let origin: IpAddr = "192.0.2.1".parse().unwrap();
        let packet = sap_packet(SapMessageKind::Announcement, origin, 1, SDP);
        let mut encrypted = packet.clone();
        encrypted[0] |= ENCRYPTED;
        assert_eq!(parse_sap_packet(&encrypted), None);
        assert_eq!(parse_sap_packet(&packet[..6]), None);
        let mut other_payload = packet[..8].to_vec();
        other_payload.extend_from_slice(b"text/plain\0hello");
        assert_eq!(parse_sap_packet(&other_payload), None);
        let mut long_authentication = packet.clone();
        long_authentication[1] = u8::MAX;
        assert_eq!(parse_sap_packet(&long_authentication), None);
    }
}
