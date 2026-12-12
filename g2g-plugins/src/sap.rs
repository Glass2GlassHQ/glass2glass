// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use alloc::vec::Vec;

pub const SAP_PORT: u16 = 9875;

const GLOBAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(224, 2, 127, 254);
const ORGANIZATION_LOCAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(239, 195, 255, 255);
const SITE_LOCAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(239, 255, 255, 255);
const LINK_LOCAL_V4_GROUP: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 255);
const GLOBAL_V6_SCOPE: u16 = 0xe;

const VERSION_1: u8 = 0b0010_0000;
const IPV6_ORIGIN: u8 = 0b0001_0000;
const DELETION: u8 = 0b0000_0100;
const SDP_PAYLOAD_TYPE: &[u8] = b"application/sdp\0";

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
            IpAddr::V6(Ipv6Addr::new(0xff00 | scope, 0, 0, 0, 0, 0, 2, 0x7ffe))
        }
    }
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
}
