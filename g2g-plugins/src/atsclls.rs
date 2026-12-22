// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::{IpAddr, Ipv4Addr, SocketAddr};

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::G2gError;

use crate::fetch::MAX_MANIFEST_BYTES;
use crate::losslesscompress::{gzip, inflate_gzip};
use crate::xmlutil::xml_escape;

// A/331 6.1: the address and port of the low level signalling tables
pub(crate) const LLS_ENDPOINT: SocketAddr =
    SocketAddr::new(IpAddr::V4(Ipv4Addr::new(224, 0, 23, 60)), 4937);
const SERVICE_LIST_TABLE_ID: u8 = 1;
// the table id, group id, group count less one and table version
const LLS_HEADER_LEN: usize = 4;
const SLS_PROTOCOL_ROUTE: &str = "1";
const LINEAR_AUDIO_VIDEO_SERVICE: u8 = 1;
pub(crate) const MAX_SHORT_SERVICE_NAME_LEN: usize = 7;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AtscService {
    pub(crate) id: u16,
    pub(crate) short_name: String,
    pub(crate) broadcast_stream_id: u16,
}

pub(crate) fn service_list_table(
    service: &AtscService,
    session: SocketAddr,
    source: IpAddr,
) -> Result<Vec<u8>, G2gError> {
    let xml = alloc::format!(
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<SLT xmlns=\"tag:atsc.org,2016:XMLSchemas/ATSC3/Delivery/SLT/1.0/\" bsid=\"{bsid}\">\n",
            " <Service serviceId=\"{id}\" sltSvcSeqNum=\"0\" serviceCategory=\"{category}\" shortServiceName=\"{name}\">\n",
            "  <BroadcastSvcSignaling slsProtocol=\"{protocol}\" slsDestinationIpAddress=\"{address}\"",
            " slsDestinationUdpPort=\"{port}\" slsSourceIpAddress=\"{source}\"/>\n",
            " </Service>\n",
            "</SLT>\n",
        ),
        bsid = service.broadcast_stream_id,
        id = service.id,
        category = LINEAR_AUDIO_VIDEO_SERVICE,
        name = xml_escape(&service.short_name),
        protocol = SLS_PROTOCOL_ROUTE,
        address = session.ip(),
        port = session.port(),
        source = source,
    );
    let mut table = Vec::from([SERVICE_LIST_TABLE_ID, 0, 0, 1]);
    table.extend(gzip(xml.as_bytes())?);
    Ok(table)
}

// the ROUTE session of the service with this id, or of the first one with a ROUTE session
pub(crate) fn service_session(table: &[u8], service_id: Option<u16>) -> Option<SocketAddr> {
    if *table.first()? != SERVICE_LIST_TABLE_ID {
        return None;
    }
    let xml = inflate_gzip(table.get(LLS_HEADER_LEN..)?, MAX_MANIFEST_BYTES)?;
    let document = roxmltree::Document::parse(core::str::from_utf8(&xml).ok()?).ok()?;
    let root = document.root_element();
    if root.tag_name().name() != "SLT" {
        return None;
    }
    root.children()
        .filter(|node| node.tag_name().name() == "Service")
        .filter(|service| {
            let id = service
                .attribute("serviceId")
                .and_then(|id| id.parse().ok());
            service_id.is_none_or(|wanted| id == Some(wanted))
        })
        .flat_map(|service| service.children())
        .filter(|node| node.tag_name().name() == "BroadcastSvcSignaling")
        .filter(|signalling| signalling.attribute("slsProtocol") == Some(SLS_PROTOCOL_ROUTE))
        .find_map(|signalling| {
            let address = signalling.attribute("slsDestinationIpAddress")?;
            let port = signalling.attribute("slsDestinationUdpPort")?;
            Some(SocketAddr::new(address.parse().ok()?, port.parse().ok()?))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_of_gpac_routeout_names_its_session() {
        // the first LLS_table() datagram of `gpac -i av.mp4 dasher:profile=live -o atsc://:ip=239.255.1.1`
        let table = include_bytes!("../tests/fixtures/atsc_slt_gpac.bin");
        assert_eq!(
            service_session(table, None),
            Some("239.255.1.1:6000".parse().unwrap())
        );
        assert_eq!(service_session(table, Some(2)), None);
    }

    #[test]
    fn a_table_names_the_session_of_the_service_asked_for() {
        let session: SocketAddr = "239.255.1.1:6000".parse().unwrap();
        let service = AtscService {
            id: 1001,
            short_name: "g2g".into(),
            broadcast_stream_id: 800,
        };
        let source = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let table = service_list_table(&service, session, source).unwrap();
        assert_eq!(service_session(&table, None), Some(session));
        assert_eq!(service_session(&table, Some(1001)), Some(session));
        assert_eq!(service_session(&table, Some(1002)), None);
        assert_eq!(service_session(&table[..20], None), None);
        let mut system_time = table.clone();
        system_time[0] = 3;
        assert_eq!(service_session(&system_time, None), None);
    }
}
