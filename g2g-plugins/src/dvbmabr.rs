// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::SocketAddr;

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::flute::{FluteFile, FluteReceiver};
use crate::mpd::{parse, AdaptationSet, Mpd, Representation};
use crate::objectassembly::{Assembled, ObjectAssembly};
use crate::route::{child, AlcPacket, ReceivedObject, RouteFlow, INIT_TOI, MPD_CONTENT_TYPE};
use crate::unicastrepair::{repair_parameters, FileNumber, RepairParameters, UnfinishedFile};

// ETSI TS 103 769 8.3.5: how the FDT names the gateway configuration
pub(crate) const CONFIGURATION_LOCATION: &str =
    "urn:dvb:metadata:cs:MulticastTransportObjectTypeCS:2021:gateway-configuration";
pub(crate) const CONFIGURATION_CONTENT_TYPE: &str =
    "application/xml+dvb-mabr-session-configuration";
pub(crate) const FLUTE_PROTOCOL: &str =
    "urn:dvb:metadata:cs:MulticastTransportProtocolCS:2019:FLUTE";
const MAX_MEDIA_SESSIONS: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
struct MediaSession {
    endpoint: SocketAddr,
    tsi: u32,
    representation_id: String,
    repair: Option<RepairParameters>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GatewayConfiguration {
    // the Content-Location the FDT gives the MPD
    manifest_location: Option<String>,
    sessions: Vec<MediaSession>,
}

impl GatewayConfiguration {
    fn lists_manifest(&self, location: &str) -> bool {
        self.manifest_location
            .as_deref()
            .is_none_or(|listed| listed == location)
    }
}

fn media_session(node: roxmltree::Node) -> Option<MediaSession> {
    let protocol = child(node, "TransportProtocol")?.attribute("protocolIdentifier")?;
    if protocol != FLUTE_PROTOCOL {
        return None;
    }
    let endpoint = child(node, "EndpointAddress")?;
    let text = |name| Some(child(endpoint, name)?.text()?.trim());
    let address = text("NetworkDestinationGroupAddress")?.parse().ok()?;
    let port = text("TransportDestinationPort")?.parse().ok()?;
    Some(MediaSession {
        endpoint: SocketAddr::new(address, port),
        tsi: text("MediaTransportSessionIdentifier")?.parse().ok()?,
        representation_id: child(node, "ServiceComponentIdentifier")?
            .attribute("representationIdentifier")?
            .into(),
        repair: repair_parameters(node),
    })
}

// the multicast session of the service asked for, or the first one sent over FLUTE
fn parse_configuration(xml: &str, service_id: Option<&str>) -> Option<GatewayConfiguration> {
    let document = roxmltree::Document::parse(xml).ok()?;
    let root = document.root_element();
    if root.tag_name().name() != "MulticastGatewayConfiguration" {
        return None;
    }
    root.children()
        .filter(|node| node.tag_name().name() == "MulticastSession")
        .filter(|service| {
            service_id.is_none_or(|wanted| service.attribute("serviceIdentifier") == Some(wanted))
        })
        .map(|service| GatewayConfiguration {
            manifest_location: child(service, "PresentationManifestLocator")
                .and_then(|locator| locator.attribute("transportObjectURI"))
                .map(String::from),
            sessions: service
                .children()
                .filter(|node| node.tag_name().name() == "MulticastTransportSession")
                .filter_map(media_session)
                .take(MAX_MEDIA_SESSIONS)
                .collect(),
        })
        .find(|configuration| !configuration.sessions.is_empty())
}

fn content_type(set: &AdaptationSet, representation: &Representation) -> String {
    let from_mime_type = representation
        .mime_type
        .as_deref()
        .and_then(|mime_type| mime_type.split('/').next());
    set.content_type
        .as_deref()
        .or(from_mime_type)
        .unwrap_or_default()
        .into()
}

fn names_file(location: &str, name: &str) -> bool {
    location
        .strip_suffix(name)
        .is_some_and(|directory| directory.is_empty() || directory.ends_with('/'))
}

// ETSI TS 103 769 F.2.2: a chunk's URI ends with its offset, and the last one has an isLast query component
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChunkName<'a> {
    segment: &'a str,
    offset: u32,
    last: bool,
}

fn chunk_name(location: &str) -> Option<ChunkName<'_>> {
    let (name, offset) = location.rsplit_once('#')?;
    let (segment, query) = name.rsplit_once('?').unwrap_or((name, ""));
    Some(ChunkName {
        segment,
        offset: offset.parse().ok()?,
        last: query.split('&').any(|component| component == "isLast"),
    })
}

const MAX_GROWING_SEGMENTS: usize = 16;

#[derive(Debug)]
struct GrowingSegment {
    tsi: u32,
    name: String,
    // the number of its first chunk
    number: u32,
}

#[derive(Debug)]
pub(crate) struct MabrReceiver {
    configuration_endpoint: SocketAddr,
    // `None` takes the first service sent over FLUTE
    service_id: Option<String>,
    receivers: Vec<(SocketAddr, FluteReceiver)>,
    configuration: Option<GatewayConfiguration>,
    // with the Content-Location it was sent under
    manifest: Option<(String, Mpd)>,
    // the flow of the configuration's session at index N has TSI N + 1, as sessions on two endpoints can share one
    flows: Vec<RouteFlow>,
    growing_segments: VecDeque<GrowingSegment>,
    chunks: ObjectAssembly,
}

impl MabrReceiver {
    pub(crate) fn new(configuration_endpoint: SocketAddr, service_id: Option<String>) -> Self {
        Self {
            configuration_endpoint,
            service_id,
            receivers: Vec::new(),
            configuration: None,
            manifest: None,
            flows: Vec::new(),
            growing_segments: VecDeque::new(),
            chunks: ObjectAssembly::default(),
        }
    }

    pub(crate) fn leading_bytes(&self, tsi: u32, toi: u32) -> &[u8] {
        self.chunks.leading_bytes(tsi, toi)
    }

    fn add_chunk(
        &mut self,
        tsi: u32,
        file: &FluteFile,
        chunk: ChunkName,
    ) -> Option<ReceivedObject> {
        let known = self
            .growing_segments
            .iter()
            .find(|segment| segment.tsi == tsi && segment.name == chunk.segment)
            .map(|segment| segment.number);
        let toi = known.unwrap_or_else(|| {
            if self.growing_segments.len() == MAX_GROWING_SEGMENTS {
                self.growing_segments.pop_front();
            }
            self.growing_segments.push_back(GrowingSegment {
                tsi,
                name: chunk.segment.into(),
                number: file.number,
            });
            file.number
        });
        let end = u64::from(chunk.offset) + file.bytes.len() as u64;
        // an empty chunk ends its segment too
        let last = chunk.last || file.bytes.is_empty();
        let assembled = self.chunks.add(&AlcPacket {
            tsi,
            toi,
            transfer_length: last.then_some(end),
            start_offset: chunk.offset,
            payload: &file.bytes,
        })?;
        let complete_bytes = match assembled {
            Assembled::Partly => None,
            Assembled::Whole(bytes) => Some(bytes),
        };
        Some(ReceivedObject {
            tsi,
            toi,
            complete_bytes,
        })
    }

    pub(crate) fn flows(&self) -> &[RouteFlow] {
        &self.flows
    }

    fn sessions(&self) -> &[MediaSession] {
        self.configuration
            .as_ref()
            .map_or(&[], |configuration| &configuration.sessions)
    }

    fn session_of(&self, flow_tsi: u32) -> Option<&MediaSession> {
        let index = usize::try_from(flow_tsi).ok()?.checked_sub(1)?;
        self.sessions().get(index)
    }

    pub(crate) fn endpoint(&self, flow: &RouteFlow) -> Option<SocketAddr> {
        self.session_of(flow.tsi).map(|session| session.endpoint)
    }

    // the session of a flow whose lost bytes a server has, and the receiver of its packets
    fn repairable(
        &self,
        flow_tsi: u32,
    ) -> Option<(&MediaSession, &RepairParameters, &FluteReceiver)> {
        let session = self.session_of(flow_tsi)?;
        let (_, receiver) = self
            .receivers
            .iter()
            .find(|(endpoint, _)| *endpoint == session.endpoint)?;
        Some((session, session.repair.as_ref()?, receiver))
    }

    pub(crate) fn has_unfinished_before(&self, flow_tsi: u32, number: u32) -> bool {
        self.repairable(flow_tsi)
            .is_some_and(|(session, _, receiver)| {
                receiver.has_unfinished_before(session.tsi, number)
            })
    }

    pub(crate) fn unfinished(&self, flow_tsi: u32) -> Vec<(UnfinishedFile, RepairParameters)> {
        let Some((session, parameters, receiver)) = self.repairable(flow_tsi) else {
            return Vec::new();
        };
        receiver
            .unfinished(session.tsi)
            .map(|file| {
                let (uri, offset) = match chunk_name(&file.location) {
                    Some(chunk) => (chunk.segment.into(), chunk.offset as usize),
                    None => (file.location, 0),
                };
                let unfinished = UnfinishedFile {
                    file: FileNumber {
                        tsi: flow_tsi,
                        number: file.number,
                    },
                    uri,
                    offset,
                    length: file.length,
                    missing: file.missing,
                    last_packet: file.last_packet,
                };
                (unfinished, parameters.clone())
            })
            .collect()
    }

    fn receiver_of(&mut self, flow_tsi: u32) -> Option<(SocketAddr, u32, &mut FluteReceiver)> {
        let session = self.session_of(flow_tsi)?;
        let (endpoint, tsi) = (session.endpoint, session.tsi);
        let (_, receiver) = self.receivers.iter_mut().find(|(at, _)| *at == endpoint)?;
        Some((endpoint, tsi, receiver))
    }

    pub(crate) fn patch(
        &mut self,
        file: FileNumber,
        start: usize,
        bytes: &[u8],
    ) -> Option<ReceivedObject> {
        let (endpoint, tsi, receiver) = self.receiver_of(file.tsi)?;
        let patched = receiver.patch(tsi, file.number, start, bytes)?;
        self.take_file(endpoint, patched)
    }

    pub(crate) fn give_up(&mut self, file: FileNumber) {
        if let Some((_, tsi, receiver)) = self.receiver_of(file.tsi) {
            receiver.give_up(tsi, file.number);
        }
    }

    fn update_flows(&mut self) {
        let Some((_, manifest)) = &self.manifest else {
            return;
        };
        let listed = |id: &str| {
            manifest
                .periods
                .iter()
                .flat_map(|period| &period.adaptation_sets)
                .flat_map(|set| set.representations.iter().map(move |listed| (set, listed)))
                .find(|(_, listed)| listed.id == id)
        };
        self.flows = (1u32..)
            .zip(self.sessions())
            .filter_map(|(tsi, session)| {
                let (set, representation) = listed(&session.representation_id)?;
                let (init_name, _) = representation.init()?;
                Some(RouteFlow {
                    tsi,
                    representation_id: representation.id.clone(),
                    content_type: content_type(set, representation),
                    init_name,
                    init_toi: INIT_TOI,
                    file_template: String::new(),
                })
            })
            .collect();
    }

    fn is_manifest(&self, file: &FluteFile) -> bool {
        file.content_type == MPD_CONTENT_TYPE
            && self
                .configuration
                .as_ref()
                .is_none_or(|configuration| configuration.lists_manifest(&file.location))
    }

    fn take_signalling(&mut self, file: &FluteFile) -> Option<()> {
        let xml = core::str::from_utf8(&file.bytes).ok()?;
        if file.location == CONFIGURATION_LOCATION
            || file.content_type == CONFIGURATION_CONTENT_TYPE
        {
            let configuration = parse_configuration(xml, self.service_id.as_deref())?;
            let listens_at = |endpoint: &SocketAddr| {
                *endpoint == self.configuration_endpoint
                    || configuration
                        .sessions
                        .iter()
                        .any(|session| session.endpoint == *endpoint)
            };
            self.receivers.retain(|(endpoint, _)| listens_at(endpoint));
            // an MPD that arrived first can be another service's
            self.manifest = self
                .manifest
                .take()
                .filter(|(location, _)| configuration.lists_manifest(location));
            self.configuration = Some(configuration);
        } else if self.is_manifest(file) {
            self.manifest = Some((file.location.clone(), parse(xml).ok()?));
        } else {
            return None;
        }
        self.update_flows();
        Some(())
    }

    pub(crate) fn receive(
        &mut self,
        endpoint: SocketAddr,
        datagram: &[u8],
    ) -> Option<ReceivedObject> {
        let index = match self.receivers.iter().position(|(at, _)| *at == endpoint) {
            Some(index) => index,
            None => {
                self.receivers.push((endpoint, FluteReceiver::default()));
                self.receivers.len() - 1
            }
        };
        let file = self.receivers[index].1.receive(datagram)?;
        self.take_file(endpoint, file)
    }

    fn take_file(&mut self, endpoint: SocketAddr, file: FluteFile) -> Option<ReceivedObject> {
        if endpoint == self.configuration_endpoint && self.take_signalling(&file).is_some() {
            return None;
        }
        let init_flow = self
            .flows
            .iter()
            .find(|flow| names_file(&file.location, &flow.init_name));
        let (tsi, toi) = match init_flow {
            Some(flow) => (flow.tsi, flow.init_toi),
            None => {
                let session = self
                    .sessions()
                    .iter()
                    .position(|session| (session.endpoint, session.tsi) == (endpoint, file.tsi))?;
                let tsi = session as u32 + 1;
                if let Some(chunk) = chunk_name(&file.location) {
                    return self.add_chunk(tsi, &file, chunk);
                }
                (tsi, file.number)
            }
        };
        Some(ReceivedObject {
            tsi,
            toi,
            complete_bytes: Some(file.bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_names_state_the_segment_the_offset_and_the_end() {
        let chunk = |segment, offset, last| {
            Some(ChunkName {
                segment,
                offset,
                last,
            })
        };
        assert_eq!(chunk_name("a/1.m4s#140"), chunk("a/1.m4s", 140, false));
        assert_eq!(chunk_name("1.m4s?isLast#99"), chunk("1.m4s", 99, true));
        assert_eq!(
            chunk_name("1.m4s?isLast&hasRandomAccessPoint#0"),
            chunk("1.m4s", 0, true)
        );
        assert_eq!(
            chunk_name("1.m4s?hasRandomAccessPoint#0"),
            chunk("1.m4s", 0, false)
        );
        assert_eq!(chunk_name("1.m4s"), None);
    }
}
