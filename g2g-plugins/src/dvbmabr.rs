// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::SocketAddr;

use alloc::string::String;
use alloc::vec::Vec;

use crate::flute::{FluteFile, FluteReceiver};
use crate::mpd::{parse, AdaptationSet, Mpd, Representation};
use crate::route::{child, ReceivedObject, RouteFlow, INIT_TOI, MPD_CONTENT_TYPE};

// ETSI TS 103 769 8.3.5: how the FDT names the gateway configuration
const CONFIGURATION_LOCATION: &str =
    "urn:dvb:metadata:cs:MulticastTransportObjectTypeCS:2021:gateway-configuration";
const CONFIGURATION_CONTENT_TYPE: &str = "application/xml+dvb-mabr-session-configuration";
const FLUTE_PROTOCOL: &str = "urn:dvb:metadata:cs:MulticastTransportProtocolCS:2019:FLUTE";
const MAX_MEDIA_SESSIONS: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
struct MediaSession {
    endpoint: SocketAddr,
    tsi: u32,
    representation_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GatewayConfiguration {
    // the Content-Location the FDT gives the MPD
    manifest_location: Option<String>,
    sessions: Vec<MediaSession>,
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
    })
}

// the first multicast session sent over FLUTE
fn parse_configuration(xml: &str) -> Option<GatewayConfiguration> {
    let document = roxmltree::Document::parse(xml).ok()?;
    let root = document.root_element();
    if root.tag_name().name() != "MulticastGatewayConfiguration" {
        return None;
    }
    root.children()
        .filter(|node| node.tag_name().name() == "MulticastSession")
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

#[derive(Debug)]
pub(crate) struct MabrReceiver {
    configuration_endpoint: SocketAddr,
    receivers: Vec<(SocketAddr, FluteReceiver)>,
    configuration: Option<GatewayConfiguration>,
    manifest: Option<Mpd>,
    // the flow of the configuration's session at index N has TSI N + 1, as sessions on two endpoints can share one
    flows: Vec<RouteFlow>,
}

impl MabrReceiver {
    pub(crate) fn new(configuration_endpoint: SocketAddr) -> Self {
        Self {
            configuration_endpoint,
            receivers: Vec::new(),
            configuration: None,
            manifest: None,
            flows: Vec::new(),
        }
    }

    pub(crate) fn flows(&self) -> &[RouteFlow] {
        &self.flows
    }

    fn sessions(&self) -> &[MediaSession] {
        self.configuration
            .as_ref()
            .map_or(&[], |configuration| &configuration.sessions)
    }

    pub(crate) fn endpoint(&self, flow: &RouteFlow) -> Option<SocketAddr> {
        let index = usize::try_from(flow.tsi).ok()?.checked_sub(1)?;
        self.sessions().get(index).map(|session| session.endpoint)
    }

    fn update_flows(&mut self) {
        let Some(manifest) = &self.manifest else {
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
                .and_then(|configuration| configuration.manifest_location.as_ref())
                .is_none_or(|location| *location == file.location)
    }

    fn take_signalling(&mut self, file: &FluteFile) -> Option<()> {
        let xml = core::str::from_utf8(&file.bytes).ok()?;
        if file.location == CONFIGURATION_LOCATION
            || file.content_type == CONFIGURATION_CONTENT_TYPE
        {
            let configuration = parse_configuration(xml)?;
            let listens_at = |endpoint: &SocketAddr| {
                *endpoint == self.configuration_endpoint
                    || configuration
                        .sessions
                        .iter()
                        .any(|session| session.endpoint == *endpoint)
            };
            self.receivers.retain(|(endpoint, _)| listens_at(endpoint));
            self.configuration = Some(configuration);
        } else if self.is_manifest(file) {
            self.manifest = Some(parse(xml).ok()?);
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
                (session as u32 + 1, file.number)
            }
        };
        Some(ReceivedObject {
            tsi,
            toi,
            complete_bytes: Some(file.bytes),
        })
    }
}
