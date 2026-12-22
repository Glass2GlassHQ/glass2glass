// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::fmt::Write;
use core::net::SocketAddr;

use alloc::string::String;
use alloc::vec::Vec;

use crate::dvbmabr::{CONFIGURATION_CONTENT_TYPE, CONFIGURATION_LOCATION, FLUTE_PROTOCOL};
use crate::flutewrite::{fdt_packets, next_fdt_instance, FdtEntry, FluteObject, MAX_FILE_LEN};
use crate::route::{RouteFlow, RouteManifest, MPD_CONTENT_TYPE};
use crate::xmlutil::xml_escape;

// GPAC's routeout gives the signalling TSI 1 too
const SIGNALLING_TSI: u16 = 1;
const MEDIA_CONTENT_TYPE: &str = "video/mp4";
const MANIFEST_ID: &str = "manifest";
// GPAC's routeout tells gateways to leave a silent transport session after the same time
const SESSION_IDLE_TIMEOUT_MS: u64 = 60_000;
// the values of the example configuration in ETSI TS 103 769 clause C.1
const RECEPTION_TIMEOUT_MS: u64 = 500;
const FIXED_BACK_OFF_MS: u64 = 10;
const RANDOM_BACK_OFF_MS: u64 = 20;

// a Representation of one Period, as the MPD names it
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ServiceComponent {
    pub(crate) period_id: String,
    pub(crate) adaptation_set_id: u32,
    pub(crate) representation_id: String,
}

fn next_toi(toi: u16) -> u16 {
    // TOI 0 is the FDT
    toi.checked_add(1).unwrap_or(1)
}

#[derive(Debug)]
struct MediaSession {
    representation_id: String,
    tsi: u16,
    bits_per_second: u64,
    toi: u16,
    fdt_instance: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SignallingFile {
    location: String,
    content_type: &'static str,
    bytes: Vec<u8>,
}

// a transport session per flow, and one with the gateway configuration, the MPD and the init segments
#[derive(Debug)]
pub(crate) struct MabrSignalling {
    endpoint: SocketAddr,
    manifest_name: String,
    service_id: String,
    // HTTP directories with the same files
    repair_urls: Vec<String>,
    // each fragment of a segment is a file of its own
    chunked: bool,
    components: Vec<ServiceComponent>,
    sessions: Vec<MediaSession>,
    // each with its TOI, which a file whose bytes change gives up
    published: Vec<(u16, SignallingFile)>,
    last_toi: u16,
    fdt_instance: u32,
}

fn transport(out: &mut String, endpoint: SocketAddr, tsi: u16, bits_per_second: u64) {
    let _ = write!(
        out,
        concat!(
            "   <TransportProtocol protocolIdentifier=\"{protocol}\" protocolVersion=\"1\"/>\n",
            "   <EndpointAddress>\n",
            "    <NetworkDestinationGroupAddress>{address}</NetworkDestinationGroupAddress>\n",
            "    <TransportDestinationPort>{port}</TransportDestinationPort>\n",
            "    <MediaTransportSessionIdentifier>{tsi}</MediaTransportSessionIdentifier>\n",
            "   </EndpointAddress>\n",
            "   <BitRate average=\"{rate}\" maximum=\"{rate}\"/>\n",
        ),
        protocol = FLUTE_PROTOCOL,
        address = endpoint.ip(),
        port = endpoint.port(),
        tsi = tsi,
        rate = bits_per_second,
    );
}

impl MabrSignalling {
    pub(crate) fn new(
        endpoint: SocketAddr,
        manifest_name: String,
        service_id: String,
        repair_urls: Vec<String>,
        chunked: bool,
    ) -> Self {
        Self {
            endpoint,
            manifest_name,
            service_id,
            repair_urls,
            chunked,
            components: Vec::new(),
            sessions: Vec::new(),
            published: Vec::new(),
            last_toi: 0,
            fdt_instance: 0,
        }
    }

    pub(crate) fn set_components(&mut self, components: Vec<ServiceComponent>) {
        self.components = components;
    }

    fn components_of<'a>(
        &'a self,
        session: &'a MediaSession,
    ) -> impl Iterator<Item = &'a ServiceComponent> {
        self.components
            .iter()
            .filter(|component| component.representation_id == session.representation_id)
    }

    fn write_repair_parameters(&self, out: &mut String) {
        if self.repair_urls.is_empty() {
            return;
        }
        let _ = writeln!(
            out,
            "   <UnicastRepairParameters transportObjectReceptionTimeout=\"{RECEPTION_TIMEOUT_MS}\" fixedBackOffPeriod=\"{FIXED_BACK_OFF_MS}\" randomBackOffPeriod=\"{RANDOM_BACK_OFF_MS}\">",
        );
        for url in &self.repair_urls {
            let _ = writeln!(out, "    <BaseURL>{}</BaseURL>", xml_escape(url));
        }
        out.push_str("   </UnicastRepairParameters>\n");
    }

    // ETSI TS 103 769 clause 10.2
    fn configuration(&self, carries_manifest: bool) -> String {
        let mut out = String::from(concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<MulticastGatewayConfiguration xmlns=\"urn:dvb:metadata:MulticastSessionConfiguration:2024\"",
            " xmlns:ext=\"urn:dvb:metadata:Extensibility:2024\" ext:schemaVersion=\"2\"",
            " xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n",
            " <MulticastGatewayConfigurationTransportSession transportSecurity=\"none\">\n",
        ));
        let total = self
            .sessions
            .iter()
            .map(|session| session.bits_per_second)
            .sum();
        let service_id = xml_escape(&self.service_id);
        transport(&mut out, self.endpoint, SIGNALLING_TSI, total);
        out.push_str("   <ObjectCarousel>\n");
        // GPAC's routein looks for the MPD only while it reads a new configuration, and this line changes it
        if carries_manifest {
            let _ = writeln!(
                out,
                "    <PresentationManifests serviceIdRef=\"{service_id}\"/>"
            );
        }
        let _ = write!(
            out,
            concat!(
                "    <InitSegments serviceIdRef=\"{service}\"/>\n",
                "   </ObjectCarousel>\n",
                " </MulticastGatewayConfigurationTransportSession>\n",
                " <MulticastSession serviceIdentifier=\"{service}\">\n",
                "  <PresentationManifestLocator manifestId=\"{manifest}\" contentType=\"{content_type}\"",
                " transportObjectURI=\"{location}\">{location}</PresentationManifestLocator>\n",
            ),
            service = service_id,
            manifest = MANIFEST_ID,
            content_type = MPD_CONTENT_TYPE,
            location = xml_escape(&self.manifest_name),
        );
        for session in &self.sessions {
            // a transport session has at least one component
            if self.components_of(session).next().is_none() {
                continue;
            }
            let _ = writeln!(
                out,
                "  <MulticastTransportSession id=\"{}\" transportSecurity=\"none\" transmissionMode=\"{}\" sessionIdleTimeout=\"{SESSION_IDLE_TIMEOUT_MS}\">",
                session.tsi,
                if self.chunked { "chunked" } else { "resource" },
            );
            transport(
                &mut out,
                self.endpoint,
                session.tsi,
                session.bits_per_second,
            );
            self.write_repair_parameters(&mut out);
            for component in self.components_of(session) {
                let _ = writeln!(
                    out,
                    concat!(
                        "   <ServiceComponentIdentifier xsi:type=\"DASHComponentIdentifierType\" manifestIdRef=\"{manifest}\"",
                        " periodIdentifier=\"{period}\" adaptationSetIdentifier=\"{set}\" representationIdentifier=\"{representation}\"/>",
                    ),
                    manifest = MANIFEST_ID,
                    period = xml_escape(&component.period_id),
                    set = component.adaptation_set_id,
                    representation = xml_escape(&component.representation_id),
                );
            }
            out.push_str("  </MulticastTransportSession>\n");
        }
        out.push_str(" </MulticastSession>\n</MulticastGatewayConfiguration>\n");
        out
    }

    fn publish(&mut self, files: Vec<SignallingFile>) {
        if self.published.iter().map(|(_, file)| file).eq(&files) {
            return;
        }
        let mut published = Vec::with_capacity(files.len());
        for file in files {
            let unchanged = self
                .published
                .iter()
                .find(|(_, known)| *known == file)
                .map(|(toi, _)| *toi);
            let toi = unchanged.unwrap_or_else(|| {
                self.last_toi = next_toi(self.last_toi);
                self.last_toi
            });
            published.push((toi, file));
        }
        self.published = published;
        self.fdt_instance = next_fdt_instance(self.fdt_instance);
    }

    pub(crate) fn packets(
        &mut self,
        inits: &[(&RouteFlow, &[u8])],
        manifest: Option<&RouteManifest>,
    ) -> Vec<Vec<u8>> {
        // the configuration states bitrates, which the first segments give, and Periods, known once every input has started
        let nothing_to_name = self
            .sessions
            .iter()
            .all(|session| self.components_of(session).next().is_none());
        if nothing_to_name {
            return Vec::new();
        }
        let mut files = Vec::from([SignallingFile {
            location: CONFIGURATION_LOCATION.into(),
            content_type: CONFIGURATION_CONTENT_TYPE,
            bytes: self.configuration(manifest.is_some()).into_bytes(),
        }]);
        if let Some(manifest) = manifest {
            files.push(SignallingFile {
                location: manifest.name.clone(),
                content_type: MPD_CONTENT_TYPE,
                bytes: manifest.xml.clone().into_bytes(),
            });
        }
        for (flow, init) in inits {
            // the tracks of a tile set share one
            if files.iter().all(|file| file.location != flow.init_name) {
                files.push(SignallingFile {
                    location: flow.init_name.clone(),
                    content_type: MEDIA_CONTENT_TYPE,
                    bytes: init.to_vec(),
                });
            }
        }
        self.publish(files);
        let entries: Vec<FdtEntry> = self
            .published
            .iter()
            .map(|(toi, file)| FdtEntry {
                toi: *toi,
                location: &file.location,
                content_type: file.content_type,
                length: file.bytes.len(),
            })
            .collect();
        let mut packets = fdt_packets(SIGNALLING_TSI, self.fdt_instance, &entries);
        for (toi, file) in &self.published {
            let object = FluteObject {
                tsi: SIGNALLING_TSI,
                toi: *toi,
            };
            packets.extend(object.packets(&file.bytes));
        }
        packets
    }

    // whether the flow is new to the gateway configuration
    pub(crate) fn describe(&mut self, flow: &RouteFlow, bits_per_second: u64) -> bool {
        let described = self
            .sessions
            .iter()
            .any(|session| session.representation_id == flow.representation_id);
        if described {
            return false;
        }
        self.sessions.push(MediaSession {
            representation_id: flow.representation_id.clone(),
            tsi: SIGNALLING_TSI + flow.tsi as u16,
            bits_per_second,
            toi: 0,
            fdt_instance: 0,
        });
        true
    }

    // the FDT naming a media file, and the object it is sent as, `None` when it has too many symbols to number
    pub(crate) fn media_file(
        &mut self,
        flow: &RouteFlow,
        name: &str,
        length: usize,
    ) -> Option<(Vec<Vec<u8>>, FluteObject)> {
        if length > MAX_FILE_LEN {
            return None;
        }
        let session = self
            .sessions
            .iter_mut()
            .find(|session| session.representation_id == flow.representation_id)?;
        session.toi = next_toi(session.toi);
        session.fdt_instance = next_fdt_instance(session.fdt_instance);
        let entry = FdtEntry {
            toi: session.toi,
            location: name,
            content_type: MEDIA_CONTENT_TYPE,
            length,
        };
        let packets = fdt_packets(session.tsi, session.fdt_instance, &[entry]);
        let object = FluteObject {
            tsi: session.tsi,
            toi: session.toi,
        };
        Some((packets, object))
    }
}
