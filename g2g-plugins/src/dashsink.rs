// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use std::fs;
use std::io::Write;
use std::path::Path;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_error, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec,
};

use crate::cenc::{parse_pssh, parse_sinf, PLAYREADY_SYSTEM_ID, WIDEVINE_SYSTEM_ID};
use crate::filesink::path_io_err;
use crate::fmp4segment::{segment_bits_per_second, Fmp4Segment, Fmp4Segmenter, TrackTimescale};
use crate::mp4box::{
    boxes, find_box, find_path, full_box, mp4_box, protected_entry_sinf, sample_entries,
    sample_entry_info, SampleEntryInfo,
};
use crate::mpd::{
    write_mpd, AdaptationSet, ByteRange, ContentProtection, Mpd, Period, Representation,
    SegmentBase, SegmentSource, SegmentTemplate, TimelineEntry, TimelineRepeat, UtcTiming,
    MP4_PROTECTION_SCHEME,
};
use crate::textencoding::{base64_encode, uuid_text};

const INIT_TEMPLATE: &str = "$RepresentationID$_init.mp4";
const MEDIA_TEMPLATE: &str = "$RepresentationID$_$Number%05d$.m4s";
const FIRST_SEGMENT_NUMBER: u64 = 1;
const MPD_CONTENT_TYPE: &str = "application/dash+xml";
#[cfg(feature = "http-server")]
const HTTP_DEFAULT_ADDRESS: &str = "localhost";
// the port GPAC's routeout sends a ROUTE session to when its URL names none
#[cfg(feature = "route")]
const ROUTE_DEFAULT_PORT: u16 = 6000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DashProfile {
    // ISO/IEC 23009-1 isoff-live: a file per segment, addressed by SegmentTemplate
    Live,
    // isoff-on-demand: one file per Representation, its segments indexed by a sidx
    OnDemand,
}

#[derive(Debug)]
struct RepresentationTrack {
    id: String,
    entry: SampleEntryInfo,
    track_id: u32,
    timescale: u32,
    lang: Option<String>,
    content_protections: Vec<ContentProtection>,
}

// Microsoft's PlayReady DASH content protection spec: the descriptor value names the PlayReady version
const PLAYREADY_DESCRIPTOR_VALUE: &str = "MSPR 2.0";

impl RepresentationTrack {
    fn mime_type(&self) -> &'static str {
        match self.entry {
            SampleEntryInfo::Video { .. } => "video/mp4",
            SampleEntryInfo::Audio { .. } => "audio/mp4",
            SampleEntryInfo::Text { .. } => "application/mp4",
        }
    }

    fn codecs(&self) -> &str {
        match &self.entry {
            SampleEntryInfo::Video { codecs, .. }
            | SampleEntryInfo::Audio { codecs, .. }
            | SampleEntryInfo::Text { codecs } => codecs,
        }
    }

    // a player switches only between Representations of one codec, language and key
    fn switchable_with(&self, other: &RepresentationTrack) -> bool {
        content_type(&self.entry) == content_type(&other.entry)
            && self.codecs().split('.').next() == other.codecs().split('.').next()
            && self.lang == other.lang
            && self.content_protections == other.content_protections
    }

    fn segment_name(&self, number: u64) -> String {
        alloc::format!("{}_{number:05}.m4s", self.id)
    }

    fn on_demand_name(&self) -> String {
        alloc::format!("{}.mp4", self.id)
    }

    fn staged_segments_name(&self) -> String {
        alloc::format!("{}.mp4.part", self.id)
    }
}

#[derive(Debug, Clone, Copy)]
struct ListedSegment {
    number: u64,
    start_ticks: u64,
    duration_ticks: u64,
    size_bytes: u64,
}

#[derive(Debug, Default)]
struct RepresentationState {
    segmenter: Fmp4Segmenter,
    // set once the pad's init segment has passed the CMAF check and been written
    track: Option<RepresentationTrack>,
    // the segments still on disk, oldest first
    listed: VecDeque<ListedSegment>,
    next_number: u64,
    peak_bits_per_second: u64,
    ended: bool,
}

#[derive(Debug)]
pub struct DashSink {
    mpd_root_path: String,
    mpd_filename: String,
    // empty writes no BaseURL
    mpd_baseurl: String,
    target_duration_secs: u64,
    min_buffer_time_ms: u64,
    dynamic: bool,
    minimum_update_period_ms: u64,
    suggested_presentation_delay_ms: u64,
    // empty writes no UTCTiming
    utc_timing_url: String,
    widevine_license_url: String,
    playready_license_url: String,
    max_files: u64,
    profile: DashProfile,
    // wall clock at the first frame, presentation time zero of a dynamic MPD
    availability_start_unix: Option<f64>,
    representations: Vec<RepresentationState>,
    log_name: LogName,
    #[cfg(feature = "http-server")]
    http_address: String,
    // `None` serves nothing, `Some(0)` lets the OS pick the port
    #[cfg(feature = "http-server")]
    http_port: Option<u16>,
    #[cfg(feature = "http-server")]
    file_server: Option<crate::httpserver::FileServer>,
    // empty sends no ROUTE session
    #[cfg(feature = "route")]
    route_address: String,
    #[cfg(feature = "route")]
    route_port: u16,
    #[cfg(feature = "route")]
    route_sender: Option<crate::route::RouteSender>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SidxReference {
    size: u32,
    duration: u32,
}

// sidx referenced_size has 31 bits
const SIDX_MAX_REFERENCED_SIZE: u32 = 0x7FFF_FFFF;
// starts_with_SAP set and SAP_type 1, a closed GOP start
const SIDX_STARTS_WITH_SAP_TYPE_1: u32 = 0x9000_0000;

// ISO/IEC 14496-12 8.16.3 sidx v1 with first_offset 0: one media reference per segment, the segments following the box back to back
fn sidx_box(
    reference_id: u32,
    timescale: u32,
    earliest_presentation_time: u64,
    references: &[SidxReference],
) -> Result<Vec<u8>, G2gError> {
    let count = u16::try_from(references.len()).map_err(|_| G2gError::CapsMismatch)?;
    let mut payload = Vec::new();
    payload.extend_from_slice(&reference_id.to_be_bytes());
    payload.extend_from_slice(&timescale.to_be_bytes());
    payload.extend_from_slice(&earliest_presentation_time.to_be_bytes());
    payload.extend_from_slice(&0u64.to_be_bytes()); // first_offset
    payload.extend_from_slice(&0u16.to_be_bytes()); // reserved
    payload.extend_from_slice(&count.to_be_bytes());
    for reference in references {
        if reference.size > SIDX_MAX_REFERENCED_SIZE {
            return Err(G2gError::CapsMismatch);
        }
        payload.extend_from_slice(&reference.size.to_be_bytes());
        payload.extend_from_slice(&reference.duration.to_be_bytes());
        payload.extend_from_slice(&SIDX_STARTS_WITH_SAP_TYPE_1.to_be_bytes());
    }
    Ok(full_box(b"sidx", 1, 0, &payload))
}

impl DashSink {
    pub fn new(inputs: usize) -> Self {
        Self {
            mpd_root_path: String::from("."),
            mpd_filename: String::from("dash.mpd"),
            mpd_baseurl: String::new(),
            target_duration_secs: 15,
            min_buffer_time_ms: 2000,
            dynamic: false,
            minimum_update_period_ms: 0,
            suggested_presentation_delay_ms: 0,
            utc_timing_url: String::new(),
            widevine_license_url: String::new(),
            playready_license_url: String::new(),
            max_files: 0,
            profile: DashProfile::Live,
            availability_start_unix: None,
            representations: (0..inputs)
                .map(|_| RepresentationState {
                    next_number: FIRST_SEGMENT_NUMBER,
                    ..RepresentationState::default()
                })
                .collect(),
            log_name: LogName::default(),
            #[cfg(feature = "http-server")]
            http_address: String::from(HTTP_DEFAULT_ADDRESS),
            #[cfg(feature = "http-server")]
            http_port: None,
            #[cfg(feature = "http-server")]
            file_server: None,
            #[cfg(feature = "route")]
            route_address: String::new(),
            #[cfg(feature = "route")]
            route_port: ROUTE_DEFAULT_PORT,
            #[cfg(feature = "route")]
            route_sender: None,
        }
    }

    #[cfg(feature = "http-server")]
    pub fn http_port(&self) -> Option<u16> {
        self.file_server.as_ref().map(|server| server.port())
    }

    #[cfg(feature = "http-server")]
    fn publish(&self, name: &str, content_type: &'static str) {
        if let Some(server) = &self.file_server {
            server
                .publisher()
                .publish(name, &self.path(name), content_type);
        }
    }

    #[cfg(not(feature = "http-server"))]
    fn publish(&self, _name: &str, _content_type: &'static str) {}

    #[cfg(feature = "http-server")]
    fn withdraw(&self, name: &str) {
        if let Some(server) = &self.file_server {
            server.publisher().withdraw(name);
        }
    }

    #[cfg(not(feature = "http-server"))]
    fn withdraw(&self, _name: &str) {}

    #[cfg(feature = "route")]
    fn route_sender(&self) -> Result<crate::route::RouteSender, G2gError> {
        if self.profile == DashProfile::OnDemand {
            g2g_error!(
                self,
                "profile=on-demand writes its files at EOS, so it cannot send them over ROUTE"
            );
            return Err(G2gError::CapsMismatch);
        }
        let address: core::net::IpAddr = self.route_address.parse().map_err(|_| {
            g2g_error!(
                self,
                "route-address {:?} is not an IP address",
                self.route_address
            );
            G2gError::CapsMismatch
        })?;
        let session = core::net::SocketAddr::new(address, self.route_port);
        crate::route::RouteSender::bind(session, self.representations.len())
    }

    fn path(&self, name: &str) -> String {
        Path::new(&self.mpd_root_path)
            .join(name)
            .to_string_lossy()
            .into_owned()
    }

    fn write_file(
        &self,
        name: &str,
        bytes: &[u8],
        content_type: &'static str,
    ) -> Result<(), G2gError> {
        let path = self.path(name);
        fs::write(&path, bytes)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "write", &path, e))?;
        self.publish(name, content_type);
        Ok(())
    }

    // ISO/IEC 23001-7 11.2: the scheme and key id from the sinf, plus one descriptor per pssh carrying the box, never the key
    fn content_protections(
        &self,
        moov: &[u8],
        entries: &[u8],
    ) -> Result<Vec<ContentProtection>, &'static str> {
        let Some(sinf) = protected_entry_sinf(entries) else {
            return Ok(Vec::new());
        };
        let defaults = parse_sinf(sinf).map_err(|_| "the track's sinf is malformed")?;
        // DASH-IF IOP part 6 9.3: under in-band key rotation the MPD names no key and carries no pssh
        let rotating = defaults.rotates_keys();
        let mut protections = Vec::from([ContentProtection {
            scheme_id_uri: String::from(MP4_PROTECTION_SCHEME),
            value: Some(String::from(defaults.scheme.scheme_type())),
            default_kid: (!rotating).then(|| uuid_text(&defaults.kid)),
            pssh: None,
            playready_object: None,
            license_url: None,
        }]);
        let mut systems = Vec::new();
        for (_, payload) in boxes(moov).filter(|(kind, _)| *kind == b"pssh") {
            let bytes = mp4_box(b"pssh", payload);
            let pssh = parse_pssh(&bytes).ok_or("a pssh box in the moov is malformed")?;
            let (value, playready_object, license_url) = match pssh.system_id {
                WIDEVINE_SYSTEM_ID => (None, None, self.widevine_license_url.as_str()),
                PLAYREADY_SYSTEM_ID => (
                    Some(String::from(PLAYREADY_DESCRIPTOR_VALUE)),
                    Some(base64_encode(&pssh.data)),
                    self.playready_license_url.as_str(),
                ),
                _ => (None, None, ""),
            };
            protections.push(ContentProtection {
                scheme_id_uri: alloc::format!("urn:uuid:{}", uuid_text(&pssh.system_id)),
                value,
                default_kid: None,
                pssh: (!rotating).then(|| base64_encode(&bytes)),
                playready_object: playready_object.filter(|_| !rotating),
                license_url: (!license_url.is_empty()).then(|| String::from(license_url)),
            });
            systems.push(pssh.system_id);
        }
        if !self.widevine_license_url.is_empty() && !systems.contains(&WIDEVINE_SYSTEM_ID) {
            return Err("widevine-license-url is set but the track has no Widevine pssh");
        }
        if !self.playready_license_url.is_empty() && !systems.contains(&PLAYREADY_SYSTEM_ID) {
            return Err("playready-license-url is set but the track has no PlayReady pssh");
        }
        Ok(protections)
    }

    // CMAF track files only: mp4mux without cmaf=true can mux several tracks into one
    // file and start fragments on non-sync samples, which DASH players cannot switch on
    fn check_cmaf_init(
        &self,
        input: usize,
        init: &[u8],
        track_timescale: TrackTimescale,
    ) -> Result<RepresentationTrack, G2gError> {
        let ftyp = find_box(init, b"ftyp").ok_or(G2gError::CapsMismatch)?;
        // ftyp: major brand, minor version, then the compatible brands
        let is_cmaf = ftyp
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .any(|(index, brand)| index != 1 && brand == b"cmfc");
        let moov = find_box(init, b"moov").ok_or(G2gError::CapsMismatch)?;
        let track_count = boxes(moov).filter(|(kind, _)| *kind == b"trak").count();
        if !is_cmaf || track_count != 1 {
            g2g_error!(
                self,
                "input {input} is not a CMAF track file: set cmaf=true on the mp4mux feeding it"
            );
            return Err(G2gError::CapsMismatch);
        }
        let trak = find_box(moov, b"trak").ok_or(G2gError::CapsMismatch)?;
        let mdhd = find_path(trak, &[b"mdia", b"mdhd"]).ok_or(G2gError::CapsMismatch)?;
        let entries = sample_entries(trak).ok_or(G2gError::CapsMismatch)?;
        let entry = sample_entry_info(entries).inspect_err(|_| {
            g2g_error!(
                self,
                "input {input}: the track's codec has no DASH codecs string"
            );
        })?;
        let protections = self.content_protections(moov, entries).map_err(|reason| {
            g2g_error!(self, "input {input}: {reason}");
            G2gError::CapsMismatch
        })?;
        Ok(RepresentationTrack {
            id: alloc::format!("{}_{input}", content_type(&entry)),
            entry,
            track_id: track_timescale.track_id,
            timescale: track_timescale.timescale,
            lang: crate::fmp4::read_mdhd(mdhd)?.language,
            content_protections: protections,
        })
    }

    fn start_representation(&mut self, input: usize) -> Result<(), G2gError> {
        let state = &self.representations[input];
        let Some(&track_timescale) = state.segmenter.timescales().first() else {
            return Ok(());
        };
        let init = state.segmenter.init().to_vec();
        let track = self.check_cmaf_init(input, &init, track_timescale)?;
        match self.profile {
            DashProfile::Live => {
                let init_name = alloc::format!("{}_init.mp4", track.id);
                self.write_file(&init_name, &init, track.mime_type())?;
                #[cfg(feature = "route")]
                if let Some(sender) = &mut self.route_sender {
                    let flow = crate::route::RouteFlow {
                        // TSI 0 carries the signalling
                        tsi: u32::try_from(input + 1).map_err(|_| G2gError::CapsMismatch)?,
                        representation_id: track.id.clone(),
                        content_type: content_type(&track.entry).into(),
                        init_name,
                        init_toi: crate::route::INIT_TOI,
                        file_template: MEDIA_TEMPLATE
                            .replace("$RepresentationID$", &track.id)
                            .replace("$Number", "$TOI"),
                    };
                    sender.start_flow(input, flow, &init)?;
                }
            }
            DashProfile::OnDemand => {
                let staged = self.path(&track.staged_segments_name());
                fs::write(&staged, [])
                    .map_err(|e| path_io_err(short_type_name::<Self>(), "create", &staged, e))?;
            }
        }
        self.representations[input].track = Some(track);
        Ok(())
    }

    fn close_segment(&mut self, input: usize, segment: Fmp4Segment) -> Result<(), G2gError> {
        let state = &self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let start = segment.start_ticks.ok_or_else(|| {
            g2g_error!(self, "input {input}: a fragment carries no tfdt");
            G2gError::CapsMismatch
        })?;
        match self.profile {
            DashProfile::Live => {
                self.write_file(
                    &track.segment_name(state.next_number),
                    &segment.bytes,
                    track.mime_type(),
                )?;
                #[cfg(feature = "route")]
                if let Some(sender) = &mut self.route_sender {
                    sender.send_segment(input, state.next_number, &segment.bytes)?;
                }
            }
            DashProfile::OnDemand => {
                let staged = self.path(&track.staged_segments_name());
                let io_err = |op, e| path_io_err(short_type_name::<Self>(), op, &staged, e);
                fs::OpenOptions::new()
                    .append(true)
                    .open(&staged)
                    .map_err(|e| io_err("open", e))?
                    .write_all(&segment.bytes)
                    .map_err(|e| io_err("append", e))?;
            }
        }

        let state = &mut self.representations[input];
        state.listed.push_back(ListedSegment {
            number: state.next_number,
            start_ticks: start,
            duration_ticks: segment.duration_ticks,
            size_bytes: segment.bytes.len() as u64,
        });
        state.next_number += 1;
        if let Some(bits_per_second) =
            segment_bits_per_second(segment.bytes.len(), segment.duration_ns)
        {
            state.peak_bits_per_second = state.peak_bits_per_second.max(bits_per_second);
        }
        self.prune(input)?;
        let every_track_started = self.representations.iter().all(|s| s.track.is_some());
        if self.dynamic && every_track_started {
            self.write_manifest()?;
        }
        Ok(())
    }

    fn prune(&mut self, input: usize) -> Result<(), G2gError> {
        if self.max_files == 0 {
            return Ok(());
        }
        let state = &mut self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let excess = (state.listed.len() as u64).saturating_sub(self.max_files) as usize;
        let pruned: Vec<String> = state
            .listed
            .drain(..excess)
            .map(|segment| track.segment_name(segment.number))
            .collect();
        for name in pruned {
            self.withdraw(&name);
            let path = self.path(&name);
            fs::remove_file(&path)
                .map_err(|e| path_io_err(short_type_name::<Self>(), "remove", &path, e))?;
        }
        Ok(())
    }

    // pad order decides set order, and each input joins the first set it can switch within
    fn adaptation_set_inputs(&self) -> Result<Vec<Vec<usize>>, G2gError> {
        let mut sets: Vec<Vec<usize>> = Vec::new();
        for (input, state) in self.representations.iter().enumerate() {
            let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
            let joined = sets.iter_mut().find(|set| {
                let first = self.representations[set[0]].track.as_ref();
                first.is_some_and(|first| first.switchable_with(track))
            });
            match joined {
                Some(set) => set.push(input),
                None => sets.push(Vec::from([input])),
            }
        }
        Ok(sets)
    }

    // a player switching Representations mid-stream skips or repeats media unless segment N starts at the same instant in each
    fn check_segment_alignment(&self, inputs: &[usize]) -> Result<(), G2gError> {
        let Some((&first, others)) = inputs.split_first() else {
            return Ok(());
        };
        let reference = &self.representations[first];
        let reference_timescale = reference
            .track
            .as_ref()
            .ok_or(G2gError::NotConfigured)?
            .timescale;
        for &input in others {
            let state = &self.representations[input];
            let timescale = state
                .track
                .as_ref()
                .ok_or(G2gError::NotConfigured)?
                .timescale;
            let misaligned = state.listed.iter().find(|segment| {
                reference
                    .listed
                    .iter()
                    .find(|other| other.number == segment.number)
                    .is_some_and(|other| {
                        !same_instant(
                            (other.start_ticks, reference_timescale),
                            (segment.start_ticks, timescale),
                        )
                    })
            });
            let both_ended = reference.ended && state.ended;
            if let Some(segment) = misaligned {
                g2g_error!(
                    self,
                    "inputs {first} and {input}: segment {} starts at different times, so their encoders need keyframes at the same positions",
                    segment.number
                );
                return Err(G2gError::CapsMismatch);
            }
            if both_ended && reference.next_number != state.next_number {
                g2g_error!(
                    self,
                    "inputs {first} and {input} were cut into different numbers of segments, so their encoders need keyframes at the same positions"
                );
                return Err(G2gError::CapsMismatch);
            }
        }
        Ok(())
    }

    fn sidx(&self, input: usize) -> Result<Vec<u8>, G2gError> {
        let state = &self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let references = state
            .listed
            .iter()
            .map(|segment| {
                Ok(SidxReference {
                    size: u32::try_from(segment.size_bytes).map_err(|_| G2gError::CapsMismatch)?,
                    duration: u32::try_from(segment.duration_ticks)
                        .map_err(|_| G2gError::CapsMismatch)?,
                })
            })
            .collect::<Result<Vec<_>, G2gError>>()?;
        let earliest = state
            .listed
            .front()
            .map_or(0, |segment| segment.start_ticks);
        sidx_box(track.track_id, track.timescale, earliest, &references).inspect_err(|_| {
            g2g_error!(
                self,
                "input {input}: a segment is too large or too long for the sidx"
            );
        })
    }

    // the init segment, the sidx, then the staged segments in order
    fn write_on_demand_file(&self, input: usize) -> Result<(), G2gError> {
        let state = &self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let (name, staged) = (
            track.on_demand_name(),
            self.path(&track.staged_segments_name()),
        );
        let path = self.path(&name);
        let io_err = |op, path: &str, e| path_io_err(short_type_name::<Self>(), op, path, e);
        let sidx = self.sidx(input)?;
        let mut file = fs::File::create(&path).map_err(|e| io_err("create", &path, e))?;
        file.write_all(state.segmenter.init())
            .and_then(|()| file.write_all(&sidx))
            .map_err(|e| io_err("write", &path, e))?;
        let mut segments = fs::File::open(&staged).map_err(|e| io_err("open", &staged, e))?;
        std::io::copy(&mut segments, &mut file).map_err(|e| io_err("copy", &path, e))?;
        fs::remove_file(&staged).map_err(|e| io_err("remove", &staged, e))?;
        self.publish(&name, track.mime_type());
        Ok(())
    }

    fn segment_base(&self, input: usize) -> Result<SegmentBase, G2gError> {
        let state = &self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let init_length = state.segmenter.init().len() as u64;
        Ok(SegmentBase {
            index_range: ByteRange {
                offset: init_length,
                length: self.sidx(input)?.len() as u64,
            },
            timescale: track.timescale,
            init_range: Some(ByteRange {
                offset: 0,
                length: init_length,
            }),
            init_present: true,
        })
    }

    fn segment_template(&self, input: usize) -> Result<SegmentTemplate, G2gError> {
        let state = &self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let mut timeline = Vec::new();
        for segment in &state.listed {
            append_to_timeline(&mut timeline, segment.start_ticks, segment.duration_ticks);
        }
        Ok(SegmentTemplate {
            initialization: Some(String::from(INIT_TEMPLATE)),
            media: String::from(MEDIA_TEMPLATE),
            start_number: state.listed.front().map_or(state.next_number, |s| s.number),
            duration: 0,
            timescale: track.timescale,
            presentation_time_offset: 0,
            availability_time_offset: None,
            timeline,
        })
    }

    fn representation(&self, input: usize) -> Result<Representation, G2gError> {
        let state = &self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let (source, base_url) = match self.profile {
            DashProfile::Live => (SegmentSource::Template(self.segment_template(input)?), None),
            DashProfile::OnDemand => (
                SegmentSource::Base(self.segment_base(input)?),
                Some(track.on_demand_name()),
            ),
        };
        let (width, height, supplemental_codec) = match &track.entry {
            SampleEntryInfo::Video {
                width,
                height,
                supplemental_codec,
                ..
            } => (
                Some(u32::from(*width)),
                Some(u32::from(*height)),
                supplemental_codec.as_ref(),
            ),
            SampleEntryInfo::Audio { .. } | SampleEntryInfo::Text { .. } => (None, None, None),
        };
        Ok(Representation {
            id: track.id.clone(),
            bandwidth: state.peak_bits_per_second,
            width,
            height,
            codecs: Some(String::from(track.codecs())),
            supplemental_codecs: supplemental_codec.map(|supplemental| supplemental.codec.clone()),
            supplemental_profiles: supplemental_codec
                .map(|supplemental| String::from(supplemental.brand)),
            mime_type: Some(String::from(track.mime_type())),
            source,
            base_url,
        })
    }

    fn manifest(&self) -> Result<Mpd, G2gError> {
        // a live MPD turns static once every input has ended
        let dynamic = self.dynamic && !self.representations.iter().all(|state| state.ended);
        let mut end_secs = 0.0f64;
        let mut shortest_listed_secs = f64::INFINITY;
        for state in &self.representations {
            let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
            let timescale = f64::from(track.timescale);
            if let Some(last) = state.listed.back() {
                let end_ticks = last.start_ticks.saturating_add(last.duration_ticks);
                end_secs = end_secs.max(end_ticks as f64 / timescale);
            }
            let listed_ticks: u64 = state.listed.iter().map(|s| s.duration_ticks).sum();
            shortest_listed_secs = shortest_listed_secs.min(listed_ticks as f64 / timescale);
        }
        let mut adaptation_sets = Vec::new();
        for inputs in self.adaptation_set_inputs()? {
            self.check_segment_alignment(&inputs)?;
            let first = self.representations[inputs[0]]
                .track
                .as_ref()
                .ok_or(G2gError::NotConfigured)?;
            adaptation_sets.push(AdaptationSet {
                content_type: Some(String::from(content_type(&first.entry))),
                lang: first.lang.clone(),
                segment_alignment: inputs.len() > 1,
                content_protections: first.content_protections.clone(),
                representations: inputs
                    .iter()
                    .map(|&input| self.representation(input))
                    .collect::<Result<_, _>>()?,
            });
        }
        let milliseconds = |ms: u64| (ms > 0).then_some(ms as f64 / 1000.0);
        Ok(Mpd {
            base_url: (!self.mpd_baseurl.is_empty()).then(|| self.mpd_baseurl.clone()),
            duration_secs: if dynamic { 0.0 } else { end_secs },
            dynamic,
            minimum_update_period_secs: milliseconds(self.minimum_update_period_ms)
                .filter(|_| dynamic),
            min_buffer_time_secs: Some(self.min_buffer_time_ms as f64 / 1000.0),
            availability_start_unix: self.availability_start_unix.filter(|_| dynamic),
            publish_time_unix: dynamic.then(unix_now),
            time_shift_buffer_depth_secs: (dynamic && self.max_files > 0)
                .then_some(shortest_listed_secs),
            suggested_presentation_delay_secs: milliseconds(self.suggested_presentation_delay_ms)
                .filter(|_| dynamic),
            max_segment_duration_secs: None,
            periods: Vec::from([Period {
                id: Some(String::from("0")),
                start_secs: 0.0,
                duration_secs: None,
                base_url: None,
                adaptation_sets,
            }]),
            utc_timings: if dynamic && !self.utc_timing_url.is_empty() {
                Vec::from([UtcTiming {
                    scheme_id_uri: String::from(UTC_TIMING_HTTP_XSDATE),
                    value: self.utc_timing_url.clone(),
                }])
            } else {
                Vec::new()
            },
        })
    }

    fn write_manifest(&mut self) -> Result<(), G2gError> {
        let xml = write_mpd(&self.manifest()?).map_err(|_| G2gError::CapsMismatch)?;
        // a client polling the MPD never sees it half written, rename replaces it whole
        let path = self.path(&self.mpd_filename);
        let staging = alloc::format!("{path}.tmp");
        fs::write(&staging, &xml)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "write", &staging, e))?;
        fs::rename(&staging, &path)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "rename", &path, e))?;
        self.publish(&self.mpd_filename, MPD_CONTENT_TYPE);
        #[cfg(feature = "route")]
        if let Some(sender) = &mut self.route_sender {
            sender.send_manifest(&self.mpd_filename, &xml)?;
        }
        Ok(())
    }

    fn push(&mut self, input: usize, bytes: &[u8]) -> Result<(), G2gError> {
        if self.availability_start_unix.is_none() {
            self.availability_start_unix = Some(unix_now());
        }
        let target_ns = self.target_duration_secs.saturating_mul(1_000_000_000);
        let closed = self.representations[input]
            .segmenter
            .push(bytes, target_ns)?;
        if self.representations[input].track.is_none() {
            self.start_representation(input)?;
        }
        for segment in closed {
            self.close_segment(input, segment)?;
        }
        Ok(())
    }

    fn end(&mut self, input: usize) -> Result<(), G2gError> {
        if let Some(segment) = self.representations[input].segmenter.finish() {
            self.close_segment(input, segment)?;
        }
        self.representations[input].ended = true;
        if !self.representations.iter().all(|state| state.ended) {
            return Ok(());
        }
        if self.profile == DashProfile::OnDemand {
            for input in 0..self.representations.len() {
                self.write_on_demand_file(input)?;
            }
        }
        self.write_manifest()
    }
}

// ISO/IEC 23009-1 UTCTiming scheme: an HTTP GET returning an xs:dateTime
const UTC_TIMING_HTTP_XSDATE: &str = "urn:mpeg:dash:utc:http-xsdate:2014";

// ISO/IEC 23009-1 AdaptationSet@contentType
fn content_type(entry: &SampleEntryInfo) -> &'static str {
    match entry {
        SampleEntryInfo::Video { .. } => "video",
        SampleEntryInfo::Audio { .. } => "audio",
        SampleEntryInfo::Text { .. } => "text",
    }
}

// equal to within one tick of the coarser timescale
fn same_instant(a: (u64, u32), b: (u64, u32)) -> bool {
    let (a_ticks, a_timescale) = a;
    let (b_ticks, b_timescale) = b;
    let a_scaled = u128::from(a_ticks) * u128::from(b_timescale);
    let b_scaled = u128::from(b_ticks) * u128::from(a_timescale);
    a_scaled.abs_diff(b_scaled) <= u128::from(a_timescale.max(b_timescale))
}

fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock reads after 1970")
        .as_secs_f64()
}

// equal back-to-back durations fold into the previous entry's repeat count
fn append_to_timeline(timeline: &mut Vec<TimelineEntry>, start: u64, duration: u64) {
    if let Some(last) = timeline.last_mut() {
        if let (Some(t), TimelineRepeat::Times(repeats)) = (last.t, last.r) {
            let next_start = t.saturating_add(last.d.saturating_mul(repeats + 1));
            if last.d == duration && next_start == start {
                last.r = TimelineRepeat::Times(repeats + 1);
                return;
            }
        }
    }
    timeline.push(TimelineEntry {
        t: Some(start),
        d: duration,
        r: TimelineRepeat::Times(0),
    });
}

fn accepted_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::IsoBmff,
    }
}

impl MultiInputElement for DashSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.representations.len()
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if *upstream_caps != accepted_caps() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(accepted_caps()))
    }

    fn configure_pipeline(
        &mut self,
        _input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        if *absolute_caps != accepted_caps() {
            return Err(G2gError::CapsMismatch);
        }
        let on_demand = self.profile == DashProfile::OnDemand;
        if on_demand && (self.dynamic || self.max_files > 0) {
            g2g_error!(
                self,
                "profile=on-demand writes one file per Representation at EOS, so it takes neither dynamic nor max-files"
            );
            return Err(G2gError::CapsMismatch);
        }
        #[cfg(feature = "http-server")]
        if let (Some(port), None) = (self.http_port, &self.file_server) {
            self.file_server = Some(crate::httpserver::FileServer::bind(
                &self.http_address,
                port,
            )?);
        }
        #[cfg(feature = "route")]
        if !self.route_address.is_empty() && self.route_sender.is_none() {
            self.route_sender = Some(self.route_sender()?);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(accepted_caps())
    }

    fn is_terminal(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "DASH sink",
            "Sink/File",
            "Segments CMAF track files and writes a DASH MPD",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            #[cfg(feature = "http-server")]
            if let Some(server) = &mut self.file_server {
                server.start()?;
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    self.push(input, slice)
                }
                PipelinePacket::Eos => self.end(input),
                PipelinePacket::CapsChanged(caps) if caps != accepted_caps() => {
                    Err(G2gError::CapsMismatch)
                }
                _ => Ok(()),
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        DASHSINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "mpd-root-path" => self.mpd_root_path = value.as_str().ok_or(PropError::Type)?.into(),
            "mpd-filename" => self.mpd_filename = value.as_str().ok_or(PropError::Type)?.into(),
            "mpd-baseurl" => self.mpd_baseurl = value.as_str().ok_or(PropError::Type)?.into(),
            "target-duration" => {
                self.target_duration_secs = value.as_uint().ok_or(PropError::Type)?
            }
            "min-buffer-time" => {
                self.min_buffer_time_ms = value.as_uint().ok_or(PropError::Type)?
            }
            "dynamic" => self.dynamic = value.as_bool().ok_or(PropError::Type)?,
            "minimum-update-period" => {
                self.minimum_update_period_ms = value.as_uint().ok_or(PropError::Type)?
            }
            "suggested-presentation-delay" => {
                self.suggested_presentation_delay_ms = value.as_uint().ok_or(PropError::Type)?
            }
            "utc-timing-url" => self.utc_timing_url = value.as_str().ok_or(PropError::Type)?.into(),
            "widevine-license-url" => {
                self.widevine_license_url = value.as_str().ok_or(PropError::Type)?.into()
            }
            "playready-license-url" => {
                self.playready_license_url = value.as_str().ok_or(PropError::Type)?.into()
            }
            "max-files" => self.max_files = value.as_uint().ok_or(PropError::Type)?,
            "profile" => {
                self.profile = match value.as_str().ok_or(PropError::Type)? {
                    "live" => DashProfile::Live,
                    "on-demand" => DashProfile::OnDemand,
                    _ => return Err(PropError::Value),
                }
            }
            #[cfg(feature = "http-server")]
            "http-address" => self.http_address = value.as_str().ok_or(PropError::Type)?.into(),
            #[cfg(feature = "http-server")]
            "http-port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                let port = u16::try_from(port).map_err(|_| PropError::Value)?;
                self.http_port = (port != 0).then_some(port);
            }
            #[cfg(feature = "route")]
            "route-address" => self.route_address = value.as_str().ok_or(PropError::Type)?.into(),
            #[cfg(feature = "route")]
            "route-port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                self.route_port = u16::try_from(port).map_err(|_| PropError::Value)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "mpd-root-path" => Some(PropValue::Str(self.mpd_root_path.clone())),
            "mpd-filename" => Some(PropValue::Str(self.mpd_filename.clone())),
            "mpd-baseurl" => Some(PropValue::Str(self.mpd_baseurl.clone())),
            "target-duration" => Some(PropValue::Uint(self.target_duration_secs)),
            "min-buffer-time" => Some(PropValue::Uint(self.min_buffer_time_ms)),
            "dynamic" => Some(PropValue::Bool(self.dynamic)),
            "minimum-update-period" => Some(PropValue::Uint(self.minimum_update_period_ms)),
            "suggested-presentation-delay" => {
                Some(PropValue::Uint(self.suggested_presentation_delay_ms))
            }
            "utc-timing-url" => Some(PropValue::Str(self.utc_timing_url.clone())),
            "widevine-license-url" => Some(PropValue::Str(self.widevine_license_url.clone())),
            "playready-license-url" => Some(PropValue::Str(self.playready_license_url.clone())),
            "max-files" => Some(PropValue::Uint(self.max_files)),
            "profile" => Some(PropValue::Str(String::from(match self.profile {
                DashProfile::Live => "live",
                DashProfile::OnDemand => "on-demand",
            }))),
            #[cfg(feature = "http-server")]
            "http-address" => Some(PropValue::Str(self.http_address.clone())),
            #[cfg(feature = "http-server")]
            "http-port" => Some(PropValue::Uint(u64::from(self.http_port.unwrap_or(0)))),
            #[cfg(feature = "route")]
            "route-address" => Some(PropValue::Str(self.route_address.clone())),
            #[cfg(feature = "route")]
            "route-port" => Some(PropValue::Uint(u64::from(self.route_port))),
            _ => None,
        }
    }
}

impl LogSource for DashSink {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

static DASHSINK_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "mpd-root-path",
        PropKind::Str,
        "directory the MPD, init segments and media segments are written to",
    )
    .with_default("."),
    PropertySpec::new("mpd-filename", PropKind::Str, "file name of the MPD")
        .with_default("dash.mpd"),
    PropertySpec::new(
        "mpd-baseurl",
        PropKind::Str,
        "BaseURL written into the MPD (empty = none)",
    ),
    PropertySpec::new(
        "target-duration",
        PropKind::Uint,
        "target segment duration in seconds (0 = cut at every sync fragment)",
    )
    .with_default("15"),
    PropertySpec::new(
        "min-buffer-time",
        PropKind::Uint,
        "MPD minBufferTime, milliseconds",
    )
    .with_default("2000"),
    PropertySpec::new(
        "dynamic",
        PropKind::Bool,
        "write a live MPD after every segment, turned static at EOS",
    )
    .with_default("false"),
    PropertySpec::new(
        "minimum-update-period",
        PropKind::Uint,
        "live MPD minimumUpdatePeriod, milliseconds (0 = not written)",
    )
    .with_default("0"),
    PropertySpec::new(
        "suggested-presentation-delay",
        PropKind::Uint,
        "live MPD suggestedPresentationDelay, milliseconds (0 = not written)",
    )
    .with_default("0"),
    PropertySpec::new(
        "utc-timing-url",
        PropKind::Str,
        "live MPD UTCTiming http-xsdate URL (empty = not written)",
    ),
    PropertySpec::new(
        "widevine-license-url",
        PropKind::Str,
        "Widevine license server, written as dashif:Laurl in the Widevine ContentProtection (empty = not written)",
    ),
    PropertySpec::new(
        "playready-license-url",
        PropKind::Str,
        "PlayReady license server, written as dashif:Laurl in the PlayReady ContentProtection (empty = not written)",
    ),
    PropertySpec::new(
        "max-files",
        PropKind::Uint,
        "segment files kept on disk per representation (0 = all)",
    )
    .with_default("0"),
    PropertySpec::new(
        "profile",
        PropKind::Str,
        "live: a file per segment addressed by SegmentTemplate; on-demand: one sidx-indexed file per representation, written at EOS",
    )
    .with_default("live"),
    #[cfg(feature = "http-server")]
    PropertySpec::new(
        "http-address",
        PropKind::Str,
        "address the HTTP server listens on when http-port is set",
    )
    .with_default(HTTP_DEFAULT_ADDRESS),
    #[cfg(feature = "http-server")]
    PropertySpec::new(
        "http-port",
        PropKind::Uint,
        "serve the MPD and segments over HTTP on this port (0 = no server)",
    )
    .with_default("0")
    .with_range("0", "65535"),
    #[cfg(feature = "route")]
    PropertySpec::new(
        "route-address",
        PropKind::Str,
        "also send the MPD and segments as a ROUTE (ATSC 3.0) session to this multicast group or unicast address (empty = no ROUTE)",
    ),
    #[cfg(feature = "route")]
    PropertySpec::new(
        "route-port",
        PropKind::Uint,
        "UDP port of the ROUTE session",
    )
    .with_default("6000")
    .with_range("1", "65535"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_contiguous_segments_fold_into_one_timeline_entry() {
        let mut timeline = Vec::new();
        append_to_timeline(&mut timeline, 0, 100);
        append_to_timeline(&mut timeline, 100, 100);
        append_to_timeline(&mut timeline, 200, 100);
        append_to_timeline(&mut timeline, 300, 60);
        append_to_timeline(&mut timeline, 400, 60);
        assert_eq!(
            timeline,
            Vec::from([
                TimelineEntry {
                    t: Some(0),
                    d: 100,
                    r: TimelineRepeat::Times(2),
                },
                TimelineEntry {
                    t: Some(300),
                    d: 60,
                    r: TimelineRepeat::Times(0),
                },
                TimelineEntry {
                    t: Some(400),
                    d: 60,
                    r: TimelineRepeat::Times(0),
                },
            ])
        );
    }
}
