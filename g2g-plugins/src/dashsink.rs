// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::{BTreeSet, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;

use std::fs;
use std::io::Write;
use std::path::Path;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{
    g2g_error, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, MultiInputElement, OutputSink, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec,
};

use crate::cenc::{parse_pssh, parse_sinf, PLAYREADY_SYSTEM_ID, WIDEVINE_SYSTEM_ID};
use crate::dashlowlatency::{share_availability_time_offset, ChunkedTrack, ListedSegment};
use crate::dashsplice::{MediaTime, SpliceEvent, SpliceSchedule, SCTE35_INBAND_SCHEME};
use crate::dashts::{TsFrame, TsInput, TsProgram};
use crate::filesink::path_io_err;
use crate::fmp4segment::{
    fragment_info, segment_bits_per_second, track_timelines, Fmp4Segmenter, MediaSegment,
    TrackTimeline,
};
use crate::fmp4split::{split_fragment, sync_sample_at_or_after, SyncSample};
use crate::h265parse::H265TileRegion;
use crate::mp4box::{
    be32, box_spans, boxes, emsg, find_box, find_path, full_box, mp4_box, protected_entry_sinf,
    sample_entries, sample_entry_info, tile_region, tile_sample_entry_info, EventMessage,
    EventStart, SampleEntryInfo,
};
use crate::mpd::{
    write_mpd, AdaptationSet, ByteRange, ContentProtection, Mpd, Period, ProducerReferenceTime,
    PropertyDescriptor, Representation, ResyncPoint, SegmentBase, SegmentSource, SegmentTemplate,
    ServiceLatency, TimelineEntry, TimelineRepeat, UtcTiming, MP4_PROTECTION_SCHEME,
    SPATIAL_RELATIONSHIP_SCHEME,
};
use crate::mpegts::PES_CLOCK_HZ;
use crate::scte35::SPLICE_TOLERANCE_NS;
use crate::textencoding::{base64_encode, uuid_text};

const MEDIA_TEMPLATE: &str = "$RepresentationID$_$Number%05d$.m4s";
const TS_MEDIA_TEMPLATE: &str = "$RepresentationID$_$Number%05d$.ts";
const FIRST_SEGMENT_NUMBER: u64 = 1;
const MPD_CONTENT_TYPE: &str = "application/dash+xml";
#[cfg(feature = "http-server")]
const HTTP_DEFAULT_ADDRESS: &str = "localhost";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DashProfile {
    // ISO/IEC 23009-1 isoff-live: a file per segment, addressed by SegmentTemplate
    Live,
    // isoff-on-demand: one file per Representation, its segments indexed by a sidx
    OnDemand,
}

// the names of GPAC's dasher `scte35` option
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scte35Signalling {
    None,
    // an EventStream in the MPD
    XmlBin,
    // emsg boxes in the segments
    Inband,
    All,
}

impl Scte35Signalling {
    fn in_mpd(self) -> bool {
        matches!(self, Self::XmlBin | Self::All)
    }

    fn in_segments(self) -> bool {
        matches!(self, Self::Inband | Self::All)
    }
}

// ISO/IEC 23009-1 Annex H spatial relationship description
const SPATIAL_SOURCE_ID: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpatialRegion {
    TileBase { width: u16, height: u16 },
    Tile(H265TileRegion),
}

impl SpatialRegion {
    // GPAC gives the tile base no area of its own and the picture size as the total, and each tile only its area
    fn descriptor(self) -> PropertyDescriptor {
        let value = match self {
            SpatialRegion::TileBase { width, height } => {
                alloc::format!("{SPATIAL_SOURCE_ID},0,0,0,0,{width},{height}")
            }
            SpatialRegion::Tile(region) => alloc::format!(
                "{SPATIAL_SOURCE_ID},{},{},{},{}",
                region.x,
                region.y,
                region.width,
                region.height
            ),
        };
        PropertyDescriptor {
            scheme_id_uri: String::from(SPATIAL_RELATIONSHIP_SCHEME),
            value: Some(value),
        }
    }
}

#[derive(Debug)]
enum SegmentContainer {
    Cmaf,
    MpegTs(TsProgram),
}

#[derive(Debug)]
struct RepresentationTrack {
    id: String,
    entry: SampleEntryInfo,
    track_id: u32,
    timescale: u32,
    // the media time its edit list presents first
    media_start: u64,
    lang: Option<String>,
    content_protections: Vec<ContentProtection>,
    spatial_region: Option<SpatialRegion>,
    // a tile's base, whose samples it decodes with
    dependency_id: Option<String>,
    container: SegmentContainer,
}

// Microsoft's PlayReady DASH content protection spec: the descriptor value names the PlayReady version
const PLAYREADY_DESCRIPTOR_VALUE: &str = "MSPR 2.0";

pub(crate) fn drm_system_urn(system_id: &[u8; 16]) -> String {
    alloc::format!("urn:uuid:{}", uuid_text(system_id))
}

pub(crate) fn drm_system_protection(
    system_id: [u8; 16],
    pssh: Option<&[u8]>,
    playready_object: Option<&[u8]>,
) -> ContentProtection {
    ContentProtection {
        scheme_id_uri: drm_system_urn(&system_id),
        value: (system_id == PLAYREADY_SYSTEM_ID).then(|| String::from(PLAYREADY_DESCRIPTOR_VALUE)),
        default_kid: None,
        pssh: pssh.map(base64_encode),
        playready_object: playready_object.map(base64_encode),
        license_url: None,
    }
}

// ISO/IEC 23001-7 11.2: the scheme and key id from the sinf, plus one descriptor per pssh carrying the box, never the key
pub(crate) fn content_protections(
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
    for (_, payload) in boxes(moov).filter(|(kind, _)| *kind == b"pssh") {
        let bytes = mp4_box(b"pssh", payload);
        let pssh = parse_pssh(&bytes).ok_or("a pssh box in the moov is malformed")?;
        let playready_object = (pssh.system_id == PLAYREADY_SYSTEM_ID).then_some(&pssh.data[..]);
        protections.push(drm_system_protection(
            pssh.system_id,
            (!rotating).then_some(&bytes[..]),
            playready_object.filter(|_| !rotating),
        ));
    }
    Ok(protections)
}

impl RepresentationTrack {
    fn timeline(&self) -> TrackTimeline {
        TrackTimeline {
            track_id: self.track_id,
            timescale: self.timescale,
            media_start: self.media_start,
        }
    }

    fn mime_type(&self) -> &'static str {
        match (&self.container, &self.entry) {
            (SegmentContainer::MpegTs(_), SampleEntryInfo::Audio { .. }) => "audio/mp2t",
            (SegmentContainer::MpegTs(_), _) => "video/mp2t",
            (SegmentContainer::Cmaf, SampleEntryInfo::Video { .. }) => "video/mp4",
            (SegmentContainer::Cmaf, SampleEntryInfo::Audio { .. }) => "audio/mp4",
            (SegmentContainer::Cmaf, SampleEntryInfo::Text { .. }) => "application/mp4",
        }
    }

    fn is_text(&self) -> bool {
        matches!(self.entry, SampleEntryInfo::Text { .. })
    }

    fn streams(&self) -> &[SampleEntryInfo] {
        match &self.container {
            SegmentContainer::Cmaf => core::slice::from_ref(&self.entry),
            SegmentContainer::MpegTs(program) => &program.streams,
        }
    }

    // one string per stream
    fn codecs(&self) -> impl Iterator<Item = &str> {
        self.streams().iter().map(SampleEntryInfo::codecs)
    }

    // a player switches only between Representations of one codec, language, key and picture region
    fn switchable_with(&self, other: &RepresentationTrack) -> bool {
        let formats = |track: &RepresentationTrack| -> Vec<String> {
            track
                .codecs()
                .map(|codecs| codecs.split('.').next().unwrap_or(codecs).into())
                .collect()
        };
        self.mime_type() == other.mime_type()
            && content_type(&self.entry) == content_type(&other.entry)
            && formats(self) == formats(other)
            && self.lang == other.lang
            && self.content_protections == other.content_protections
            && self.spatial_region == other.spatial_region
    }

    // the tracks of one input share the init segment, named after the track that is not a tile
    fn init_name(&self) -> String {
        let lead_id = self.dependency_id.as_ref().unwrap_or(&self.id);
        alloc::format!("{lead_id}_init.mp4")
    }

    fn segment_name(&self, number: u64) -> String {
        let extension = match self.container {
            SegmentContainer::Cmaf => "m4s",
            SegmentContainer::MpegTs(_) => "ts",
        };
        alloc::format!("{}_{number:05}.{extension}", self.id)
    }

    // a SegmentBase indexes one Period, so each Period has a file
    fn on_demand_name(&self, period: usize) -> String {
        match period {
            0 => alloc::format!("{}.mp4", self.id),
            _ => alloc::format!("{}_p{period}.mp4", self.id),
        }
    }

    fn staged_segments_name(&self, period: usize) -> String {
        alloc::format!("{}.part", self.on_demand_name(period))
    }
}

#[derive(Debug)]
enum MediaRun {
    // one fragment, with the styp and prft ahead of it and the boxes after it
    Fmp4(Vec<u8>),
    MpegTs(TsFrame),
}

#[derive(Debug)]
struct RepresentationState {
    track: RepresentationTrack,
    // the segments still on disk, oldest first
    listed: VecDeque<ListedSegment>,
    next_number: u64,
    peak_bits_per_second: u64,
    // the Period its next segment belongs to
    period: usize,
    // where its first media presents, `None` before that media
    first_start_ticks: Option<u64>,
    fed_end_ns: u64,
    // the last splice event its segments carry
    sent_event_id: u32,
    // the last one ahead of the first chunk of the open segment
    event_id_at_segment_start: u32,
    // media past a splice time whose Period start is not known yet
    held: VecDeque<MediaRun>,
    chunks: ChunkedTrack,
    // the low-latency segment being written
    #[cfg(feature = "http-server")]
    growing_file: Option<crate::growingfile::GrowingFile>,
}

impl RepresentationState {
    fn listed_in(&self, period: usize) -> impl Iterator<Item = &ListedSegment> {
        self.listed
            .iter()
            .filter(move |segment| segment.period == period)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentEnd {
    // the next keyframe, or the next audio frame, that is due
    Keyframe,
    PeriodOrStream,
}

// one push of the muxer, added to the open segment
#[derive(Debug, Clone, Copy)]
struct MediaChunk {
    end_ticks: u64,
    duration_ticks: u64,
}

// a splice section that arrived ahead of its input's first fragment
#[derive(Debug)]
struct EarlyCue {
    section: Vec<u8>,
    pts_ns: u64,
}

impl RepresentationState {
    fn new(track: RepresentationTrack) -> Self {
        Self {
            track,
            listed: VecDeque::new(),
            next_number: FIRST_SEGMENT_NUMBER,
            peak_bits_per_second: 0,
            period: 0,
            first_start_ticks: None,
            fed_end_ns: 0,
            sent_event_id: 0,
            event_id_at_segment_start: 0,
            held: VecDeque::new(),
            chunks: ChunkedTrack::default(),
            #[cfg(feature = "http-server")]
            growing_file: None,
        }
    }
}

#[derive(Debug, Default)]
struct InputState {
    // `Some` for an input configured with MPEG-TS caps
    mpeg_ts: Option<TsInput>,
    // the ftyp and moov every Representation of the input shares
    init: Vec<u8>,
    // styp and prft boxes wait here until the next moof names their track
    pending: Vec<u8>,
    // the Representation of the last moof's track
    current: Option<usize>,
    // one per track of the moov, in its order, once the moov has passed the checks
    representations: Vec<RepresentationState>,
    // one per Representation of a CMAF input
    fmp4_segmenters: Vec<Fmp4Segmenter>,
    // pipeline time less the MPD's timeline, known from the first fragment
    media_lag_ns: Option<i128>,
    early_cues: Vec<EarlyCue>,
    upstream_ended: bool,
    ended: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RepresentationIndex {
    input: usize,
    track: usize,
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
    low_latency: bool,
    // 0 writes no ServiceDescription
    target_latency_ms: u32,
    minimum_update_period_ms: u64,
    suggested_presentation_delay_ms: u64,
    // empty writes no UTCTiming
    utc_timing_url: String,
    widevine_license_url: String,
    playready_license_url: String,
    max_files: u64,
    profile: DashProfile,
    splice_periods: bool,
    scte35: Scte35Signalling,
    splices: SpliceSchedule,
    // wall clock at the first frame, presentation time zero of a dynamic MPD
    availability_start_unix: Option<f64>,
    inputs: Vec<InputState>,
    log_name: LogName,
    #[cfg(feature = "http-server")]
    http_address: String,
    // `None` serves nothing, `Some(0)` lets the OS pick the port
    #[cfg(feature = "http-server")]
    http_port: Option<u16>,
    #[cfg(feature = "http-server")]
    file_server: Option<crate::httpserver::FileServer>,
    #[cfg(feature = "route")]
    route: crate::routesettings::RouteSettings,
    #[cfg(feature = "route")]
    route_sender: Option<crate::routesender::RouteSender>,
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
            low_latency: false,
            target_latency_ms: 0,
            minimum_update_period_ms: 0,
            suggested_presentation_delay_ms: 0,
            utc_timing_url: String::new(),
            widevine_license_url: String::new(),
            playready_license_url: String::new(),
            max_files: 0,
            profile: DashProfile::Live,
            splice_periods: false,
            scte35: Scte35Signalling::None,
            splices: SpliceSchedule::default(),
            availability_start_unix: None,
            inputs: (0..inputs).map(|_| InputState::default()).collect(),
            log_name: LogName::default(),
            #[cfg(feature = "http-server")]
            http_address: String::from(HTTP_DEFAULT_ADDRESS),
            #[cfg(feature = "http-server")]
            http_port: None,
            #[cfg(feature = "http-server")]
            file_server: None,
            #[cfg(feature = "route")]
            route: crate::routesettings::RouteSettings::default(),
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

    // a chunk reaches the clients waiting for it before the segment closed by it is listed
    #[cfg(feature = "http-server")]
    fn publish_chunk(
        &mut self,
        index: RepresentationIndex,
        chunk: &[u8],
        opens_next_segment: bool,
    ) -> Result<(), G2gError> {
        if opens_next_segment {
            self.complete_growing_file(index);
        }
        let state = self.representation_state(index);
        let number = state.next_number + u64::from(opens_next_segment);
        let name = state.track.segment_name(number);
        let path = self.path(&name);
        let io_err = |op, e| path_io_err(short_type_name::<Self>(), op, &path, e);
        let publisher = self
            .file_server
            .as_ref()
            .ok_or(G2gError::NotConfigured)?
            .publisher()
            .clone();
        let content_type = state.track.mime_type();
        let next_name = state.track.segment_name(number + 1);
        let target_duration_ms = self.target_duration_secs.max(1).saturating_mul(1000);
        let state = &mut self.inputs[index.input].representations[index.track];
        if state.growing_file.is_none() {
            state.growing_file = Some(
                publisher
                    .publish_growing(&name, &path, content_type)
                    .map_err(|e| io_err("create", e))?,
            );
            publisher.expect(&next_name, target_duration_ms);
        }
        let Some(file) = &mut state.growing_file else {
            return Ok(());
        };
        file.append(chunk).map_err(|e| io_err("append", e))
    }

    #[cfg(not(feature = "http-server"))]
    fn publish_chunk(
        &mut self,
        _index: RepresentationIndex,
        _chunk: &[u8],
        _opens_next_segment: bool,
    ) -> Result<(), G2gError> {
        Err(G2gError::NotConfigured)
    }

    #[cfg(feature = "http-server")]
    fn complete_growing_file(&mut self, index: RepresentationIndex) {
        let state = &mut self.inputs[index.input].representations[index.track];
        let name = state.track.segment_name(state.next_number);
        if let (Some(file), Some(server)) = (state.growing_file.take(), &self.file_server) {
            server.publisher().complete(&name, file);
        }
    }

    #[cfg(not(feature = "http-server"))]
    fn complete_growing_file(&mut self, _index: RepresentationIndex) {}

    #[cfg(feature = "http-server")]
    fn serves_http(&self) -> bool {
        self.http_port.is_some()
    }

    #[cfg(not(feature = "http-server"))]
    fn serves_http(&self) -> bool {
        false
    }

    #[cfg(feature = "route")]
    fn sends_route(&self) -> bool {
        self.route.enabled()
    }

    #[cfg(not(feature = "route"))]
    fn sends_route(&self) -> bool {
        false
    }

    #[cfg(feature = "route")]
    fn route_low_latency(&self) -> bool {
        self.route.low_latency
    }

    #[cfg(not(feature = "route"))]
    fn route_low_latency(&self) -> bool {
        false
    }

    fn route_refusal(&self, mpeg_ts: bool) -> Option<&'static str> {
        if !self.sends_route() {
            return None;
        }
        if mpeg_ts {
            return Some("route-address sends CMAF only, not MPEG-TS");
        }
        if self.route_low_latency() && self.scte35.in_segments() {
            return Some("scte-35=inband and scte-35=all write emsg boxes at the start of a finished segment, and route-low-latency has sent it by then: use scte-35=xmlbin");
        }
        None
    }

    fn low_latency_refusal(&self) -> Option<&'static str> {
        if !self.low_latency {
            return (self.target_latency_ms > 0).then_some("target-latency needs low-latency=true");
        }
        if self.target_latency_ms > 0 && self.utc_timing_url.is_empty() {
            return Some("target-latency is measured from a ProducerReferenceTime, and that names the clock at utc-timing-url");
        }
        if !(self.dynamic && self.serves_http()) {
            return Some("low-latency serves each segment while it is being written, so it needs dynamic=true and http-port");
        }
        if self.sends_route() && !self.route_low_latency() {
            return Some("low-latency tells clients to request unfinished segments, and route-address sends only whole ones without route-low-latency=true");
        }
        if self.splice_periods && self.minimum_update_period_ms == 0 {
            return Some("low-latency players request segments without reloading the MPD, so splice-periods needs minimum-update-period for them to find the new Periods");
        }
        None
    }

    #[cfg(feature = "route")]
    fn route_sender(&self) -> Result<crate::routesender::RouteSender, G2gError> {
        if self.profile == DashProfile::OnDemand {
            g2g_error!(
                self,
                "profile=on-demand writes its files at EOS, so it cannot send them over ROUTE"
            );
            return Err(G2gError::CapsMismatch);
        }
        let destination = self.route.destination(&self.mpd_filename)?;
        crate::routesender::RouteSender::start(&destination)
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

    fn content_protections(
        &self,
        moov: &[u8],
        entries: &[u8],
    ) -> Result<Vec<ContentProtection>, &'static str> {
        let mut protections = content_protections(moov, entries)?;
        if protections.is_empty() {
            return Ok(protections);
        }
        let license_urls = [
            (
                &self.widevine_license_url,
                WIDEVINE_SYSTEM_ID,
                "widevine-license-url is set but the track has no Widevine pssh",
            ),
            (
                &self.playready_license_url,
                PLAYREADY_SYSTEM_ID,
                "playready-license-url is set but the track has no PlayReady pssh",
            ),
        ];
        for (license_url, system_id, without_pssh) in license_urls {
            if license_url.is_empty() {
                continue;
            }
            let system_urn = drm_system_urn(&system_id);
            let mut of_system = protections
                .iter_mut()
                .filter(|protection| protection.scheme_id_uri == system_urn)
                .peekable();
            of_system.peek().ok_or(without_pssh)?;
            of_system.for_each(|protection| protection.license_url = Some(license_url.clone()));
        }
        Ok(protections)
    }

    fn representation_state(&self, index: RepresentationIndex) -> &RepresentationState {
        &self.inputs[index.input].representations[index.track]
    }

    // a CMAF track file, or the tile base and tile tracks of one H.265 picture: mp4mux without
    // cmaf=true can mux unrelated tracks into one file, which DASH players cannot take apart
    fn tracks(&self, input: usize) -> Result<Vec<RepresentationTrack>, G2gError> {
        let init = &self.inputs[input].init;
        let ftyp = find_box(init, b"ftyp").ok_or(G2gError::CapsMismatch)?;
        // ftyp: major brand, minor version, then the compatible brands
        let is_cmaf = ftyp
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .any(|(index, brand)| index != 1 && brand == b"cmfc");
        let moov = find_box(init, b"moov").ok_or(G2gError::CapsMismatch)?;
        let traks: Vec<&[u8]> = boxes(moov)
            .filter(|(kind, _)| *kind == b"trak")
            .map(|(_, trak)| trak)
            .collect();
        let fourccs: Vec<Option<&[u8; 4]>> = traks
            .iter()
            .map(|trak| {
                sample_entries(trak)
                    .and_then(|entries| boxes(entries).next())
                    .map(|(fourcc, _)| fourcc)
            })
            .collect();
        let tile_count = fourccs.iter().filter(|&&f| f == Some(b"hvt1")).count();
        let fragmented = find_box(moov, b"mvex").is_some();
        let tile_base = fourccs
            .iter()
            .position(|&f| f == Some(b"hvc2"))
            .filter(|_| fragmented && tile_count > 0 && tile_count + 1 == traks.len());
        if tile_base.is_none() && !(is_cmaf && traks.len() == 1) {
            g2g_error!(
                self,
                "input {input} is neither a CMAF track file nor a fragmented H.265 tile set: set cmaf=true or fragmented=true on the mp4mux feeding it"
            );
            return Err(G2gError::CapsMismatch);
        }
        let lead = tile_base.unwrap_or(0);
        let lead_entries = sample_entries(traks[lead]).ok_or(G2gError::CapsMismatch)?;
        let lead_entry = sample_entry_info(lead_entries).inspect_err(|_| {
            g2g_error!(
                self,
                "input {input}: the track's codec has no DASH codecs string"
            );
        })?;
        let lead_id = alloc::format!("{}_{input}", content_type(&lead_entry));
        let picture = match (&lead_entry, tile_base) {
            (SampleEntryInfo::Video { width, height, .. }, Some(_)) => {
                Some(SpatialRegion::TileBase {
                    width: *width,
                    height: *height,
                })
            }
            _ => None,
        };
        let timelines = track_timelines(moov)?;
        let mut tracks = Vec::new();
        for (index, (trak, timeline)) in traks.iter().zip(timelines).enumerate() {
            let entries = sample_entries(trak).ok_or(G2gError::CapsMismatch)?;
            let mdhd = find_path(trak, &[b"mdia", b"mdhd"]).ok_or(G2gError::CapsMismatch)?;
            let content_protections =
                self.content_protections(moov, entries).map_err(|reason| {
                    g2g_error!(self, "input {input}: {reason}");
                    G2gError::CapsMismatch
                })?;
            let lang = crate::fmp4::read_mdhd(mdhd)?.language;
            let (id, entry, spatial_region, dependency_id) = if index == lead {
                (lead_id.clone(), lead_entry.clone(), picture, None)
            } else {
                let region = tile_region(trak).ok_or_else(|| {
                    g2g_error!(
                        self,
                        "input {input}: tile track {} states no tile region",
                        timeline.track_id
                    );
                    G2gError::CapsMismatch
                })?;
                (
                    alloc::format!("{lead_id}_{}", timeline.track_id),
                    tile_sample_entry_info(entries, &lead_entry)?,
                    Some(SpatialRegion::Tile(region)),
                    Some(lead_id.clone()),
                )
            };
            tracks.push(RepresentationTrack {
                id,
                entry,
                track_id: timeline.track_id,
                timescale: timeline.timescale,
                media_start: timeline.media_start,
                lang,
                content_protections,
                spatial_region,
                dependency_id,
                container: SegmentContainer::Cmaf,
            });
        }
        Ok(tracks)
    }

    fn create_staged_segments(
        &self,
        track: &RepresentationTrack,
        period: usize,
    ) -> Result<(), G2gError> {
        let staged = self.path(&track.staged_segments_name(period));
        fs::write(&staged, [])
            .map_err(|e| path_io_err(short_type_name::<Self>(), "create", &staged, e))
    }

    fn start_input(&mut self, input: usize) -> Result<(), G2gError> {
        let tracks = self.tracks(input)?;
        let has_text = tracks.iter().any(RepresentationTrack::is_text);
        if self.low_latency && has_text && self.minimum_update_period_ms == 0 {
            return Err(self.input_refusal(
                input,
                "low-latency lists each text segment in the MPD once its cue is in, so it needs minimum-update-period",
            ));
        }
        match self.profile {
            DashProfile::Live => {
                let init_name = tracks[0].init_name();
                self.write_file(&init_name, &self.inputs[input].init, tracks[0].mime_type())?;
                #[cfg(feature = "route")]
                if let Some(sender) = &mut self.route_sender {
                    let flows = tracks
                        .iter()
                        .zip(sender.next_tsi()..)
                        .map(|(track, tsi)| crate::route::RouteFlow {
                            tsi,
                            representation_id: track.id.clone(),
                            content_type: content_type(&track.entry).into(),
                            init_name: init_name.clone(),
                            init_toi: crate::route::INIT_TOI,
                            file_template: MEDIA_TEMPLATE
                                .replace("$RepresentationID$", &track.id)
                                .replace("$Number", "$TOI"),
                        })
                        .collect();
                    sender.start_flows(flows, &self.inputs[input].init)?;
                }
            }
            DashProfile::OnDemand => {
                for track in &tracks {
                    self.create_staged_segments(track, 0)?;
                }
            }
        }
        let state = &mut self.inputs[input];
        state.fmp4_segmenters = tracks
            .iter()
            .map(|track| Fmp4Segmenter::for_track(track.timeline()))
            .collect();
        state.representations = tracks.into_iter().map(RepresentationState::new).collect();
        Ok(())
    }

    // a program names no Representation until its codecs are known, so its frames wait in the input until then
    fn admit_ts_frames(&mut self, input: usize) -> Result<(), G2gError> {
        let state = &mut self.inputs[input];
        let Some(ts) = &mut state.mpeg_ts else {
            return Err(G2gError::NotConfigured);
        };
        if state.representations.is_empty() {
            let Some(program) = ts.program() else {
                return Ok(());
            };
            let entry = program.lead_stream().clone();
            state.representations = Vec::from([RepresentationState::new(RepresentationTrack {
                id: alloc::format!("{}_{input}", content_type(&entry)),
                entry,
                track_id: 0,
                timescale: PES_CLOCK_HZ,
                media_start: 0,
                lang: program.language.clone(),
                content_protections: Vec::new(),
                spatial_region: None,
                dependency_id: None,
                container: SegmentContainer::MpegTs(program),
            })]);
        }
        for frame in ts.take_waiting() {
            let index = RepresentationIndex { input, track: 0 };
            self.admit(index, MediaRun::MpegTs(frame))?;
        }
        Ok(())
    }

    fn push_ts(&mut self, input: usize, bytes: &[u8], timing: FrameTiming) -> Result<(), G2gError> {
        self.availability_start_unix.get_or_insert_with(unix_now);
        if let Some(ts) = &mut self.inputs[input].mpeg_ts {
            ts.probe(TsFrame {
                bytes: bytes.to_vec(),
                timing,
                arrived_unix: unix_now(),
            })
            .map_err(|reason| self.input_refusal(input, reason))?;
        }
        self.admit_ts_frames(input)
    }

    fn input_refusal(&self, input: usize, reason: &str) -> G2gError {
        g2g_error!(self, "input {input}: {reason}");
        G2gError::CapsMismatch
    }

    // mp4mux writes one traf per moof, and a moof of several tracks cannot be split between Representations
    fn fragment_track(&self, input: usize, moof: &[u8]) -> Result<usize, G2gError> {
        let mut trafs = boxes(moof).filter(|(kind, _)| *kind == b"traf");
        let (Some((_, traf)), None) = (trafs.next(), trafs.next()) else {
            g2g_error!(
                self,
                "input {input}: a moof does not hold exactly one track fragment"
            );
            return Err(G2gError::CapsMismatch);
        };
        let tfhd = find_box(traf, b"tfhd").ok_or(G2gError::CapsMismatch)?;
        let track_id = be32(tfhd, 4)?;
        self.inputs[input]
            .representations
            .iter()
            .position(|state| state.track.track_id == track_id)
            .ok_or_else(|| {
                g2g_error!(
                    self,
                    "input {input}: a fragment of track {track_id} arrived before the moov naming it"
                );
                G2gError::CapsMismatch
            })
    }

    // the video sets announce events, or every set of a presentation without video
    fn carries_inband_events(&self, track: &RepresentationTrack) -> bool {
        let is_video =
            |track: &RepresentationTrack| matches!(track.entry, SampleEntryInfo::Video { .. });
        self.scte35.in_segments()
            && (is_video(track)
                || !self
                    .representation_indices()
                    .any(|index| is_video(&self.representation_state(index).track)))
    }

    // the events after `sent_id`, as emsg boxes ahead of the first moof of `media` or in packets ahead of it
    fn insert_events(
        &mut self,
        index: RepresentationIndex,
        media: &mut Vec<u8>,
        sent_id: u32,
        segment_start: Option<u64>,
    ) {
        let state = self.representation_state(index);
        if !self.carries_inband_events(&state.track) {
            return;
        }
        let timescale = state.track.timescale;
        let mpeg_ts = matches!(state.track.container, SegmentContainer::MpegTs(_));
        let start_of = |event: &SpliceEvent| {
            let time = ns_to_ticks(event.media_ns, timescale);
            if !mpeg_ts {
                return Some(EventStart::MediaTime(time));
            }
            // the time of version 1 counts on a movie timeline, which a transport stream does not have
            let segment_start = segment_start.expect("a transport stream segment has a start time");
            // version 0 has no time before the segment, and the segment before had this event
            if time < segment_start && event.id <= state.sent_event_id {
                return None;
            }
            let delta = time.saturating_sub(segment_start);
            Some(EventStart::AfterSegmentStart(
                u32::try_from(delta).unwrap_or(u32::MAX),
            ))
        };
        let messages: Vec<Vec<u8>> = self
            .splices
            .events_after(sent_id)
            .filter_map(|event| {
                Some(emsg(EventMessage {
                    scheme_id_uri: SCTE35_INBAND_SCHEME,
                    id: event.id,
                    timescale,
                    start: start_of(event)?,
                    duration: event
                        .duration_ns
                        .and_then(|duration| u32::try_from(ns_to_ticks(duration, timescale)).ok()),
                    message: &event.section,
                }))
            })
            .collect();
        let (at, bytes) = match &mut self.inputs[index.input].mpeg_ts {
            Some(input) => {
                let packets = messages.iter().map(|message| input.event_packets(message));
                (0, packets.collect::<Vec<_>>().concat())
            }
            None => {
                let moof_at = box_spans(media)
                    .find(|span| span.kind == b"moof")
                    .map_or(0, |span| span.start);
                (moof_at, messages.concat())
            }
        };
        media.splice(at..at, bytes);
        self.inputs[index.input].representations[index.track].sent_event_id =
            self.splices.last_event_id();
    }

    // ISO/IEC 23009-1: an emsg between two chunks is repeated ahead of the first moof of the next segment
    fn insert_chunk_events(
        &mut self,
        index: RepresentationIndex,
        chunk: &mut Vec<u8>,
        opens_segment: bool,
        segment_start: Option<u64>,
    ) {
        let state = self.representation_state(index);
        let sent_id = if opens_segment {
            state.event_id_at_segment_start
        } else {
            state.sent_event_id
        };
        self.insert_events(index, chunk, sent_id, segment_start);
        if opens_segment {
            let state = &mut self.inputs[index.input].representations[index.track];
            state.event_id_at_segment_start = state.sent_event_id;
        }
    }

    fn close_segment(
        &mut self,
        index: RepresentationIndex,
        mut segment: MediaSegment,
        end: SegmentEnd,
    ) -> Result<(), G2gError> {
        let state = self.representation_state(index);
        if !self.sends_chunks(&state.track) {
            let sent_id = state.sent_event_id;
            self.insert_events(index, &mut segment.bytes, sent_id, segment.start_ticks);
        }
        let state = self.representation_state(index);
        let track = &state.track;
        let start = segment.start_ticks.ok_or_else(|| {
            g2g_error!(self, "{}: a fragment carries no tfdt", track.id);
            G2gError::CapsMismatch
        })?;
        match self.profile {
            DashProfile::Live => {
                // the others are written already, chunk by chunk
                if !self.sends_chunks(track) {
                    self.write_file(
                        &track.segment_name(state.next_number),
                        &segment.bytes,
                        track.mime_type(),
                    )?;
                }
            }
            DashProfile::OnDemand => {
                let staged = self.path(&track.staged_segments_name(state.period));
                let io_err = |op, e| path_io_err(short_type_name::<Self>(), op, &staged, e);
                fs::OpenOptions::new()
                    .append(true)
                    .open(&staged)
                    .map_err(|e| io_err("open", e))?
                    .write_all(&segment.bytes)
                    .map_err(|e| io_err("append", e))?;
            }
        }

        let state = &mut self.inputs[index.input].representations[index.track];
        let listed = ListedSegment {
            period: state.period,
            number: state.next_number,
            start_ticks: start,
            duration_ticks: segment.duration_ticks,
            size_bytes: segment.bytes.len() as u64,
        };
        state.listed.push_back(listed);
        state.next_number += 1;
        if end == SegmentEnd::Keyframe {
            state.chunks.segment_closed(&listed);
        }
        if let Some(bits_per_second) =
            segment_bits_per_second(segment.bytes.len(), segment.duration_ns)
        {
            state.peak_bits_per_second = state.peak_bits_per_second.max(bits_per_second);
        }
        #[cfg(feature = "route")]
        self.name_route_components()?;
        #[cfg(feature = "route")]
        if let Some(sender) = &mut self.route_sender {
            let state = &self.inputs[index.input].representations[index.track];
            sender.send_segment(
                &state.track.id,
                crate::routesender::RouteSegment {
                    name: state.track.segment_name(state.next_number - 1),
                    number: state.next_number - 1,
                    bytes: &segment.bytes,
                    start_ns: g2g_core::time::ticks_to_ns(start, state.track.timescale),
                    duration_ns: segment.duration_ns,
                },
            )?;
        }
        self.prune(index)?;
        let every_input_started = self
            .inputs
            .iter()
            .all(|state| !state.representations.is_empty());
        // a low-latency MPD states the measured length of each Representation's first segment
        let every_length_known = !self.low_latency
            || self.representation_indices().all(|index| {
                let state = self.representation_state(index);
                state.track.is_text() || state.chunks.grid(0).is_some() || state.period > 0
            });
        if self.dynamic && every_input_started && every_length_known {
            self.write_manifest()?;
        }
        Ok(())
    }

    fn is_live(&self) -> bool {
        self.dynamic && !self.inputs.iter().all(|state| state.ended)
    }

    // the track that arrives last decides when every segment exists
    fn low_latency_availability_start(&self) -> Option<f64> {
        self.representation_indices()
            .filter_map(|index| self.representation_state(index).chunks.media_zero_unix)
            .reduce(f64::max)
            .map(|media_zero_unix| media_zero_unix + self.presentation_start().as_secs())
    }

    // a client computes every segment's time and number from @duration, without waiting for an MPD that lists it
    fn check_segment_lengths(&self) -> Result<(), G2gError> {
        for index in self.representation_indices() {
            let state = self.representation_state(index);
            let Some(newest) = state.listed.back() else {
                continue;
            };
            let Some(grid) = state.chunks.grid(newest.period) else {
                continue;
            };
            if !grid.is_chunked() {
                g2g_error!(
                    self,
                    "{}: low-latency needs segments of several chunks, set chunk-duration on the mp4mux feeding it",
                    state.track.id
                );
                return Err(G2gError::CapsMismatch);
            }
            let period_start = self.period_start(newest.period);
            if !grid.allows(period_start, newest, state.track.timescale) {
                g2g_error!(
                    self,
                    "{}: segment {} starts over half a segment away from where equal lengths put it: set minimum-update-period so a new Period can start there, or use an encoder with a fixed keyframe interval",
                    state.track.id,
                    newest.number
                );
                return Err(G2gError::CapsMismatch);
            }
        }
        Ok(())
    }

    fn prune(&mut self, index: RepresentationIndex) -> Result<(), G2gError> {
        if self.max_files == 0 {
            return Ok(());
        }
        let state = &mut self.inputs[index.input].representations[index.track];
        let excess = (state.listed.len() as u64).saturating_sub(self.max_files) as usize;
        let pruned: Vec<u64> = state
            .listed
            .drain(..excess)
            .map(|segment| segment.number)
            .collect();
        for number in pruned {
            let name = self.representation_state(index).track.segment_name(number);
            self.withdraw(&name);
            let path = self.path(&name);
            fs::remove_file(&path)
                .map_err(|e| path_io_err(short_type_name::<Self>(), "remove", &path, e))?;
        }
        let window_start_ns = self
            .representation_indices()
            .filter_map(|index| {
                let state = self.representation_state(index);
                let oldest = state.listed.front()?;
                Some(ticks_to_ns(oldest.start_ticks, state.track.timescale))
            })
            .min()
            .unwrap_or(0);
        self.splices.forget_events_ended_by(window_start_ns);
        Ok(())
    }

    fn representation_indices(&self) -> impl Iterator<Item = RepresentationIndex> + '_ {
        self.inputs.iter().enumerate().flat_map(|(input, state)| {
            (0..state.representations.len()).map(move |track| RepresentationIndex { input, track })
        })
    }

    // pad and track order decide set order, and each Representation joins the first set it can switch within
    fn adaptation_set_members(&self) -> Vec<Vec<RepresentationIndex>> {
        let mut sets: Vec<Vec<RepresentationIndex>> = Vec::new();
        for index in self.representation_indices() {
            let track = &self.representation_state(index).track;
            let joined = sets.iter_mut().find(|set| {
                self.representation_state(set[0])
                    .track
                    .switchable_with(track)
            });
            match joined {
                Some(set) => set.push(index),
                None => sets.push(Vec::from([index])),
            }
        }
        sets
    }

    // a player switching Representations mid-stream skips or repeats media unless segment N starts at the same instant in each
    fn check_segment_alignment(&self, members: &[RepresentationIndex]) -> Result<(), G2gError> {
        let Some((&first, others)) = members.split_first() else {
            return Ok(());
        };
        let reference = self.representation_state(first);
        for &index in others {
            let state = self.representation_state(index);
            let misaligned = state.listed.iter().find(|segment| {
                reference
                    .listed
                    .iter()
                    .find(|other| other.number == segment.number)
                    .is_some_and(|other| {
                        !same_instant(
                            (other.start_ticks, reference.track.timescale),
                            (segment.start_ticks, state.track.timescale),
                        )
                    })
            });
            let both_ended = self.inputs[first.input].ended && self.inputs[index.input].ended;
            if let Some(segment) = misaligned {
                g2g_error!(
                    self,
                    "{} and {}: segment {} starts at different times, so their encoders need keyframes at the same positions",
                    reference.track.id,
                    state.track.id,
                    segment.number
                );
                return Err(G2gError::CapsMismatch);
            }
            if both_ended && reference.next_number != state.next_number {
                g2g_error!(
                    self,
                    "{} and {} were cut into different numbers of segments, so their encoders need keyframes at the same positions",
                    reference.track.id,
                    state.track.id
                );
                return Err(G2gError::CapsMismatch);
            }
        }
        Ok(())
    }

    fn sidx(&self, state: &RepresentationState, period: usize) -> Result<Vec<u8>, G2gError> {
        let track = &state.track;
        let references = state
            .listed_in(period)
            .map(|segment| {
                Ok(SidxReference {
                    size: u32::try_from(segment.size_bytes).map_err(|_| G2gError::CapsMismatch)?,
                    duration: u32::try_from(segment.duration_ticks)
                        .map_err(|_| G2gError::CapsMismatch)?,
                })
            })
            .collect::<Result<Vec<_>, G2gError>>()?;
        let earliest = state
            .listed_in(period)
            .next()
            .map_or(0, |segment| segment.start_ticks);
        sidx_box(track.track_id, track.timescale, earliest, &references).inspect_err(|_| {
            g2g_error!(
                self,
                "{}: a segment is too large or too long for the sidx",
                track.id
            );
        })
    }

    // the init segment, the sidx, then the staged segments in order
    fn write_on_demand_file(
        &self,
        index: RepresentationIndex,
        period: usize,
    ) -> Result<(), G2gError> {
        let state = self.representation_state(index);
        let track = &state.track;
        let (name, staged) = (
            track.on_demand_name(period),
            self.path(&track.staged_segments_name(period)),
        );
        let path = self.path(&name);
        let io_err = |op, path: &str, e| path_io_err(short_type_name::<Self>(), op, path, e);
        let sidx = self.sidx(state, period)?;
        let mut file = fs::File::create(&path).map_err(|e| io_err("create", &path, e))?;
        file.write_all(&self.inputs[index.input].init)
            .and_then(|()| file.write_all(&sidx))
            .map_err(|e| io_err("write", &path, e))?;
        let mut segments = fs::File::open(&staged).map_err(|e| io_err("open", &staged, e))?;
        std::io::copy(&mut segments, &mut file).map_err(|e| io_err("copy", &path, e))?;
        fs::remove_file(&staged).map_err(|e| io_err("remove", &staged, e))?;
        self.publish(&name, track.mime_type());
        Ok(())
    }

    // the media time that lines up with the Period's start
    fn presentation_time_offset(&self, state: &RepresentationState, period: usize) -> u64 {
        self.period_start(period).ticks_in(state.track.timescale)
    }

    fn period_start(&self, period: usize) -> MediaTime {
        match self.splices.period_start(period) {
            Some(start) if period > 0 => start,
            _ => self.presentation_start(),
        }
    }

    // the media time of the earliest audio or video, or of the text of a presentation without them
    fn presentation_start(&self) -> MediaTime {
        self.representation_indices()
            .filter_map(|index| {
                let state = self.representation_state(index);
                let start = MediaTime {
                    ticks: state.first_start_ticks?,
                    timescale: state.track.timescale,
                };
                Some((state.track.is_text(), start))
            })
            .min_by_key(|(is_text, start)| (*is_text, start.as_ns()))
            .map_or(MediaTime::ZERO, |(_, start)| start)
    }

    fn segment_base(
        &self,
        index: RepresentationIndex,
        period: usize,
    ) -> Result<SegmentBase, G2gError> {
        let state = self.representation_state(index);
        let init_length = self.inputs[index.input].init.len() as u64;
        Ok(SegmentBase {
            index_range: ByteRange {
                offset: init_length,
                length: self.sidx(state, period)?.len() as u64,
            },
            timescale: state.track.timescale,
            presentation_time_offset: self.presentation_time_offset(state, period),
            init_range: Some(ByteRange {
                offset: 0,
                length: init_length,
            }),
            init_present: true,
        })
    }

    fn segment_template(&self, state: &RepresentationState, period: usize) -> SegmentTemplate {
        // MPEG-TS segments start with a PAT and PMT, so they need no init segment
        let (initialization, media, pts_offset_ticks) = match &state.track.container {
            SegmentContainer::Cmaf => (Some(state.track.init_name()), MEDIA_TEMPLATE, 0),
            SegmentContainer::MpegTs(program) => {
                (None, TS_MEDIA_TEMPLATE, program.pts_offset_ticks)
            }
        };
        let mut timeline = Vec::new();
        for segment in state.listed_in(period) {
            let media_time = segment.start_ticks.saturating_add(pts_offset_ticks);
            append_to_timeline(&mut timeline, media_time, segment.duration_ticks);
        }
        let listed = SegmentTemplate {
            initialization,
            media: String::from(media),
            start_number: state
                .listed_in(period)
                .next()
                .map_or(state.next_number, |s| s.number),
            duration: 0,
            timescale: state.track.timescale,
            presentation_time_offset: self
                .presentation_time_offset(state, period)
                .saturating_add(pts_offset_ticks),
            availability_time_offset: None,
            availability_time_complete: true,
            timeline,
        };
        // a Period that has ended lists its segments, since @duration miscounts one whose last segment is longer or shorter
        match state.chunks.grid(period) {
            Some(grid) if self.low_latency && self.is_live() => {
                if period == self.newest_listed_period() {
                    grid.open_template(listed)
                } else {
                    grid.chunked_template(listed)
                }
            }
            // a listed text segment exists already, and players wait for its end unless told so
            _ if self.low_latency && self.is_live() && state.track.is_text() => SegmentTemplate {
                availability_time_offset: state
                    .listed_in(period)
                    .map(|segment| segment.duration_ticks as f64 / f64::from(state.track.timescale))
                    .reduce(f64::max),
                ..listed
            },
            _ => listed,
        }
    }

    fn representation(
        &self,
        index: RepresentationIndex,
        period: usize,
    ) -> Result<Representation, G2gError> {
        let state = self.representation_state(index);
        let track = &state.track;
        let (source, base_url) = match self.profile {
            DashProfile::Live => (
                SegmentSource::Template(self.segment_template(state, period)),
                None,
            ),
            DashProfile::OnDemand => (
                SegmentSource::Base(self.segment_base(index, period)?),
                Some(track.on_demand_name(period)),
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
            codecs: Some(track.codecs().collect::<Vec<_>>().join(",")),
            supplemental_codecs: supplemental_codec.map(|supplemental| supplemental.codec.clone()),
            supplemental_profiles: supplemental_codec
                .map(|supplemental| String::from(supplemental.brand)),
            mime_type: Some(String::from(track.mime_type())),
            source,
            base_url,
            dependency_ids: track.dependency_id.iter().cloned().collect(),
            coding_dependency: None,
        })
    }

    fn adaptation_sets(
        &self,
        sets: &[Vec<RepresentationIndex>],
        period: usize,
    ) -> Result<Vec<AdaptationSet>, G2gError> {
        let only_period = self.splices.period_count() == 1;
        let mut adaptation_sets = Vec::new();
        for (set, mut members) in sets.iter().cloned().enumerate() {
            members.retain(|&index| {
                let state = self.representation_state(index);
                only_period
                    || state.listed_in(period).next().is_some()
                    // dash.js never shows a text track that a later MPD adds to a Period it already plays
                    || (state.track.is_text() && self.is_live())
            });
            if members.is_empty() {
                continue;
            }
            let first = &self.representation_state(members[0]).track;
            let region = first.spatial_region;
            // ISO/IEC 23009-1 Annex H: the tile base decodes nothing alone, so a player without SRD support must skip it
            let tile_base =
                region.filter(|region| matches!(region, SpatialRegion::TileBase { .. }));
            let tile = region.filter(|region| matches!(region, SpatialRegion::Tile(_)));
            let mpeg_ts = matches!(first.container, SegmentContainer::MpegTs(_));
            let muxed = first.streams().len() > 1;
            let mut representations = members
                .iter()
                .map(|&index| self.representation(index, period))
                .collect::<Result<Vec<_>, _>>()?;
            share_availability_time_offset(&mut representations);
            adaptation_sets.push(AdaptationSet {
                id: Some(adaptation_set_id(set)),
                content_type: (!muxed).then(|| String::from(content_type(&first.entry))),
                lang: first.lang.clone(),
                segment_alignment: mpeg_ts || members.len() > 1,
                bitstream_switching: mpeg_ts,
                content_components: first
                    .streams()
                    .iter()
                    .filter(|_| muxed)
                    .map(|stream| String::from(content_type(stream)))
                    .collect(),
                content_protections: first.content_protections.clone(),
                essential_properties: tile_base
                    .map(SpatialRegion::descriptor)
                    .into_iter()
                    .collect(),
                supplemental_properties: tile.map(SpatialRegion::descriptor).into_iter().collect(),
                inband_event_streams: self
                    .carries_inband_events(first)
                    .then(|| PropertyDescriptor {
                        scheme_id_uri: String::from(SCTE35_INBAND_SCHEME),
                        value: None,
                    })
                    .into_iter()
                    .collect(),
                producer_reference_times: self
                    .producer_reference_time(set, &members, period)
                    .into_iter()
                    .collect(),
                resync_points: self.resync_point(&members, period).into_iter().collect(),
                representations,
            });
        }
        Ok(adaptation_sets)
    }

    // DASH-IF Low-Latency Modes for DASH, 9.X.4.3: the reference is the start of the Period
    fn producer_reference_time(
        &self,
        set: usize,
        members: &[RepresentationIndex],
        period: usize,
    ) -> Option<ProducerReferenceTime> {
        let media_zero_unix = members
            .iter()
            .filter_map(|&index| self.representation_state(index).chunks.media_zero_unix)
            .reduce(f64::max)?;
        let state = self.representation_state(members[0]);
        let utc_timing = self.utc_timing().filter(|_| self.is_live())?;
        Some(ProducerReferenceTime {
            // dash.js looks for the id the Latency names in every Period
            id: adaptation_set_id(set),
            wall_clock_unix: media_zero_unix + self.period_start(period).as_secs(),
            presentation_time: self
                .segment_template(state, period)
                .presentation_time_offset,
            utc_timing: Some(utc_timing),
        })
    }

    // every CMAF chunk starts with a moof
    fn resync_point(&self, members: &[RepresentationIndex], period: usize) -> Option<ResyncPoint> {
        let longest_ticks = members
            .iter()
            .map(|&index| self.representation_state(index))
            .filter(|state| matches!(state.track.container, SegmentContainer::Cmaf))
            .filter_map(|state| state.chunks.grid(period))
            .map(|grid| grid.longest_chunk_ticks)
            .max()
            .filter(|_| self.low_latency && self.is_live())?;
        Some(ResyncPoint {
            sap_type: 0,
            max_distance_ticks: u32::try_from(longest_ticks).ok()?,
        })
    }

    fn utc_timing(&self) -> Option<UtcTiming> {
        (!self.utc_timing_url.is_empty()).then(|| UtcTiming {
            scheme_id_uri: String::from(UTC_TIMING_HTTP_XSDATE),
            value: self.utc_timing_url.clone(),
        })
    }

    // the video's reference time, or the audio's without video
    fn service_latency(&self, periods: &[Period]) -> Option<ServiceLatency> {
        let sets = &periods.last()?.adaptation_sets;
        let references = || {
            sets.iter()
                .filter(|set| !set.producer_reference_times.is_empty())
        };
        let reference = references()
            .find(|set| set.content_type.as_deref() == Some("video"))
            .or_else(|| references().next())?;
        Some(ServiceLatency {
            target_ms: self.target_latency_ms,
            reference_id: Some(reference.producer_reference_times[0].id),
        })
        .filter(|latency| latency.target_ms > 0)
    }

    // a player joins a Period once, so a live MPD lists it only when every track has media there, except text, which can go minutes without any
    fn period_is_complete(&self, period: usize) -> bool {
        self.representation_indices().all(|index| {
            let state = self.representation_state(index);
            self.inputs[index.input].ended
                || state.track.is_text()
                || state.period > period
                || state.listed_in(period).next().is_some()
        })
    }

    // pruned Periods drop off the front
    fn oldest_listed_period(&self) -> usize {
        self.representation_indices()
            .filter_map(|index| self.representation_state(index).listed.front())
            .map(|segment| segment.period)
            .min()
            .unwrap_or(0)
    }

    fn newest_listed_period(&self) -> usize {
        let oldest = self.oldest_listed_period();
        (oldest + 1..self.splices.period_count())
            .take_while(|&period| self.period_is_complete(period))
            .last()
            .unwrap_or(oldest)
    }

    fn listed_periods(&self, dynamic: bool) -> Result<Vec<Period>, G2gError> {
        let sets = self.adaptation_set_members();
        for members in &sets {
            self.check_segment_alignment(members)?;
        }
        let newest = if dynamic {
            self.newest_listed_period()
        } else {
            self.splices.period_count() - 1
        };
        let mut periods: Vec<Period> = Vec::new();
        let mut starts: Vec<MediaTime> = Vec::new();
        for period in self.oldest_listed_period()..=newest {
            let adaptation_sets = self.adaptation_sets(&sets, period)?;
            if adaptation_sets.is_empty() {
                continue;
            }
            let start = self.period_start(period);
            let start_secs = start.as_secs() - self.presentation_start().as_secs();
            starts.push(start);
            if let Some(previous) = periods.last_mut() {
                previous.duration_secs = Some(start_secs - previous.start_secs);
            }
            periods.push(Period {
                id: Some(period_id(period)),
                start_secs,
                duration_secs: None,
                base_url: None,
                event_streams: Vec::new(),
                adaptation_sets,
            });
        }
        if self.scte35.in_mpd() {
            for (at, period) in periods.iter_mut().enumerate() {
                period.event_streams = self
                    .splices
                    .event_stream(starts[at], starts.get(at + 1).copied())
                    .into_iter()
                    .collect();
            }
        }
        Ok(periods)
    }

    fn manifest(&self) -> Result<Mpd, G2gError> {
        if self
            .inputs
            .iter()
            .any(|state| state.representations.is_empty())
        {
            return Err(G2gError::NotConfigured);
        }
        // a live MPD turns static once every input has ended
        let dynamic = self.is_live();
        if self.low_latency && dynamic {
            self.check_segment_lengths()?;
        }
        let mut end_secs = 0.0f64;
        // text has media only where a cue is, so it counts only without audio or video
        let mut shortest_listed = (true, f64::INFINITY);
        for index in self.representation_indices() {
            let state = self.representation_state(index);
            let timescale = f64::from(state.track.timescale);
            if let Some(last) = state.listed.back() {
                let end_ticks = last.start_ticks.saturating_add(last.duration_ticks);
                end_secs = end_secs.max(end_ticks as f64 / timescale);
            }
            let listed_ticks: u64 = state.listed.iter().map(|s| s.duration_ticks).sum();
            let listed = (state.track.is_text(), listed_ticks as f64 / timescale);
            if listed < shortest_listed {
                shortest_listed = listed;
            }
        }
        let periods = self.listed_periods(dynamic)?;
        let milliseconds = |ms: u64| (ms > 0).then_some(ms as f64 / 1000.0);
        Ok(Mpd {
            base_url: (!self.mpd_baseurl.is_empty()).then(|| self.mpd_baseurl.clone()),
            duration_secs: if dynamic {
                0.0
            } else {
                end_secs - self.presentation_start().as_secs()
            },
            dynamic,
            minimum_update_period_secs: milliseconds(self.minimum_update_period_ms)
                .filter(|_| dynamic),
            min_buffer_time_secs: Some(self.min_buffer_time_ms as f64 / 1000.0),
            availability_start_unix: self
                .low_latency_availability_start()
                .or(self.availability_start_unix)
                .filter(|_| dynamic),
            publish_time_unix: dynamic.then(unix_now),
            // ffmpeg takes a missing depth as zero and requests @duration segments twice
            time_shift_buffer_depth_secs: (dynamic && (self.max_files > 0 || self.low_latency))
                .then_some(shortest_listed.1),
            suggested_presentation_delay_secs: milliseconds(self.suggested_presentation_delay_ms)
                .filter(|_| dynamic),
            max_segment_duration_secs: None,
            service_latency: self.service_latency(&periods),
            playback_rates: None,
            periods,
            utc_timings: self.utc_timing().filter(|_| dynamic).into_iter().collect(),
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
            sender.send_manifest(&self.mpd_filename, xml)?;
        }
        Ok(())
    }

    // each moof and the boxes after it go to its track's segmenter, the styp and prft ahead of it included
    fn push(&mut self, input: usize, bytes: &[u8], pts_ns: u64) -> Result<(), G2gError> {
        if self.availability_start_unix.is_none() {
            self.availability_start_unix = Some(unix_now());
        }
        let mut consumed = 0usize;
        let mut runs: Vec<(usize, Vec<u8>)> = Vec::new();
        for span in box_spans(bytes) {
            let whole = &bytes[span.start..span.end];
            consumed = span.end;
            match span.kind {
                b"ftyp" | b"moov" => {
                    let state = &mut self.inputs[input];
                    state.init.extend_from_slice(whole);
                    if span.kind == b"moov" && state.representations.is_empty() {
                        self.start_input(input)?;
                    }
                }
                b"styp" | b"prft" => self.inputs[input].pending.extend_from_slice(whole),
                b"moof" => {
                    let track = self.fragment_track(input, span.payload)?;
                    let state = &mut self.inputs[input];
                    state.current = Some(track);
                    let mut run = core::mem::take(&mut state.pending);
                    run.extend_from_slice(whole);
                    runs.push((track, run));
                }
                _ => {
                    let state = &mut self.inputs[input];
                    match (state.current, runs.last_mut()) {
                        (Some(_), Some((_, run))) => run.extend_from_slice(whole),
                        (Some(track), None) => runs.push((track, whole.to_vec())),
                        (None, _) => state.pending.extend_from_slice(whole),
                    }
                }
            }
        }
        if consumed != bytes.len() {
            return Err(G2gError::CapsMismatch);
        }
        for (track, run) in runs {
            let resolved_cues = self.note_media_lag(input, track, &run, pts_ns)?;
            self.admit(RepresentationIndex { input, track }, MediaRun::Fmp4(run))?;
            if resolved_cues {
                self.release_held()?;
            }
        }
        Ok(())
    }

    // returns whether cues waited for it, and the frame's PTS is its first sample's
    fn note_media_lag(
        &mut self,
        input: usize,
        track: usize,
        run: &[u8],
        pts_ns: u64,
    ) -> Result<bool, G2gError> {
        let state = &mut self.inputs[input];
        let timeline = state.representations[track].track.timeline();
        let Some(moof) = find_box(run, b"moof") else {
            return Ok(false);
        };
        let Some(times) = fragment_info(moof, run.len())?.sample_times else {
            return Ok(false);
        };
        let first_ns = ticks_to_ns(timeline.presentation_time(times.first), timeline.timescale);
        let media_lag_ns = i128::from(pts_ns) - i128::from(first_ns);
        state.media_lag_ns = Some(media_lag_ns);
        let early_cues = core::mem::take(&mut state.early_cues);
        for cue in &early_cues {
            self.schedule_cue(&cue.section, cue.pts_ns, media_lag_ns);
        }
        Ok(!early_cues.is_empty())
    }

    fn schedule_cue(&mut self, section: &[u8], pts_ns: u64, media_lag_ns: i128) {
        self.splices.add_cue(section, pts_ns, media_lag_ns);
        if !self.splice_periods {
            self.splices.cancel_all();
        }
    }

    fn note_cue(&mut self, input: usize, section: &[u8], pts_ns: u64) -> Result<(), G2gError> {
        let lead_is_live = self
            .splices
            .lead_input
            .is_some_and(|lead| !self.inputs[lead].upstream_ended);
        if !lead_is_live {
            self.splices.lead_input = Some(input);
        }
        match self.inputs[input].media_lag_ns {
            Some(media_lag_ns) => self.schedule_cue(section, pts_ns, media_lag_ns),
            None => self.inputs[input].early_cues.push(EarlyCue {
                section: section.to_vec(),
                pts_ns,
            }),
        }
        // a cancelled splice frees the media that waited for it
        self.release_held()
    }

    // a tile set's base decides for its tiles
    fn decides_periods(&self, index: RepresentationIndex) -> bool {
        self.splices.lead_input == Some(index.input)
            && self
                .representation_state(index)
                .track
                .dependency_id
                .is_none()
    }

    fn must_hold(&self, index: RepresentationIndex, run: &MediaRun) -> Result<bool, G2gError> {
        let state = self.representation_state(index);
        if !state.held.is_empty() || self.inputs.iter().any(|i| !i.early_cues.is_empty()) {
            return Ok(true);
        }
        let splice_ns = self.splices.next_splice_ns();
        let latest_cut_ns = match state.track.entry {
            SampleEntryInfo::Video { .. } => None,
            _ => self.latest_video_cut_ns(),
        };
        if splice_ns.or(latest_cut_ns).is_none() {
            return Ok(false);
        }
        let timeline = state.track.timeline();
        let Some(span) = run.presented(&timeline)? else {
            return Ok(false);
        };
        let passes = |ticks: u64, limit_ns: Option<u64>| {
            limit_ns.is_some_and(|limit_ns| {
                ticks_to_ns(ticks, timeline.timescale) > limit_ns + SPLICE_TOLERANCE_NS
            })
        };
        // a cue can last for several segments, and waiting for its end shows it late
        let reached = if state.track.is_text() {
            span.start
        } else {
            span.end
        };
        Ok(passes(span.end, splice_ns) || passes(reached, latest_cut_ns))
    }

    // the latest its open segment can end without the next one starting a new Period
    fn latest_cut_ns(&self, index: RepresentationIndex) -> Option<u64> {
        let state = self.representation_state(index);
        let decides = self.low_latency
            && self.minimum_update_period_ms > 0
            && matches!(state.track.entry, SampleEntryInfo::Video { .. })
            && state.track.dependency_id.is_none()
            && state.period + 1 == self.splices.period_count();
        let grid = state.chunks.grid(state.period).filter(|_| decides)?;
        Some(grid.latest_start_ns(
            self.period_start(state.period),
            state.next_number + 1,
            state.track.timescale,
        ))
    }

    // the other inputs wait there, since only the next video keyframe tells whether a new Period starts
    fn latest_video_cut_ns(&self) -> Option<u64> {
        self.representation_indices()
            .filter(|index| !self.inputs[index.input].upstream_ended)
            .filter_map(|index| self.latest_cut_ns(index))
            .min()
    }

    // feeds the media ahead of `sample`, and returns the rest
    fn start_period(
        &mut self,
        index: RepresentationIndex,
        run: MediaRun,
        sample: SyncSample,
    ) -> Result<MediaRun, G2gError> {
        self.splices.start_period(MediaTime {
            ticks: sample.presentation_time,
            timescale: self.representation_state(index).track.timescale,
        });
        let MediaRun::Fmp4(fragment) = run else {
            return Ok(run);
        };
        let split = split_fragment(fragment, sample.index)?;
        if !split.before.is_empty() {
            self.feed(index, MediaRun::Fmp4(split.before))?;
        }
        Ok(MediaRun::Fmp4(split.after))
    }

    // a new Period starts at the lead input's first keyframe at or after the splice time, and media of the other inputs past the splice time waits for it
    fn admit(&mut self, index: RepresentationIndex, mut run: MediaRun) -> Result<(), G2gError> {
        let decides = self.decides_periods(index);
        if !decides && self.must_hold(index, &run)? {
            self.inputs[index.input].representations[index.track]
                .held
                .push_back(run);
            return Ok(());
        }
        let timeline = self.representation_state(index).track.timeline();
        let mut started = false;
        let video_cut_ns = self.latest_video_cut_ns();
        if let Some(latest_ns) = self.latest_cut_ns(index) {
            if let Some(sample) = run.sync_sample_at_or_after(latest_ns, &timeline)? {
                run = self.start_period(index, run, sample)?;
                started = true;
            }
        }
        while let Some(splice_ns) = self.splices.next_splice_ns().filter(|_| decides) {
            // an input that is already past the splice time cannot be cut there
            let earliest_ns = self
                .representation_indices()
                .filter(|&other| other != index)
                .map(|other| self.representation_state(other).fed_end_ns)
                .fold(splice_ns, u64::max)
                .saturating_sub(SPLICE_TOLERANCE_NS);
            let Some(sample) = run.sync_sample_at_or_after(earliest_ns, &timeline)? else {
                break;
            };
            run = self.start_period(index, run, sample)?;
            started = true;
        }
        self.feed(index, run)?;
        if started || self.latest_video_cut_ns() != video_cut_ns {
            self.release_held()?;
        }
        Ok(())
    }

    fn release_held(&mut self) -> Result<(), G2gError> {
        for index in self.representation_indices().collect::<Vec<_>>() {
            let state = &mut self.inputs[index.input].representations[index.track];
            for run in core::mem::take(&mut state.held) {
                self.admit(index, run)?;
            }
        }
        for input in 0..self.inputs.len() {
            let state = &self.inputs[input];
            let drained = state.representations.iter().all(|r| r.held.is_empty());
            if state.upstream_ended && !state.ended && drained {
                self.finish_input(input)?;
            }
        }
        Ok(())
    }

    fn feed(&mut self, index: RepresentationIndex, run: MediaRun) -> Result<(), G2gError> {
        let state = &mut self.inputs[index.input].representations[index.track];
        let timeline = state.track.timeline();
        if let Some(presented) = run.presented(&timeline)? {
            state.first_start_ticks.get_or_insert(presented.start);
            state.fed_end_ns = ticks_to_ns(presented.end, timeline.timescale);
        }
        match run {
            MediaRun::Fmp4(fragment) => self.feed_fragment(index, fragment),
            MediaRun::MpegTs(frame) => self.feed_ts_frame(index, frame),
        }
    }

    // cuts at every Period start the fragment reaches, and between those by target-duration
    fn feed_fragment(
        &mut self,
        index: RepresentationIndex,
        mut run: Vec<u8>,
    ) -> Result<(), G2gError> {
        let timeline = self.representation_state(index).track.timeline();
        loop {
            let next_period = self.representation_state(index).period + 1;
            let Some(start) = self.splices.period_start(next_period) else {
                break;
            };
            let start_ticks = start.ticks_in(timeline.timescale);
            let Some(sample) = sync_sample_at_or_after(&run, start_ticks, &timeline)? else {
                break;
            };
            let split = split_fragment(run, sample.index)?;
            if !split.before.is_empty() {
                self.segment(index, &split.before)?;
            }
            run = split.after;
            self.finish_segment(index)?;
            self.inputs[index.input].representations[index.track].period = next_period;
            if self.profile == DashProfile::OnDemand {
                self.create_staged_segments(&self.representation_state(index).track, next_period)?;
            }
        }
        self.segment(index, &run)
    }

    fn segment(&mut self, index: RepresentationIndex, run: &[u8]) -> Result<(), G2gError> {
        let target_ns = self.target_duration_ns();
        let track = &self.representation_state(index).track;
        let low_latency = self.sends_chunks(track);
        let whole_cues = self.low_latency && track.is_text();
        let sends_route_chunks = self.sends_route_chunks() && !whole_cues;
        let input = &mut self.inputs[index.input];
        let segmenter = &mut input.fmp4_segmenters[index.track];
        let mut route_chunk = None;
        let closed = if low_latency || sends_route_chunks {
            let state = &mut input.representations[index.track];
            if low_latency {
                // aac frames do not fill a segment exactly, so cuts counted from the last cut drift
                let grid = state.chunks.grid(state.period);
                segmenter.cut_next_at(grid.map(|grid| grid.start_ticks(state.next_number + 1)));
            }
            let opens_first_segment = segmenter.open_start_ticks().is_none();
            let ticks_before = segmenter.open_duration_ticks();
            let closed = segmenter.push(run, target_ns)?;
            let open_ticks = segmenter.open_duration_ticks();
            let chunk_ticks = if closed.is_empty() {
                open_ticks - ticks_before
            } else {
                open_ticks
            };
            if let Some(start_ticks) = segmenter.open_start_ticks() {
                let chunk = MediaChunk {
                    end_ticks: start_ticks.saturating_add(open_ticks),
                    duration_ticks: chunk_ticks,
                };
                if low_latency {
                    state.chunks.chunk_arrived(
                        unix_now(),
                        chunk.end_ticks,
                        chunk.duration_ticks,
                        state.track.timescale,
                    );
                }
                route_chunk = sends_route_chunks.then_some(chunk);
            }
            if low_latency {
                let segment_start = segmenter.open_start_ticks();
                let opens_segment = opens_first_segment || !closed.is_empty();
                let mut chunk = run.to_vec();
                self.insert_chunk_events(index, &mut chunk, opens_segment, segment_start);
                self.publish_chunk(index, &chunk, !closed.is_empty())?;
            }
            closed
        } else {
            segmenter.push(run, target_ns)?
        };
        for segment in closed {
            self.close_segment(index, segment, SegmentEnd::Keyframe)?;
        }
        if whole_cues {
            // the next cue can be minutes away
            return self.finish_segment(index);
        }
        match route_chunk {
            Some(chunk) => self.send_route_chunk(index, run, chunk),
            None => Ok(()),
        }
    }

    fn sends_chunks(&self, track: &RepresentationTrack) -> bool {
        self.low_latency && !track.is_text()
    }

    #[cfg(feature = "route")]
    fn sends_route_chunks(&self) -> bool {
        self.route_low_latency() && self.route_sender.is_some()
    }

    #[cfg(not(feature = "route"))]
    fn sends_route_chunks(&self) -> bool {
        false
    }

    // the Periods and AdaptationSets of the media sent, known once every input has its tracks
    #[cfg(feature = "route")]
    fn name_route_components(&mut self) -> Result<(), G2gError> {
        let every_input_started = self.inputs.iter().all(|i| !i.representations.is_empty());
        if !self.route.sends_mabr() || !every_input_started {
            return Ok(());
        }
        let mut components = Vec::new();
        for (set, members) in self.adaptation_set_members().iter().enumerate() {
            for &index in members {
                let state = self.representation_state(index);
                let listed = state.listed.iter().map(|segment| segment.period);
                let periods: BTreeSet<usize> = listed.chain([state.period]).collect();
                components.extend(periods.into_iter().map(|period| {
                    crate::mabrsender::ServiceComponent {
                        period_id: period_id(period),
                        adaptation_set_id: adaptation_set_id(set),
                        representation_id: state.track.id.clone(),
                    }
                }));
            }
        }
        match &mut self.route_sender {
            Some(sender) => sender.set_components(components),
            None => Ok(()),
        }
    }

    #[cfg(feature = "route")]
    fn send_route_chunk(
        &mut self,
        index: RepresentationIndex,
        bytes: &[u8],
        chunk: MediaChunk,
    ) -> Result<(), G2gError> {
        self.name_route_components()?;
        let state = &self.inputs[index.input].representations[index.track];
        let sender = self.route_sender.as_mut().ok_or(G2gError::NotConfigured)?;
        let timescale = state.track.timescale;
        let start_ticks = chunk.end_ticks - chunk.duration_ticks;
        sender.send_chunk(
            &state.track.id,
            crate::routesender::RouteSegment {
                name: state.track.segment_name(state.next_number),
                number: state.next_number,
                bytes,
                start_ns: ticks_to_ns(start_ticks, timescale),
                duration_ns: ticks_to_ns(chunk.duration_ticks, timescale),
            },
        )
    }

    #[cfg(not(feature = "route"))]
    fn send_route_chunk(
        &mut self,
        _index: RepresentationIndex,
        _bytes: &[u8],
        _chunk: MediaChunk,
    ) -> Result<(), G2gError> {
        Err(G2gError::NotConfigured)
    }

    fn target_duration_ns(&self) -> u64 {
        self.target_duration_secs.saturating_mul(1_000_000_000)
    }

    // the keyframe that reaches a Period start opens a segment whatever the target-duration
    fn feed_ts_frame(
        &mut self,
        index: RepresentationIndex,
        mut frame: TsFrame,
    ) -> Result<(), G2gError> {
        let RepresentationIndex { input, track } = index;
        let mut period = self.inputs[input].representations[track].period;
        let timescale = self.representation_state(index).track.timescale;
        while let Some(start) = self.splices.period_start(period + 1) {
            if !frame.timing.keyframe
                || ns_to_ticks(frame.timing.pts_ns, timescale) < start.ticks_in(timescale)
            {
                break;
            }
            period += 1;
        }
        let starts_period = period != self.inputs[input].representations[track].period;
        let state = &self.inputs[input].representations[track];
        let grid = state.chunks.grid(period).filter(|_| self.low_latency);
        let target_ns = match grid {
            _ if starts_period => 0,
            Some(grid) => {
                let cut_ns = ticks_to_ns(grid.start_ticks(state.next_number + 1), timescale);
                let middle_ns = frame
                    .timing
                    .pts_ns
                    .saturating_add(frame.timing.duration_ns / 2);
                if middle_ns >= cut_ns {
                    0
                } else {
                    u64::MAX
                }
            }
            None => self.target_duration_ns(),
        };
        let Some(ts) = &mut self.inputs[input].mpeg_ts else {
            return Err(G2gError::NotConfigured);
        };
        let opens_first_segment = ts.open_start_ticks().is_none();
        let closed = ts
            .segment(&frame, target_ns)
            .map_err(|reason| self.input_refusal(input, reason))?;
        if self.low_latency {
            let segment_start = self.inputs[input]
                .mpeg_ts
                .as_ref()
                .and_then(TsInput::open_start_ticks);
            let presented = frame.presented(timescale);
            self.inputs[input].representations[track]
                .chunks
                .chunk_arrived(
                    frame.arrived_unix,
                    presented.end,
                    presented.end - presented.start,
                    timescale,
                );
            let opens_segment = opens_first_segment || closed.is_some();
            self.insert_chunk_events(index, &mut frame.bytes, opens_segment, segment_start);
            self.publish_chunk(index, &frame.bytes, closed.is_some())?;
        }
        if let Some(segment) = closed {
            let end = if starts_period {
                SegmentEnd::PeriodOrStream
            } else {
                SegmentEnd::Keyframe
            };
            self.close_segment(index, segment, end)?;
        }
        self.inputs[input].representations[track].period = period;
        Ok(())
    }

    fn finish_segment(&mut self, index: RepresentationIndex) -> Result<(), G2gError> {
        self.complete_growing_file(index);
        let state = &mut self.inputs[index.input];
        let open = match &mut state.mpeg_ts {
            Some(ts) => ts
                .finish_segment()
                .map_err(|reason| self.input_refusal(index.input, reason))?,
            None => state.fmp4_segmenters[index.track].finish(),
        };
        match open {
            Some(segment) => self.close_segment(index, segment, SegmentEnd::PeriodOrStream),
            None => Ok(()),
        }
    }

    fn end(&mut self, input: usize) -> Result<(), G2gError> {
        if let Some(ts) = &mut self.inputs[input].mpeg_ts {
            ts.finish_probe()
                .map_err(|reason| self.input_refusal(input, reason))?;
            self.admit_ts_frames(input)?;
        }
        self.inputs[input].upstream_ended = true;
        self.inputs[input].early_cues.clear();
        if self.splices.lead_input == Some(input) {
            self.splices.cancel_all();
        }
        self.release_held()
    }

    fn finish_input(&mut self, input: usize) -> Result<(), G2gError> {
        for track in 0..self.inputs[input].representations.len() {
            let index = RepresentationIndex { input, track };
            self.finish_segment(index)?;
            if self.low_latency {
                let state = self.representation_state(index);
                self.withdraw(&state.track.segment_name(state.next_number));
            }
        }
        self.inputs[input].ended = true;
        if !self.inputs.iter().all(|state| state.ended) {
            return Ok(());
        }
        if self.profile == DashProfile::OnDemand {
            for index in self.representation_indices().collect::<Vec<_>>() {
                let state = self.representation_state(index);
                let periods: BTreeSet<usize> = state.listed.iter().map(|s| s.period).collect();
                for period in periods {
                    self.write_on_demand_file(index, period)?;
                }
            }
        }
        self.write_manifest()
    }
}

impl MediaRun {
    // `None` without a moof, the rest of a fragment whose moof came in an earlier frame
    fn presented(&self, track: &TrackTimeline) -> Result<Option<core::ops::Range<u64>>, G2gError> {
        match self {
            MediaRun::Fmp4(fragment) => {
                let Some(moof) = find_box(fragment, b"moof") else {
                    return Ok(None);
                };
                Ok(fragment_info(moof, fragment.len())?.presented(track))
            }
            MediaRun::MpegTs(frame) => Ok(Some(frame.presented(track.timescale))),
        }
    }

    fn sync_sample_at_or_after(
        &self,
        media_ns: u64,
        track: &TrackTimeline,
    ) -> Result<Option<SyncSample>, G2gError> {
        match self {
            MediaRun::Fmp4(fragment) => {
                sync_sample_at_or_after(fragment, ns_to_ticks(media_ns, track.timescale), track)
            }
            MediaRun::MpegTs(TsFrame { timing, .. }) => Ok((timing.keyframe
                && timing.pts_ns >= media_ns)
                .then(|| SyncSample {
                    index: 0,
                    presentation_time: ns_to_ticks(timing.pts_ns, track.timescale),
                })),
        }
    }
}

// ISO/IEC 23009-1 UTCTiming scheme: an HTTP GET returning an xs:dateTime
const UTC_TIMING_HTTP_XSDATE: &str = "urn:mpeg:dash:utc:http-xsdate:2014";

// ISO/IEC 23009-1 AdaptationSet@contentType
pub(crate) fn content_type(entry: &SampleEntryInfo) -> &'static str {
    match entry {
        SampleEntryInfo::Video { .. } => "video",
        SampleEntryInfo::Audio { .. } => "audio",
        SampleEntryInfo::Text { .. } => "text",
    }
}

fn period_id(period: usize) -> String {
    alloc::format!("{period}")
}

// counted over the whole presentation from 1, as GPAC's dasher does, so a set keeps its id in every Period
fn adaptation_set_id(set: usize) -> u32 {
    set as u32 + 1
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

const CMAF_CAPS: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::IsoBmff,
};
const MPEG_TS_CAPS: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::MpegTs,
};
const ACCEPTED_CAPS: [Caps; 2] = [CMAF_CAPS, MPEG_TS_CAPS];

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
        self.inputs.len()
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if !ACCEPTED_CAPS.contains(upstream_caps) {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::from_alternatives(Vec::from(ACCEPTED_CAPS)))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        if !ACCEPTED_CAPS.contains(absolute_caps) {
            return Err(G2gError::CapsMismatch);
        }
        let on_demand = self.profile == DashProfile::OnDemand;
        let mpeg_ts = *absolute_caps == MPEG_TS_CAPS;
        if mpeg_ts && on_demand {
            return Err(self.input_refusal(
                input,
                "profile=on-demand takes CMAF only: MPEG-TS segments need profile=live",
            ));
        }
        if let Some(reason) = self.low_latency_refusal() {
            return Err(self.input_refusal(input, reason));
        }
        if let Some(reason) = self.route_refusal(mpeg_ts) {
            return Err(self.input_refusal(input, reason));
        }
        if mpeg_ts != self.inputs[input].mpeg_ts.is_some() {
            if !self.inputs[input].representations.is_empty() {
                return Err(self.input_refusal(input, "the container changed mid-stream"));
            }
            self.inputs[input].mpeg_ts = mpeg_ts.then(TsInput::default);
            // MPEG-TS media time is the pipeline's
            self.inputs[input].media_lag_ns = mpeg_ts.then_some(0);
        }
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
        if self.route.enabled() && self.route_sender.is_none() {
            self.route_sender = Some(self.route_sender()?);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(CMAF_CAPS)
    }

    fn is_terminal(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "DASH sink",
            "Sink/File",
            "Segments CMAF track files or MPEG-TS and writes a DASH MPD",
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
            let handled = match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    match self.inputs[input].mpeg_ts {
                        Some(_) => self.push_ts(input, slice, frame.timing),
                        None => self.push(input, slice, frame.timing.pts_ns),
                    }
                }
                PipelinePacket::SpliceInfo(frame)
                    if self.splice_periods || self.scte35 != Scte35Signalling::None =>
                {
                    let section = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    self.note_cue(input, section, frame.timing.pts_ns)
                }
                PipelinePacket::Eos => self.end(input),
                PipelinePacket::CapsChanged(caps) => {
                    let configured = match self.inputs[input].mpeg_ts {
                        Some(_) => MPEG_TS_CAPS,
                        None => CMAF_CAPS,
                    };
                    if caps != configured {
                        return Err(G2gError::CapsMismatch);
                    }
                    Ok(())
                }
                _ => Ok(()),
            };
            handled?;
            #[cfg(feature = "route")]
            if self.inputs.iter().all(|state| state.ended) {
                if let Some(sender) = self.route_sender.take() {
                    sender.finish().await?;
                }
            } else if let Some(sender) = &mut self.route_sender {
                sender.wait_for_room().await?;
            }
            Ok(())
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
            "low-latency" => self.low_latency = value.as_bool().ok_or(PropError::Type)?,
            "target-latency" => {
                let target_ms = value.as_uint().ok_or(PropError::Type)?;
                self.target_latency_ms = u32::try_from(target_ms).map_err(|_| PropError::Value)?;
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
            "splice-periods" => self.splice_periods = value.as_bool().ok_or(PropError::Type)?,
            "profile" => {
                self.profile = match value.as_str().ok_or(PropError::Type)? {
                    "live" => DashProfile::Live,
                    "on-demand" => DashProfile::OnDemand,
                    _ => return Err(PropError::Value),
                }
            }
            "scte-35" => {
                self.scte35 = match value.as_str().ok_or(PropError::Type)? {
                    "none" => Scte35Signalling::None,
                    "xmlbin" => Scte35Signalling::XmlBin,
                    "inband" => Scte35Signalling::Inband,
                    "all" => Scte35Signalling::All,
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
            _ => return self.route.set_property(name, &value),
            #[cfg(not(feature = "route"))]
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
            "low-latency" => Some(PropValue::Bool(self.low_latency)),
            "target-latency" => Some(PropValue::Uint(u64::from(self.target_latency_ms))),
            "dynamic" => Some(PropValue::Bool(self.dynamic)),
            "minimum-update-period" => Some(PropValue::Uint(self.minimum_update_period_ms)),
            "suggested-presentation-delay" => {
                Some(PropValue::Uint(self.suggested_presentation_delay_ms))
            }
            "utc-timing-url" => Some(PropValue::Str(self.utc_timing_url.clone())),
            "widevine-license-url" => Some(PropValue::Str(self.widevine_license_url.clone())),
            "playready-license-url" => Some(PropValue::Str(self.playready_license_url.clone())),
            "max-files" => Some(PropValue::Uint(self.max_files)),
            "splice-periods" => Some(PropValue::Bool(self.splice_periods)),
            "scte-35" => Some(PropValue::Str(String::from(match self.scte35 {
                Scte35Signalling::None => "none",
                Scte35Signalling::XmlBin => "xmlbin",
                Scte35Signalling::Inband => "inband",
                Scte35Signalling::All => "all",
            }))),
            "profile" => Some(PropValue::Str(String::from(match self.profile {
                DashProfile::Live => "live",
                DashProfile::OnDemand => "on-demand",
            }))),
            #[cfg(feature = "http-server")]
            "http-address" => Some(PropValue::Str(self.http_address.clone())),
            #[cfg(feature = "http-server")]
            "http-port" => Some(PropValue::Uint(u64::from(self.http_port.unwrap_or(0)))),
            #[cfg(feature = "route")]
            _ => self.route.get_property(name),
            #[cfg(not(feature = "route"))]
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
        "low-latency",
        PropKind::Bool,
        "write availabilityTimeOffset and serve each segment chunk by chunk while it is being written (needs dynamic, http-port, and chunk-duration on an mp4mux)",
    )
    .with_default("false"),
    PropertySpec::new(
        "target-latency",
        PropKind::Uint,
        "latency from the encoder to the screen that low-latency players aim for, milliseconds, written as the ServiceDescription's Latency (0 = not written, needs utc-timing-url)",
    )
    .with_default("0")
    .with_range("0", "4294967295"),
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
    PropertySpec::new(
        "splice-periods",
        PropKind::Bool,
        "start a new Period at each SCTE-35 splice point arriving with the video, on its next keyframe",
    )
    .with_default("false"),
    PropertySpec::new(
        "scte-35",
        PropKind::Str,
        "where the SCTE-35 sections arriving with the video go. none: dropped; xmlbin: an EventStream in the MPD; inband: emsg boxes in the video segments; all: both",
    )
    .with_default("none"),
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
    crate::routesettings::PROTOCOL_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ADDRESS_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::PORT_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::LOW_LATENCY_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::TTL_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::MULTICAST_IFACE_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::MABR_SERVICE_ID_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::MABR_REPAIR_URLS_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_SERVICE_ID_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_SERVICE_NAME_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_BSID_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_GLOBAL_SERVICE_ID_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_SERVICE_CATEGORY_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_MAJOR_CHANNEL_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_MINOR_CHANNEL_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_UTC_OFFSET_PROPERTY,
    #[cfg(feature = "route")]
    crate::routesettings::ATSC_DAYLIGHT_SAVING_PROPERTY,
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
