// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ops::Range;

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::log::Target;
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{g2g_warn, ByteStreamEncoding, G2gError};

use crate::cenc::{parse_pssh_boxes, PLAYREADY_SYSTEM_ID};
use crate::dashsink::{content_protections, content_type, drm_system_protection};
use crate::dataurisrc::decode_data_uri;
use crate::fetch::{get_text, resolve_url, MAX_MANIFEST_BYTES};
use crate::fmp4::{moof_samples, parse_all_tracks, FragmentStarts, TrackKind};
use crate::fmp4segment::segment_bits_per_second;
use crate::hls::{
    parse, HlsError, InitSegment, KeyMethod, MasterPlaylist, MediaPlaylist, MediaType, Playlist,
    Segment, SegmentKey,
};
use crate::hlsmultivariantsink::TsCodecProbe;
use crate::hlssink::PLAYREADY_KEY_FORMAT;
use crate::hlssrc::media_bytes;
use crate::mp4box::{boxes, find_box, sample_entries, sample_entry_info, SampleEntryInfo};
use crate::mpd::{
    AdaptationSet, ContentProtection, Mpd, Period, PropertyDescriptor, Representation, SegmentList,
    SegmentSource, SegmentUrl, TimelineEntry, TimelineRepeat,
};
use crate::mpegts::{ticks_90khz_to_ns, PES_CLOCK_HZ};
use crate::subparse::{block_timestamp_offset, WEBVTT_HEADER};
use crate::textencoding::uuid_bytes;
use crate::tsdemux::demux_segment;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HlsToMpdError {
    pub url: String,
    pub reason: HlsToMpdFailure,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum HlsToMpdFailure {
    Fetch(G2gError),
    NotALocation,
    ControlCharacter,
    MalformedPlaylist(HlsError),
    NestedMultivariantPlaylist,
    NoVariants,
    TooManyPlaylists,
    Live,
    Encrypted,
    KeyChange,
    CutFragment,
    NoSegments,
    SegmentWithoutFile,
    SegmentWithoutDuration,
    EmptyByteRange,
    PeriodsDiffer,
    UnsupportedMedia,
    CuesBeforePeriodStart,
}

impl core::fmt::Display for HlsToMpdError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: ", self.url)?;
        f.write_str(match &self.reason {
            HlsToMpdFailure::Fetch(error) => return write!(f, "{error:?}"),
            HlsToMpdFailure::MalformedPlaylist(error) => {
                return write!(f, "malformed playlist: {error:?}")
            }
            HlsToMpdFailure::NotALocation => "neither a URL nor a file path",
            HlsToMpdFailure::ControlCharacter => "a control character in the playlist",
            HlsToMpdFailure::NestedMultivariantPlaylist => {
                "a multivariant playlist where a media playlist belongs"
            }
            HlsToMpdFailure::NoVariants => "no variant or rendition playlist with audio or video",
            HlsToMpdFailure::TooManyPlaylists => "too many variant and rendition playlists",
            HlsToMpdFailure::Live => "a live playlist, convert it once it has EXT-X-ENDLIST",
            HlsToMpdFailure::Encrypted => {
                "whole-segment AES-128 or MPEG-TS SAMPLE-AES, which DASH players do not read, or keys for an unencrypted init segment"
            }
            HlsToMpdFailure::KeyChange => {
                "EXT-X-KEY changes while the init segment names one key id for every segment"
            }
            HlsToMpdFailure::CutFragment => "a byte range that ends inside an fMP4 mdat box",
            HlsToMpdFailure::NoSegments => "no segments",
            HlsToMpdFailure::SegmentWithoutFile => {
                "an EXT-X-GAP or unfinished segment, which has no file to point at"
            }
            HlsToMpdFailure::SegmentWithoutDuration => "a segment with no duration",
            HlsToMpdFailure::EmptyByteRange => "a byte range that is empty or too large",
            HlsToMpdFailure::PeriodsDiffer => {
                "its EXT-X-DISCONTINUITY and EXT-X-MAP changes do not match the first playlist's"
            }
            HlsToMpdFailure::UnsupportedMedia => {
                "neither fMP4, MPEG-TS nor WebVTT with codecs DASH can name"
            }
            HlsToMpdFailure::CuesBeforePeriodStart => {
                "X-TIMESTAMP-MAP puts cue time 0 after the start of the media"
            }
        })
    }
}

impl std::error::Error for HlsToMpdError {}

fn failure(url: &str, reason: HlsToMpdFailure) -> HlsToMpdError {
    HlsToMpdError {
        url: String::from(url),
        reason,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RenditionTrack {
    name: String,
    language: Option<String>,
}

#[derive(Debug)]
struct SourcePlaylist {
    url: String,
    base_url: Option<String>,
    // `None` for a playlist no `EXT-X-STREAM-INF` lists
    bandwidth: Option<u64>,
    // `None` for a variant
    rendition: Option<RenditionTrack>,
    kind: PlaylistKind,
    media: MediaPlaylist,
    // the segments of each Period
    periods: Vec<Range<usize>>,
}

#[derive(Debug)]
struct ListedPlaylist {
    uri: String,
    bandwidth: Option<u64>,
    rendition: Option<RenditionTrack>,
    kind: PlaylistKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlaylistKind {
    AudioVideo,
    Subtitles,
    IFrames,
}

// a playlist listed under several groups is one Representation
fn listed_playlists(master: &MasterPlaylist) -> Vec<ListedPlaylist> {
    let mut renditions: Vec<_> = master
        .renditions
        .iter()
        .filter(|rendition| rendition.media_type != MediaType::ClosedCaptions)
        .filter_map(|rendition| Some((rendition, rendition.uri.as_ref()?)))
        .collect();
    // DASH players start on the first AdaptationSet of a kind
    renditions.sort_by_key(|(rendition, _)| !rendition.default);
    let mut listed: Vec<ListedPlaylist> = Vec::new();
    for variant in &master.variants {
        if renditions.iter().any(|(_, uri)| **uri == variant.uri) {
            continue;
        }
        match listed.iter_mut().find(|entry| entry.uri == variant.uri) {
            // BANDWIDTH counts the renditions too, so the lowest is nearest the variant's
            Some(entry) => entry.bandwidth = entry.bandwidth.min(Some(variant.bandwidth)),
            None => listed.push(ListedPlaylist {
                uri: variant.uri.clone(),
                bandwidth: Some(variant.bandwidth),
                rendition: None,
                kind: PlaylistKind::AudioVideo,
            }),
        }
    }
    for (rendition, uri) in renditions {
        if listed.iter().any(|entry| entry.uri == *uri) {
            continue;
        }
        listed.push(ListedPlaylist {
            uri: uri.clone(),
            bandwidth: None,
            rendition: Some(RenditionTrack {
                name: rendition.name.clone(),
                language: rendition.language.clone(),
            }),
            kind: match rendition.media_type {
                MediaType::Subtitles => PlaylistKind::Subtitles,
                _ => PlaylistKind::AudioVideo,
            },
        });
    }
    for variant in &master.i_frame_variants {
        if listed.iter().any(|entry| entry.uri == variant.uri) {
            continue;
        }
        listed.push(ListedPlaylist {
            uri: variant.uri.clone(),
            bandwidth: Some(variant.bandwidth),
            rendition: None,
            kind: PlaylistKind::IFrames,
        });
    }
    listed
}

fn directory(uri: &str) -> Option<String> {
    let path_end = uri.find(['?', '#']).unwrap_or(uri.len());
    let slash = uri[..path_end].rfind('/')?;
    Some(String::from(&uri[..=slash]))
}

// a byte range `dash_range` can write
fn valid_byte_range(range: Option<crate::hls::ByteRange>) -> bool {
    range.is_none_or(|range| range.length > 0 && range.offset.checked_add(range.length).is_some())
}

fn check_convertible(media: &MediaPlaylist) -> Result<(), HlsToMpdFailure> {
    if !media.end_list {
        return Err(HlsToMpdFailure::Live);
    }
    if media.segments.is_empty() {
        return Err(HlsToMpdFailure::NoSegments);
    }
    for segment in &media.segments {
        let sample_encrypted_fmp4 = segment.map.is_some()
            && segment
                .keys
                .iter()
                .all(|key| key.method != KeyMethod::Aes128);
        if !segment.keys.is_empty() && !sample_encrypted_fmp4 {
            return Err(HlsToMpdFailure::Encrypted);
        }
        if segment.gap || segment.incomplete() {
            return Err(HlsToMpdFailure::SegmentWithoutFile);
        }
        if segment.duration_ms == 0 {
            return Err(HlsToMpdFailure::SegmentWithoutDuration);
        }
        let map_range = segment.map.as_ref().and_then(|map| map.byte_range);
        if !valid_byte_range(segment.byte_range) || !valid_byte_range(map_range) {
            return Err(HlsToMpdFailure::EmptyByteRange);
        }
    }
    Ok(())
}

// a DASH Representation has one init segment and one media timeline per Period
fn period_ranges(segments: &[Segment]) -> Vec<Range<usize>> {
    let mut starts = Vec::from([0]);
    starts.extend((1..segments.len()).filter(|&index| {
        segments[index].discontinuity || segments[index].map != segments[index - 1].map
    }));
    let ends = starts.iter().skip(1).copied().chain([segments.len()]);
    starts
        .iter()
        .zip(ends)
        .map(|(&start, end)| start..end)
        .collect()
}

fn total_ms(segments: &[Segment]) -> u64 {
    segments
        .iter()
        .map(|segment| u64::from(segment.duration_ms))
        .sum()
}

#[derive(Debug)]
struct PeriodMedia {
    mime_type: &'static str,
    // `None` for tracks of more than one kind
    content_type: Option<&'static str>,
    tracks: Vec<SampleEntryInfo>,
    protections: Vec<ContentProtection>,
    first_segment_len: usize,
    start: MediaStart,
}

#[derive(Debug, Clone, Copy)]
enum MediaStart {
    // of the video track if there is one, since packagers cut segments and time EXTINF on it
    FirstPresentationNs(u64),
    // WebVTT: added to a cue time, the time on the media timeline
    CueOffsetNs(i64),
}

impl PeriodMedia {
    fn has_video(&self) -> bool {
        self.tracks
            .iter()
            .any(|track| matches!(track, SampleEntryInfo::Video { .. }))
    }

    fn codecs(&self) -> Vec<&str> {
        self.tracks
            .iter()
            .map(|track| match track {
                SampleEntryInfo::Video { codecs, .. }
                | SampleEntryInfo::Audio { codecs, .. }
                | SampleEntryInfo::Text { codecs } => codecs.as_str(),
            })
            .collect()
    }

    fn codec_families(&self) -> Vec<&str> {
        self.codecs()
            .into_iter()
            .filter_map(|codecs| codecs.split('.').next())
            .collect()
    }
}

fn single_content_type(tracks: &[SampleEntryInfo]) -> Option<&'static str> {
    let first = content_type(tracks.first()?);
    tracks
        .iter()
        .all(|track| content_type(track) == first)
        .then_some(first)
}

fn fmp4_media(
    init: &[u8],
    segment: &[u8],
    segment_offset: u64,
) -> Result<PeriodMedia, HlsToMpdFailure> {
    let unsupported = |_: G2gError| HlsToMpdFailure::UnsupportedMedia;
    let headers = parse_all_tracks(init).map_err(unsupported)?;
    let moov = find_box(init, b"moov").ok_or(HlsToMpdFailure::UnsupportedMedia)?;
    let mut tracks = Vec::new();
    let mut protections = Vec::new();
    for (_, trak) in boxes(moov).filter(|(kind, _)| *kind == b"trak") {
        let entries = sample_entries(trak).ok_or(HlsToMpdFailure::UnsupportedMedia)?;
        tracks.push(sample_entry_info(entries).map_err(unsupported)?);
        if protections.is_empty() {
            protections = content_protections(moov, entries)
                .map_err(|_| HlsToMpdFailure::UnsupportedMedia)?;
        }
    }

    let timed_track = headers
        .iter()
        .find(|header| matches!(header.kind, TrackKind::Video { .. }))
        .unwrap_or(&headers[0]);
    let mut starts = FragmentStarts::default();
    let first_demuxed_ns = moof_samples(segment, segment_offset, &mut starts, |track_id| {
        (track_id == Some(timed_track.track_id)).then_some((
            timed_track.timescale,
            None,
            timed_track.trex_defaults,
        ))
    })
    .map_err(unsupported)?
    .iter()
    .map(|sample| sample.timing.pts_ns)
    .min()
    .ok_or(HlsToMpdFailure::UnsupportedMedia)?;
    // the demuxers move a track with negative composition offsets later, which players do not
    let composition_shift = starts.composition_shift(timed_track.track_id).unwrap_or(0);
    let first_presentation_ns =
        first_demuxed_ns.saturating_sub(ticks_to_ns(composition_shift, timed_track.timescale));

    let content_type = single_content_type(&tracks);
    let mime_type = match content_type {
        Some("audio") => "audio/mp4",
        Some("text") => "application/mp4",
        _ => "video/mp4",
    };
    Ok(PeriodMedia {
        mime_type,
        content_type,
        tracks,
        protections,
        first_segment_len: segment.len(),
        start: MediaStart::FirstPresentationNs(first_presentation_ns),
    })
}

fn ts_media(segment: &[u8]) -> Result<PeriodMedia, HlsToMpdFailure> {
    let mut probe = TsCodecProbe::default();
    probe
        .push(segment)
        .and_then(|()| probe.finish())
        .map_err(|_| HlsToMpdFailure::UnsupportedMedia)?;
    let tracks = probe.tracks.ok_or(HlsToMpdFailure::UnsupportedMedia)?;
    let mut demuxer = demux_segment(segment);
    let video_pid = demuxer.video_pid();
    let first_presentation_ns = demuxer
        .take_units()
        .iter()
        .filter(|unit| video_pid.is_none_or(|pid| pid == unit.pid))
        .filter_map(|unit| unit.pts_90khz)
        .min()
        .map(ticks_90khz_to_ns)
        .ok_or(HlsToMpdFailure::UnsupportedMedia)?;
    let content_type = single_content_type(&tracks);
    Ok(PeriodMedia {
        mime_type: match content_type {
            Some("audio") => "audio/mp2t",
            _ => "video/mp2t",
        },
        content_type,
        tracks,
        protections: Vec::new(),
        first_segment_len: segment.len(),
        start: MediaStart::FirstPresentationNs(first_presentation_ns),
    })
}

fn webvtt_media(segment: &[u8]) -> Result<PeriodMedia, HlsToMpdFailure> {
    let text = core::str::from_utf8(segment)
        .ok()
        .map(|text| text.trim_start_matches('\u{FEFF}'))
        .filter(|text| text.starts_with(WEBVTT_HEADER))
        .ok_or(HlsToMpdFailure::UnsupportedMedia)?;
    let header: Vec<&str> = text
        .lines()
        .take_while(|line| !line.trim().is_empty())
        .collect();
    Ok(PeriodMedia {
        mime_type: "text/vtt",
        content_type: Some("text"),
        tracks: Vec::new(),
        protections: Vec::new(),
        first_segment_len: segment.len(),
        // RFC 8216 3.5: without X-TIMESTAMP-MAP, cue time 0 is MPEG-2 timestamp 0
        start: MediaStart::CueOffsetNs(block_timestamp_offset(&header).unwrap_or(0)),
    })
}

// packagers can write a DRM system's data in EXT-X-KEY and leave it out of the init segment
fn add_playlist_protections(
    protections: &mut Vec<ContentProtection>,
    segments: &[Segment],
) -> Result<(), HlsToMpdFailure> {
    // segments ahead of the first key are clear
    let mut keyed = segments
        .iter()
        .map(|segment| &segment.keys)
        .filter(|keys| !keys.is_empty());
    let Some(keys) = keyed.next() else {
        return Ok(());
    };
    let mp4_protection = protections.first().ok_or(HlsToMpdFailure::Encrypted)?;
    let rotating = mp4_protection.default_kid.is_none();
    if !rotating && keyed.any(|later| later != keys) {
        return Err(HlsToMpdFailure::KeyChange);
    }
    for protection in keys.iter().filter_map(|key| key_protection(key, rotating)) {
        let described = protections
            .iter()
            .any(|known| known.scheme_id_uri == protection.scheme_id_uri);
        if !described {
            protections.push(protection);
        }
    }
    Ok(())
}

// a KEYFORMAT whose data is not in the playlist, as FairPlay's and identity's, has no DASH descriptor
fn key_protection(key: &SegmentKey, rotating: bool) -> Option<ContentProtection> {
    let format = key.key_format.as_deref()?;
    let data = decode_data_uri(&key.uri)?;
    if format == PLAYREADY_KEY_FORMAT {
        return Some(drm_system_protection(
            PLAYREADY_SYSTEM_ID,
            None,
            (!rotating).then_some(&data),
        ));
    }
    uuid_bytes(format.strip_prefix("urn:uuid:")?)?;
    let boxes = parse_pssh_boxes(&data)?;
    let pssh = boxes.first()?;
    Some(drm_system_protection(
        pssh.system_id,
        (!rotating).then_some(&pssh.bytes),
        None,
    ))
}

struct Converter {
    client: reqwest::Client,
}

impl Converter {
    async fn playlist(&self, url: &str) -> Result<Playlist, HlsToMpdError> {
        let text = get_text(&self.client, url, MAX_MANIFEST_BYTES)
            .await
            .map_err(|error| failure(url, HlsToMpdFailure::Fetch(error)))?;
        // XML 1.0 has no form, escaped or not, for these characters
        let unwritable = |character: char| {
            (character.is_control() && !matches!(character, '\t' | '\n' | '\r'))
                || matches!(character, '\u{FFFE}' | '\u{FFFF}')
        };
        if text.contains(unwritable) {
            return Err(failure(url, HlsToMpdFailure::ControlCharacter));
        }
        parse(&text).map_err(|error| failure(url, HlsToMpdFailure::MalformedPlaylist(error)))
    }

    async fn source_playlist(
        &self,
        multivariant_url: &str,
        listed: ListedPlaylist,
    ) -> Result<SourcePlaylist, HlsToMpdError> {
        let url = resolve_url(multivariant_url, &listed.uri);
        let Playlist::Media(media) = self.playlist(&url).await? else {
            return Err(failure(&url, HlsToMpdFailure::NestedMultivariantPlaylist));
        };
        check_convertible(&media).map_err(|reason| failure(&url, reason))?;
        Ok(SourcePlaylist {
            periods: period_ranges(&media.segments),
            base_url: directory(&listed.uri),
            bandwidth: listed.bandwidth,
            rendition: listed.rendition,
            kind: listed.kind,
            url,
            media,
        })
    }

    async fn period_media(
        &self,
        source: &SourcePlaylist,
        period: usize,
    ) -> Result<PeriodMedia, HlsToMpdError> {
        let segments = &source.media.segments[source.periods[period].clone()];
        let segment = &segments[0];
        let url = resolve_url(&source.url, &segment.uri);
        let bytes = media_bytes(&self.client, &url, segment.byte_range)
            .await
            .map_err(|error| failure(&url, HlsToMpdFailure::Fetch(error)))?;
        let media = match &segment.map {
            Some(InitSegment { uri, byte_range }) => {
                let init_url = resolve_url(&source.url, uri);
                let init = media_bytes(&self.client, &init_url, *byte_range)
                    .await
                    .map_err(|error| failure(&init_url, HlsToMpdFailure::Fetch(error)))?;
                let segment_offset = segment.byte_range.map_or(0, |range| range.offset);
                if source.kind == PlaylistKind::IFrames && find_box(&bytes, b"mdat").is_none() {
                    Err(HlsToMpdFailure::CutFragment)
                } else {
                    fmp4_media(&init, &bytes, segment_offset)
                }
            }
            None if crate::typefind::sniff(&bytes) == Some(ByteStreamEncoding::MpegTs) => {
                ts_media(&bytes)
            }
            None => webvtt_media(&bytes),
        };
        media
            .and_then(|mut media| {
                add_playlist_protections(&mut media.protections, segments)?;
                Ok(media)
            })
            .map_err(|reason| failure(&url, reason))
    }
}

// the MPEG-TS clock, a whole number of ticks per millisecond of EXTINF
const TIMESCALE: u32 = PES_CLOCK_HZ;
const TICKS_PER_MS: u64 = TIMESCALE as u64 / 1000;

fn segment_list(segments: &[Segment], presentation_time_offset: u64) -> SegmentList {
    let mut timeline: Vec<TimelineEntry> = Vec::new();
    for segment in segments {
        let duration = u64::from(segment.duration_ms) * TICKS_PER_MS;
        match timeline.last_mut() {
            Some(TimelineEntry {
                d,
                r: TimelineRepeat::Times(repeats),
                ..
            }) if *d == duration => *repeats += 1,
            _ => timeline.push(TimelineEntry {
                t: timeline.is_empty().then_some(presentation_time_offset),
                d: duration,
                r: TimelineRepeat::Times(0),
            }),
        }
    }
    let init = segments[0].map.as_ref();
    SegmentList {
        init_url: init.map(|map| map.uri.clone()).unwrap_or_default(),
        init_range: init.and_then(|map| map.byte_range),
        init_present: init.is_some(),
        duration: 0,
        timescale: TIMESCALE,
        presentation_time_offset,
        availability_time_offset: None,
        timeline,
        segments: segments
            .iter()
            .map(|segment| SegmentUrl {
                media: segment.uri.clone(),
                media_range: segment.byte_range,
            })
            .collect(),
    }
}

// from the segments whose size is known without a request: the byte ranges and the first segment
fn measured_bandwidth(segments: &[Segment], first_segment_len: usize) -> u64 {
    segments
        .iter()
        .enumerate()
        .filter_map(|(index, segment)| {
            let length = match segment.byte_range {
                Some(range) => usize::try_from(range.length).ok()?,
                None if index == 0 => first_segment_len,
                None => return None,
            };
            segment_bits_per_second(length, u64::from(segment.duration_ms) * 1_000_000)
        })
        .max()
        .unwrap_or(0)
}

fn representation(
    id: usize,
    source: &SourcePlaylist,
    segments: &[Segment],
    media: &PeriodMedia,
    period_media_start_ns: u64,
) -> Result<Representation, HlsToMpdError> {
    let start_ns = match media.start {
        // RFC 8216 6.2.4: matching content has matching timestamps in every variant and rendition
        MediaStart::FirstPresentationNs(_) => period_media_start_ns,
        MediaStart::CueOffsetNs(offset_ns) => {
            u64::try_from(i128::from(period_media_start_ns) - i128::from(offset_ns))
                .map_err(|_| failure(&source.url, HlsToMpdFailure::CuesBeforePeriodStart))?
        }
    };
    let video = media.tracks.iter().find_map(|track| match track {
        SampleEntryInfo::Video {
            width,
            height,
            supplemental_codec,
            ..
        } => Some((u32::from(*width), u32::from(*height), supplemental_codec)),
        _ => None,
    });
    let supplemental = video.and_then(|(_, _, supplemental)| supplemental.as_ref());
    let codecs = media.codecs().join(",");
    Ok(Representation {
        id: id.to_string(),
        bandwidth: source
            .bandwidth
            .unwrap_or_else(|| measured_bandwidth(segments, media.first_segment_len)),
        width: video.map(|(width, _, _)| width),
        height: video.map(|(_, height, _)| height),
        codecs: (!codecs.is_empty()).then_some(codecs),
        supplemental_codecs: supplemental.map(|supplemental| supplemental.codec.clone()),
        supplemental_profiles: supplemental.map(|supplemental| String::from(supplemental.brand)),
        mime_type: Some(String::from(media.mime_type)),
        source: SegmentSource::List(segment_list(segments, ns_to_ticks(start_ns, TIMESCALE))),
        base_url: source.base_url.clone(),
        dependency_ids: Vec::new(),
        coding_dependency: (source.kind == PlaylistKind::IFrames).then_some(false),
    })
}

// DASH-IF IOP: players use a trick mode set only to seek and scrub in the set its value names
fn link_trick_mode_sets(sets: &mut Vec<(&SourcePlaylist, &PeriodMedia, AdaptationSet)>) {
    const TRICK_MODE_SCHEME: &str = "http://dashif.org/guidelines/trickmode";
    let main_video: Vec<(Vec<&str>, Option<u32>)> = sets
        .iter()
        .filter(|(source, media, _)| source.kind == PlaylistKind::AudioVideo && media.has_video())
        .map(|(_, media, set)| (media.codec_families(), set.id))
        .collect();
    sets.retain_mut(|(source, media, set)| {
        if source.kind != PlaylistKind::IFrames {
            return true;
        }
        let families = media.codec_families();
        let same_codec = main_video
            .iter()
            .find(|(main, _)| families.iter().all(|family| main.contains(family)));
        let Some((_, Some(main_id))) = same_codec.or(main_video.first()) else {
            return false;
        };
        set.essential_properties.push(PropertyDescriptor {
            scheme_id_uri: String::from(TRICK_MODE_SCHEME),
            value: Some(main_id.to_string()),
        });
        true
    });
}

fn same_track(
    (first, first_media): (&SourcePlaylist, &PeriodMedia),
    (second, second_media): (&SourcePlaylist, &PeriodMedia),
) -> bool {
    first.rendition == second.rendition
        && first.kind == second.kind
        && first_media.mime_type == second_media.mime_type
        && first_media.codec_families() == second_media.codec_families()
}

// ISO/IEC 23009-1 5.3.3.5: players switch between sets of one track that differ in their keys only when each names the others
fn link_sets_of_other_keys(sets: &mut [(&SourcePlaylist, &PeriodMedia, AdaptationSet)]) {
    const SET_SWITCHING_SCHEME: &str = "urn:mpeg:dash:adaptation-set-switching:2016";
    let tracks: Vec<_> = sets
        .iter()
        .map(|(source, media, set)| ((*source, *media), set.id))
        .collect();
    for (source, media, set) in sets {
        let others: Vec<String> = tracks
            .iter()
            .filter(|(track, id)| *id != set.id && same_track(*track, (source, media)))
            .filter_map(|(_, id)| Some((*id)?.to_string()))
            .collect();
        if !others.is_empty() {
            set.supplemental_properties.push(PropertyDescriptor {
                scheme_id_uri: String::from(SET_SWITCHING_SCHEME),
                value: Some(others.join(",")),
            });
        }
    }
}

// a player switches between Representations of one set, so each has the same track, container, codecs and keys
fn adaptation_sets(
    representations: Vec<(&SourcePlaylist, &PeriodMedia, Representation)>,
) -> Vec<AdaptationSet> {
    let mut sets: Vec<(&SourcePlaylist, &PeriodMedia, AdaptationSet)> = Vec::new();
    for (source, media, representation) in representations {
        let switchable = sets.iter_mut().find(|(first, first_media, _)| {
            same_track((first, first_media), (source, media))
                && first_media.protections == media.protections
        });
        if let Some((_, _, set)) = switchable {
            set.representations.push(representation);
            continue;
        }
        let set = AdaptationSet {
            id: Some(sets.len() as u32 + 1),
            content_type: media.content_type.map(String::from),
            lang: source
                .rendition
                .as_ref()
                .and_then(|rendition| rendition.language.clone()),
            segment_alignment: true,
            inband_event_streams: Vec::new(),
            producer_reference_times: Vec::new(),
            resync_points: Vec::new(),
            bitstream_switching: false,
            content_components: match media.content_type {
                Some(_) => Vec::new(),
                None => media
                    .tracks
                    .iter()
                    .map(|track| String::from(content_type(track)))
                    .collect(),
            },
            content_protections: media.protections.clone(),
            essential_properties: Vec::new(),
            supplemental_properties: Vec::new(),
            representations: Vec::from([representation]),
        };
        sets.push((source, media, set));
    }
    link_sets_of_other_keys(&mut sets);
    link_trick_mode_sets(&mut sets);
    sets.into_iter().map(|(_, _, set)| set).collect()
}

fn location_url(location: &str) -> Result<String, HlsToMpdError> {
    if location.contains("://") {
        return Ok(String::from(location));
    }
    std::path::absolute(location)
        .ok()
        .and_then(|path| reqwest::Url::from_file_path(path).ok())
        .map(String::from)
        .ok_or_else(|| failure(location, HlsToMpdFailure::NotALocation))
}

fn warn_left_out(error: &HlsToMpdError) {
    g2g_warn!(
        Target::category("hlstompd"),
        "no trick mode set for an I-frame playlist: {error}"
    );
}

// each one costs a playlist and a segment request
const MAX_PLAYLISTS: usize = 256;

// a file's MPD has URLs relative to the playlist, so it belongs in the playlist's directory
pub async fn mpd_from_hls(location: &str) -> Result<Mpd, HlsToMpdError> {
    let url = location_url(location)?;
    let converter = Converter {
        client: reqwest::Client::new(),
    };
    let mut sources = Vec::new();
    match converter.playlist(&url).await? {
        Playlist::Media(media) => {
            check_convertible(&media).map_err(|reason| failure(&url, reason))?;
            sources.push(SourcePlaylist {
                url: url.clone(),
                base_url: None,
                bandwidth: None,
                rendition: None,
                kind: PlaylistKind::AudioVideo,
                periods: period_ranges(&media.segments),
                media,
            });
        }
        Playlist::Master(master) => {
            let listed = listed_playlists(&master);
            if listed.len() > MAX_PLAYLISTS {
                return Err(failure(&url, HlsToMpdFailure::TooManyPlaylists));
            }
            for playlist in listed {
                let kind = playlist.kind;
                match converter.source_playlist(&url, playlist).await {
                    Ok(source) => sources.push(source),
                    Err(error) if kind == PlaylistKind::IFrames => warn_left_out(&error),
                    Err(error) => return Err(error),
                }
            }
        }
    }
    let period_count = sources
        .first()
        .map(|source| source.periods.len())
        .ok_or_else(|| failure(&url, HlsToMpdFailure::NoVariants))?;
    let (sources, periods_differ): (Vec<_>, Vec<_>) = sources
        .into_iter()
        .partition(|source| source.periods.len() == period_count);
    for source in periods_differ {
        let error = failure(&source.url, HlsToMpdFailure::PeriodsDiffer);
        if source.kind != PlaylistKind::IFrames {
            return Err(error);
        }
        warn_left_out(&error);
    }

    let mut periods = Vec::new();
    let mut start_ms = 0u64;
    for index in 0..period_count {
        let mut described = Vec::new();
        for (id, source) in sources.iter().enumerate() {
            match converter.period_media(source, index).await {
                Ok(media) => described.push((id, source, media)),
                Err(error) if source.kind == PlaylistKind::IFrames => warn_left_out(&error),
                Err(error) => return Err(error),
            }
        }
        // an audio-only variant replaces the others in HLS, and a DASH player adds its set to theirs
        let variants_have_video = described
            .iter()
            .any(|(_, source, media)| source.rendition.is_none() && media.has_video());
        described.retain(|(_, source, media)| {
            source.rendition.is_some() || !variants_have_video || media.has_video()
        });

        let media_start_ns = described
            .iter()
            .find_map(|(_, source, media)| match media.start {
                MediaStart::FirstPresentationNs(start_ns)
                    if source.kind == PlaylistKind::AudioVideo =>
                {
                    Some(start_ns)
                }
                _ => None,
            })
            .ok_or_else(|| failure(&url, HlsToMpdFailure::NoVariants))?;
        let duration_ms = described
            .iter()
            .filter(|(_, source, _)| source.kind == PlaylistKind::AudioVideo)
            .map(|(_, source, _)| total_ms(&source.media.segments[source.periods[index].clone()]))
            .max()
            .unwrap_or(0);
        let representations = described
            .iter()
            .map(|(id, source, media)| {
                let segments = &source.media.segments[source.periods[index].clone()];
                let representation = representation(*id, source, segments, media, media_start_ns)?;
                Ok((*source, media, representation))
            })
            .collect::<Result<Vec<_>, HlsToMpdError>>()?;
        periods.push(Period {
            id: Some(index.to_string()),
            start_secs: start_ms as f64 / 1000.0,
            duration_secs: Some(duration_ms as f64 / 1000.0),
            base_url: None,
            event_streams: Vec::new(),
            adaptation_sets: adaptation_sets(representations),
        });
        start_ms += duration_ms;
    }
    Ok(Mpd {
        base_url: (!crate::fetch::is_file_url(&url))
            .then(|| directory(&url))
            .flatten(),
        duration_secs: start_ms as f64 / 1000.0,
        dynamic: false,
        minimum_update_period_secs: None,
        min_buffer_time_secs: Some(f64::from(sources[0].media.target_duration_secs)),
        availability_start_unix: None,
        publish_time_unix: None,
        time_shift_buffer_depth_secs: None,
        suggested_presentation_delay_secs: None,
        max_segment_duration_secs: None,
        periods,
        utc_timings: Vec::new(),
        service_latency: None,
        playback_rates: None,
    })
}
