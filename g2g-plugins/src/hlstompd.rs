// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ops::Range;

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{ByteStreamEncoding, G2gError};

use crate::dashsink::content_type;
use crate::fetch::{get_text, resolve_url, MAX_MANIFEST_BYTES};
use crate::fmp4::{moof_samples, parse_all_tracks, FragmentStarts, TrackKind};
use crate::fmp4segment::segment_bits_per_second;
use crate::hls::{
    parse, HlsError, InitSegment, MasterPlaylist, MediaPlaylist, MediaType, Playlist, Segment,
};
use crate::hlsmultivariantsink::TsCodecProbe;
use crate::hlssrc::media_bytes;
use crate::mp4box::{boxes, find_box, sample_entries, sample_entry_info, SampleEntryInfo};
use crate::mpd::{
    AdaptationSet, Mpd, Period, Representation, SegmentList, SegmentSource, SegmentUrl,
    TimelineEntry, TimelineRepeat,
};
use crate::mpegts::{ticks_90khz_to_ns, PES_CLOCK_HZ};
use crate::subparse::{block_timestamp_offset, WEBVTT_HEADER};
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
                "encrypted segments, which this conversion does not describe"
            }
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
    subtitles: bool,
    media: MediaPlaylist,
    // the segments of each Period
    periods: Vec<Range<usize>>,
}

#[derive(Debug)]
struct ListedPlaylist {
    uri: String,
    bandwidth: Option<u64>,
    rendition: Option<RenditionTrack>,
    subtitles: bool,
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
                subtitles: false,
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
            subtitles: rendition.media_type == MediaType::Subtitles,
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
        if !segment.keys.is_empty() {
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
    if headers.iter().any(|header| header.cenc.is_some()) {
        return Err(HlsToMpdFailure::Encrypted);
    }
    let moov = find_box(init, b"moov").ok_or(HlsToMpdFailure::UnsupportedMedia)?;
    let tracks = boxes(moov)
        .filter(|(kind, _)| *kind == b"trak")
        .map(|(_, trak)| sample_entry_info(sample_entries(trak).ok_or(G2gError::CapsMismatch)?))
        .collect::<Result<Vec<_>, _>>()
        .map_err(unsupported)?;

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
        first_segment_len: segment.len(),
        // RFC 8216 3.5: without X-TIMESTAMP-MAP, cue time 0 is MPEG-2 timestamp 0
        start: MediaStart::CueOffsetNs(block_timestamp_offset(&header).unwrap_or(0)),
    })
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
        Ok(SourcePlaylist {
            periods: period_ranges(&media.segments),
            base_url: directory(&listed.uri),
            bandwidth: listed.bandwidth,
            rendition: listed.rendition,
            subtitles: listed.subtitles,
            url,
            media,
        })
    }

    async fn period_media(
        &self,
        source: &SourcePlaylist,
        period: usize,
    ) -> Result<PeriodMedia, HlsToMpdError> {
        let segment = &source.media.segments[source.periods[period].start];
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
                fmp4_media(&init, &bytes, segment_offset)
            }
            None if crate::typefind::sniff(&bytes) == Some(ByteStreamEncoding::MpegTs) => {
                ts_media(&bytes)
            }
            None => webvtt_media(&bytes),
        };
        media.map_err(|reason| failure(&url, reason))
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
    })
}

// a player switches between Representations of one set, so each has the same track, container and codecs
fn adaptation_sets(
    representations: Vec<(&SourcePlaylist, &PeriodMedia, Representation)>,
) -> Vec<AdaptationSet> {
    let mut sets: Vec<(&SourcePlaylist, &PeriodMedia, AdaptationSet)> = Vec::new();
    for (source, media, representation) in representations {
        let switchable = sets.iter_mut().find(|(first, first_media, _)| {
            first.rendition == source.rendition
                && first_media.mime_type == media.mime_type
                && first_media.codec_families() == media.codec_families()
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
            content_protections: Vec::new(),
            essential_properties: Vec::new(),
            supplemental_properties: Vec::new(),
            representations: Vec::from([representation]),
        };
        sets.push((source, media, set));
    }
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
        Playlist::Media(media) => sources.push(SourcePlaylist {
            url: url.clone(),
            base_url: None,
            bandwidth: None,
            rendition: None,
            subtitles: false,
            periods: period_ranges(&media.segments),
            media,
        }),
        Playlist::Master(master) => {
            let listed = listed_playlists(&master);
            if listed.len() > MAX_PLAYLISTS {
                return Err(failure(&url, HlsToMpdFailure::TooManyPlaylists));
            }
            for playlist in listed {
                sources.push(converter.source_playlist(&url, playlist).await?);
            }
        }
    }
    for source in &sources {
        check_convertible(&source.media).map_err(|reason| failure(&source.url, reason))?;
    }
    let period_count = sources
        .first()
        .map(|source| source.periods.len())
        .ok_or_else(|| failure(&url, HlsToMpdFailure::NoVariants))?;
    if let Some(source) = sources
        .iter()
        .find(|source| source.periods.len() != period_count)
    {
        return Err(failure(&source.url, HlsToMpdFailure::PeriodsDiffer));
    }

    let mut periods = Vec::new();
    let mut start_ms = 0u64;
    for index in 0..period_count {
        let mut described = Vec::new();
        for (id, source) in sources.iter().enumerate() {
            described.push((id, source, converter.period_media(source, index).await?));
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
                MediaStart::FirstPresentationNs(start_ns) if !source.subtitles => Some(start_ns),
                _ => None,
            })
            .ok_or_else(|| failure(&url, HlsToMpdFailure::NoVariants))?;
        let duration_ms = described
            .iter()
            .filter(|(_, source, _)| !source.subtitles)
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
    })
}
