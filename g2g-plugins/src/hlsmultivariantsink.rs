// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use std::fs;
use std::path::Path;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_error, AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, TextFormat, TransferCharacteristics,
};

use crate::aacparse::adts_header;
use crate::annexb::prepend_param_sets;
use crate::audioframe::{ac3_header, eac3_header, mpa_header, MpaLayer};
use crate::dolbyvision::{keyframe_colorimetry, DolbyVisionConfig, SupplementalCodec};
use crate::filesink::path_io_err;
use crate::fmp4::{nclx_colorimetry, parse_all_tracks, TrackKind};
use crate::fmp4segment::{fragment_info, track_timescales, TrackTimescale};
use crate::h264parse::H264Codec;
use crate::h264util::h264_codec_string;
use crate::h265parse::{h265_codec_string, H265Codec};
use crate::hls::{
    write_master, IFrameVariant, MasterPlaylist, MediaType, Rendition, Variant, VideoRange,
};
use crate::hlssink::HlsSink;
#[cfg(feature = "http-server")]
use crate::hlssink::{basename, PLAYLIST_CONTENT_TYPE};
use crate::mp4box::{
    boxes, find_box, find_entry_child, sample_entries, sample_entry_info, SampleEntryInfo,
    VISUAL_SAMPLE_ENTRY_LEN,
};
use crate::mpegts::{
    video_codec, ElementaryStream, TsDemuxer, TsPacketSplitter, PES_CLOCK_HZ, STREAM_TYPE_AAC,
    STREAM_TYPE_AC3, STREAM_TYPE_EAC3, STREAM_TYPE_H264, STREAM_TYPE_H265, STREAM_TYPE_MPEG1_AUDIO,
    STREAM_TYPE_MPEG2_AUDIO,
};
use crate::nalparse::{NalCodec, SpsGeometry};
use crate::padprop::split_pad_name;
use crate::tsdemux::es_to_ts_stream;

#[cfg(feature = "http-server")]
const HTTP_DEFAULT_ADDRESS: &str = "localhost";

// the input's media playlist is a variant when `rendition` is None, else an EXT-X-MEDIA rendition
#[derive(Debug, Clone, Default)]
struct StreamSettings {
    uri: String,
    // 0 writes the measured peak segment bit rate
    bandwidth: u64,
    rendition: Option<MediaType>,
    group_id: String,
    name: String,
    language: String,
    default: bool,
    autoselect: bool,
    audio_group: String,
    subtitles_group: String,
    // empty writes no I-frame playlist
    i_frame_uri: String,
}

impl StreamSettings {
    // a subtitle rendition takes timed text cues for WebVTT segments or an IMSC1 CMAF track file, every other input a CMAF track file or MPEG-TS
    fn input_caps(&self) -> Vec<Caps> {
        let cmaf = Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        };
        match self.rendition {
            Some(MediaType::Subtitles) => Vec::from([WEBVTT_CUES, cmaf]),
            _ => Vec::from([
                cmaf,
                Caps::ByteStream {
                    encoding: ByteStreamEncoding::MpegTs,
                },
            ]),
        }
    }

    fn playlist_name(&self, input: usize) -> String {
        if self.uri.is_empty() {
            return alloc::format!("stream_{input}.m3u8");
        }
        self.uri.clone()
    }
}

const WEBVTT_CUES: Caps = Caps::Text {
    format: TextFormat::Utf8,
};

fn non_empty(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| String::from(text))
}

fn segment_extension(caps: &Caps) -> &'static str {
    match caps {
        Caps::Text { .. } => "vtt",
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs,
        } => "ts",
        _ => "m4s",
    }
}

// RFC 8216bis 4.4.6.2: an absent VIDEO-RANGE means SDR, so a stream with no colour description is SDR
fn video_range(transfer: TransferCharacteristics) -> VideoRange {
    match transfer {
        TransferCharacteristics::Pq => VideoRange::Pq,
        TransferCharacteristics::Hlg => VideoRange::Hlg,
        _ => VideoRange::Sdr,
    }
}

// from the Dolby Vision record, the colr or vpcC box, or the parameter sets, whichever the sample entry has first
fn init_segment_transfer(init: &[u8]) -> Result<TransferCharacteristics, G2gError> {
    let moov = find_box(init, b"moov").ok_or(G2gError::CapsMismatch)?;
    let trak = find_box(moov, b"trak").ok_or(G2gError::CapsMismatch)?;
    let entries = sample_entries(trak).ok_or(G2gError::CapsMismatch)?;
    let children = boxes(entries)
        .next()
        .and_then(|(_, entry)| entry.get(VISUAL_SAMPLE_ENTRY_LEN..))
        .ok_or(G2gError::CapsMismatch)?;
    if let Some(dolby_vision) = DolbyVisionConfig::from_sample_entry_children(children) {
        return Ok(dolby_vision.transfer());
    }
    if let Some(colorimetry) = find_entry_child(children, b"colr").and_then(nclx_colorimetry) {
        return Ok(colorimetry.transfer);
    }
    if let Some(vpcc) = find_entry_child(children, b"vpcC") {
        const VPCC_TRANSFER_AT: usize = 8;
        let codepoint = *vpcc.get(VPCC_TRANSFER_AT).ok_or(G2gError::CapsMismatch)?;
        return Ok(TransferCharacteristics::from_cicp(codepoint));
    }
    let tracks = parse_all_tracks(init)?;
    let Some(TrackKind::Video {
        codec, param_sets, ..
    }) = tracks.first().map(|track| &track.kind)
    else {
        return Err(G2gError::CapsMismatch);
    };
    let keyframe_head = prepend_param_sets(&[], param_sets, *codec);
    Ok(keyframe_colorimetry(*codec, &keyframe_head)
        .map_or(TransferCharacteristics::Unknown, |colorimetry| {
            colorimetry.transfer
        }))
}

// frames and the time they last, in the timescale's ticks
#[derive(Debug, Default)]
struct FrameCount {
    frames: u64,
    ticks: u64,
}

impl FrameCount {
    fn rate_millihertz(&self, timescale: u32) -> Option<u32> {
        let scaled = u128::from(self.frames) * u128::from(timescale) * 1000;
        let ticks = u128::from(self.ticks);
        let rounded = (scaled + ticks / 2).checked_div(ticks)?;
        u32::try_from(rounded).ok().filter(|rate| *rate > 0)
    }
}

#[derive(Debug, Default)]
struct CmafFrameRate {
    lead_track: Option<TrackTimescale>,
    count: FrameCount,
}

impl CmafFrameRate {
    fn push(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        for (kind, payload) in boxes(bytes) {
            match kind {
                b"moov" => self.lead_track = track_timescales(payload)?.first().copied(),
                b"moof" => {
                    let fragment = fragment_info(payload, bytes.len())?;
                    if self.lead_track.map(|track| track.track_id) == Some(fragment.track_id) {
                        self.count.frames += fragment.sample_count;
                        self.count.ticks += fragment.duration_ticks;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
enum StreamProbe {
    Cmaf(CmafFrameRate),
    MpegTs(Box<TsCodecProbe>),
}

impl StreamProbe {
    fn for_caps(caps: &Caps) -> Option<Self> {
        match caps {
            Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegTs,
            } => Some(Self::MpegTs(Box::default())),
            Caps::ByteStream { .. } => Some(Self::Cmaf(CmafFrameRate::default())),
            _ => None,
        }
    }

    fn frame_rate_millihertz(&self) -> Option<u32> {
        match self {
            Self::Cmaf(rate) => rate.count.rate_millihertz(rate.lead_track?.timescale),
            Self::MpegTs(probe) => probe.later_video_units.rate_millihertz(PES_CLOCK_HZ),
        }
    }
}

// why ts_track_info fails
pub(crate) const UNNAMED_TS_CODEC: &str =
    "only H.264, H.265, ADTS AAC, AC-3, E-AC-3 and MP3 streams have a codecs name in MPEG-TS";
pub(crate) const NO_TS_CODECS: &str =
    "no SPS or audio frame header named the codecs of every stream";

pub(crate) fn ts_track_info(
    stream_type: u8,
    unit: &[u8],
) -> Result<Option<SampleEntryInfo>, G2gError> {
    let video = |codecs: Option<String>, geometry: Option<SpsGeometry>| {
        // units ahead of the first SPS name no codec
        let (Some(codecs), Some(geometry)) = (codecs, geometry) else {
            return Ok(None);
        };
        Ok(Some(SampleEntryInfo::Video {
            codecs,
            width: u16::try_from(geometry.width).map_err(|_| G2gError::CapsMismatch)?,
            height: u16::try_from(geometry.height).map_err(|_| G2gError::CapsMismatch)?,
            supplemental_codec: None,
        }))
    };
    match stream_type {
        STREAM_TYPE_H264 => video(h264_codec_string(unit), H264Codec::extract_sps_info(unit)),
        // gst's hlsmultivariantsink also names HEVC in MPEG-TS hvc1
        STREAM_TYPE_H265 => video(
            h265_codec_string(unit).map(|codecs| codecs.replacen("hev1", "hvc1", 1)),
            H265Codec::extract_sps_info(unit),
        ),
        STREAM_TYPE_AAC => Ok(adts_header(unit).map(|header| SampleEntryInfo::Audio {
            codecs: alloc::format!("mp4a.40.{}", header.profile + 1),
            sample_rate: header.sample_rate,
            channels: u16::from(header.channels),
        })),
        STREAM_TYPE_AC3 => Ok(ac3_header(unit).map(|header| SampleEntryInfo::Audio {
            codecs: String::from("ac-3"),
            sample_rate: header.sample_rate,
            channels: u16::from(header.channels()),
        })),
        STREAM_TYPE_EAC3 => Ok(eac3_header(unit).map(|header| SampleEntryInfo::Audio {
            codecs: String::from("ec-3"),
            sample_rate: header.sample_rate,
            channels: u16::from(header.channels),
        })),
        STREAM_TYPE_MPEG1_AUDIO | STREAM_TYPE_MPEG2_AUDIO => match mpa_header(unit) {
            Some(header) if header.layer != MpaLayer::Three => Err(G2gError::CapsMismatch),
            header => Ok(header.map(|header| SampleEntryInfo::Audio {
                // the ISO/IEC 14496-3 object type of MPEG-1/2 Layer III, which ffmpeg's HLS muxer also writes
                codecs: String::from("mp4a.40.34"),
                sample_rate: header.sample_rate,
                channels: u16::from(header.channels),
            })),
        },
        _ => Err(G2gError::CapsMismatch),
    }
}

// tsdemux has no E-AC-3 port, so its stream map leaves that type out
fn is_audio_or_video(stream: &ElementaryStream) -> bool {
    stream.stream_type == STREAM_TYPE_EAC3 || es_to_ts_stream(stream).is_some()
}

#[derive(Debug, Default)]
pub(crate) struct TsCodecProbe {
    splitter: TsPacketSplitter,
    demuxer: TsDemuxer,
    found: Vec<(u16, SampleEntryInfo)>,
    // in PMT order, once every stream is found
    pub(crate) tracks: Option<Vec<SampleEntryInfo>>,
    video_range: Option<VideoRange>,
    // the video units after the first one, and its decode time
    first_decode_time: Option<u64>,
    later_video_units: FrameCount,
}

impl TsCodecProbe {
    // the audio and video streams, in PMT order
    pub(crate) fn streams(&self) -> impl Iterator<Item = &ElementaryStream> {
        self.demuxer
            .streams()
            .iter()
            .filter(|stream| is_audio_or_video(stream))
    }

    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        self.splitter.push(bytes, &mut self.demuxer);
        self.read_units()
    }

    // a stream's last PES packet is a unit only once the stream ends
    pub(crate) fn finish(&mut self) -> Result<(), G2gError> {
        self.splitter.finish(&mut self.demuxer);
        self.demuxer.flush();
        self.read_units()
    }

    fn read_units(&mut self) -> Result<(), G2gError> {
        for unit in self.demuxer.take_units() {
            let video_codec = video_codec(unit.stream_type);
            if video_codec.is_some() {
                self.count_video_unit(unit.dts_90khz.or(unit.pts_90khz));
            }
            if self.found.iter().any(|(pid, _)| *pid == unit.pid) {
                continue;
            }
            let Some(stream) = self.demuxer.streams().iter().find(|es| es.pid == unit.pid) else {
                continue;
            };
            if !is_audio_or_video(stream) {
                continue;
            }
            if let Some(info) = ts_track_info(unit.stream_type, &unit.data)? {
                if let Some(codec) = video_codec {
                    let transfer = keyframe_colorimetry(codec, &unit.data)
                        .map_or(TransferCharacteristics::Unknown, |color| color.transfer);
                    self.video_range = Some(video_range(transfer));
                }
                self.found.push((unit.pid, info));
            }
        }
        let tracks: Option<Vec<SampleEntryInfo>> = self
            .streams()
            .map(|stream| {
                self.found
                    .iter()
                    .find(|(found, _)| *found == stream.pid)
                    .map(|(_, info)| info.clone())
            })
            .collect();
        self.tracks = tracks.filter(|tracks| !tracks.is_empty());
        Ok(())
    }

    fn count_video_unit(&mut self, decode_time: Option<u64>) {
        let Some(decode_time) = decode_time else {
            return;
        };
        let Some(first) = self.first_decode_time else {
            self.first_decode_time = Some(decode_time);
            return;
        };
        self.later_video_units.frames += 1;
        self.later_video_units.ticks = decode_time.saturating_sub(first);
    }
}

#[derive(Debug)]
pub struct HlsMultivariantSink {
    multivariant_playlist_location: String,
    target_duration_secs: u64,
    playlist_length: u64,
    max_files: u64,
    key_uri: String,
    fairplay_key_uri: String,
    // LL-HLS parts for the CMAF inputs, 0 for none
    part_target_ms: u64,
    settings: Vec<StreamSettings>,
    // built at each input's first configure, once every property is set
    streams: Vec<Option<HlsSink>>,
    // `None` for a WebVTT input
    probes: Vec<Option<StreamProbe>>,
    written_multivariant: String,
    log_name: LogName,
    #[cfg(feature = "http-server")]
    http_address: String,
    // `None` serves nothing, `Some(0)` lets the OS pick the port
    #[cfg(feature = "http-server")]
    http_port: Option<u16>,
    #[cfg(feature = "http-server")]
    file_server: Option<crate::httpserver::FileServer>,
}

impl HlsMultivariantSink {
    pub fn new(inputs: usize) -> Self {
        Self {
            multivariant_playlist_location: String::from("multivariant.m3u8"),
            target_duration_secs: 15,
            playlist_length: 5,
            max_files: 10,
            key_uri: String::new(),
            fairplay_key_uri: String::new(),
            part_target_ms: 0,
            settings: alloc::vec![StreamSettings::default(); inputs],
            streams: (0..inputs).map(|_| None).collect(),
            probes: (0..inputs).map(|_| None).collect(),
            written_multivariant: String::new(),
            log_name: LogName::default(),
            #[cfg(feature = "http-server")]
            http_address: String::from(HTTP_DEFAULT_ADDRESS),
            #[cfg(feature = "http-server")]
            http_port: None,
            #[cfg(feature = "http-server")]
            file_server: None,
        }
    }

    #[cfg(feature = "http-server")]
    pub fn http_port(&self) -> Option<u16> {
        self.file_server.as_ref().map(|server| server.port())
    }

    fn sibling_path(&self, name: &str) -> String {
        Path::new(&self.multivariant_playlist_location)
            .with_file_name(name)
            .to_string_lossy()
            .into_owned()
    }

    // RFC 8216 4.3.4.1.1: every group a variant names holds renditions, and names are unique in a group
    fn check_settings(&self) -> Result<(), G2gError> {
        let refuse = |reason: String| {
            g2g_error!(self, "{reason}");
            G2gError::CapsMismatch
        };
        if self.settings.iter().all(|s| s.rendition.is_some()) {
            return Err(refuse(String::from("no input is a variant")));
        }
        for (input, settings) in self.settings.iter().enumerate() {
            if settings.rendition.is_some()
                && (settings.group_id.is_empty() || settings.name.is_empty())
            {
                return Err(refuse(alloc::format!(
                    "input {input}: a rendition needs group-id and name"
                )));
            }
            let duplicate = self.settings[..input].iter().any(|earlier| {
                earlier.rendition.is_some()
                    && earlier.group_id == settings.group_id
                    && earlier.name == settings.name
            });
            if settings.rendition.is_some() && !settings.i_frame_uri.is_empty() {
                return Err(refuse(alloc::format!(
                    "input {input}: an I-frame playlist belongs to a variant, not a rendition"
                )));
            }
            if settings.rendition.is_some() && duplicate {
                return Err(refuse(alloc::format!(
                    "input {input}: another rendition in group {} is named {}",
                    settings.group_id,
                    settings.name
                )));
            }
            let groups = [
                (MediaType::Audio, &settings.audio_group),
                (MediaType::Subtitles, &settings.subtitles_group),
            ];
            for (media_type, group) in groups {
                let has_rendition = self
                    .settings
                    .iter()
                    .any(|other| other.rendition == Some(media_type) && other.group_id == *group);
                if !group.is_empty() && !has_rendition {
                    return Err(refuse(alloc::format!(
                        "input {input}: group {group} has no rendition"
                    )));
                }
            }
        }
        Ok(())
    }

    fn stream_sink(&self, input: usize, caps: &Caps) -> Result<HlsSink, G2gError> {
        let settings = &self.settings[input];
        let playlist = settings.playlist_name(input);
        let stem = playlist.strip_suffix(".m3u8").unwrap_or(&playlist);
        let webvtt = *caps == WEBVTT_CUES;
        let extension = segment_extension(caps);
        let mut sink = HlsSink::new(self.sibling_path(&alloc::format!("{stem}_%05d.{extension}")))
            .with_playlist_location(self.sibling_path(&playlist))
            .with_init_location(self.sibling_path(&alloc::format!("{stem}_init.mp4")))
            .with_target_duration(self.target_duration_secs)
            .with_playlist_length(self.playlist_length)
            .with_max_files(self.max_files);
        sink.set_property("key-uri", PropValue::Str(self.key_uri.clone()))
            .map_err(|_| G2gError::CapsMismatch)?;
        sink.set_property(
            "fairplay-key-uri",
            PropValue::Str(self.fairplay_key_uri.clone()),
        )
        .map_err(|_| G2gError::CapsMismatch)?;
        if !settings.i_frame_uri.is_empty() {
            sink.set_property(
                "i-frame-playlist-location",
                PropValue::Str(self.sibling_path(&settings.i_frame_uri)),
            )
            .map_err(|_| G2gError::CapsMismatch)?;
        }
        // WebVTT segments have no parts
        if !webvtt {
            sink.set_property("part-target", PropValue::Uint(self.part_target_ms))
                .map_err(|_| G2gError::CapsMismatch)?;
        }
        #[cfg(feature = "http-server")]
        if let Some(server) = &self.file_server {
            sink = sink.with_publisher(server.publisher().clone());
        }
        Ok(sink)
    }

    // None until every input has written a segment and named its codecs, since BANDWIDTH and CODECS come from them
    fn multivariant(&self) -> Result<Option<MasterPlaylist>, G2gError> {
        let mut entries = Vec::new();
        for (sink, probe) in self.streams.iter().zip(&self.probes) {
            let Some(sink) = sink.as_ref().filter(|sink| sink.segments_written() > 0) else {
                return Ok(None);
            };
            // WebVTT segments have no init segment, and CODECS names no sample entry for them
            let tracks = match (probe, sink.init_segment()) {
                (Some(StreamProbe::MpegTs(probe)), _) => match &probe.tracks {
                    Some(tracks) => tracks.clone(),
                    None => return Ok(None),
                },
                (_, []) => Vec::new(),
                (_, init) => {
                    let moov = find_box(init, b"moov").ok_or(G2gError::CapsMismatch)?;
                    let trak = find_box(moov, b"trak").ok_or(G2gError::CapsMismatch)?;
                    let entries_box = sample_entries(trak).ok_or(G2gError::CapsMismatch)?;
                    Vec::from([sample_entry_info(entries_box)?])
                }
            };
            entries.push((tracks, sink));
        }
        let mut playlist = MasterPlaylist {
            variants: Vec::new(),
            renditions: Vec::new(),
            session_keys: Vec::new(),
            i_frame_variants: Vec::new(),
        };
        for sink in self.streams.iter().flatten() {
            for key in sink.session_keys() {
                if !playlist.session_keys.contains(key) {
                    playlist.session_keys.push(key.clone());
                }
            }
        }
        for (input, settings) in self.settings.iter().enumerate() {
            let (tracks, sink) = &entries[input];
            let uri = settings.playlist_name(input);
            if let Some(media_type) = settings.rendition {
                playlist.renditions.push(Rendition {
                    media_type,
                    group_id: settings.group_id.clone(),
                    name: settings.name.clone(),
                    language: non_empty(&settings.language),
                    uri: Some(uri),
                    default: settings.default,
                    autoselect: settings.autoselect,
                });
                continue;
            }
            // RFC 8216 4.3.4.2: CODECS lists every format of the variant and of the renditions it names
            let named_renditions =
                self.settings
                    .iter()
                    .zip(&entries)
                    .filter(|(other, _)| match other.rendition {
                        Some(MediaType::Audio) => other.group_id == settings.audio_group,
                        Some(MediaType::Subtitles) => other.group_id == settings.subtitles_group,
                        _ => false,
                    });
            let rendition_tracks = named_renditions.flat_map(|(_, (other_tracks, _))| other_tracks);
            let mut variant_codecs: Vec<String> = Vec::new();
            for track_codecs in tracks
                .iter()
                .chain(rendition_tracks)
                .map(SampleEntryInfo::codecs)
            {
                if !variant_codecs.iter().any(|codecs| codecs == track_codecs) {
                    variant_codecs.push(String::from(track_codecs));
                }
            }
            let video = tracks.iter().find_map(|track| match track {
                SampleEntryInfo::Video {
                    codecs,
                    width,
                    height,
                    supplemental_codec,
                } => Some((
                    codecs,
                    (u32::from(*width), u32::from(*height)),
                    supplemental_codec,
                )),
                _ => None,
            });
            let resolution = video.map(|(_, resolution, _)| resolution);
            let video_range = match (&self.probes[input], video) {
                (_, None) => None,
                (Some(StreamProbe::MpegTs(probe)), _) => probe.video_range,
                _ => Some(video_range(init_segment_transfer(sink.init_segment())?)),
            };
            let supplemental_codecs = video.and_then(|(_, _, supplemental_codec)| {
                supplemental_codec
                    .as_ref()
                    .map(SupplementalCodec::hls_attribute)
            });
            if !settings.i_frame_uri.is_empty() {
                let (video_codecs, _, _) = video.ok_or_else(|| {
                    g2g_error!(
                        self,
                        "input {input}: an I-frame playlist needs a video track"
                    );
                    G2gError::CapsMismatch
                })?;
                playlist.i_frame_variants.push(IFrameVariant {
                    bandwidth: sink.i_frame_peak_bits_per_second(),
                    resolution,
                    codecs: Some(video_codecs.clone()),
                    video_range,
                    uri: settings.i_frame_uri.clone(),
                });
            }
            playlist.variants.push(Variant {
                bandwidth: match settings.bandwidth {
                    0 => sink.peak_bits_per_second(),
                    declared => declared,
                },
                resolution,
                codecs: Some(variant_codecs.join(",")),
                supplemental_codecs,
                frame_rate_millihertz: video.and(
                    self.probes[input]
                        .as_ref()
                        .and_then(StreamProbe::frame_rate_millihertz),
                ),
                video_range,
                uri,
                audio_group: non_empty(&settings.audio_group),
                subtitles_group: non_empty(&settings.subtitles_group),
                video_group: None,
            });
        }
        Ok(Some(playlist))
    }

    // rewritten while a measured BANDWIDTH grows, through a rename so a reader never sees half of it
    fn write_multivariant(&mut self) -> Result<(), G2gError> {
        let Some(playlist) = self.multivariant()? else {
            return Ok(());
        };
        let text = write_master(&playlist);
        if text == self.written_multivariant {
            return Ok(());
        }
        let path = &self.multivariant_playlist_location;
        let staging = alloc::format!("{path}.tmp");
        let io_err = |op, path: &str, e| path_io_err(short_type_name::<Self>(), op, path, e);
        fs::write(&staging, &text).map_err(|e| io_err("write", &staging, e))?;
        fs::rename(&staging, path).map_err(|e| io_err("rename", path, e))?;
        #[cfg(feature = "http-server")]
        if let Some(server) = &self.file_server {
            server
                .publisher()
                .publish(basename(path), path, PLAYLIST_CONTENT_TYPE);
        }
        self.written_multivariant = text;
        Ok(())
    }

    fn set_stream_property(
        &mut self,
        input: usize,
        knob: &str,
        value: PropValue,
    ) -> Result<(), PropError> {
        let settings = self.settings.get_mut(input).ok_or(PropError::Value)?;
        let text = || Ok::<String, PropError>(String::from(value.as_str().ok_or(PropError::Type)?));
        let flag = || value.as_bool().ok_or(PropError::Type);
        match knob {
            "uri" => settings.uri = text()?,
            "bandwidth" => settings.bandwidth = value.as_uint().ok_or(PropError::Type)?,
            "rendition" => {
                settings.rendition = match value.as_str().ok_or(PropError::Type)? {
                    "" => None,
                    "audio" => Some(MediaType::Audio),
                    "subtitles" => Some(MediaType::Subtitles),
                    _ => return Err(PropError::Value),
                }
            }
            "group-id" => settings.group_id = text()?,
            "name" => settings.name = text()?,
            "language" => settings.language = text()?,
            "default" => settings.default = flag()?,
            "autoselect" => settings.autoselect = flag()?,
            "audio-group" => settings.audio_group = text()?,
            "subtitles-group" => settings.subtitles_group = text()?,
            "i-frame-uri" => settings.i_frame_uri = text()?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn stream_property(&self, input: usize, knob: &str) -> Option<PropValue> {
        let settings = self.settings.get(input)?;
        let text = |text: &String| Some(PropValue::Str(text.clone()));
        match knob {
            "uri" => text(&settings.uri),
            "bandwidth" => Some(PropValue::Uint(settings.bandwidth)),
            "rendition" => Some(PropValue::Str(String::from(match settings.rendition {
                Some(MediaType::Audio) => "audio",
                Some(MediaType::Subtitles) => "subtitles",
                _ => "",
            }))),
            "group-id" => text(&settings.group_id),
            "name" => text(&settings.name),
            "language" => text(&settings.language),
            "default" => Some(PropValue::Bool(settings.default)),
            "autoselect" => Some(PropValue::Bool(settings.autoselect)),
            "audio-group" => text(&settings.audio_group),
            "subtitles-group" => text(&settings.subtitles_group),
            "i-frame-uri" => text(&settings.i_frame_uri),
            _ => None,
        }
    }
}

impl MultiInputElement for HlsMultivariantSink {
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
        self.settings.len()
    }

    fn intercept_caps(&self, input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if !self.settings[input].input_caps().contains(upstream_caps) {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self, input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::from_alternatives(
            self.settings[input].input_caps(),
        ))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        if !self.settings[input].input_caps().contains(absolute_caps) {
            return Err(G2gError::CapsMismatch);
        }
        self.check_settings()?;
        #[cfg(feature = "http-server")]
        if let (Some(port), None) = (self.http_port, &self.file_server) {
            self.file_server = Some(crate::httpserver::FileServer::bind(
                &self.http_address,
                port,
            )?);
        }
        if self.streams[input].is_none() {
            self.streams[input] = Some(self.stream_sink(input, absolute_caps)?);
            self.probes[input] = StreamProbe::for_caps(absolute_caps);
        }
        let sink = self.streams[input]
            .as_mut()
            .ok_or(G2gError::NotConfigured)?;
        sink.configure_pipeline(absolute_caps)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
    }

    fn is_terminal(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "HLS multivariant sink",
            "Sink/File",
            "Segments CMAF track files or MPEG-TS into HLS media playlists and writes the multivariant playlist naming them",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            #[cfg(feature = "http-server")]
            if let Some(server) = &mut self.file_server {
                server.start()?;
            }
            if let PipelinePacket::CapsChanged(caps) = &packet {
                if !self.settings[input].input_caps().contains(caps) {
                    return Err(G2gError::CapsMismatch);
                }
            }
            // the frame rate is the one of the input's first segment
            let first_segment = self.streams[input]
                .as_ref()
                .is_some_and(|sink| sink.segments_written() == 0);
            let probed = match (&packet, &mut self.probes[input]) {
                (PipelinePacket::DataFrame(frame), Some(probe)) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    match probe {
                        StreamProbe::MpegTs(probe) if first_segment || probe.tracks.is_none() => {
                            probe.push(bytes)
                        }
                        StreamProbe::Cmaf(rate) if first_segment => {
                            rate.push(bytes)?;
                            Ok(())
                        }
                        _ => Ok(()),
                    }
                }
                (PipelinePacket::Eos, Some(StreamProbe::MpegTs(probe)))
                    if first_segment || probe.tracks.is_none() =>
                {
                    probe.finish()
                }
                _ => Ok(()),
            };
            if let Err(error) = probed {
                g2g_error!(self, "input {input}: {UNNAMED_TS_CODEC}");
                return Err(error);
            }
            let codecs_unnamed = matches!(
                &self.probes[input],
                Some(StreamProbe::MpegTs(probe)) if probe.tracks.is_none()
            );
            if matches!(packet, PipelinePacket::Eos) && codecs_unnamed {
                g2g_error!(self, "input {input}: {NO_TS_CODECS}");
                return Err(G2gError::CapsMismatch);
            }
            self.streams[input]
                .as_mut()
                .ok_or(G2gError::NotConfigured)?
                .process(packet, out)
                .await?;
            self.write_multivariant()
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        HLSMULTIVARIANTSINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some((input, knob)) = split_pad_name(name) {
            return self.set_stream_property(input, knob, value);
        }
        match name {
            "multivariant-playlist-location" => {
                self.multivariant_playlist_location = value.as_str().ok_or(PropError::Type)?.into()
            }
            "target-duration" => {
                self.target_duration_secs = value.as_uint().ok_or(PropError::Type)?
            }
            "playlist-length" => self.playlist_length = value.as_uint().ok_or(PropError::Type)?,
            "max-files" => self.max_files = value.as_uint().ok_or(PropError::Type)?,
            "key-uri" => self.key_uri = value.as_str().ok_or(PropError::Type)?.into(),
            "fairplay-key-uri" => {
                self.fairplay_key_uri = value.as_str().ok_or(PropError::Type)?.into()
            }
            "part-target" => self.part_target_ms = value.as_uint().ok_or(PropError::Type)?,
            #[cfg(feature = "http-server")]
            "http-address" => self.http_address = value.as_str().ok_or(PropError::Type)?.into(),
            #[cfg(feature = "http-server")]
            "http-port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                let port = u16::try_from(port).map_err(|_| PropError::Value)?;
                self.http_port = (port != 0).then_some(port);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some((input, knob)) = split_pad_name(name) {
            return self.stream_property(input, knob);
        }
        match name {
            "multivariant-playlist-location" => {
                Some(PropValue::Str(self.multivariant_playlist_location.clone()))
            }
            "target-duration" => Some(PropValue::Uint(self.target_duration_secs)),
            "playlist-length" => Some(PropValue::Uint(self.playlist_length)),
            "max-files" => Some(PropValue::Uint(self.max_files)),
            "key-uri" => Some(PropValue::Str(self.key_uri.clone())),
            "fairplay-key-uri" => Some(PropValue::Str(self.fairplay_key_uri.clone())),
            "part-target" => Some(PropValue::Uint(self.part_target_ms)),
            #[cfg(feature = "http-server")]
            "http-address" => Some(PropValue::Str(self.http_address.clone())),
            #[cfg(feature = "http-server")]
            "http-port" => Some(PropValue::Uint(u64::from(self.http_port.unwrap_or(0)))),
            _ => None,
        }
    }
}

impl LogSource for HlsMultivariantSink {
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

// the properties table is &'static, so the per-input settings are spelled out for inputs 0 to 7
macro_rules! hlsmultivariantsink_props {
    ([$($i:literal)*]) => {
        &[
            PropertySpec::new(
                "multivariant-playlist-location",
                PropKind::Str,
                "path of the multivariant playlist; media playlists and segments go beside it",
            )
            .with_default("multivariant.m3u8"),
            PropertySpec::new(
                "target-duration",
                PropKind::Uint,
                "target segment duration in seconds",
            )
            .with_default("15"),
            PropertySpec::new(
                "playlist-length",
                PropKind::Uint,
                "segments listed in each media playlist (0 = all)",
            )
            .with_default("5"),
            PropertySpec::new(
                "max-files",
                PropKind::Uint,
                "segment files kept on disk per input (0 = all)",
            )
            .with_default("10"),
            PropertySpec::new(
                "key-uri",
                PropKind::Str,
                "URI of the content key for encrypted inputs, the identity #EXT-X-KEY (empty = not written)",
            ),
            PropertySpec::new(
                "fairplay-key-uri",
                PropKind::Str,
                "FairPlay key URI (skd://...) for cbcs-encrypted inputs (empty = not written)",
            ),
            PropertySpec::new(
                "part-target",
                PropKind::Uint,
                "LL-HLS part target in milliseconds for the CMAF inputs (0 = no parts)",
            )
            .with_default("0"),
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
                "serve every playlist and segment over HTTP on this port (0 = no server)",
            )
            .with_default("0")
            .with_range("0", "65535"),
            $(
                PropertySpec::new(
                    concat!("sink", $i, "-uri"),
                    PropKind::Str,
                    concat!("input ", $i, ": media playlist name (empty = stream_", $i, ".m3u8)"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-bandwidth"),
                    PropKind::Uint,
                    concat!("input ", $i, ": variant BANDWIDTH in bits/second (0 = measured peak)"),
                )
                .with_default("0"),
                PropertySpec::new(
                    concat!("sink", $i, "-rendition"),
                    PropKind::Str,
                    concat!("input ", $i, ": audio or subtitles makes it an EXT-X-MEDIA rendition (empty = variant)"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-group-id"),
                    PropKind::Str,
                    concat!("input ", $i, ": rendition GROUP-ID"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-name"),
                    PropKind::Str,
                    concat!("input ", $i, ": rendition NAME"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-language"),
                    PropKind::Str,
                    concat!("input ", $i, ": rendition LANGUAGE"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-default"),
                    PropKind::Bool,
                    concat!("input ", $i, ": rendition DEFAULT=YES"),
                )
                .with_default("false"),
                PropertySpec::new(
                    concat!("sink", $i, "-autoselect"),
                    PropKind::Bool,
                    concat!("input ", $i, ": rendition AUTOSELECT=YES"),
                )
                .with_default("false"),
                PropertySpec::new(
                    concat!("sink", $i, "-audio-group"),
                    PropKind::Str,
                    concat!("input ", $i, ": AUDIO group the variant plays"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-subtitles-group"),
                    PropKind::Str,
                    concat!("input ", $i, ": SUBTITLES group the variant offers"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-i-frame-uri"),
                    PropKind::Str,
                    concat!("input ", $i, ": I-frame playlist name, listed as EXT-X-I-FRAME-STREAM-INF (empty = none)"),
                ),
            )*
        ]
    };
}

static HLSMULTIVARIANTSINK_PROPS: &[PropertySpec] = hlsmultivariantsink_props!([0 1 2 3 4 5 6 7]);
