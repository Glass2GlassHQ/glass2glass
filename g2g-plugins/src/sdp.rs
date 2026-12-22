// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! RFC 4566 SDP: the shared media-section scanner plus the RTP/AVP mapping from
//! a media description to [`Caps`].
//!
//! An RTP receiver has no in-band stream description, so the SDP a sender
//! publishes (`ffmpeg -sdp_file`, an RTSP `DESCRIBE` body, a file next to the
//! stream) is what tells it the payload type, codec, clock rate, and, via the
//! H.264 / H.265 `fmtp` parameter sets, the geometry. [`SdpMedia::parse`] turns
//! one such description into absolute caps a source can produce.
//!
//! The line scanner ([`scan_sections`]) is the one SDP parser in the workspace:
//! [`crate::st2110sdp`] maps the same sections onto SMPTE ST 2110 essences.
//! Sans-IO (`no_std` + alloc): the caller supplies the text, whether it came
//! from a file, an HTTP body, or an RTSP response.
//!
//! Never trust the stream: an unmappable encoding, a malformed base64 parameter
//! set, or a missing field yields `None` / no geometry rather than a guess.
//!
//! The writer side ([`session_description`] and the per-codec media sections)
//! builds the offers g2g sends: the RTSP server's DESCRIBE body, the
//! `rtspclientsink` ANNOUNCE body and the `sapsink` announcement.

use core::net::{IpAddr, Ipv4Addr};
use core::num::NonZeroU8;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::mediaclock::MediaClock;
use g2g_core::rtp::{CaptureTimeExtensionIds, ABS_CAPTURE_TIME_URI, NTP_64_URI};
use g2g_core::{AudioFormat, Caps, Dim, Rate, RtpPayloadFormat, VideoCodec};

use crate::nalparse::NalCodec;
use crate::rtpdepay::{Mp4aLatmAac, Mpeg4GenericAac, RtpEncoding};
use crate::rtppay::{AAC_AU_INDEX_BITS, AAC_AU_SIZE_BITS};
use crate::textencoding::{base64_decode, base64_encode, hex_encode};

/// One media section's raw SDP fields, before any codec interpretation: the
/// `m=` line plus the attributes under it, with the session-level connection
/// address and reference clock inherited when the section carries none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SdpSection {
    /// The `m=` media kind (`video`, `audio`, `application`, ...).
    pub kind: String,
    pub port: u16,
    pub payload_type: u8,
    /// `c=IN IP4 <addr>` or `c=IN IP6 <addr>` (the TTL and address count
    /// suffixes stripped), section or session level.
    pub address: Option<String>,
    /// `a=rtpmap:` past the payload type, e.g. `H264/90000` or `opus/48000/2`.
    pub rtpmap: Option<String>,
    /// `a=fmtp:` past the payload type, e.g. `packetization-mode=1; sprop-...`.
    pub fmtp: Option<String>,
    /// `a=ptime:` in microseconds.
    pub ptime_us: Option<u32>,
    /// `a=framerate:` as written (`15`, `29.97`).
    pub framerate: Option<String>,
    /// `a=ts-refclk:ptp=...` as `(grandmaster identity, domain)`.
    pub ptp: Option<(String, u8)>,
    pub extmap: Vec<(NonZeroU8, String)>,
    /// `a=control:`, the URL (absolute, or relative to the session URL) an RTSP
    /// SETUP names this section by.
    pub control: Option<String>,
    pub source_filter: Option<SourceFilter>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFilter {
    pub exclusive: bool,
    pub sources: Vec<String>,
}

// `<mode> IN <addrtype> <dest-address> <source>...`, RFC 4570 section 3
fn parse_source_filter(a: &str) -> Option<(String, SourceFilter)> {
    let mut fields = a.split_whitespace();
    let exclusive = match fields.next()? {
        "incl" => false,
        "excl" => true,
        _ => return None,
    };
    if fields.next()? != "IN" || !matches!(fields.next()?, "IP4" | "IP6" | "*") {
        return None;
    }
    let destination = fields.next()?.to_string();
    let sources: Vec<String> = fields.map(String::from).collect();
    if sources.is_empty() {
        return None;
    }
    Some((destination, SourceFilter { exclusive, sources }))
}

fn source_filters(lines: &[&str]) -> Option<Vec<(String, SourceFilter)>> {
    lines
        .iter()
        .filter_map(|line| line.strip_prefix("a=source-filter:"))
        .map(parse_source_filter)
        .collect()
}

fn connection_address(line: &str) -> Option<&str> {
    let address = line
        .strip_prefix("c=IN IP4 ")
        .or_else(|| line.strip_prefix("c=IN IP6 "))?;
    address.split('/').next()
}

/// Scan every media section of an SDP document. Sections whose `m=` or
/// `a=source-filter` line is malformed are skipped; the session-level `c=`,
/// `a=ts-refclk` and `a=source-filter` lines (those before the first `m=`) are
/// inherited by sections that carry none.
pub fn scan_sections(text: &str) -> Vec<SdpSection> {
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("m="))
        .map(|(i, _)| i)
        .collect();
    let Some(&first) = starts.first() else {
        return Vec::new();
    };

    let mut session_address = None;
    let mut session_ptp = None;
    for l in &lines[..first] {
        if let Some(address) = connection_address(l) {
            session_address = Some(address.to_string());
        } else if let Some(a) = l.strip_prefix("a=ts-refclk:ptp=") {
            session_ptp = parse_refclk(a);
        }
    }

    let Some(session_filters) = source_filters(&lines[..first]) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(lines.len());
        let Some(mut section) = scan_one(&lines[start..end]) else {
            continue;
        };
        let Some(media_filters) = source_filters(&lines[start..end]) else {
            continue;
        };
        if section.address.is_none() {
            section.address = session_address.clone();
        }
        if section.ptp.is_none() {
            section.ptp = session_ptp.clone();
        }
        // RFC 4570: media-level source filters replace the session-level ones
        let filters = if media_filters.is_empty() {
            &session_filters
        } else {
            &media_filters
        };
        section.source_filter = filters
            .iter()
            .find(|(destination, _)| {
                destination == "*" || section.address.as_deref() == Some(destination.as_str())
            })
            .map(|(_, filter)| filter.clone());
        out.push(section);
    }
    out
}

/// Scan the lines of a single media section (`lines[0]` is its `m=` line).
fn scan_one(lines: &[&str]) -> Option<SdpSection> {
    // "m=<kind> <port>[/<number of ports>] <proto> <pt>"; a port of 0 means "not carried here".
    let mut m = lines.first()?.strip_prefix("m=")?.split_whitespace();
    let kind = m.next()?.to_string();
    let port = m.next()?.split('/').next()?.parse::<u16>().ok()?;
    let _proto = m.next()?;
    let payload_type = m.next()?.parse::<u8>().ok()?;

    let mut section = SdpSection {
        kind,
        port,
        payload_type,
        ..Default::default()
    };
    for line in &lines[1..] {
        if let Some(address) = connection_address(line) {
            section.address = Some(address.to_string());
        } else if let Some(a) = line.strip_prefix("a=rtpmap:") {
            if let Some(rtpmap) = for_payload_type(a, payload_type) {
                section.rtpmap = Some(rtpmap.to_string());
            }
        } else if let Some(a) = line.strip_prefix("a=fmtp:") {
            if let Some(fmtp) = for_payload_type(a, payload_type) {
                section.fmtp = Some(fmtp.to_string());
            }
        } else if let Some(a) = line.strip_prefix("a=ptime:") {
            section.ptime_us = parse_ptime_us(a);
        } else if let Some(a) = line.strip_prefix("a=framerate:") {
            section.framerate = Some(a.trim().to_string());
        } else if let Some(a) = line.strip_prefix("a=ts-refclk:ptp=") {
            section.ptp = parse_refclk(a);
        } else if let Some(a) = line.strip_prefix("a=extmap:") {
            section.extmap.extend(parse_extmap(a));
        } else if let Some(a) = line.strip_prefix("a=control:") {
            section.control = Some(a.trim().to_string());
        }
    }
    if section.rtpmap.is_none() {
        section.rtpmap = STATIC_PAYLOAD_TYPES
            .iter()
            .find(|(static_type, _)| *static_type == payload_type)
            .map(|(_, rtpmap)| rtpmap.to_string());
    }
    Some(section)
}

// the RFC 3551 static payload types g2g has caps for, which need no `a=rtpmap`
const STATIC_PAYLOAD_TYPES: [(u8, &str); 3] =
    [(0, "PCMU/8000/1"), (8, "PCMA/8000/1"), (26, "JPEG/90000")];

/// The text after `<pt> ` of an `a=rtpmap:` / `a=fmtp:` value, when `<pt>` is
/// `payload_type`.
fn for_payload_type(s: &str, payload_type: u8) -> Option<&str> {
    let (pt, rest) = s.split_once(' ')?;
    (pt.parse::<u8>().ok()? == payload_type).then_some(rest)
}

// `<id>[/<direction>] <uri> [<attributes>]`, RFC 8285 section 5
fn parse_extmap(a: &str) -> Option<(NonZeroU8, String)> {
    let mut fields = a.split_whitespace();
    let id = fields
        .next()?
        .split('/')
        .next()?
        .parse::<NonZeroU8>()
        .ok()?;
    Some((id, fields.next()?.to_string()))
}

// the `a=extmap` lines `parse_extmap` reads back, one per capture-time extension in use
pub fn capture_time_extmap(ids: &CaptureTimeExtensionIds) -> String {
    [
        (ids.abs_capture_time, ABS_CAPTURE_TIME_URI),
        (ids.ntp_64, NTP_64_URI),
    ]
    .into_iter()
    .filter_map(|(id, uri)| Some(format!("a=extmap:{} {uri}\r\n", id?)))
    .collect()
}

/// Parse `IEEE1588-2008:<gmid>:<domain>` into `(gmid, domain)`.
fn parse_refclk(a: &str) -> Option<(String, u8)> {
    let rest = a.split_once(':')?.1; // drop the profile
    let (gmid, domain) = rest.rsplit_once(':')?;
    Some((gmid.to_string(), domain.parse::<u8>().ok()?))
}

/// Parse an `a=ptime:` value in (fractional) milliseconds to microseconds.
fn parse_ptime_us(s: &str) -> Option<u32> {
    let s = s.trim();
    match s.split_once('.') {
        Some((ms, frac)) => {
            // Take up to 3 fractional digits (millisecond -> microsecond).
            let mut micros = ms.parse::<u32>().ok()?.checked_mul(1000)?;
            let mut scale = 100u32;
            for c in frac.chars().take(3) {
                micros = micros.checked_add(c.to_digit(10)? * scale)?;
                scale /= 10;
            }
            Some(micros)
        }
        None => s.parse::<u32>().ok()?.checked_mul(1000),
    }
}

/// One RTP/AVP media description resolved to the caps a receiver of it produces.
#[derive(Clone, Debug, PartialEq)]
pub struct SdpMedia {
    /// What a receiver of this stream produces. Video geometry is filled in from
    /// the `fmtp` parameter sets when they are present, and left `Dim::Any` /
    /// `Rate::Any` otherwise (the in-band SPS is authoritative either way).
    pub caps: Caps,
    pub payload_type: u8,
    /// RTP media clock from the `rtpmap` (90000 for video, the sample rate for
    /// audio).
    pub clock_rate: u32,
    /// The `c=` connection address, or `0.0.0.0` when the SDP carries none.
    pub address: String,
    /// The `m=` port. 0 means the SDP does not pin one.
    pub port: u16,
    /// Annex-B parameter sets decoded from `sprop-parameter-sets` (H.264) or
    /// `sprop-vps` / `sprop-sps` / `sprop-pps` (H.265). Empty when the SDP
    /// carries none.
    pub parameter_sets: Vec<u8>,
    pub extmap: Vec<(NonZeroU8, String)>,
    // `None` unless the section is mpeg4-generic AAC whose fmtp a depayloader can follow
    pub mpeg4_generic_aac: Option<Mpeg4GenericAac>,
    // `None` unless the section is MP4A-LATM AAC whose fmtp a depayloader can follow
    pub mp4a_latm_aac: Option<Mp4aLatmAac>,
    pub source_filter: Option<SourceFilter>,
}

impl SdpMedia {
    /// Map the first media section this understands. `None` when the document
    /// has no section with a mappable `rtpmap` encoding.
    pub fn parse(text: &str) -> Option<Self> {
        Self::parse_all(text).into_iter().next()
    }

    /// Map every media section whose encoding is known, in document order.
    /// Unmappable sections are skipped rather than failing the whole document,
    /// so a program carrying one unsupported codec still configures the rest.
    pub fn parse_all(text: &str) -> Vec<Self> {
        scan_sections(text)
            .into_iter()
            .filter_map(|s| Self::from_section(&s))
            .collect()
    }

    /// The receive path for this section's AAC, `None` when it carries no AAC a
    /// depayloader can follow.
    pub fn aac_encoding(&self) -> Option<RtpEncoding> {
        self.mpeg4_generic_aac
            .clone()
            .map(RtpEncoding::Aac)
            .or_else(|| self.mp4a_latm_aac.clone().map(RtpEncoding::AacLatm))
    }

    pub fn capture_time_ids(&self) -> CaptureTimeExtensionIds {
        let mut ids = CaptureTimeExtensionIds::default();
        for (id, uri) in &self.extmap {
            ids.assign_extmap(*id, uri);
        }
        ids
    }

    pub(crate) fn from_section(s: &SdpSection) -> Option<Self> {
        let rtpmap = s.rtpmap.as_deref()?;
        let mut parts = rtpmap.split('/');
        let encoding = parts.next()?;
        let declared_clock_rate = parts.next()?.parse::<u32>().ok()?;
        let channels = parts.next().and_then(|c| c.parse::<u8>().ok()).unwrap_or(1);
        // gst's sdpmessage reads a rate of 0, which some RTSP servers send, as the encoding's default
        let clock_rate = match (declared_clock_rate, encoding_kind(encoding)?) {
            (0, Encoding::Video(_)) => VIDEO_CLOCK_HZ,
            (0, Encoding::Audio(AudioFormat::Opus)) => OPUS_CLOCK_HZ,
            (0, Encoding::Audio(AudioFormat::Mulaw | AudioFormat::Alaw)) => {
                crate::g711::G711_CLOCK_RATE_HZ
            }
            (0, Encoding::Audio(_)) => return None,
            (declared, _) => declared,
        };

        let mut parameter_sets = Vec::new();
        let mpeg4_generic_aac = s
            .fmtp
            .as_deref()
            .filter(|_| encoding.eq_ignore_ascii_case(MPEG4_GENERIC))
            .and_then(|fmtp| mpeg4_generic_aac(fmtp, clock_rate));
        let mp4a_latm_aac = s
            .fmtp
            .as_deref()
            .filter(|_| encoding.eq_ignore_ascii_case(MP4A_LATM))
            .and_then(|fmtp| mp4a_latm_aac(fmtp, clock_rate));
        let caps = match encoding_kind(encoding)? {
            Encoding::Video(codec) => {
                if let Some(fmtp) = s.fmtp.as_deref() {
                    parameter_sets = sprop_parameter_sets(codec, fmtp);
                }
                let (width, height, sps_fps) = match sps_geometry(codec, &parameter_sets) {
                    Some(g) => (Dim::Fixed(g.width), Dim::Fixed(g.height), g.framerate),
                    None => (Dim::Any, Dim::Any, None),
                };
                Caps::CompressedVideo {
                    codec,
                    width,
                    height,
                    // The SDP's own a=framerate wins over the SPS VUI: it is what
                    // the sender declares it is actually sending.
                    framerate: s
                        .framerate
                        .as_deref()
                        .and_then(parse_q16_fps)
                        .or(sps_fps)
                        .map_or(Rate::Any, Rate::Fixed),
                    colorimetry: g2g_core::Colorimetry::UNKNOWN,
                    pixel_aspect: g2g_core::PixelAspect::Any,
                    alignment: g2g_core::BitstreamAlignment::Unspecified,
                }
            }
            Encoding::Audio(format) => Caps::Audio {
                format,
                channels,
                sample_rate: clock_rate,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
        };
        Some(SdpMedia {
            caps,
            payload_type: s.payload_type,
            clock_rate,
            address: s.address.clone().unwrap_or_else(|| "0.0.0.0".to_string()),
            port: s.port,
            parameter_sets,
            extmap: s.extmap.clone(),
            mpeg4_generic_aac,
            mp4a_latm_aac,
            source_filter: s.source_filter.clone(),
        })
    }
}

const MPEG4_GENERIC: &str = "mpeg4-generic";

// RFC 3640 4.1: these AU header fields are absent unless the fmtp gives them a length
const UNSUPPORTED_AU_HEADER_FIELDS: [&str; 5] = [
    "ctsdeltalength",
    "dtsdeltalength",
    "randomaccessindication",
    "streamstateindication",
    "auxiliarydatasizelength",
];

// `None` for a mode other than AAC-hbr / AAC-lbr, an AU header field past size and index, or a
// config ADTS cannot carry
pub(crate) fn mpeg4_generic_aac(fmtp: &str, clock_rate_hz: u32) -> Option<Mpeg4GenericAac> {
    const AAC_MODES: [&str; 2] = ["AAC-hbr", "AAC-lbr"];
    const MAX_FIELD_BITS: u32 = 16;
    let mode = fmtp_param(fmtp, "mode")?;
    if !AAC_MODES
        .iter()
        .any(|known| mode.eq_ignore_ascii_case(known))
    {
        return None;
    }
    let field_bits = |key: &str| -> Option<u32> {
        match fmtp_param(fmtp, key) {
            None => Some(0),
            Some(value) => value
                .parse::<u32>()
                .ok()
                .filter(|&bits| bits <= MAX_FIELD_BITS),
        }
    };
    if UNSUPPORTED_AU_HEADER_FIELDS
        .iter()
        .any(|key| field_bits(key) != Some(0))
    {
        return None;
    }
    let audio_specific_config = crate::textencoding::hex_decode(fmtp_param(fmtp, "config")?)?;
    Some(Mpeg4GenericAac {
        size_length: field_bits("sizelength").filter(|&bits| bits > 0)?,
        index_length: field_bits("indexlength")?,
        index_delta_length: field_bits("indexdeltalength")?,
        clock_rate_hz,
        ticks_per_access_unit: aac_ticks_per_access_unit(&audio_specific_config, clock_rate_hz)?,
        audio_specific_config,
    })
}

// `None` for a configuration ADTS cannot carry
fn aac_ticks_per_access_unit(audio_specific_config: &[u8], clock_rate_hz: u32) -> Option<u32> {
    crate::aacparse::adts_from_asc(audio_specific_config, &[])?;
    let core_rate = crate::aacparse::audio_specific_config_info(audio_specific_config)?.sample_rate;
    let ticks = (u64::from(crate::aacparse::SAMPLES_PER_ACCESS_UNIT) * u64::from(clock_rate_hz))
        .checked_div(u64::from(core_rate))?;
    u32::try_from(ticks).ok()
}

const MP4A_LATM: &str = "MP4A-LATM";

// RFC 6416 7.1: `cpresent` defaults to 1, the StreamMuxConfig in band, which the depayloader does not read
pub(crate) fn mp4a_latm_aac(fmtp: &str, clock_rate_hz: u32) -> Option<Mp4aLatmAac> {
    if fmtp_param(fmtp, "cpresent")? != "0" {
        return None;
    }
    let stream_mux_config = crate::textencoding::hex_decode(fmtp_param(fmtp, "config")?)?;
    let audio_specific_config = latm_audio_specific_config(&stream_mux_config)?;
    Some(Mp4aLatmAac {
        clock_rate_hz,
        ticks_per_access_unit: aac_ticks_per_access_unit(&audio_specific_config, clock_rate_hz)?,
        audio_specific_config,
    })
}

// ISO/IEC 14496-3 1.7.3 StreamMuxConfig, audioMuxVersion 0 with one program of one layer
fn latm_audio_specific_config(stream_mux_config: &[u8]) -> Option<Vec<u8>> {
    let mut reader = crate::annexb::BitReader::new(stream_mux_config);
    let audio_mux_version = reader.read_bits(1)?;
    let all_streams_same_time_framing = reader.read_bits(1)?;
    let _num_sub_frames = reader.read_bits(6)?;
    let num_program = reader.read_bits(4)?;
    let num_layer = reader.read_bits(3)?;
    if audio_mux_version != 0
        || all_streams_same_time_framing != 1
        || num_program != 0
        || num_layer != 0
    {
        return None;
    }
    // the AudioSpecificConfig starts on bit 15
    let mut writer = crate::annexb::BitWriter::default();
    while let Some(bit) = reader.read_bit() {
        writer.write_bit(bit);
    }
    Some(writer.into_bytes())
}

/// What an `rtpmap` encoding name carries.
enum Encoding {
    Video(VideoCodec),
    Audio(AudioFormat),
}

/// Map an RTP `rtpmap` encoding name (case-insensitive, RFC 4566) to the codec
/// it names. `None` for an encoding g2g has no caps kind for.
fn encoding_kind(name: &str) -> Option<Encoding> {
    // Compare uppercased without allocating: the names are short and ASCII.
    let eq = |want: &str| name.eq_ignore_ascii_case(want);
    Some(match () {
        _ if eq("H264") => Encoding::Video(VideoCodec::H264),
        _ if eq("H265") || eq("HEVC") => Encoding::Video(VideoCodec::H265),
        _ if eq("VP8") => Encoding::Video(VideoCodec::Vp8),
        _ if eq("VP9") => Encoding::Video(VideoCodec::Vp9),
        _ if eq("AV1") || eq("AV1X") => Encoding::Video(VideoCodec::Av1),
        _ if eq("JPEG") => Encoding::Video(VideoCodec::Mjpeg),
        _ if eq("opus") => Encoding::Audio(AudioFormat::Opus),
        _ if eq("mpeg4-generic") || eq("MP4A-LATM") => Encoding::Audio(AudioFormat::Aac),
        _ if eq("PCMU") => Encoding::Audio(AudioFormat::Mulaw),
        _ if eq("PCMA") => Encoding::Audio(AudioFormat::Alaw),
        _ => return None,
    })
}

/// Decode the codec's `fmtp` parameter sets into one Annex-B buffer, in the
/// order a decoder wants them (H.265: VPS, SPS, PPS). A parameter set that is
/// not valid base64 is dropped.
fn sprop_parameter_sets(codec: VideoCodec, fmtp: &str) -> Vec<u8> {
    let keys: &[&str] = match codec {
        VideoCodec::H264 => &["sprop-parameter-sets"],
        VideoCodec::H265 => &["sprop-vps", "sprop-sps", "sprop-pps"],
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    for key in keys {
        let Some(value) = fmtp_param(fmtp, key) else {
            continue;
        };
        for encoded in value.split(',') {
            let Some(nal) = base64_decode(encoded.trim()) else {
                continue;
            };
            if nal.is_empty() {
                continue;
            }
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&nal);
        }
    }
    out
}

/// The value of one `key=value` parameter in an `fmtp` line (`;`-separated,
/// case-insensitive key).
fn fmtp_param<'a>(fmtp: &'a str, key: &str) -> Option<&'a str> {
    fmtp.split(';').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        k.trim().eq_ignore_ascii_case(key).then(|| v.trim())
    })
}

/// Geometry from the SPS in `parameter_sets`, for the codecs whose parameter
/// sets carry it.
fn sps_geometry(codec: VideoCodec, parameter_sets: &[u8]) -> Option<crate::nalparse::SpsGeometry> {
    match codec {
        VideoCodec::H264 => crate::h264parse::H264Codec::extract_sps_info(parameter_sets),
        VideoCodec::H265 => crate::h265parse::H265Codec::extract_sps_info(parameter_sets),
        _ => None,
    }
}

/// Parse an `a=framerate:` value (`15`, `29.97`) into Q16 fixed-point fps, the
/// [`Rate::Fixed`] unit. Integer math only (no `f64::round` in `no_std`).
fn parse_q16_fps(s: &str) -> Option<u32> {
    let s = s.trim();
    let (whole, frac) = match s.split_once('.') {
        Some((w, f)) => (w, f),
        None => (s, ""),
    };
    let whole_q16 = framerate_q16_from_fraction(whole.parse::<u32>().ok()?, 1)?;
    let mut num = 0u32;
    let mut den = 1u32;
    for c in frac.chars().take(6) {
        num = num.checked_mul(10)?.checked_add(c.to_digit(10)?)?;
        den = den.checked_mul(10)?;
    }
    let q16 = whole_q16.checked_add(framerate_q16_from_fraction(num, den)?)?;
    (q16 > 0).then_some(q16)
}

const VIDEO_CLOCK_HZ: u32 = MediaClock::VIDEO_RATE_HZ;
// RFC 7587 fixes the Opus rtpmap at 48 kHz and two channels whatever the stream carries
pub const OPUS_CLOCK_HZ: u32 = 48_000;
pub const OPUS_RTPMAP_CHANNELS: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionHeader<'a> {
    pub session_id: u64,
    pub session_version: u64,
    pub origin_address: IpAddr,
    pub name: &'a str,
    pub connection_address: IpAddr,
    pub multicast_ttl: u32,
}

impl SessionHeader<'static> {
    // RTSP gives each stream's address in the SETUP reply, not in the SDP
    pub const UNSPECIFIED: SessionHeader<'static> = SessionHeader {
        session_id: 0,
        session_version: 0,
        origin_address: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
        name: "g2g",
        connection_address: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
        multicast_ttl: 0,
    };
}

fn network_address(address: IpAddr) -> String {
    match address {
        IpAddr::V4(v4) => format!("IN IP4 {v4}"),
        IpAddr::V6(v6) => format!("IN IP6 {v6}"),
    }
}

pub fn session_description(header: &SessionHeader<'_>, media_sections: &[String]) -> String {
    let mut connection = network_address(header.connection_address);
    // RFC 4566 section 5.7 requires the TTL on an IPv4 multicast address and forbids it on IPv6
    if let IpAddr::V4(v4) = header.connection_address {
        if v4.is_multicast() {
            connection.push_str(&format!("/{}", header.multicast_ttl));
        }
    }
    let mut sdp = format!(
        "v=0\r\n\
         o=- {} {} {}\r\n\
         s={}\r\n\
         c={connection}\r\n\
         t=0 0\r\n",
        header.session_id,
        header.session_version,
        network_address(header.origin_address),
        header.name,
    );
    for section in media_sections {
        sdp.push_str(section);
    }
    sdp
}

// the media section's control path, relative to the session URL
pub fn stream_control(stream_id: usize) -> String {
    format!("streamid={stream_id}")
}

fn rtp_media_lines(
    kind: &str,
    port: u16,
    payload_type: u8,
    rtpmap: &str,
    fmtp: Option<&str>,
) -> String {
    let pt = payload_type & 0x7F;
    let mut section = format!("m={kind} {port} RTP/AVP {pt}\r\na=rtpmap:{pt} {rtpmap}\r\n");
    if let Some(fmtp) = fmtp {
        section.push_str(&format!("a=fmtp:{pt} {fmtp}\r\n"));
    }
    section
}

fn media_section(
    kind: &str,
    payload_type: u8,
    rtpmap: &str,
    fmtp: Option<String>,
    stream_id: usize,
) -> String {
    let mut section = rtp_media_lines(kind, 0, payload_type, rtpmap, fmtp.as_deref());
    section.push_str(&format!("a=control:{}\r\n", stream_control(stream_id)));
    section
}

// `None` until the caps state the payload format, payload type and clock rate
pub fn rtp_caps_media_section(caps: &Caps, port: u16) -> Option<String> {
    let Caps::Rtp {
        format: Some(format),
        payload_type: Some(payload_type),
        clock_rate: Some(clock_rate),
        fmtp,
        media,
    } = caps
    else {
        return None;
    };
    let mut rtpmap = format!("{}/{clock_rate}", format.encoding_name());
    let channels = match (format, media.as_deref()) {
        (RtpPayloadFormat::Opus, _) => Some(OPUS_RTPMAP_CHANNELS),
        (_, Some(Caps::Audio { channels, .. })) => Some(*channels),
        _ => None,
    };
    if let Some(channels) = channels {
        rtpmap.push_str(&format!("/{channels}"));
    }
    Some(rtp_media_lines(
        format.media_kind(),
        port,
        *payload_type,
        &rtpmap,
        fmtp.as_deref(),
    ))
}

pub fn h264_media_section(
    payload_type: u8,
    sps: Option<&[u8]>,
    pps: Option<&[u8]>,
    stream_id: usize,
) -> String {
    media_section(
        "video",
        payload_type,
        &format!("H264/{VIDEO_CLOCK_HZ}"),
        h264_fmtp(sps, pps),
        stream_id,
    )
}

/// The RFC 6184 §8.1 `a=fmtp` parameters for an H.264 stream: `packetization-mode=1`
/// (the packetizer emits single-NAL and FU-A packets), the base64 parameter
/// sets, and the profile / level the SPS declares. `None` when either parameter
/// set is missing or the SPS is too short to carry
/// `profile_idc / profile_iop / level_idc`, so a malformed stream leaves the
/// offer bare rather than advertising a profile nothing can honour.
pub(crate) fn h264_fmtp(sps: Option<&[u8]>, pps: Option<&[u8]>) -> Option<String> {
    let (sps, pps) = (sps?, pps?);
    // profile_idc, profile_iop (the constraint-set flags), level_idc: the three
    // bytes after the NAL header byte.
    let profile_level = sps.get(1..4)?;
    let mut hex = String::with_capacity(6);
    for b in profile_level {
        hex.push_str(&format!("{b:02X}"));
    }
    Some(format!(
        "packetization-mode=1; sprop-parameter-sets={},{}; profile-level-id={hex}",
        base64_encode(sps),
        base64_encode(pps),
    ))
}

/// SDP `a=rtpmap` encoding name of an uncompressed ONVIF metadata track
/// (Streaming spec 5.2.2.4).
pub const ONVIF_METADATA_ENCODING: &str = "vnd.onvif.metadata";

pub fn onvif_metadata_media_section(payload_type: u8, stream_id: usize) -> String {
    media_section(
        "application",
        payload_type,
        &format!("{ONVIF_METADATA_ENCODING}/{VIDEO_CLOCK_HZ}"),
        None,
        stream_id,
    )
}

// RFC 7798 §7.1 parameter sets, as ffmpeg writes them
pub fn h265_media_section(
    payload_type: u8,
    vps: &[u8],
    sps: &[u8],
    pps: &[u8],
    stream_id: usize,
) -> String {
    media_section(
        "video",
        payload_type,
        &format!("H265/{VIDEO_CLOCK_HZ}"),
        Some(h265_fmtp(vps, sps, pps)),
        stream_id,
    )
}

pub(crate) fn h265_fmtp(vps: &[u8], sps: &[u8], pps: &[u8]) -> String {
    format!(
        "sprop-vps={}; sprop-sps={}; sprop-pps={}",
        base64_encode(vps),
        base64_encode(sps),
        base64_encode(pps),
    )
}

pub fn aac_media_section(
    payload_type: u8,
    audio_specific_config: &[u8],
    sample_rate: u32,
    channels: u8,
    stream_id: usize,
) -> String {
    media_section(
        "audio",
        payload_type,
        &format!("MPEG4-GENERIC/{sample_rate}/{channels}"),
        Some(aac_fmtp(audio_specific_config)),
        stream_id,
    )
}

pub(crate) fn aac_fmtp(audio_specific_config: &[u8]) -> String {
    format!(
        "profile-level-id=1;mode=AAC-hbr;sizelength={AAC_AU_SIZE_BITS};indexlength={AAC_AU_INDEX_BITS};indexdeltalength={AAC_AU_INDEX_BITS}; config={}",
        hex_encode(audio_specific_config),
    )
}

pub fn opus_media_section(payload_type: u8, channels: u8, stream_id: usize) -> String {
    media_section(
        "audio",
        payload_type,
        &format!("opus/{OPUS_CLOCK_HZ}/{OPUS_RTPMAP_CHANNELS}"),
        opus_fmtp(channels),
        stream_id,
    )
}

pub(crate) fn opus_fmtp(channels: u8) -> Option<String> {
    (channels == OPUS_RTPMAP_CHANNELS).then(|| String::from("sprop-stereo=1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The SDP `ffmpeg -f rtp -sdp_file` writes for a 320x240@15 H.264 stream
    /// (`-flags +global_header`, so the parameter sets ride in the fmtp).
    const FFMPEG_H264_SDP: &str = "v=0\r\n\
        o=- 0 0 IN IP4 127.0.0.1\r\n\
        s=No Name\r\n\
        c=IN IP4 127.0.0.1\r\n\
        t=0 0\r\n\
        a=tool:libavformat 62.12.102\r\n\
        m=video 45999 RTP/AVP 96\r\n\
        a=framerate:15\r\n\
        a=rtpmap:96 H264/90000\r\n\
        a=fmtp:96 packetization-mode=1; \
        sprop-parameter-sets=Z/QADJGWgUH7ARAAAAMAEAAAAwHg8UKq,aM4PGSA=; profile-level-id=F4000C\r\n";

    #[test]
    fn an_ipv6_connection_address_loses_its_address_count() {
        let sdp = FFMPEG_H264_SDP.replace("c=IN IP4 127.0.0.1", "c=IN IP6 ff15::101/3");
        let media = SdpMedia::parse(&sdp).expect("maps the H.264 section");
        assert_eq!(media.address, "ff15::101");
    }

    #[test]
    fn ffmpeg_h264_sdp_maps_to_absolute_caps() {
        let media = SdpMedia::parse(FFMPEG_H264_SDP).expect("maps the H.264 section");
        assert_eq!(media.payload_type, 96);
        assert_eq!(media.clock_rate, 90_000);
        assert_eq!(media.port, 45999);
        assert_eq!(media.address, "127.0.0.1", "session-level c= is inherited");
        assert_eq!(
            media.caps,
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                width: Dim::Fixed(320),
                height: Dim::Fixed(240),
                framerate: Rate::Fixed(15 << 16),
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            },
            "geometry comes from the sprop SPS, rate from a=framerate"
        );
        // The parameter sets decode to Annex-B SPS (type 7) then PPS (type 8).
        assert_eq!(&media.parameter_sets[..5], &[0, 0, 0, 1, 0x67]);
        assert!(
            media
                .parameter_sets
                .windows(5)
                .any(|w| w == [0, 0, 0, 1, 0x68]),
            "PPS follows the SPS"
        );
    }

    #[test]
    fn a_media_source_filter_replaces_the_session_one_for_its_address() {
        let text = "v=0\r\n\
            c=IN IP4 232.0.0.1\r\n\
            a=source-filter: incl IN IP4 * 192.0.2.1 192.0.2.2\r\n\
            m=video 5000 RTP/AVP 96\r\n\
            a=rtpmap:96 H264/90000\r\n\
            m=video 5002 RTP/AVP 96\r\n\
            a=rtpmap:96 H264/90000\r\n\
            a=source-filter: excl IN IP4 232.0.0.9 192.0.2.3\r\n\
            a=source-filter: excl IN IP4 232.0.0.1 192.0.2.4\r\n\
            m=video 5004 RTP/AVP 96\r\n\
            a=rtpmap:96 H264/90000\r\n\
            a=source-filter: incl IN IP4 232.0.0.1\r\n";
        let sections = scan_sections(text);
        assert_eq!(
            sections.len(),
            2,
            "a filter with no source drops its section"
        );
        assert_eq!(
            sections[0].source_filter,
            Some(SourceFilter {
                exclusive: false,
                sources: alloc::vec!["192.0.2.1".to_string(), "192.0.2.2".to_string()],
            }),
            "the session filter covers every address"
        );
        assert_eq!(
            sections[1].source_filter,
            Some(SourceFilter {
                exclusive: true,
                sources: alloc::vec!["192.0.2.4".to_string()],
            }),
            "the media filter for the section's own address applies"
        );
    }

    #[test]
    fn an_m_line_with_a_port_count_takes_its_first_port() {
        let text = "v=0\r\n\
            m=audio 5006/2 RTP/AVP 111\r\n\
            a=rtpmap:111 opus/48000/2\r\n";
        let sections = scan_sections(text);
        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].port, 5006);
        assert_eq!(sections[0].payload_type, 111);
    }

    #[test]
    fn rtpmap_and_fmtp_lines_for_another_payload_type_are_ignored() {
        let text = "v=0\r\n\
            m=audio 5006 RTP/AVP 111\r\n\
            a=rtpmap:96 H264/90000\r\n\
            a=rtpmap:111 opus/48000/2\r\n\
            a=fmtp:111 useinbandfec=1\r\n\
            a=fmtp:96 packetization-mode=1\r\n";
        let sections = scan_sections(text);
        assert_eq!(sections[0].rtpmap.as_deref(), Some("opus/48000/2"));
        assert_eq!(sections[0].fmtp.as_deref(), Some("useinbandfec=1"));
    }

    #[test]
    fn a_static_payload_type_needs_no_rtpmap() {
        let media = SdpMedia::parse("v=0\r\nm=audio 5004 RTP/AVP 8\r\n").expect("PCMA");
        assert_eq!(
            media.caps,
            Caps::Audio {
                format: AudioFormat::Alaw,
                channels: 1,
                sample_rate: 8_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            }
        );
    }

    #[test]
    fn opus_section_maps_to_audio_caps() {
        let text = "v=0\r\n\
            m=audio 5006 RTP/AVP 111\r\n\
            a=rtpmap:111 opus/48000/2\r\n\
            a=fmtp:111 minptime=10;useinbandfec=1\r\n";
        let media = SdpMedia::parse(text).expect("maps the opus section");
        assert_eq!(
            media.caps,
            Caps::Audio {
                format: AudioFormat::Opus,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            }
        );
        assert_eq!(media.payload_type, 111);
    }

    #[test]
    fn parse_all_keeps_both_sections_and_skips_unknown_codecs() {
        let text = "v=0\r\n\
            c=IN IP4 239.1.2.3\r\n\
            m=video 5000 RTP/AVP 96\r\n\
            a=rtpmap:96 H264/90000\r\n\
            m=audio 5002 RTP/AVP 111\r\n\
            a=rtpmap:111 opus/48000/2\r\n\
            m=application 5004 RTP/AVP 100\r\n\
            a=rtpmap:100 nonsense/8000\r\n";
        let all = SdpMedia::parse_all(text);
        assert_eq!(all.len(), 2, "the unmappable section is skipped");
        assert!(matches!(all[0].caps, Caps::CompressedVideo { .. }));
        assert!(matches!(all[1].caps, Caps::Audio { .. }));
        assert!(all.iter().all(|m| m.address == "239.1.2.3"));
        // No fmtp: the codec is known but the geometry is not invented.
        assert_eq!(
            all[0].caps,
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                width: Dim::Any,
                height: Dim::Any,
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            }
        );
    }

    #[test]
    fn malformed_input_yields_nothing_rather_than_a_guess() {
        assert!(SdpMedia::parse("v=0\r\ns=x\r\n").is_none(), "no m= line");
        // A truncated m= line.
        assert!(SdpMedia::parse("m=video 5000\r\na=rtpmap:96 H264/90000\r\n").is_none());
        // A zero clock rate takes the encoding's default, as gst's sdpmessage does.
        let zero_rate = SdpMedia::parse("m=video 5000 RTP/AVP 96\r\na=rtpmap:96 H264/0\r\n")
            .expect("H264 at its default rate");
        assert_eq!(zero_rate.clock_rate, VIDEO_CLOCK_HZ);
        assert!(
            SdpMedia::parse("m=audio 5000 RTP/AVP 97\r\na=rtpmap:97 MP4A-LATM/0\r\n").is_none()
        );
        // Bad base64 in the sprop: the codec still maps, the geometry does not.
        let bad = "m=video 5000 RTP/AVP 96\r\n\
            a=rtpmap:96 H264/90000\r\n\
            a=fmtp:96 sprop-parameter-sets=!!!!,aM4PGSA=\r\n";
        let media = SdpMedia::parse(bad).expect("codec still maps");
        assert!(matches!(
            media.caps,
            Caps::CompressedVideo {
                width: Dim::Any,
                ..
            }
        ));
    }

    #[test]
    fn fractional_framerate_becomes_q16() {
        // 29.97 fps: 29 << 16 plus 0.97 scaled to 1/65536.
        let q16 = parse_q16_fps("29.97").expect("parses");
        assert_eq!(q16 >> 16, 29);
        assert_eq!(q16, (29 << 16) + ((97u32 << 16) / 100));
        assert_eq!(parse_q16_fps("15"), Some(15 << 16));
        assert_eq!(parse_q16_fps("0"), None, "a zero rate is not a rate");
        assert_eq!(parse_q16_fps("x"), None);
    }

    #[test]
    fn extmap_lines_carry_their_ids_and_uris() {
        let sdp = "v=0\r\nm=video 5004 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n\
                   a=extmap:3 urn:ietf:params:rtp-hdrext:ntp-64\r\n\
                   a=extmap:20/sendonly http://www.webrtc.org/experiments/rtp-hdrext/abs-capture-time\r\n\
                   a=extmap:0 urn:ietf:params:rtp-hdrext:toffset\r\n\
                   a=extmap:x urn:bogus\r\n";
        let media = SdpMedia::parse(sdp).expect("an H.264 section");
        let ids: Vec<(u8, &str)> = media
            .extmap
            .iter()
            .map(|(id, uri)| (id.get(), uri.as_str()))
            .collect();
        assert_eq!(
            ids,
            alloc::vec![
                (3, g2g_core::rtp::NTP_64_URI),
                (20, g2g_core::rtp::ABS_CAPTURE_TIME_URI)
            ],
            "id 0 and a non-numeric id are not RFC 8285 ids"
        );
    }

    #[test]
    fn rtp_caps_session_reads_back_with_its_address_port_and_codec() {
        let caps = Caps::Rtp {
            format: Some(RtpPayloadFormat::Opus),
            payload_type: Some(111),
            clock_rate: Some(OPUS_CLOCK_HZ),
            fmtp: opus_fmtp(OPUS_RTPMAP_CHANNELS),
            media: None,
        };
        let header = SessionHeader {
            session_id: 7,
            session_version: 2,
            origin_address: "192.0.2.1".parse().unwrap(),
            name: "talk",
            connection_address: "239.1.2.1".parse().unwrap(),
            multicast_ttl: 16,
        };
        let section = rtp_caps_media_section(&caps, 5004).expect("stated RTP caps");
        let sdp = session_description(&header, &[section]);
        assert!(sdp.contains("o=- 7 2 IN IP4 192.0.2.1\r\n"), "{sdp}");
        assert!(sdp.contains("c=IN IP4 239.1.2.1/16\r\n"), "{sdp}");
        let media = SdpMedia::parse(&sdp).expect("an Opus section");
        assert!(
            matches!(
                media.caps,
                Caps::Audio {
                    format: AudioFormat::Opus,
                    channels: OPUS_RTPMAP_CHANNELS,
                    sample_rate: OPUS_CLOCK_HZ,
                    ..
                }
            ),
            "{:?}",
            media.caps
        );
        assert_eq!((media.address.as_str(), media.port), ("239.1.2.1", 5004));
        assert_eq!((media.payload_type, media.clock_rate), (111, OPUS_CLOCK_HZ));
        assert_eq!(
            rtp_caps_media_section(&Caps::ANY_RTP, 5004),
            None,
            "caps without a payload type cannot be described"
        );
    }

    #[test]
    fn capture_time_extmap_reads_back_as_the_ids_written() {
        let ids = CaptureTimeExtensionIds {
            abs_capture_time: NonZeroU8::new(7),
            ntp_64: NonZeroU8::new(20),
        };
        let mut section = h264_media_section(96, None, None, 0);
        section.push_str(&capture_time_extmap(&ids));
        let media = SdpMedia::parse(&session_description(
            &SessionHeader::UNSPECIFIED,
            &[section],
        ))
        .expect("an H.264 section");
        assert_eq!(media.capture_time_ids(), ids);
        assert_eq!(
            capture_time_extmap(&CaptureTimeExtensionIds::default()),
            "",
            "no extension in use writes no line"
        );
    }

    #[test]
    fn h265_sprop_sets_are_concatenated_in_decode_order() {
        // Hand-built VPS (type 32) / SPS (33) / PPS (34) NAL headers, base64'd.
        let fmtp = "sprop-vps=QAEM; sprop-sps=QgEB; sprop-pps=RAHA";
        let sets = sprop_parameter_sets(VideoCodec::H265, fmtp);
        let types: Vec<u8> = sets
            .windows(5)
            .filter(|w| w[..4] == [0, 0, 0, 1])
            .map(|w| (w[4] >> 1) & 0x3F)
            .collect();
        assert_eq!(types, alloc::vec![32, 33, 34], "VPS, SPS, then PPS");
    }

    // the ANNOUNCE gst `rtspclientsink` sends for `avenc_aac` at 48 kHz stereo, through `rtpmp4apay`
    const GST_LATM_ANNOUNCE: &str = "v=0\r\no=- 836769071 1 IN IP4 127.0.0.1\r\n\
        s=Session streamed with GStreamer\r\ni=rtspclientsink\r\nt=0 0\r\n\
        a=tool:GStreamer\r\nm=audio 0 RTP/AVP 96\r\nc=IN IP4 0.0.0.0\r\n\
        a=rtpmap:96 MP4A-LATM/48000\r\na=fmtp:96 cpresent=0;config=40002320adca00\r\n\
        a=control:stream=0\r\na=ts-refclk:local\r\na=mediaclk:sender\r\n";

    #[test]
    fn mp4a_latm_config_yields_the_audio_specific_config_inside_it() {
        let media = SdpMedia::parse(GST_LATM_ANNOUNCE).expect("an audio section");
        let latm = media.mp4a_latm_aac.clone().expect("MP4A-LATM AAC");
        // AAC-LC, 48 kHz, stereo, then ffmpeg's explicit no-SBR extension (sync
        // word 0x2b7), each shifted up the 15 bits of StreamMuxConfig before it
        assert_eq!(
            latm.audio_specific_config,
            [0x11, 0x90, 0x56, 0xE5, 0x00, 0x00]
        );
        assert_eq!(latm.ticks_per_access_unit, 1024);
        assert_eq!(media.aac_encoding(), Some(RtpEncoding::AacLatm(latm)));
    }

    #[test]
    fn mp4a_latm_with_the_config_in_band_maps_to_no_aac() {
        let in_band = GST_LATM_ANNOUNCE.replace("cpresent=0;", "");
        let media = SdpMedia::parse(&in_band).expect("an audio section");
        assert_eq!(media.mp4a_latm_aac, None);
        assert_eq!(media.aac_encoding(), None);
    }
}
