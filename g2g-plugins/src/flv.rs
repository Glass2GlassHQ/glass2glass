// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Pure FLV (Flash Video) container parser, the byte-stream sibling of
//! [`crate::mpegts::TsDemuxer`] / [`crate::ogg::OggDemuxer`]. `no_std`, no I/O.
//!
//! FLV is a flat tag stream: a 9-byte header, then `PreviousTagSize` (UI32) /
//! tag pairs. Each tag is an 11-byte header (type, 24-bit data size, 24+8-bit
//! millisecond timestamp, stream id) followed by its body. The body's first byte
//! identifies the codec, and each codec puts a different number of bytes between
//! it and the access unit; [`FlvCodec`] names the ones this parser carries and
//! `payload_offset` holds the widths.
//!
//! Video: H.264 (id 7, AVCC length-prefixed NALUs), Sorenson Spark (id 2),
//! VP6 (id 4) and VP6 with alpha (id 5). Audio: AAC (sound format 10, raw
//! frames), MP3 (format 2, and format 14 for MP3 at 8 kHz) and Speex (format 11,
//! always 16 kHz mono).
//!
//! The sequence-header tags (the `AVCDecoderConfigurationRecord` /
//! `AudioSpecificConfig`) are retained as the codec-config side channel
//! ([`FlvDemuxer::video_config`] / [`FlvDemuxer::audio_config`]) rather
//! than emitted as units, so the element can convert the AVCC media frames to a
//! self-describing elementary stream. VP6's one-byte dimension adjustment stays
//! at the front of each unit, so a remux writes it back unchanged. The `onMetaData`
//! script tag's body is retained ([`FlvDemuxer::metadata`]) so the element can
//! surface its AMF0 metadata via the tag system.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::bereader::be_u24;

use g2g_core::{Tag, TagList};

/// FLV tag type: an audio tag (codec-tagged audio data).
pub(crate) const TAG_AUDIO: u8 = 8;
/// FLV tag type: a video tag (codec-tagged video data).
pub(crate) const TAG_VIDEO: u8 = 9;
/// FLV tag type: a script-data tag (AMF, carries `onMetaData`).
const TAG_SCRIPT: u8 = 18;

/// FLV video codec id for AVC / H.264 (the low nibble of a video tag's first
/// byte).
const VIDEO_CODEC_AVC: u8 = 7;
/// FLV audio sound format for AAC (the high nibble of an audio tag's first byte).
const SOUND_FORMAT_AAC: u8 = 10;
// Enhanced RTMP v2 audio: the sound format nibble 9 puts an audio packet type in the low nibble and a fourcc after it
const SOUND_FORMAT_EX_HEADER: u8 = 9;
// MP3 at 8 kHz, a rate the 2-bit rate field cannot express
const SOUND_FORMAT_MP3_8KHZ: u8 = 14;
// PCM in the writer's byte order, which every reader takes as little-endian
const SOUND_FORMAT_PCM_PLATFORM: u8 = 0;
const SOUND_FORMAT_PCM_LE: u8 = 3;
const SOUND_FORMAT_ALAW: u8 = 7;
const SOUND_FORMAT_MULAW: u8 = 8;
// the audio flags bit set for 16-bit samples, clear for 8-bit
const SOUND_SIZE_16_BIT: u8 = 0x02;
// FLV's G.711 formats ignore the rate field and always run at 8 kHz
const G711_RATE_HZ: u32 = 8_000;
const AUDIO_PACKET_SEQUENCE_START: u8 = 0;
const AUDIO_PACKET_CODED_FRAMES: u8 = 1;
const AUDIO_PACKET_MULTITRACK: u8 = 5;
// Enhanced RTMP video: an ex-header tag's low nibble is one of these packet types
const VIDEO_PACKET_SEQUENCE_START: u8 = 0;
const VIDEO_PACKET_CODED_FRAMES: u8 = 1;
// coded frames with no composition time offset, which is then zero
const VIDEO_PACKET_CODED_FRAMES_X: u8 = 3;
const VIDEO_PACKET_MULTITRACK: u8 = 6;
// audio and video share the ModEx packet type, which prefixes another packet type with extra data
const PACKET_MOD_EX: u8 = 7;
const VIDEO_FRAME_KEY: u8 = 1;
const VIDEO_FRAME_INTER: u8 = 2;
// a command frame carries one command byte and no video
const VIDEO_FRAME_COMMAND: u8 = 5;
const MULTITRACK_ONE_TRACK: u8 = 0;
const MULTITRACK_MANY_TRACKS_MANY_CODECS: u8 = 2;
const FOURCC_LEN: usize = 4;
const TRACK_SIZE_LEN: usize = 3;
// the legacy audio tags carry the stream's first audio track
pub const LEGACY_AUDIO_TRACK: u8 = 0;

/// A codec an FLV tag can carry, in the form the tag's first byte identifies it:
/// a video codec id (low nibble of a video tag) or an audio sound format (high
/// nibble of an audio tag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlvCodec {
    /// Sorenson Spark (video codec id 2).
    SorensonH263,
    /// On2 VP6, Flash variant (video codec id 4).
    Vp6,
    /// On2 VP6 with an alpha plane (video codec id 5).
    Vp6Alpha,
    /// H.264 / AVC (video codec id 7).
    H264,
    /// MP3 (audio sound format 2, or 14 for the 8 kHz variant).
    Mp3,
    /// AAC (audio sound format 10).
    Aac,
    /// Speex (audio sound format 11), fixed at 16 kHz mono.
    Speex,
    /// 8-bit unsigned PCM (audio sound format 0 or 3, 8-bit samples).
    PcmU8,
    /// 16-bit little-endian PCM (audio sound format 0 or 3, 16-bit samples).
    PcmS16Le,
    /// G.711 A-law (audio sound format 7), fixed at 8 kHz.
    Alaw,
    /// G.711 mu-law (audio sound format 8), fixed at 8 kHz.
    Mulaw,
    // Enhanced RTMP `hvc1`
    H265,
    // Enhanced RTMP `av01`
    Av1,
    // Enhanced RTMP `vp09`
    Vp9,
    // Enhanced RTMP `Opus`
    Opus,
    // Enhanced RTMP `fLaC`
    Flac,
    // Enhanced RTMP `ac-3`
    Ac3,
    // Enhanced RTMP `ec-3`
    Eac3,
}

impl FlvCodec {
    /// Which of FLV's two elementary streams this codec belongs to.
    pub fn track(self) -> FlvTrack {
        match self {
            FlvCodec::SorensonH263
            | FlvCodec::Vp6
            | FlvCodec::Vp6Alpha
            | FlvCodec::H264
            | FlvCodec::H265
            | FlvCodec::Av1
            | FlvCodec::Vp9 => FlvTrack::Video,
            FlvCodec::Mp3
            | FlvCodec::Aac
            | FlvCodec::Speex
            | FlvCodec::PcmU8
            | FlvCodec::PcmS16Le
            | FlvCodec::Alaw
            | FlvCodec::Mulaw
            | FlvCodec::Opus
            | FlvCodec::Flac
            | FlvCodec::Ac3
            | FlvCodec::Eac3 => FlvTrack::Audio,
        }
    }

    /// The video codec id / audio sound format written into a tag's first byte.
    /// MP3 always writes format 2: format 14 (MP3 at 8 kHz) is readable but not
    /// written, since libavcodec's FLV demuxer does not recognize it.
    fn tag_id(self) -> u8 {
        match self {
            FlvCodec::SorensonH263 => 2,
            FlvCodec::Vp6 => 4,
            FlvCodec::Vp6Alpha => 5,
            FlvCodec::H264 => VIDEO_CODEC_AVC,
            FlvCodec::Mp3 => 2,
            FlvCodec::Aac => SOUND_FORMAT_AAC,
            FlvCodec::Speex => 11,
            FlvCodec::PcmU8 | FlvCodec::PcmS16Le => SOUND_FORMAT_PCM_LE,
            FlvCodec::Alaw => SOUND_FORMAT_ALAW,
            FlvCodec::Mulaw => SOUND_FORMAT_MULAW,
            FlvCodec::H265
            | FlvCodec::Av1
            | FlvCodec::Vp9
            | FlvCodec::Opus
            | FlvCodec::Flac
            | FlvCodec::Ac3
            | FlvCodec::Eac3 => {
                unreachable!("Enhanced RTMP codecs are named by fourcc, not a codec id")
            }
        }
    }

    /// The video codec for a video tag's codec id, or `None` for one this parser
    /// does not carry (screen video, MPEG-4 part 2, the enhanced-FLV fourccs).
    fn from_video_id(id: u8) -> Option<Self> {
        match id {
            2 => Some(FlvCodec::SorensonH263),
            4 => Some(FlvCodec::Vp6),
            5 => Some(FlvCodec::Vp6Alpha),
            VIDEO_CODEC_AVC => Some(FlvCodec::H264),
            _ => None,
        }
    }

    fn from_video_fourcc(fourcc: &[u8]) -> Option<Self> {
        match fourcc {
            b"avc1" => Some(FlvCodec::H264),
            b"hvc1" => Some(FlvCodec::H265),
            b"av01" => Some(FlvCodec::Av1),
            b"vp09" => Some(FlvCodec::Vp9),
            _ => None,
        }
    }

    // the fourcc Enhanced RTMP names the codec by, `None` for the legacy Flash codecs
    pub(crate) fn fourcc(self) -> Option<&'static [u8; FOURCC_LEN]> {
        match self {
            FlvCodec::H264 => Some(b"avc1"),
            FlvCodec::H265 => Some(b"hvc1"),
            FlvCodec::Av1 => Some(b"av01"),
            FlvCodec::Vp9 => Some(b"vp09"),
            FlvCodec::Aac => Some(b"mp4a"),
            FlvCodec::Mp3 => Some(b".mp3"),
            FlvCodec::Opus => Some(b"Opus"),
            FlvCodec::Flac => Some(b"fLaC"),
            FlvCodec::Ac3 => Some(b"ac-3"),
            FlvCodec::Eac3 => Some(b"ec-3"),
            _ => None,
        }
    }

    fn from_audio_fourcc(fourcc: &[u8]) -> Option<Self> {
        match fourcc {
            b"mp4a" => Some(FlvCodec::Aac),
            b".mp3" => Some(FlvCodec::Mp3),
            b"Opus" => Some(FlvCodec::Opus),
            b"fLaC" => Some(FlvCodec::Flac),
            b"ac-3" => Some(FlvCodec::Ac3),
            b"ec-3" => Some(FlvCodec::Eac3),
            _ => None,
        }
    }

    // Enhanced RTMP names these by fourcc alone, so only `eflvmux` writes them
    pub(crate) fn has_legacy_id(self) -> bool {
        !matches!(
            self,
            FlvCodec::H265
                | FlvCodec::Av1
                | FlvCodec::Vp9
                | FlvCodec::Opus
                | FlvCodec::Flac
                | FlvCodec::Ac3
                | FlvCodec::Eac3
        )
    }

    /// The audio codec for a legacy audio tag's first byte, or `None` for a
    /// sound format this parser does not carry (ADPCM, Nellymoser).
    fn from_audio_flags(first: u8) -> Option<Self> {
        match first >> 4 {
            // 14 is MP3 at 8 kHz: the same bitstream, a rate the 2-bit rate field
            // cannot express.
            2 | SOUND_FORMAT_MP3_8KHZ => Some(FlvCodec::Mp3),
            SOUND_FORMAT_AAC => Some(FlvCodec::Aac),
            11 => Some(FlvCodec::Speex),
            SOUND_FORMAT_PCM_PLATFORM | SOUND_FORMAT_PCM_LE if first & SOUND_SIZE_16_BIT != 0 => {
                Some(FlvCodec::PcmS16Le)
            }
            SOUND_FORMAT_PCM_PLATFORM | SOUND_FORMAT_PCM_LE => Some(FlvCodec::PcmU8),
            SOUND_FORMAT_ALAW => Some(FlvCodec::Alaw),
            SOUND_FORMAT_MULAW => Some(FlvCodec::Mulaw),
            _ => None,
        }
    }
}

/// Bytes between a tag's first byte and the access unit, per codec. H.264 spends
/// 4 (packet type + 24-bit composition offset); AAC spends 1 (the packet type);
/// the rest none. VP6 and VP6-alpha units start with the dimension adjustment
/// byte, which the decoder splits off as extradata (VP6-alpha's 24-bit offset to
/// the alpha plane follows it, where its decoder reads it).
fn payload_offset(codec: FlvCodec) -> usize {
    match codec {
        FlvCodec::H264 => 4,
        FlvCodec::Aac => 1,
        FlvCodec::SorensonH263
        | FlvCodec::Vp6
        | FlvCodec::Vp6Alpha
        | FlvCodec::Mp3
        | FlvCodec::Speex
        | FlvCodec::PcmU8
        | FlvCodec::PcmS16Le
        | FlvCodec::Alaw
        | FlvCodec::Mulaw => 0,
        FlvCodec::H265
        | FlvCodec::Av1
        | FlvCodec::Vp9
        | FlvCodec::Opus
        | FlvCodec::Flac
        | FlvCodec::Ac3
        | FlvCodec::Eac3 => {
            unreachable!("Enhanced RTMP codecs never arrive in a legacy tag")
        }
    }
}

// the 2-bit rate field counts 5512, 11025, 22050 and 44100 Hz
fn declared_rate(rate_bits: u8) -> u32 {
    44_100 >> (3 - rate_bits)
}

/// Channel count and sample rate an audio tag's first byte declares, for the
/// codecs whose rate is not carried in a decoder config. The 2-bit rate field
/// counts 5512 / 11025 / 22050 / 44100 Hz; sound format 14 overrides it with
/// 8 kHz and Speex is always 16 kHz mono, matching libavcodec's FLV demuxer.
/// `None` for AAC, whose real layout comes from the `AudioSpecificConfig`.
fn audio_tag_params(codec: FlvCodec, first: u8) -> Option<(u8, u32)> {
    let channels = if first & 0x01 == 1 { 2 } else { 1 };
    let rate = declared_rate((first >> 2) & 0x03);
    match codec {
        FlvCodec::Mp3 if first >> 4 == SOUND_FORMAT_MP3_8KHZ => Some((channels, 8_000)),
        FlvCodec::Mp3 | FlvCodec::PcmU8 | FlvCodec::PcmS16Le => Some((channels, rate)),
        FlvCodec::Alaw | FlvCodec::Mulaw => Some((channels, G711_RATE_HZ)),
        FlvCodec::Speex => Some((1, 16_000)),
        FlvCodec::Aac => None,
        _ => None,
    }
}

// whether the legacy tag flags declare this layout, for the codecs whose layout is only there
pub(crate) fn tag_flags_declare(codec: FlvCodec, channels: u8, sample_rate: u32) -> bool {
    let rate_declared = match codec {
        FlvCodec::PcmU8 | FlvCodec::PcmS16Le => {
            (0..=3u8).any(|bits| declared_rate(bits) == sample_rate)
        }
        FlvCodec::Alaw | FlvCodec::Mulaw => sample_rate == G711_RATE_HZ,
        _ => return true,
    };
    rate_declared && matches!(channels, 1 | 2)
}

/// The first byte of an audio tag: sound format, then the rate / sample-size /
/// channel flags. AAC pins the flags at 44 kHz 16-bit stereo (the FLV spec's
/// requirement, the real layout being in the `AudioSpecificConfig`) and Speex at
/// 11 kHz 16-bit mono (what libavcodec writes, its real rate being fixed at
/// 16 kHz); MP3 declares the nearest expressible rate at or below its own, and
/// 8 kHz MP3 is its own sound format.
fn audio_tag_flags(codec: FlvCodec, channels: u8, sample_rate: u32) -> u8 {
    if codec == FlvCodec::Mp3 && sample_rate == 8_000 {
        return (SOUND_FORMAT_MP3_8KHZ << 4) | SOUND_SIZE_16_BIT | u8::from(channels >= 2);
    }
    let (rate_bits, stereo) = match codec {
        FlvCodec::Aac => (3, 1),
        FlvCodec::Speex => (1, 0),
        // ffmpeg and gst both write the 5.5 kHz bits, which readers ignore for G.711
        FlvCodec::Alaw | FlvCodec::Mulaw => (0, u8::from(channels >= 2)),
        _ => {
            // 44100 >> (3 - bits): the largest declared rate not above the real one.
            let bits = (0..=3u8)
                .rev()
                .find(|&b| declared_rate(b) <= sample_rate)
                .unwrap_or(0);
            (bits, u8::from(channels >= 2))
        }
    };
    let sample_size = if codec == FlvCodec::PcmU8 {
        0
    } else {
        SOUND_SIZE_16_BIT
    };
    (codec.tag_id() << 4) | (rate_bits << 2) | sample_size | stereo
}

/// The FLV header (`FLV` signature + version + flags) plus the first
/// `PreviousTagSize0`; `data_offset` (header bytes) is read from the header.
const FLV_HEADER_MIN: usize = 9;
/// Bytes of an FLV tag header before the body: type(1) + data size(3) +
/// timestamp(3) + timestamp extension(1) + stream id(3).
pub(crate) const TAG_HEADER_LEN: usize = 11;
/// The `PreviousTagSize` (UI32) that prefixes every tag after the header.
const PREV_TAG_SIZE_LEN: usize = 4;
/// The header flags naming which tracks the file carries.
pub(crate) const FLV_FLAG_VIDEO: u8 = 0x01;
pub(crate) const FLV_FLAG_AUDIO: u8 = 0x04;
/// The FLV signature, then the version byte.
const FLV_SIGNATURE: &[u8; 3] = b"FLV";
const FLV_VERSION: u8 = 1;
/// The header's `DataOffset` field: where the first `PreviousTagSize` starts.
const FLV_DATA_OFFSET_AT: usize = 5;
/// The tag type is the low five bits of the first byte, the rest is the
/// filter flag and reserved bits.
const TAG_TYPE_MASK: u8 = 0x1F;

/// Append the FLV file header with these presence `flags`, then
/// `PreviousTagSize0`, the size of the tag before the first one.
pub(crate) fn put_file_header(out: &mut Vec<u8>, flags: u8) {
    out.extend_from_slice(FLV_SIGNATURE);
    out.push(FLV_VERSION);
    out.push(flags);
    out.extend_from_slice(&(FLV_HEADER_MIN as u32).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
}

// FLV version 1 headers are nine bytes
const MAX_FLV_HEADER_LEN: usize = 4096;

/// The length of the FLV file header that opens `buf`, as its `DataOffset`
/// declares, `None` until that field is buffered. A `DataOffset` below the
/// minimum header counts as the minimum.
pub(crate) fn file_header_len(buf: &[u8]) -> Option<usize> {
    let offset = buf.get(FLV_DATA_OFFSET_AT..FLV_HEADER_MIN)?;
    let offset = u32::from_be_bytes(offset.try_into().ok()?) as usize;
    Some(offset.max(FLV_HEADER_MIN))
}

/// One FLV tag's header fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FlvTagHeader {
    pub(crate) tag_type: u8,
    pub(crate) timestamp_ms: u32,
}

/// The tag whose `PreviousTagSize` prefix starts at `at`: its header and the
/// range of its body in `buf`. `None` until the whole tag is buffered.
pub(crate) fn tag_at(buf: &[u8], at: usize) -> Option<(FlvTagHeader, core::ops::Range<usize>)> {
    let header_at = at.checked_add(PREV_TAG_SIZE_LEN)?;
    let body_start = header_at.checked_add(TAG_HEADER_LEN)?;
    let header = buf.get(header_at..body_start)?;
    let data_size = be_u24(header, 1)? as usize;
    let timestamp_ms = (u32::from(header[7]) << 24) | be_u24(header, 4)?;
    let body_end = body_start.checked_add(data_size)?;
    if body_end > buf.len() {
        return None;
    }
    let tag = FlvTagHeader {
        tag_type: header[0] & TAG_TYPE_MASK,
        timestamp_ms,
    };
    Some((tag, body_start..body_end))
}

// Walk backwards over the PreviousTagSize chain, skipping trailing script tags.
pub(crate) fn tail_duration_ns(tail: &[u8]) -> Option<u64> {
    let mut end = tail.len();
    while let Some(trailer) = end.checked_sub(PREV_TAG_SIZE_LEN) {
        let size = crate::bereader::be_u32(tail, trailer)? as usize;
        let prefix = trailer.checked_sub(size)?.checked_sub(PREV_TAG_SIZE_LEN)?;
        let (tag, body) = tag_at(tail, prefix)?;
        if body.end != trailer {
            return None;
        }
        if matches!(tag.tag_type, TAG_AUDIO | TAG_VIDEO) && !body.is_empty() {
            return Some(u64::from(tag.timestamp_ms) * NANOS_PER_MILLISECOND);
        }
        end = prefix + PREV_TAG_SIZE_LEN;
    }
    None
}

// AMF0 markers the `onMetaData` writer emits (the inverse of the reader subset in
// `flvdemux::amf0`).
const AMF0_NUMBER: u8 = 0x00;
const AMF0_STRING: u8 = 0x02;
const AMF0_ECMA_ARRAY: u8 = 0x08;
const AMF0_OBJECT_END: u8 = 0x09;

/// Which elementary stream an [`FlvUnit`] belongs to. An FLV stream interleaves
/// at most one video and one audio track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlvTrack {
    Video,
    Audio,
}

/// One demuxed access unit: the codec it came from, its payload (AVCC NALUs for
/// H.264, a raw frame for every other codec), and its millisecond timestamps.
/// The FLV tag timestamp is the decode time; a video tag's signed
/// composition-time offset yields the presentation time (`pts = dts + cts`),
/// so B-frame streams carry both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlvUnit {
    pub codec: FlvCodec,
    pub data: Vec<u8>,
    pub pts_ms: u32,
    pub dts_ms: u32,
    /// Whether this is a resync point: a video keyframe (FLV frame type 1) or any
    /// audio frame. Used by the demuxer seek path to snap to a decodable
    /// resume point.
    pub keyframe: bool,
    // the Enhanced RTMP track id, `LEGACY_AUDIO_TRACK` for legacy tags
    pub track_id: u8,
}

const NANOS_PER_MILLISECOND: u64 = 1_000_000;

impl FlvUnit {
    /// Which elementary stream this unit belongs to.
    pub fn track(&self) -> FlvTrack {
        self.codec.track()
    }

    pub(crate) fn pts_ns(&self) -> u64 {
        u64::from(self.pts_ms) * NANOS_PER_MILLISECOND
    }

    pub(crate) fn dts_ns(&self) -> u64 {
        u64::from(self.dts_ms) * NANOS_PER_MILLISECOND
    }
}

// a unit with its track's decoder config in force where the unit is stored
#[derive(Debug)]
pub(crate) struct ConfiguredUnit {
    pub(crate) unit: FlvUnit,
    pub(crate) config: Option<Arc<[u8]>>,
}

impl ConfiguredUnit {
    fn new(unit: FlvUnit, track_configs: &BTreeMap<u8, Arc<[u8]>>) -> Self {
        let config = track_configs.get(&unit.track_id).cloned();
        Self { unit, config }
    }
}

/// Incremental FLV demuxer: feed bytes with [`push_data`](Self::push_data), drain
/// completed access units with [`take_units`](Self::take_units).
#[derive(Debug, Default)]
pub struct FlvDemuxer {
    buf: Vec<u8>,
    header_done: bool,
    units: Vec<ConfiguredUnit>,
    /// The first `onMetaData` script-tag body, kept so the element can parse its
    /// AMF0 metadata into tags. `None` until a script tag is seen.
    metadata: Option<Vec<u8>>,
    // each video track's latest decoder config record (`avcC`, `hvcC` or `av1C`)
    video_configs: BTreeMap<u8, Arc<[u8]>>,
    audio_configs: BTreeMap<u8, Arc<[u8]>>,
    /// Channels / sample rate the first audio tag's flags declared, for the
    /// codecs that carry no decoder config.
    audio_params: Option<(u8, u32)>,
}

impl FlvDemuxer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append input bytes and parse as many whole tags as are now available.
    pub fn push_data(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        self.parse();
    }

    /// Take the access units parsed so far, leaving the demuxer ready for more.
    pub fn take_units(&mut self) -> Vec<FlvUnit> {
        self.take_configured_units()
            .into_iter()
            .map(|configured| configured.unit)
            .collect()
    }

    pub(crate) fn take_configured_units(&mut self) -> Vec<ConfiguredUnit> {
        core::mem::take(&mut self.units)
    }

    /// The `onMetaData` script-tag body (AMF0), once a script tag has been seen.
    pub fn metadata(&self) -> Option<&[u8]> {
        self.metadata.as_deref()
    }

    // the decoder config record of a video track's sequence start, once seen
    pub fn video_config(&self, track_id: u8) -> Option<&[u8]> {
        self.video_configs.get(&track_id).map(|config| &**config)
    }

    // the AAC `AudioSpecificConfig` of an audio track's sequence start, once seen
    pub fn audio_config(&self, track_id: u8) -> Option<&[u8]> {
        self.audio_configs.get(&track_id).map(|config| &**config)
    }

    /// Channels and sample rate the legacy audio tags declare, for the codecs whose
    /// layout is not in a decoder config (MP3, Speex). `None` before the first
    /// audio tag, and for AAC (whose layout is in the `AudioSpecificConfig`).
    pub fn audio_params(&self) -> Option<(u8, u32)> {
        self.audio_params
    }

    /// Consume the header (once) and every complete `PreviousTagSize` + tag
    /// record from the buffer, appending the access units of supported codecs.
    fn parse(&mut self) {
        let mut pos = 0;
        if !self.header_done {
            if self.buf.len() < FLV_HEADER_MIN {
                return;
            }
            if &self.buf[..FLV_SIGNATURE.len()] != FLV_SIGNATURE {
                // Not an FLV stream; the caps said otherwise, so drop the bytes
                // rather than spin forever on a header that will never match.
                self.buf.clear();
                return;
            }
            let Some(data_offset) = file_header_len(&self.buf) else {
                return;
            };
            if data_offset > MAX_FLV_HEADER_LEN {
                self.buf.clear();
                return;
            }
            if self.buf.len() < data_offset {
                return;
            }
            pos = data_offset;
            self.header_done = true;
        }

        // Each record is a `PreviousTagSize` prefix (PreviousTagSize0 prefixes the
        // first tag, PreviousTagSize_i prefixes tag i+1) then an 11-byte tag
        // header and its body, so the final tag needs no trailing bytes.
        while let Some((tag, body_range)) = tag_at(&self.buf, pos) {
            let (tag_type, timestamp) = (tag.tag_type, tag.timestamp_ms);
            let body = &self.buf[body_range.clone()];
            match tag_type {
                TAG_SCRIPT if self.metadata.is_none() => self.metadata = Some(body.to_vec()),
                TAG_VIDEO
                    if body
                        .first()
                        .is_some_and(|first| first & VIDEO_EX_HEADER != 0) =>
                {
                    for packet in ex_video_packets(body).unwrap_or_default() {
                        let Some(composition_offset_ms) = packet.composition_offset_ms else {
                            self.video_configs
                                .insert(packet.track_id, packet.payload.into());
                            continue;
                        };
                        let unit = FlvUnit {
                            codec: packet.codec,
                            data: packet.payload.to_vec(),
                            pts_ms: presentation_ms(timestamp, composition_offset_ms),
                            dts_ms: timestamp,
                            keyframe: packet.keyframe,
                            track_id: packet.track_id,
                        };
                        self.units
                            .push(ConfiguredUnit::new(unit, &self.video_configs));
                    }
                }
                TAG_VIDEO => {
                    if let Some(config) = video_sequence_header(body) {
                        self.video_configs.insert(LEGACY_AUDIO_TRACK, config.into());
                    } else if let Some(unit) = video_unit(timestamp, body) {
                        self.units
                            .push(ConfiguredUnit::new(unit, &self.video_configs));
                    }
                }
                TAG_AUDIO => {
                    for packet in audio_packets(body) {
                        if packet.config {
                            self.audio_configs
                                .insert(packet.track_id, packet.payload.into());
                            continue;
                        }
                        if self.audio_params.is_none() {
                            self.audio_params = if body[0] >> 4 != SOUND_FORMAT_EX_HEADER {
                                audio_tag_params(packet.codec, body[0])
                            } else if packet.codec == FlvCodec::Mp3 {
                                // enhanced audio tags have no rate flags, MP3 frames carry their own
                                crate::audioframe::mpa_header(packet.payload)
                                    .map(|header| (header.channels, header.sample_rate))
                            } else {
                                None
                            };
                        }
                        let unit = FlvUnit {
                            codec: packet.codec,
                            data: packet.payload.to_vec(),
                            pts_ms: timestamp,
                            dts_ms: timestamp,
                            keyframe: true,
                            track_id: packet.track_id,
                        };
                        self.units
                            .push(ConfiguredUnit::new(unit, &self.audio_configs));
                    }
                }
                _ => {}
            }
            pos = body_range.end;
        }
        self.buf.drain(..pos);
    }
}

/// Append a 3-byte big-endian integer (the FLV size / timestamp width).
pub(crate) fn write_u24(out: &mut Vec<u8>, v: u32) {
    out.push((v >> 16) as u8);
    out.push((v >> 8) as u8);
    out.push(v as u8);
}

/// Incremental FLV muxer, the inverse of [`FlvDemuxer`]: wrap each access unit of
/// an elementary stream into an FLV tag. The "FLV" header and `PreviousTagSize0`
/// are written ahead of the first tag; thereafter each tag is followed by its own
/// size, so the last tag's size closes the file and the byte stream matches the
/// layout [`FlvDemuxer`] reads (so a mux -> demux round trip recovers the
/// access units).
///
/// Single-track ([`new`](Self::new)) writes the one track's decoder config once
/// set ([`set_video_config`](Self::set_video_config) /
/// [`set_audio_config`](Self::set_audio_config)). [`new_av`](Self::new_av),
/// driven by [`crate::flvmuxn::FlvMuxN`], carries a video track, an audio track
/// or both and writes each track's decoder config (the `avcC` record / AAC
/// `AudioSpecificConfig`) as an FLV sequence-header tag up front, so a player can
/// decode; video and audio media tags then interleave by timestamp.
#[derive(Debug)]
pub struct FlvMuxer {
    tags: TagList,
    /// The video track's codec, `None` for an audio-only muxer.
    video: Option<FlvCodec>,
    /// The audio track's codec, `None` for a video-only muxer.
    audio: Option<FlvCodec>,
    /// H.264 `avcC` decoder configuration record, or VP6's one-byte dimension
    /// adjustment. Empty writes no video sequence-header tag (the single-track /
    /// media-only profile) and a zero VP6 adjustment.
    video_config: Vec<u8>,
    /// AAC `AudioSpecificConfig`; empty writes no audio sequence-header tag.
    audio_config: Vec<u8>,
    /// First byte of every audio tag: sound format + rate / size / channel flags.
    audio_flags: u8,
    enhanced_audio: Vec<EnhancedAudio>,
    enhanced_video: Vec<EnhancedVideo>,
    header_written: bool,
    // where the `onMetaData` duration's 8 bytes start in the output, known once the header is written
    duration_at: Option<u64>,
}

impl FlvMuxer {
    /// A single-track muxer for one codec (media frames only, no sequence
    /// header). The audio flags default to the codec's usual layout: use
    /// [`set_audio_params`](Self::set_audio_params) for a real MP3 rate.
    pub fn new(codec: FlvCodec) -> Self {
        let video = (codec.track() == FlvTrack::Video).then_some(codec);
        let audio = (codec.track() == FlvTrack::Audio).then_some(codec);
        Self::new_av(video, Vec::new(), audio, Vec::new())
    }

    /// A muxer carrying the video and audio tracks that are `Some`, each with its
    /// decoder config (the H.264 `avcC` record and AAC `AudioSpecificConfig`)
    /// written as an FLV sequence-header tag ahead of the media frames. A codec
    /// with no sequence header (Sorenson, VP6, MP3, Speex) passes an empty config.
    pub fn new_av(
        video: Option<FlvCodec>,
        video_config: Vec<u8>,
        audio: Option<FlvCodec>,
        audio_config: Vec<u8>,
    ) -> Self {
        Self {
            tags: TagList::new(),
            video,
            audio,
            video_config,
            audio_config,
            audio_flags: audio.map_or(0, |codec| audio_tag_flags(codec, 2, 44_100)),
            enhanced_audio: Vec::new(),
            enhanced_video: Vec::new(),
            header_written: false,
            duration_at: None,
        }
    }

    /// Declare the audio track's channel count and sample rate in the tag flags.
    /// Only MP3 varies (AAC and Speex have a fixed flag encoding), and only
    /// before the first tag is emitted.
    pub fn set_audio_params(&mut self, channels: u8, sample_rate: u32) {
        if let Some(codec) = self.audio {
            self.audio_flags = audio_tag_flags(codec, channels, sample_rate);
        }
    }

    pub fn add_enhanced_audio(&mut self, track: EnhancedTrack, codec: FlvCodec, config: Vec<u8>) {
        let fourcc = codec
            .fourcc()
            .expect("enhanced audio is AAC, MP3, Opus, FLAC or AC-3");
        self.enhanced_audio.push(EnhancedAudio {
            track,
            fourcc,
            config,
        });
    }

    pub fn add_enhanced_video(&mut self, track: EnhancedTrack, codec: FlvCodec, config: Vec<u8>) {
        let fourcc = codec
            .fourcc()
            .expect("enhanced video is H.264, H.265, AV1 or VP9");
        self.enhanced_video.push(EnhancedVideo {
            track,
            fourcc,
            config,
        });
    }

    /// Attach stream metadata, written as an `onMetaData` script tag ahead of the
    /// first media tag (the inverse of [`FlvDemuxer::metadata`]).
    pub fn with_tags(mut self, tags: TagList) -> Self {
        self.tags = tags;
        self
    }

    /// Set the video decoder config: the `avcC` record written as the video
    /// sequence-header tag, or VP6's one-byte dimension adjustment
    /// written into every video tag. Effective before the first tag is emitted.
    pub fn set_video_config(&mut self, config: Vec<u8>) {
        self.video_config = config;
    }

    /// Set the audio decoder config (the AAC `AudioSpecificConfig`), written as
    /// the audio sequence-header tag; effective before the first tag.
    pub fn set_audio_config(&mut self, asc: Vec<u8>) {
        self.audio_config = asc;
    }

    /// Wrap one access unit into FLV bytes, routed to the muxer's single track:
    /// the legacy single-track entry point (video frames are flagged keyframes).
    pub fn push_au(&mut self, data: &[u8], pts_ms: u32) -> Vec<u8> {
        if self.video.is_some() {
            self.push_video(data, pts_ms, 0, true)
        } else {
            self.push_audio(data, pts_ms)
        }
    }

    /// The FLV video-tag timing of a pipeline frame: `(dts_ms, cts_ms)`. FLV tag
    /// timestamps are decode time, and a frame with no DTS decodes when it
    /// presents, so only a reordering producer yields a nonzero composition offset.
    pub fn video_tag_timing(timing: &g2g_core::FrameTiming) -> (u32, i32) {
        let dts_ns = timing.dts().unwrap_or(timing.pts_ns);
        let dts_ms = (dts_ns / 1_000_000) as u32;
        let cts_ms = ((timing.pts_ns as i64 - dts_ns as i64) / 1_000_000) as i32;
        (dts_ms, cts_ms)
    }

    /// Wrap one video access unit into the FLV bytes to emit (`keyframe` sets the
    /// FLV frame type), prepending the header + sequence headers on the first
    /// call. `dts_ms` is the tag timestamp (FLV timestamps are decode time) and
    /// `cts_ms` the signed composition-time offset (`pts - dts`), so a B-frame
    /// H.264 stream's presentation times survive the mux (the demuxer's `pts =
    /// dts + cts` inverse); an I/P stream passes 0. H.264 takes an AVCC access
    /// unit, VP6 its dimension byte then the frame, the other codecs their own
    /// bitstream frame.
    pub fn push_video(&mut self, au: &[u8], dts_ms: u32, cts_ms: i32, keyframe: bool) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_header(&mut out, dts_ms);
        let codec = self.video.unwrap_or(FlvCodec::H264);
        // frame type (1 keyframe, 2 interframe) | codec id.
        let frame_type = if keyframe { 1u8 } else { 2u8 };
        // The tag body: these codec header bytes, then the access unit.
        let mut body = alloc::vec![(frame_type << 4) | codec.tag_id()];
        if codec == FlvCodec::H264 {
            // AVC packet type 1 (NALU), then the composition-time offset
            body.push(0x01);
            put_composition_offset(&mut body, cts_ms);
        }
        emit_tag(&mut out, TAG_VIDEO, dts_ms, &[&body, au]);
        out
    }

    // one sample of an enhanced video track, as the MP4 muxer stores it
    pub fn push_enhanced_video(
        &mut self,
        track_id: u8,
        sample: &[u8],
        dts_ms: u32,
        cts_ms: i32,
        keyframe: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_header(&mut out, dts_ms);
        let track = self
            .enhanced_video
            .iter()
            .find(|enhanced| enhanced.track.track_id() == track_id)
            .expect("the track was added before its frames");
        let mut prefix = track.tag_prefix(keyframe, VIDEO_PACKET_CODED_FRAMES);
        // only the codecs that reorder frames carry a composition time offset
        if matches!(track.fourcc, b"avc1" | b"hvc1") {
            put_composition_offset(&mut prefix, cts_ms);
        }
        emit_tag(&mut out, TAG_VIDEO, dts_ms, &[&prefix, sample]);
        out
    }

    /// Wrap one audio access unit into the FLV bytes to emit, prepending the
    /// header + sequence headers on the first call. AAC takes a raw (de-ADTS'd)
    /// frame, MP3 and Speex their own bitstream frame.
    pub fn push_audio(&mut self, au: &[u8], pts_ms: u32) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_header(&mut out, pts_ms);
        let mut body = alloc::vec![self.audio_flags];
        // AAC packet type 1 (a raw frame, as opposed to the config).
        if self.audio == Some(FlvCodec::Aac) {
            body.push(0x01);
        }
        emit_tag(&mut out, TAG_AUDIO, pts_ms, &[&body, au]);
        out
    }

    pub fn push_enhanced_audio(&mut self, track_id: u8, au: &[u8], pts_ms: u32) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_header(&mut out, pts_ms);
        let track = self
            .enhanced_audio
            .iter()
            .find(|enhanced| enhanced.track.track_id() == track_id)
            .expect("the track was added before its frames");
        let prefix = track.tag_prefix(AUDIO_PACKET_CODED_FRAMES);
        emit_tag(&mut out, TAG_AUDIO, pts_ms, &[&prefix, au]);
        out
    }

    // the bytes and offset that write the stream's real duration over the 0 the header carries
    pub fn duration_overwrite(&self, duration_ns: u64) -> Option<(u64, [u8; 8])> {
        let seconds = duration_ns as f64 / 1e9;
        Some((self.duration_at?, seconds.to_be_bytes()))
    }

    /// Write the FLV file header and the leading tags (an `onMetaData` script tag
    /// carrying the duration and any tags, then each present track's sequence
    /// header) on the first call; a no-op afterwards. The leading tags carry the
    /// first media tag's timestamp.
    fn write_header(&mut self, out: &mut Vec<u8>, first_tag_ms: u32) {
        if self.header_written {
            return;
        }
        let mut flags = 0u8;
        if self.video.is_some() || !self.enhanced_video.is_empty() {
            flags |= FLV_FLAG_VIDEO;
        }
        if self.audio.is_some() || !self.enhanced_audio.is_empty() {
            flags |= FLV_FLAG_AUDIO;
        }
        put_file_header(out, flags);
        self.header_written = true;

        let (script, duration_in_script) = on_metadata_body(&self.tags);
        self.duration_at = Some((out.len() + TAG_HEADER_LEN + duration_in_script) as u64);
        emit_tag(out, TAG_SCRIPT, first_tag_ms, &[&script]);
        // Sequence headers carry the decoder config a player needs before the
        // media frames. VP6's dimension byte leads each media unit instead.
        // ffmpeg numbers streams in the order their first tags arrive, and gst writes video first
        self.write_video_sequence_header(out, first_tag_ms);
        for track in &self.enhanced_video {
            track.write_sequence_header(out, first_tag_ms);
        }
        self.write_audio_sequence_header(out, first_tag_ms);
        for track in &self.enhanced_audio {
            track.write_sequence_header(out, first_tag_ms);
        }
    }

    fn write_video_sequence_header(&self, out: &mut Vec<u8>, timestamp_ms: u32) {
        if self.video == Some(FlvCodec::H264) && !self.video_config.is_empty() {
            emit_tag(
                out,
                TAG_VIDEO,
                timestamp_ms,
                &[&[0x17, 0x00, 0x00, 0x00, 0x00], &self.video_config],
            );
        }
    }

    fn write_audio_sequence_header(&self, out: &mut Vec<u8>, timestamp_ms: u32) {
        if self.audio == Some(FlvCodec::Aac) && !self.audio_config.is_empty() {
            emit_tag(
                out,
                TAG_AUDIO,
                timestamp_ms,
                &[&[self.audio_flags, 0x00], &self.audio_config],
            );
        }
    }

    pub fn change_video_config(&mut self, track_id: u8, config: Vec<u8>, dts_ms: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let enhanced = self
            .enhanced_video
            .iter_mut()
            .find(|enhanced| enhanced.track.track_id() == track_id);
        let Some(track) = enhanced else {
            self.video_config = config;
            if self.header_written {
                self.write_video_sequence_header(&mut out, dts_ms);
            }
            return out;
        };
        track.config = config;
        if self.header_written {
            track.write_sequence_header(&mut out, dts_ms);
        }
        out
    }

    pub fn change_audio_config(&mut self, track_id: u8, config: Vec<u8>, pts_ms: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let enhanced = self
            .enhanced_audio
            .iter_mut()
            .find(|enhanced| enhanced.track.track_id() == track_id);
        let Some(track) = enhanced else {
            self.audio_config = config;
            if self.header_written {
                self.write_audio_sequence_header(&mut out, pts_ms);
            }
            return out;
        };
        track.config = config;
        if self.header_written {
            track.write_sequence_header(&mut out, pts_ms);
        }
        out
    }
}

// how an Enhanced RTMP track's tags name it
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnhancedTrack {
    // tags with no track id, read as track 0
    SingleTrack,
    // one-track multitrack tags carrying this track id
    Multitrack(u8),
}

impl EnhancedTrack {
    pub fn track_id(self) -> u8 {
        match self {
            EnhancedTrack::SingleTrack => LEGACY_AUDIO_TRACK,
            EnhancedTrack::Multitrack(track_id) => track_id,
        }
    }

    // the bytes ahead of the payload: `first` with the packet type, the fourcc, and the track id of a multitrack tag
    fn tag_prefix(
        self,
        first: u8,
        multitrack_packet_type: u8,
        packet_type: u8,
        fourcc: &[u8; FOURCC_LEN],
    ) -> Vec<u8> {
        let mut prefix = match self {
            EnhancedTrack::SingleTrack => alloc::vec![first | packet_type],
            EnhancedTrack::Multitrack(_) => alloc::vec![
                first | multitrack_packet_type,
                (MULTITRACK_ONE_TRACK << 4) | packet_type
            ],
        };
        prefix.extend_from_slice(fourcc);
        if let EnhancedTrack::Multitrack(track_id) = self {
            prefix.push(track_id);
        }
        prefix
    }
}

#[derive(Debug, Clone)]
struct EnhancedAudio {
    track: EnhancedTrack,
    fourcc: &'static [u8; FOURCC_LEN],
    // the AAC `AudioSpecificConfig`, the `OpusHead` or the FLAC STREAMINFO, empty for MP3 and AC-3
    config: Vec<u8>,
}

impl EnhancedAudio {
    fn write_sequence_header(&self, out: &mut Vec<u8>, timestamp_ms: u32) {
        if self.config.is_empty() {
            return;
        }
        let prefix = self.tag_prefix(AUDIO_PACKET_SEQUENCE_START);
        emit_tag(out, TAG_AUDIO, timestamp_ms, &[&prefix, &self.config]);
    }

    fn tag_prefix(&self, packet_type: u8) -> Vec<u8> {
        self.track.tag_prefix(
            SOUND_FORMAT_EX_HEADER << 4,
            AUDIO_PACKET_MULTITRACK,
            packet_type,
            self.fourcc,
        )
    }
}

#[derive(Debug, Clone)]
struct EnhancedVideo {
    track: EnhancedTrack,
    fourcc: &'static [u8; FOURCC_LEN],
    // the `avcC`, `hvcC`, `av1C` or `vpcC` record
    config: Vec<u8>,
}

impl EnhancedVideo {
    fn write_sequence_header(&self, out: &mut Vec<u8>, timestamp_ms: u32) {
        let prefix = self.tag_prefix(true, VIDEO_PACKET_SEQUENCE_START);
        emit_tag(out, TAG_VIDEO, timestamp_ms, &[&prefix, &self.config]);
    }

    fn tag_prefix(&self, keyframe: bool, packet_type: u8) -> Vec<u8> {
        let frame_type = if keyframe {
            VIDEO_FRAME_KEY
        } else {
            VIDEO_FRAME_INTER
        };
        self.track.tag_prefix(
            VIDEO_EX_HEADER | (frame_type << 4),
            VIDEO_PACKET_MULTITRACK,
            packet_type,
            self.fourcc,
        )
    }
}

// a signed 24-bit composition time offset in milliseconds, clamped to its range
fn put_composition_offset(out: &mut Vec<u8>, cts_ms: i32) {
    let cts = (cts_ms.clamp(-(1 << 23), (1 << 23) - 1) as u32) & 0x00FF_FFFF;
    out.extend_from_slice(&[(cts >> 16) as u8, (cts >> 8) as u8, cts as u8]);
}

// one tag whose body is `parts` in order, followed by its PreviousTagSize
pub(crate) fn emit_tag(out: &mut Vec<u8>, tag_type: u8, pts_ms: u32, parts: &[&[u8]]) {
    let body_len: usize = parts.iter().map(|part| part.len()).sum();
    out.reserve(TAG_HEADER_LEN + body_len + PREV_TAG_SIZE_LEN);
    put_tag_header(out, tag_type, pts_ms, body_len);
    for part in parts {
        out.extend_from_slice(part);
    }
    out.extend_from_slice(&((TAG_HEADER_LEN + body_len) as u32).to_be_bytes());
}

/// Append one FLV tag's 11-byte header: type, 24-bit body size, 24+8-bit
/// timestamp, stream id.
pub(crate) fn put_tag_header(out: &mut Vec<u8>, tag_type: u8, timestamp_ms: u32, body_len: usize) {
    out.push(tag_type);
    write_u24(out, body_len as u32);
    write_u24(out, timestamp_ms & 0x00FF_FFFF);
    out.push((timestamp_ms >> 24) as u8); // timestamp extension
    write_u24(out, 0); // stream id
}

const DURATION_KEY: &str = "duration";

/// Serialize a [`TagList`] as an `onMetaData` script body (AMF0): the event-name
/// string then an ECMA array of a `duration` number, 0 until the muxer writes
/// the real one over it at the returned offset, and `key`/string-value
/// properties. The typed keys write their conventional FLV names so they decode
/// back to the same [`Tag`] variant; anything else uses `Tag::key` /
/// `Tag::value_string`, which keeps [`Tag::Other`]'s stored key and flattens the
/// integer / freeform variants FLV has no form for.
fn on_metadata_body(tags: &TagList) -> (Vec<u8>, usize) {
    let mut b = Vec::new();
    write_amf0_string(&mut b, "onMetaData");
    b.push(AMF0_ECMA_ARRAY);
    let text_tags: Vec<&Tag> = tags.text_tags().collect();
    b.extend_from_slice(&(text_tags.len() as u32 + 1).to_be_bytes());
    b.extend_from_slice(&(DURATION_KEY.len() as u16).to_be_bytes());
    b.extend_from_slice(DURATION_KEY.as_bytes());
    b.push(AMF0_NUMBER);
    let duration_at = b.len();
    b.extend_from_slice(&0f64.to_be_bytes());
    for t in text_tags {
        let (key, value) = (t.key(), t.value_string());
        // an object/array key is a raw (unmarked) length-prefixed string.
        b.extend_from_slice(&(key.len() as u16).to_be_bytes());
        b.extend_from_slice(key.as_bytes());
        write_amf0_string(&mut b, &value);
    }
    b.extend_from_slice(&0u16.to_be_bytes()); // empty key precedes the end marker
    b.push(AMF0_OBJECT_END);
    (b, duration_at)
}

/// Write a marker-prefixed AMF0 string value.
fn write_amf0_string(out: &mut Vec<u8>, s: &str) {
    out.push(AMF0_STRING);
    out.extend_from_slice(&(s.len() as u16).to_be_bytes());
    out.extend_from_slice(s.as_bytes());
}

// the `AVCDecoderConfigurationRecord` of an AVC packet-type-0 video tag
fn video_sequence_header(body: &[u8]) -> Option<&[u8]> {
    (*body.first()? & 0x0F == VIDEO_CODEC_AVC && *body.get(1)? == 0).then_some(body.get(5..)?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AudioPacket<'a> {
    track_id: u8,
    codec: FlvCodec,
    // an AAC `AudioSpecificConfig` rather than a frame
    config: bool,
    payload: &'a [u8],
}

// one packet for a legacy audio tag, one per track for an Enhanced RTMP multitrack tag
fn audio_packets(body: &[u8]) -> Vec<AudioPacket<'_>> {
    let Some(&first) = body.first() else {
        return Vec::new();
    };
    if first >> 4 == SOUND_FORMAT_EX_HEADER {
        return ex_audio_packets(first & 0x0F, &body[1..]).unwrap_or_default();
    }
    legacy_audio_packet(first, body).into_iter().collect()
}

fn legacy_audio_packet(first: u8, body: &[u8]) -> Option<AudioPacket<'_>> {
    let codec = FlvCodec::from_audio_flags(first)?;
    if codec != FlvCodec::Aac {
        return Some(AudioPacket {
            track_id: LEGACY_AUDIO_TRACK,
            codec,
            config: false,
            payload: &body[1..],
        });
    }
    // AAC packet type 0 is the config, 1 a raw frame
    let config = match *body.get(1)? {
        0 => true,
        1 => false,
        _ => return None,
    };
    Some(AudioPacket {
        track_id: LEGACY_AUDIO_TRACK,
        codec,
        config,
        payload: body.get(2..)?,
    })
}

// skips ModEx prefixes, returning the packet type they lead to and the bytes after them, `None` when cut short
fn skip_mod_ex(mut packet_type: u8, mut rest: &[u8]) -> Option<(u8, &[u8])> {
    while packet_type == PACKET_MOD_EX {
        let (&size_minus_one, after) = rest.split_first()?;
        let (size, after) = match size_minus_one {
            // a 255 one-byte size means a two-byte size follows
            u8::MAX => {
                let (size, after) = after.split_at_checked(2)?;
                (
                    usize::from(u16::from_be_bytes([size[0], size[1]])) + 1,
                    after,
                )
            }
            size => (usize::from(size) + 1, after),
        };
        let (_, after) = after.split_at_checked(size)?;
        let (&types, after) = after.split_first()?;
        packet_type = types & 0x0F;
        rest = after;
    }
    Some((packet_type, rest))
}

#[derive(Debug, Clone, Copy)]
struct TrackPayload<'a> {
    fourcc: &'a [u8],
    track_id: u8,
    payload: &'a [u8],
}

// the packet type and per-track payloads of an Enhanced RTMP multitrack body, `None` when a track's fourcc, id or size is cut short
fn multitrack_payloads(rest: &[u8]) -> Option<(u8, Vec<TrackPayload<'_>>)> {
    let (&modes, mut rest) = rest.split_first()?;
    let (multitrack, packet_type) = (modes >> 4, modes & 0x0F);
    let shared_fourcc = if multitrack == MULTITRACK_MANY_TRACKS_MANY_CODECS {
        None
    } else {
        let (fourcc, after) = rest.split_at_checked(FOURCC_LEN)?;
        rest = after;
        Some(fourcc)
    };
    let mut tracks = Vec::new();
    while !rest.is_empty() {
        let fourcc = match shared_fourcc {
            Some(fourcc) => fourcc,
            None => {
                let (fourcc, after) = rest.split_at_checked(FOURCC_LEN)?;
                rest = after;
                fourcc
            }
        };
        let (&track_id, after) = rest.split_first()?;
        rest = after;
        let payload = if multitrack == MULTITRACK_ONE_TRACK {
            core::mem::take(&mut rest)
        } else {
            let size = be_u24(rest, 0)? as usize;
            let (payload, after) = rest.get(TRACK_SIZE_LEN..)?.split_at_checked(size)?;
            rest = after;
            payload
        };
        tracks.push(TrackPayload {
            fourcc,
            track_id,
            payload,
        });
    }
    Some((packet_type, tracks))
}

// the packet type and per-track payloads after an ex-header tag's first byte, the one track of a single-track tag being the legacy one
fn ex_track_payloads(
    packet_type: u8,
    multitrack_packet_type: u8,
    rest: &[u8],
) -> Option<(u8, Vec<TrackPayload<'_>>)> {
    let (packet_type, rest) = skip_mod_ex(packet_type, rest)?;
    if packet_type == multitrack_packet_type {
        return multitrack_payloads(rest);
    }
    let (fourcc, payload) = rest.split_at_checked(FOURCC_LEN)?;
    let track = TrackPayload {
        fourcc,
        track_id: LEGACY_AUDIO_TRACK,
        payload,
    };
    Some((packet_type, Vec::from([track])))
}

// the packets after an ex-header audio tag's first byte, `None` when a track is cut short
fn ex_audio_packets(packet_type: u8, rest: &[u8]) -> Option<Vec<AudioPacket<'_>>> {
    let (packet_type, tracks) = ex_track_payloads(packet_type, AUDIO_PACKET_MULTITRACK, rest)?;
    Some(
        tracks
            .into_iter()
            .filter_map(|track| {
                ex_audio_packet(packet_type, track.fourcc, track.track_id, track.payload)
            })
            .collect(),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VideoPacket<'a> {
    track_id: u8,
    codec: FlvCodec,
    keyframe: bool,
    // `None` for a decoder config record rather than a frame
    composition_offset_ms: Option<i32>,
    payload: &'a [u8],
}

// the packets of an ex-header video tag, `None` when a track is cut short
fn ex_video_packets(body: &[u8]) -> Option<Vec<VideoPacket<'_>>> {
    let (&first, rest) = body.split_first()?;
    let frame_type = (first >> 4) & 0x07;
    let (packet_type, tracks) = ex_track_payloads(first & 0x0F, VIDEO_PACKET_MULTITRACK, rest)?;
    if frame_type == VIDEO_FRAME_COMMAND {
        return Some(Vec::new());
    }
    let mut packets = Vec::new();
    for track in tracks {
        let Some(codec) = FlvCodec::from_video_fourcc(track.fourcc) else {
            continue;
        };
        let reorders = matches!(codec, FlvCodec::H264 | FlvCodec::H265);
        let (composition_offset_ms, payload) = match packet_type {
            VIDEO_PACKET_SEQUENCE_START => (None, track.payload),
            VIDEO_PACKET_CODED_FRAMES if reorders => {
                let offset = composition_offset(track.payload)?;
                (Some(offset), track.payload.get(3..)?)
            }
            VIDEO_PACKET_CODED_FRAMES | VIDEO_PACKET_CODED_FRAMES_X => (Some(0), track.payload),
            _ => continue,
        };
        packets.push(VideoPacket {
            track_id: track.track_id,
            codec,
            keyframe: frame_type == VIDEO_FRAME_KEY,
            composition_offset_ms,
            payload,
        });
    }
    Some(packets)
}

// a signed 24-bit composition time offset in milliseconds
fn composition_offset(bytes: &[u8]) -> Option<i32> {
    Some(
        (i32::from(*bytes.first()?) << 16
            | i32::from(*bytes.get(1)?) << 8
            | i32::from(*bytes.get(2)?))
            << 8
            >> 8,
    )
}

// a decode timestamp plus a composition offset, a negative result clamped to 0
fn presentation_ms(timestamp: u32, composition_offset_ms: i32) -> u32 {
    (i64::from(timestamp) + i64::from(composition_offset_ms)).clamp(0, i64::from(u32::MAX)) as u32
}

fn ex_audio_packet<'a>(
    packet_type: u8,
    fourcc: &[u8],
    track_id: u8,
    payload: &'a [u8],
) -> Option<AudioPacket<'a>> {
    let codec = FlvCodec::from_audio_fourcc(fourcc)?;
    let config = match packet_type {
        AUDIO_PACKET_SEQUENCE_START => true,
        AUDIO_PACKET_CODED_FRAMES => false,
        _ => return None,
    };
    Some(AudioPacket {
        track_id,
        codec,
        config,
        payload,
    })
}

// FLV sound formats this parser does not carry, by the codec name ffmpeg gives them
#[cfg(feature = "std")]
const UNSUPPORTED_SOUND_FORMATS: [(u8, &str); 4] = [
    (1, "adpcm_swf"),
    (4, "nellymoser"),
    (5, "nellymoser"),
    (6, "nellymoser"),
];
// enhanced FLV puts a fourcc after this flag instead of a codec id in the low nibble
const VIDEO_EX_HEADER: u8 = 0x80;

// the codec of each audio and video tag in an FLV prefix that this parser does not carry
#[cfg(feature = "std")]
pub(crate) fn unsupported_codecs(data: &[u8]) -> Vec<alloc::string::String> {
    let Some(mut pos) = data
        .starts_with(FLV_SIGNATURE)
        .then(|| file_header_len(data))
        .flatten()
    else {
        return Vec::new();
    };
    let mut codecs = Vec::new();
    while let Some((tag, body)) = tag_at(data, pos) {
        pos = body.end;
        let Some(&first) = data.get(body).and_then(<[u8]>::first) else {
            continue;
        };
        let codec = match tag.tag_type {
            TAG_VIDEO if first & VIDEO_EX_HEADER != 0 => continue,
            TAG_AUDIO if first >> 4 == SOUND_FORMAT_EX_HEADER => continue,
            TAG_VIDEO if FlvCodec::from_video_id(first & 0x0F).is_none() => {
                alloc::format!("flv video codec id {}", first & 0x0F)
            }
            TAG_AUDIO if FlvCodec::from_audio_flags(first).is_none() => {
                let format = first >> 4;
                UNSUPPORTED_SOUND_FORMATS
                    .iter()
                    .find(|(unsupported, _)| *unsupported == format)
                    .map_or_else(
                        || alloc::format!("flv sound format {format}"),
                        |(_, name)| alloc::string::String::from(*name),
                    )
            }
            _ => continue,
        };
        if !codecs.contains(&codec) {
            codecs.push(codec);
        }
    }
    codecs
}

/// Map one FLV video tag to an access unit, or `None` for a tag this parser skips
/// (a sequence header or an unsupported codec).
fn video_unit(timestamp: u32, body: &[u8]) -> Option<FlvUnit> {
    let first = *body.first()?;
    // body[0] = frame type (high nibble) | codec id (low nibble). Frame type
    // 1 is a keyframe (2 interframe, 3..5 disposable/generated).
    let codec = FlvCodec::from_video_id(first & 0x0F)?;
    let keyframe = first >> 4 == 1;
    // H.264 prefixes the payload with a packet type: 0 is the decoder
    // config, kept as the side channel by `video_sequence_header`, 2 an
    // end-of-sequence marker, and only 1 is a media frame.
    if codec == FlvCodec::H264 && *body.get(1)? != 1 {
        return None;
    }
    // A VP6 unit without its dimension byte has nothing to decode.
    if matches!(codec, FlvCodec::Vp6 | FlvCodec::Vp6Alpha) && body.len() < 2 {
        return None;
    }
    // The tag timestamp is the decode time; H.264's signed 24-bit composition
    // offset gives the presentation time (negative clamps to 0). No other FLV
    // video codec reorders, so their pts is the tag timestamp.
    let pts_ms = if codec == FlvCodec::H264 {
        presentation_ms(timestamp, composition_offset(body.get(2..)?)?)
    } else {
        timestamp
    };
    Some(FlvUnit {
        codec,
        data: body.get(1 + payload_offset(codec)..)?.to_vec(),
        pts_ms,
        dts_ms: timestamp,
        keyframe,
        track_id: LEGACY_AUDIO_TRACK,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use g2g_core::Tag;

    /// Append a 3-byte big-endian length.
    fn push_u24(out: &mut Vec<u8>, v: u32) {
        out.push((v >> 16) as u8);
        out.push((v >> 8) as u8);
        out.push(v as u8);
    }

    /// Build one FLV tag (without its leading `PreviousTagSize`).
    fn tag(tag_type: u8, timestamp: u32, body: &[u8]) -> Vec<u8> {
        let mut t = vec![tag_type];
        push_u24(&mut t, body.len() as u32);
        push_u24(&mut t, timestamp & 0x00FF_FFFF);
        t.push((timestamp >> 24) as u8);
        push_u24(&mut t, 0); // stream id
        t.extend_from_slice(body);
        t
    }

    /// A video tag body carrying one AVCC access unit (`avc_packet_type` 1).
    fn avc_nalu(au: &[u8]) -> Vec<u8> {
        let mut b = vec![0x17, 0x01, 0x00, 0x00, 0x00]; // keyframe|AVC, NALU, cts=0
        b.extend_from_slice(au);
        b
    }

    /// An audio tag body carrying one raw AAC frame (`aac_packet_type` 1).
    fn aac_raw(frame: &[u8]) -> Vec<u8> {
        let mut b = vec![0xAF, 0x01]; // AAC|44k|16bit|stereo, raw frame
        b.extend_from_slice(frame);
        b
    }

    /// Assemble a full FLV stream from a sequence of tags, including the header
    /// and the `PreviousTagSize` prefixes.
    fn flv_stream(tags: &[Vec<u8>]) -> Vec<u8> {
        let mut s = b"FLV".to_vec();
        s.push(1); // version
        s.push(0x05); // flags: audio + video present
        s.extend_from_slice(&9u32.to_be_bytes()); // data offset
        let mut prev = 0u32;
        for t in tags {
            s.extend_from_slice(&prev.to_be_bytes());
            s.extend_from_slice(t);
            prev = t.len() as u32;
        }
        s
    }

    #[test]
    fn the_tail_duration_skips_scripts_and_rejects_a_bad_tag_size() {
        const LAST_MEDIA_MS: u32 = 1234;
        let script = tag(TAG_SCRIPT, 0, b"script");
        let script_size = script.len() as u32;
        let mut stream = flv_stream(&[tag(TAG_AUDIO, LAST_MEDIA_MS, &[0x2f, 0xaa]), script]);
        let trailer = stream.len();
        stream.extend_from_slice(&script_size.to_be_bytes());
        assert_eq!(
            tail_duration_ns(&stream[FLV_HEADER_MIN..]),
            Some(u64::from(LAST_MEDIA_MS) * NANOS_PER_MILLISECOND)
        );
        stream[trailer..].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(tail_duration_ns(&stream), None);
    }

    // regression: an AVC video tag whose body is shorter than the 5-byte AVC
    // header (packet type + 24-bit composition offset) must be skipped, not
    // panic on an out-of-bounds index into the composition offset. Found by
    // fuzzing the demuxer.
    #[test]
    fn truncated_avc_video_tag_does_not_panic() {
        // AVC (codec 7), avc_packet_type 1, then a body that runs out before the
        // 3-byte composition offset is complete
        for body in [
            vec![0x17u8, 0x01],
            vec![0x17, 0x01, 0x00],
            vec![0x17, 0x01, 0x00, 0x00],
        ] {
            let stream = flv_stream(&[tag(TAG_VIDEO, 0, &body)]);
            let mut d = FlvDemuxer::new();
            d.push_data(&stream); // must not panic
            assert!(d.take_units().is_empty(), "truncated tag is skipped");
        }
    }

    #[test]
    fn enhanced_video_tags_are_not_read_as_legacy_codecs() {
        // ffmpeg's colorInfo metadata tag: ex-header | keyframe | packet type 4, then a fourcc
        let metadata = [0xD4, b'h', b'v', b'c', b'1', 0x02, 0x00];
        // a ModEx packet (type 7, the AVC codec id in a legacy tag) whose next byte is 0
        let mod_ex = [0x97, 0x00, 0x00, 0x00, 0x00, 0x01, 0x64];
        let stream = flv_stream(&[tag(TAG_VIDEO, 0, &metadata), tag(TAG_VIDEO, 0, &mod_ex)]);
        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        assert!(d.take_units().is_empty());
        assert_eq!(d.video_config(LEGACY_AUDIO_TRACK), None);
    }

    #[test]
    fn a_mod_ex_prefix_leads_to_the_coded_frame_after_it() {
        // ex-header | keyframe | ModEx, two bytes of ModEx data, then type 0 | CodedFramesX
        let mut body = vec![0x97, 0x01, 0xAA, 0xBB, VIDEO_PACKET_CODED_FRAMES_X];
        body.extend_from_slice(b"hvc1");
        body.extend_from_slice(&[0, 0, 0, 1, 0x26]);
        let stream = flv_stream(&[tag(TAG_VIDEO, 40, &body)]);
        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].codec, FlvCodec::H265);
        assert_eq!(units[0].data, [0, 0, 0, 1, 0x26]);
        assert_eq!((units[0].pts_ms, units[0].dts_ms), (40, 40));
        assert!(units[0].keyframe);
    }

    #[test]
    fn truncated_enhanced_video_tags_are_skipped() {
        let mut whole = vec![0x96, (MULTITRACK_MANY_TRACKS_MANY_CODECS << 4) | 1];
        whole.extend_from_slice(b"hvc1");
        whole.extend_from_slice(&[1, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 1]);
        for len in 1..whole.len() {
            let stream = flv_stream(&[tag(TAG_VIDEO, 0, &whole[..len])]);
            let mut d = FlvDemuxer::new();
            d.push_data(&stream);
            assert!(d.take_units().is_empty(), "{len} bytes");
        }
        // a ModEx whose two-byte size runs past the tag
        let stream = flv_stream(&[tag(TAG_VIDEO, 0, &[0x97, 0xFF, 0xFF, 0xFF])]);
        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        assert!(d.take_units().is_empty());
    }

    #[test]
    fn an_oversized_data_offset_is_not_buffered() {
        let mut stream = flv_stream(&[]);
        stream[FLV_DATA_OFFSET_AT..FLV_HEADER_MIN].copy_from_slice(&u32::MAX.to_be_bytes());
        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        d.push_data(&[0; MAX_FLV_HEADER_LEN]);
        assert!(d.buf.len() < MAX_FLV_HEADER_LEN);
    }

    #[test]
    fn demuxes_interleaved_video_and_audio() {
        let v0 = [0u8, 0, 0, 5, 0x65, 0x11];
        let a0 = [0x21u8, 0x33];
        let v1 = [0u8, 0, 0, 5, 0x41, 0x22];
        let stream = flv_stream(&[
            tag(TAG_VIDEO, 0, &avc_nalu(&v0)),
            tag(TAG_AUDIO, 0, &aac_raw(&a0)),
            tag(TAG_VIDEO, 33, &avc_nalu(&v1)),
        ]);

        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        let units = d.take_units();

        assert_eq!(units.len(), 3);
        assert_eq!(
            units[0],
            FlvUnit {
                codec: FlvCodec::H264,
                data: v0.to_vec(),
                pts_ms: 0,
                dts_ms: 0,
                keyframe: true,
                track_id: LEGACY_AUDIO_TRACK
            }
        );
        assert_eq!(
            units[1],
            FlvUnit {
                codec: FlvCodec::Aac,
                data: a0.to_vec(),
                pts_ms: 0,
                dts_ms: 0,
                keyframe: true,
                track_id: LEGACY_AUDIO_TRACK
            }
        );
        assert_eq!(
            units[2],
            FlvUnit {
                codec: FlvCodec::H264,
                data: v1.to_vec(),
                pts_ms: 33,
                dts_ms: 33,
                keyframe: true,
                track_id: LEGACY_AUDIO_TRACK
            }
        );
    }

    #[test]
    fn skips_sequence_headers_and_script_tags() {
        // A video config record (avc_packet_type 0), an onMetaData script tag, and
        // an AAC AudioSpecificConfig (aac_packet_type 0): none are access units.
        let video_config = vec![0x17u8, 0x00, 0, 0, 0, 0x01, 0x64];
        let aac_config = vec![0xAFu8, 0x00, 0x12, 0x10];
        let stream = flv_stream(&[
            tag(TAG_VIDEO, 0, &video_config),
            tag(18, 0, b"onMetaData stuff"),
            tag(TAG_AUDIO, 0, &aac_config),
            tag(TAG_VIDEO, 0, &avc_nalu(&[0x65, 0xAA])),
        ]);

        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        let units = d.take_units();

        assert_eq!(units.len(), 1, "only the media frame, not the headers");
        assert_eq!(units[0].data, vec![0x65, 0xAA]);
    }

    #[test]
    fn captures_script_metadata_body() {
        let stream = flv_stream(&[
            tag(18, 0, b"onMetaData-amf0-blob"),
            tag(TAG_VIDEO, 0, &avc_nalu(&[0x65, 0xAA])),
        ]);
        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        assert_eq!(
            d.metadata(),
            Some(&b"onMetaData-amf0-blob"[..]),
            "script body retained"
        );
        assert_eq!(d.take_units().len(), 1, "the media frame still demuxes");
    }

    #[test]
    fn mux_writes_on_metadata_script_tag() {
        let tags: TagList = [Tag::Title("Clip".into()), Tag::Encoder("g2g".into())]
            .into_iter()
            .collect();
        let mut mux = FlvMuxer::new(FlvCodec::H264).with_tags(tags);
        let bytes = mux.push_au(&[0x65, 0xAA], 0);

        // The demuxer retains the first script tag's body; it round-trips to the
        // same tags, and the media AU still demuxes.
        let mut d = FlvDemuxer::new();
        d.push_data(&bytes);
        let meta = d.metadata().expect("script tag body retained");
        assert!(
            meta.starts_with(&[AMF0_STRING, 0, 10]),
            "begins with the onMetaData string"
        );
        assert!(meta.windows(10).any(|w| w == b"onMetaData"));
        assert!(meta.windows(3).any(|w| w == b"g2g"));
        assert_eq!(
            d.take_units().len(),
            1,
            "the media AU still demuxes after the script tag"
        );
    }

    #[test]
    fn mux_writes_a_zero_duration_where_the_overwrite_points() {
        let mut mux = FlvMuxer::new(FlvCodec::H264);
        let bytes = mux.push_au(&[0x65, 0xAA], 0);
        let (offset, duration) = mux
            .duration_overwrite(2_500_000_000)
            .expect("the header is written");
        let at = offset as usize;
        let key_end = at - 1;
        assert_eq!(
            &bytes[key_end - DURATION_KEY.len()..key_end],
            DURATION_KEY.as_bytes()
        );
        assert_eq!(bytes[key_end], AMF0_NUMBER);
        assert_eq!(bytes[at..at + 8], 0f64.to_be_bytes());
        assert_eq!(duration, 2.5f64.to_be_bytes());

        let mut d = FlvDemuxer::new();
        d.push_data(&bytes);
        assert!(
            d.metadata().is_some(),
            "the script tag carries the duration"
        );
        assert_eq!(d.take_units().len(), 1);
    }

    #[test]
    fn reassembles_across_chunk_boundaries() {
        let stream = flv_stream(&[
            tag(TAG_VIDEO, 0, &avc_nalu(&[0x65, 0x11, 0x22])),
            tag(TAG_AUDIO, 10, &aac_raw(&[0x33, 0x44])),
        ]);

        // Feed the stream one byte at a time: tags emerge only once whole.
        let mut d = FlvDemuxer::new();
        for &b in &stream {
            d.push_data(&[b]);
        }
        let units = d.take_units();

        assert_eq!(units.len(), 2);
        assert_eq!(units[0].data, vec![0x65, 0x11, 0x22]);
        assert_eq!(units[1].track(), FlvTrack::Audio);
        assert_eq!(units[1].pts_ms, 10);
    }

    #[test]
    fn mux_round_trips_through_demuxer() {
        // The muxer's FLV bytes feed straight back through the demuxer, recovering
        // the access units, their order, and their timestamps.
        let aus: [&[u8]; 2] = [&[0x65, 0xAA, 0xBB], &[0x41, 0xCC]];
        let mut mux = FlvMuxer::new(FlvCodec::H264);
        let mut stream = Vec::new();
        stream.extend_from_slice(&mux.push_au(aus[0], 0));
        stream.extend_from_slice(&mux.push_au(aus[1], 33));

        let mut demux = FlvDemuxer::new();
        demux.push_data(&stream);
        let units = demux.take_units();
        assert_eq!(
            units,
            vec![
                FlvUnit {
                    codec: FlvCodec::H264,
                    data: aus[0].to_vec(),
                    pts_ms: 0,
                    dts_ms: 0,
                    keyframe: true,
                    track_id: LEGACY_AUDIO_TRACK
                },
                FlvUnit {
                    codec: FlvCodec::H264,
                    data: aus[1].to_vec(),
                    pts_ms: 33,
                    dts_ms: 33,
                    keyframe: true,
                    track_id: LEGACY_AUDIO_TRACK
                },
            ]
        );
    }

    #[test]
    fn mux_writes_composition_offset() {
        // A reordered (B-frame) stream: dts 100 with pts 133 writes cts +33,
        // and the demuxer's `pts = dts + cts` inverse recovers both times.
        let mut mux = FlvMuxer::new(FlvCodec::H264);
        let mut stream = mux.push_video(&[0x65, 0xAA], 100, 33, true);
        stream.extend_from_slice(&mux.push_video(&[0x41, 0xBB], 133, 0, false));

        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        let units = d.take_units();
        assert_eq!((units[0].dts_ms, units[0].pts_ms), (100, 133), "cts +33");
        assert_eq!((units[1].dts_ms, units[1].pts_ms), (133, 133), "cts 0");

        // The pipeline timing mapping: an unset dts (0) keeps pts == dts; a
        // real dts yields the offset.
        use g2g_core::FrameTiming;
        let legacy = FrameTiming {
            pts_ns: 133_000_000,
            ..Default::default()
        };
        assert_eq!(FlvMuxer::video_tag_timing(&legacy), (133, 0));
        let reordered = FrameTiming {
            pts_ns: 133_000_000,
            dts_ns: 100_000_000,
            ..Default::default()
        };
        assert_eq!(FlvMuxer::video_tag_timing(&reordered), (100, 33));
    }

    #[test]
    fn mux_writes_audio_tags() {
        let mut mux = FlvMuxer::new(FlvCodec::Aac);
        let bytes = mux.push_au(&[0x11, 0x22], 10);
        // "FLV" header, then a demuxer recovers the AAC frame.
        assert_eq!(&bytes[0..3], b"FLV");
        let mut demux = FlvDemuxer::new();
        demux.push_data(&bytes);
        let units = demux.take_units();
        assert_eq!(
            units,
            vec![FlvUnit {
                codec: FlvCodec::Aac,
                data: vec![0x11, 0x22],
                pts_ms: 10,
                dts_ms: 10,
                keyframe: true,
                track_id: LEGACY_AUDIO_TRACK
            }]
        );
    }

    #[test]
    fn mux_closes_the_file_with_the_last_tag_size() {
        let mut mux = FlvMuxer::new_av(None, Vec::new(), Some(FlvCodec::Aac), vec![0x12, 0x10]);
        let mut stream = mux.push_audio(&[0x11, 0x22], 0);
        stream.extend_from_slice(&mux.push_audio(&[0x33], 23));

        let mut at = FLV_HEADER_MIN;
        let mut previous_tag_size = 0u32;
        let mut tags = 0;
        while let Some((_, body)) = tag_at(&stream, at) {
            assert_eq!(
                stream[at..at + PREV_TAG_SIZE_LEN],
                previous_tag_size.to_be_bytes()
            );
            previous_tag_size = (body.end - at - PREV_TAG_SIZE_LEN) as u32;
            at = body.end;
            tags += 1;
        }
        assert_eq!(tags, 4, "onMetaData, the sequence header and both frames");
        assert_eq!(stream[at..], previous_tag_size.to_be_bytes());
    }

    #[test]
    fn captures_sequence_header_configs() {
        // avcC record body after the 5-byte AVC tag prefix; ASC after the 2-byte
        // AAC tag prefix.
        let avcc = [0x01u8, 0x64, 0x00, 0x1E, 0xFF, 0xE1];
        let asc = [0x12u8, 0x10];
        let mut video_body = vec![0x17u8, 0x00, 0, 0, 0];
        video_body.extend_from_slice(&avcc);
        let mut audio_body = vec![0xAFu8, 0x00];
        audio_body.extend_from_slice(&asc);
        let stream = flv_stream(&[
            tag(TAG_VIDEO, 0, &video_body),
            tag(TAG_AUDIO, 0, &audio_body),
            tag(TAG_VIDEO, 0, &avc_nalu(&[0x65, 0xAA])),
        ]);

        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        assert_eq!(
            d.video_config(LEGACY_AUDIO_TRACK),
            Some(&avcc[..]),
            "avcC retained as the side channel"
        );
        assert_eq!(
            d.audio_config(LEGACY_AUDIO_TRACK),
            Some(&asc[..]),
            "AudioSpecificConfig retained"
        );
        assert_eq!(d.take_units().len(), 1, "config tags are not media units");
    }

    #[test]
    fn video_cts_offsets_pts_from_dts() {
        // A video tag at dts 100 with composition offset +33, and one with a
        // negative offset that clamps at 0.
        let mut plus = vec![0x27u8, 0x01, 0x00, 0x00, 0x21]; // interframe, cts +33
        plus.extend_from_slice(&[0xAA]);
        let mut neg = vec![0x27u8, 0x01, 0xFF, 0xFF, 0xD6]; // cts -42
        neg.extend_from_slice(&[0xBB]);
        let stream = flv_stream(&[tag(TAG_VIDEO, 100, &plus), tag(TAG_VIDEO, 10, &neg)]);

        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        let units = d.take_units();
        assert_eq!(
            (units[0].dts_ms, units[0].pts_ms),
            (100, 133),
            "pts = dts + cts"
        );
        assert!(!units[0].keyframe, "frame type 2 is an interframe");
        assert_eq!(
            (units[1].dts_ms, units[1].pts_ms),
            (10, 0),
            "negative pts clamps to 0"
        );
    }

    #[test]
    fn ignores_codecs_outside_the_carried_set() {
        // A Nellymoser audio tag (sound format 6) and a screen-video tag (codec
        // id 3): neither is carried, so neither yields a unit.
        let nellymoser = vec![0x62u8, 0xAA, 0xBB];
        let screen = vec![0x13u8, 0xCC, 0xDD];
        let stream = flv_stream(&[tag(TAG_AUDIO, 0, &nellymoser), tag(TAG_VIDEO, 0, &screen)]);

        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        assert!(d.take_units().is_empty());
    }

    #[test]
    fn demuxes_the_legacy_codecs_at_their_payload_offsets() {
        // Sorenson (id 2), VP6 (id 4), VP6-alpha (id 5), MP3 (format 2) and
        // Speex (format 11) start their payload right after the first byte; VP6
        // keeps its dimension adjustment byte at the front of the unit.
        let sorenson = vec![0x12u8, 0xAA, 0xBB];
        let vp6 = vec![0x14u8, 0x22, 0xCC, 0xDD];
        let vp6a = vec![0x25u8, 0x22, 0x00, 0x00, 0x02, 0xEE];
        let mp3 = vec![0x2Fu8, 0x11, 0x22]; // 44.1 kHz stereo
        let speex = vec![0xB6u8, 0x33];
        let stream = flv_stream(&[
            tag(TAG_VIDEO, 0, &sorenson),
            tag(TAG_VIDEO, 10, &vp6),
            tag(TAG_VIDEO, 20, &vp6a),
            tag(TAG_AUDIO, 0, &mp3),
            tag(TAG_AUDIO, 10, &speex),
        ]);

        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        let units = d.take_units();
        let got: Vec<_> = units.iter().map(|u| (u.codec, u.data.clone())).collect();
        assert_eq!(
            got,
            vec![
                (FlvCodec::SorensonH263, vec![0xAA, 0xBB]),
                (FlvCodec::Vp6, vec![0x22, 0xCC, 0xDD]),
                // The 24-bit alpha offset stays in the payload: its decoder reads it.
                (FlvCodec::Vp6Alpha, vec![0x22, 0x00, 0x00, 0x02, 0xEE]),
                (FlvCodec::Mp3, vec![0x11, 0x22]),
                (FlvCodec::Speex, vec![0x33]),
            ]
        );
        assert!(units[0].keyframe, "frame type 1 is a keyframe");
        assert!(!units[2].keyframe, "frame type 2 is an interframe");
        assert_eq!(units[3].track(), FlvTrack::Audio);
        assert_eq!(
            d.video_config(LEGACY_AUDIO_TRACK),
            None,
            "VP6 has no sequence header"
        );
        assert_eq!(
            d.audio_params(),
            Some((2, 44_100)),
            "the MP3 tag flags declare the layout"
        );
    }

    #[test]
    fn mp3_at_8khz_uses_sound_format_14() {
        // Sound format 14 is MP3 whose rate the 2-bit field cannot express.
        let stream = flv_stream(&[tag(TAG_AUDIO, 0, &[0xE2u8, 0x77])]);
        let mut d = FlvDemuxer::new();
        d.push_data(&stream);
        let units = d.take_units();
        assert_eq!(units[0].codec, FlvCodec::Mp3);
        assert_eq!(units[0].data, vec![0x77]);
        assert_eq!(d.audio_params(), Some((1, 8_000)));
    }

    #[test]
    fn legacy_codecs_round_trip_through_the_muxer() {
        // Each codec's mux -> demux recovers the payload byte for byte, the
        // leading VP6 dimension byte included.
        for codec in [FlvCodec::SorensonH263, FlvCodec::Vp6, FlvCodec::Vp6Alpha] {
            let mut mux = FlvMuxer::new(codec);
            let mut stream = mux.push_video(&[0xAA, 0xBB], 0, 0, true);
            stream.extend_from_slice(&mux.push_video(&[0xCC], 40, 0, false));

            let mut d = FlvDemuxer::new();
            d.push_data(&stream);
            let units = d.take_units();
            assert_eq!(units.len(), 2, "{codec:?}");
            assert_eq!(units[0].codec, codec);
            assert_eq!(units[0].data, vec![0xAA, 0xBB], "{codec:?}");
            assert!(units[0].keyframe);
            assert_eq!((units[1].data.clone(), units[1].dts_ms), (vec![0xCC], 40));
            assert!(!units[1].keyframe);
        }

        for (codec, channels, rate) in [
            (FlvCodec::Mp3, 2, 44_100),
            (FlvCodec::Mp3, 1, 22_050),
            (FlvCodec::Mp3, 1, 8_000),
            (FlvCodec::Speex, 1, 16_000),
            (FlvCodec::PcmU8, 1, 11_025),
            (FlvCodec::PcmS16Le, 2, 44_100),
            (FlvCodec::PcmS16Le, 1, 5_512),
            (FlvCodec::Alaw, 1, G711_RATE_HZ),
            (FlvCodec::Mulaw, 2, G711_RATE_HZ),
        ] {
            let mut mux = FlvMuxer::new(codec);
            mux.set_audio_params(channels, rate);
            let stream = mux.push_audio(&[0x11, 0x22], 10);

            let mut d = FlvDemuxer::new();
            d.push_data(&stream);
            let units = d.take_units();
            assert_eq!(units[0].codec, codec);
            assert_eq!(units[0].data, vec![0x11, 0x22], "{codec:?}");
            assert_eq!(units[0].pts_ms, 10);
            assert_eq!(d.audio_params(), Some((channels, rate)), "{codec:?}");
        }
    }

    #[test]
    fn platform_order_pcm_reads_by_sample_size() {
        // the first audio tag byte ffmpeg writes for 5.5 kHz mono U8 and S16 PCM
        assert_eq!(FlvCodec::from_audio_flags(0x00), Some(FlvCodec::PcmU8));
        assert_eq!(
            FlvCodec::from_audio_flags(SOUND_SIZE_16_BIT),
            Some(FlvCodec::PcmS16Le)
        );
    }

    fn multitrack_body(multitrack: u8, tracks: &[(&[u8; 4], u8, &[u8])]) -> Vec<u8> {
        let mut body = vec![
            (SOUND_FORMAT_EX_HEADER << 4) | AUDIO_PACKET_MULTITRACK,
            (multitrack << 4) | AUDIO_PACKET_CODED_FRAMES,
        ];
        if multitrack != MULTITRACK_MANY_TRACKS_MANY_CODECS {
            body.extend_from_slice(tracks[0].0);
        }
        for (fourcc, track_id, payload) in tracks {
            if multitrack == MULTITRACK_MANY_TRACKS_MANY_CODECS {
                body.extend_from_slice(*fourcc);
            }
            body.push(*track_id);
            push_u24(&mut body, payload.len() as u32);
            body.extend_from_slice(payload);
        }
        body
    }

    fn demux_audio(body: &[u8]) -> Vec<FlvUnit> {
        let mut d = FlvDemuxer::new();
        d.push_data(&flv_stream(&[tag(TAG_AUDIO, 20, body)]));
        d.take_units()
    }

    const MANY_TRACKS: u8 = 1;

    #[test]
    fn many_tracks_tag_splits_into_one_unit_per_track() {
        let body = multitrack_body(
            MANY_TRACKS,
            &[(b"mp4a", 0, b"first"), (b"mp4a", 3, b"second")],
        );
        let units = demux_audio(&body);
        let tracks: Vec<(u8, FlvCodec, &[u8])> = units
            .iter()
            .map(|u| (u.track_id, u.codec, u.data.as_slice()))
            .collect();
        assert_eq!(
            tracks,
            [
                (0, FlvCodec::Aac, b"first".as_slice()),
                (3, FlvCodec::Aac, b"second".as_slice())
            ]
        );
    }

    #[test]
    fn many_codecs_tag_reads_each_track_fourcc() {
        let body = multitrack_body(
            MULTITRACK_MANY_TRACKS_MANY_CODECS,
            &[
                (b"mp4a", 1, b"aac"),
                (b".mp3", 2, b"mp3"),
                (b"ac-4", 4, b"ac4"),
            ],
        );
        let codecs: Vec<(u8, FlvCodec)> = demux_audio(&body)
            .iter()
            .map(|u| (u.track_id, u.codec))
            .collect();
        assert_eq!(
            codecs,
            [(1, FlvCodec::Aac), (2, FlvCodec::Mp3)],
            "a fourcc with no FlvCodec is skipped"
        );
    }

    #[test]
    fn an_enhanced_mp3_tag_takes_its_layout_from_the_frame_header() {
        // MPEG-1 layer III, 128 kbit/s, 48 kHz, single channel
        const MP3_HEADER: [u8; 4] = [0xFF, 0xFB, 0x94, 0xC4];
        let body = multitrack_body(MANY_TRACKS, &[(b".mp3", 0, &MP3_HEADER)]);
        let mut d = FlvDemuxer::new();
        d.push_data(&flv_stream(&[tag(TAG_AUDIO, 20, &body)]));
        assert_eq!(d.take_units()[0].codec, FlvCodec::Mp3);
        assert_eq!(d.audio_params(), Some((1, 48_000)));
    }

    #[test]
    fn cut_short_multitrack_tag_yields_no_units() {
        let mut body = multitrack_body(
            MANY_TRACKS,
            &[(b"mp4a", 0, b"first"), (b"mp4a", 1, b"second")],
        );
        body.truncate(body.len() - 1);
        assert!(demux_audio(&body).is_empty());
    }

    #[test]
    fn multitrack_audio_round_trips_through_the_muxer() {
        let legacy_config = vec![0x12, 0x10];
        let track_config = vec![0x11, 0x90];
        let mut mux =
            FlvMuxer::new_av(None, Vec::new(), Some(FlvCodec::Aac), legacy_config.clone());
        mux.add_enhanced_audio(
            EnhancedTrack::Multitrack(1),
            FlvCodec::Aac,
            track_config.clone(),
        );
        mux.add_enhanced_audio(EnhancedTrack::Multitrack(2), FlvCodec::Mp3, Vec::new());
        let mut bytes = mux.push_audio(b"legacy", 0);
        bytes.extend(mux.push_enhanced_audio(1, b"track one", 0));
        bytes.extend(mux.push_enhanced_audio(2, b"track two", 23));

        let mut d = FlvDemuxer::new();
        d.push_data(&bytes);
        assert_eq!(
            d.audio_config(LEGACY_AUDIO_TRACK),
            Some(legacy_config.as_slice())
        );
        assert_eq!(d.audio_config(1), Some(track_config.as_slice()));
        let units: Vec<(u8, FlvCodec, Vec<u8>, u32)> = d
            .take_units()
            .into_iter()
            .map(|u| (u.track_id, u.codec, u.data, u.pts_ms))
            .collect();
        assert_eq!(
            units,
            [
                (LEGACY_AUDIO_TRACK, FlvCodec::Aac, b"legacy".to_vec(), 0),
                (1, FlvCodec::Aac, b"track one".to_vec(), 0),
                (2, FlvCodec::Mp3, b"track two".to_vec(), 23),
            ]
        );
    }
}
