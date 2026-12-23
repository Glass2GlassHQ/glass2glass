// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared fragmented-MP4 box primitives for the MP4 muxer/demuxer elements
//! (`fmp4mux`/`mp4src` and their audio counterparts). Writers build
//! size-prefixed boxes; readers walk the box tree. std-gated like its callers.

use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use g2g_core::meta::Orientation;
use g2g_core::{Chapter, G2gError, Tag, TagList, VideoCodec};

use crate::bereader::{be_u16, be_u32, be_u64};
use crate::dolbyvision::{DolbyVisionConfig, SupplementalCodec};
use crate::replaygain::{replay_gain_key, written_replay_gain};

/// Unity 3x3 transform matrix (16.16 / 2.30 fixed point) for `tkhd`/`mvhd`.
pub(crate) const MATRIX: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000];

const MATRIX_ONE: u32 = 0x0001_0000;
const MATRIX_MINUS_ONE: u32 = 0xFFFF_0000;

// the a, b, c, d entries of the tkhd matrix gst's qtmux writes and qtdemux reads for each orientation
const ORIENTATION_MATRICES: [(Orientation, [u32; 4]); 8] = [
    (Orientation::Identity, [MATRIX_ONE, 0, 0, MATRIX_ONE]),
    (
        Orientation::Rotate90Cw,
        [0, MATRIX_ONE, MATRIX_MINUS_ONE, 0],
    ),
    (
        Orientation::Rotate180,
        [MATRIX_MINUS_ONE, 0, 0, MATRIX_MINUS_ONE],
    ),
    (
        Orientation::Rotate90Ccw,
        [0, MATRIX_MINUS_ONE, MATRIX_ONE, 0],
    ),
    (
        Orientation::HorizontalMirror,
        [MATRIX_MINUS_ONE, 0, 0, MATRIX_ONE],
    ),
    (
        Orientation::Transverse,
        [0, MATRIX_MINUS_ONE, MATRIX_MINUS_ONE, 0],
    ),
    (
        Orientation::VerticalMirror,
        [MATRIX_ONE, 0, 0, MATRIX_MINUS_ONE],
    ),
    (Orientation::Transpose, [0, MATRIX_ONE, MATRIX_ONE, 0]),
];

pub(crate) fn orientation_matrix(orientation: Orientation) -> [u32; 9] {
    let [a, b, c, d] = ORIENTATION_MATRICES
        .iter()
        .find(|(known, _)| *known == orientation)
        .map(|(_, entries)| *entries)
        .expect("ORIENTATION_MATRICES lists every orientation");
    [
        a, b, MATRIX[2], c, d, MATRIX[5], MATRIX[6], MATRIX[7], MATRIX[8],
    ]
}

// `None` for a matrix that scales, shears or projects, as gst's qtdemux leaves those untagged
pub(crate) fn matrix_orientation(matrix: &[u32; 9]) -> Option<Orientation> {
    let [a, b, u, c, d, v, _, _, w] = *matrix;
    if [u, v, w] != [MATRIX[2], MATRIX[5], MATRIX[8]] {
        return None;
    }
    ORIENTATION_MATRICES
        .iter()
        .find(|(_, entries)| *entries == [a, b, c, d])
        .map(|(orientation, _)| *orientation)
}

const MDHD_LANGUAGE_LETTER_BITS: u32 = 5;
const MDHD_LANGUAGE_LETTER_OFFSET: u8 = 0x60;
// mdhd's packed language for "und", the code a track with no language carries
pub(crate) const UNDETERMINED_MDHD_LANGUAGE: u16 = 0x55C4;
// QuickTime stores a Macintosh language code below this instead of a packed ISO 639-2 code
const FIRST_PACKED_MDHD_LANGUAGE: u16 = 0x400;

// `None` for anything but three ASCII letters, as `TsMuxer::set_stream_language` takes
pub(crate) fn packed_mdhd_language(code: &str) -> Option<u16> {
    let letters: [u8; 3] = code.as_bytes().try_into().ok()?;
    letters.iter().try_fold(0u16, |packed, letter| {
        letter.is_ascii_alphabetic().then(|| {
            packed << MDHD_LANGUAGE_LETTER_BITS
                | u16::from(letter.to_ascii_lowercase() - MDHD_LANGUAGE_LETTER_OFFSET)
        })
    })
}

// `None` for "und", a Macintosh language code, or a letter outside a to z
pub(crate) fn unpacked_mdhd_language(packed: u16) -> Option<String> {
    if packed == UNDETERMINED_MDHD_LANGUAGE || packed < FIRST_PACKED_MDHD_LANGUAGE {
        return None;
    }
    let letter_mask = (1u16 << MDHD_LANGUAGE_LETTER_BITS) - 1;
    (0..3)
        .rev()
        .map(|place| {
            let letter = (packed >> (place * MDHD_LANGUAGE_LETTER_BITS)) & letter_mask;
            let letter = letter as u8 + MDHD_LANGUAGE_LETTER_OFFSET;
            letter.is_ascii_lowercase().then_some(char::from(letter))
        })
        .collect()
}

// --- writers ---------------------------------------------------------------

// ISO/IEC 14496-12 fixes an AudioSampleEntry's samplesize at 16 for every codec without a depth of its own
pub(crate) const ISO_AUDIO_SAMPLE_SIZE: u16 = 16;

/// An `AudioSampleEntry` box (`mp4a` / `Opus`): the shared sample-entry header
/// then the codec-specific config box (`esds` / `dOps`).
pub(crate) fn audio_sample_entry(
    fourcc: &[u8; 4],
    channels: u8,
    sample_size: u16,
    rate: u32,
    config: &[u8],
) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    p.extend_from_slice(&[0u8; 8]); // reserved
    p.extend_from_slice(&(channels as u16).to_be_bytes());
    p.extend_from_slice(&sample_size.to_be_bytes());
    p.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    p.extend_from_slice(&0u16.to_be_bytes()); // reserved
                                              // the 16.16 rate stops at 65535 Hz, where the FLAC mapping gives a higher rate's largest half that fits
    let integer_rate = core::iter::successors(Some(rate), |rate| {
        rate.is_multiple_of(2).then_some(rate / 2)
    })
    .find_map(|rate| u16::try_from(rate).ok())
    .unwrap_or(u16::MAX);
    p.extend_from_slice(&(u32::from(integer_rate) << 16).to_be_bytes());
    p.extend_from_slice(config);
    mp4_box(fourcc, &p)
}

/// A size-prefixed box: `[u32 size][4cc kind][payload]`.
pub(crate) fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(BOX_HEADER_LEN + payload.len());
    put_box_header(&mut b, kind, payload.len());
    b.extend_from_slice(payload);
    b
}

/// A compact box header: 32-bit size, then the type.
pub(crate) const BOX_HEADER_LEN: usize = 8;
// full boxes open their payload with a version byte and 24 bits of flags
pub(crate) const FULL_BOX_HEADER_LEN: usize = 4;

// a 32-bit size of 1 means a 64-bit size follows the type
pub(crate) const LARGE_SIZE_MARKER: u32 = 1;
pub(crate) const LARGE_BOX_HEADER_LEN: usize = 16;

/// Append the header of a box whose payload is `payload_len` bytes.
pub(crate) fn put_box_header(out: &mut Vec<u8>, kind: &[u8; 4], payload_len: usize) {
    out.extend_from_slice(&((payload_len + BOX_HEADER_LEN) as u32).to_be_bytes());
    out.extend_from_slice(kind);
}

/// A full box: a version byte plus 24-bit flags, then the payload.
pub(crate) fn full_box(kind: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(4 + payload.len());
    p.push(version);
    p.extend_from_slice(&flags.to_be_bytes()[1..]);
    p.extend_from_slice(payload);
    mp4_box(kind, &p)
}

/// A brand box (`ftyp` / `styp`): major brand, minor version, compatible brands.
pub(crate) fn brand_box(
    kind: &[u8; 4],
    major: &[u8; 4],
    minor: u32,
    compatible: &[&[u8; 4]],
) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(major);
    p.extend_from_slice(&minor.to_be_bytes());
    for b in compatible {
        p.extend_from_slice(*b);
    }
    mp4_box(kind, &p)
}

/// The `ftyp` box: iso5/isom, then the brands the file's tracks add.
pub(crate) fn ftyp(track_brands: &[&[u8; 4]]) -> Vec<u8> {
    let mut compatible: Vec<&[u8; 4]> = Vec::from([b"iso5", b"isom"]);
    compatible.extend(track_brands);
    brand_box(b"ftyp", b"iso5", 512, &compatible)
}

// 3GPP TS 26.244 release 6, with the brands gst and ffmpeg pair it with
pub(crate) fn ftyp_3gpp(fragmented: bool) -> Vec<u8> {
    const RELEASE_6_VERSION_1: u32 = 0x100;
    let mut compatible: Vec<&[u8; 4]> = Vec::from([b"3gp6", b"isom", b"iso2"]);
    // iso5 covers the moof-relative data offsets of a fragment
    compatible.extend(fragmented.then_some(b"iso5"));
    brand_box(b"ftyp", b"3gp6", RELEASE_6_VERSION_1, &compatible)
}

/// The `ftyp` of a CMAF track file. `cmfc` is CMAF's structural brand: one
/// media track, `mvex`/`trex`, a `tfdt` in every `traf`, `default-base-is-moof`,
/// and every fragment starting at a stream access point. The stricter `cmf2` is
/// deliberately not claimed: its "sample defaults repeated in each track
/// fragment" rule is not something this writer's per-sample `trun` demonstrably
/// satisfies, and ffmpeg / shaka-packager declare only `cmfc` too. `iso6` covers
/// the `tfdt` a plain ISO-BMFF reader needs to know about.
pub(crate) fn ftyp_cmaf(track_brands: &[&[u8; 4]]) -> Vec<u8> {
    let mut compatible: Vec<&[u8; 4]> = Vec::from([b"cmfc", b"iso6", b"isom", b"mp41"]);
    compatible.extend(track_brands);
    brand_box(b"ftyp", b"cmfc", 0, &compatible)
}

/// The `styp` that opens each CMAF segment, so one fragment of a track
/// file is separately addressable by an HLS `#EXT-X-BYTERANGE` or a DASH
/// `SegmentBase` range. Each unit this muxer emits is one CMAF fragment which is
/// also one CMAF segment, hence both `cmfs` and `cmff`; `msdh` marks it a generic
/// DASH media segment. `chunked` adds the CMAF chunk brand `cmfl`: the
/// segment is then delivered as a sequence of `moof`+`mdat` chunks, each a
/// separately addressable prefix of it.
pub(crate) fn styp_cmaf(chunked: bool) -> Vec<u8> {
    let compatible: &[&[u8; 4]] = if chunked {
        &[b"cmfs", b"cmff", b"cmfl", b"msdh"]
    } else {
        &[b"cmfs", b"cmff", b"msdh"]
    };
    brand_box(b"styp", b"cmfs", 0, compatible)
}

/// The `prft` (ProducerReferenceTimeBox, ISO/IEC 14496-12 8.16.5) written ahead
/// of a fragment's `moof`: it maps `media_time`, the decode time of the
/// fragment's first sample in the track's timescale, to the producer's wall clock
/// as a 64-bit NTP timestamp, which is how a low-latency player measures its own
/// end-to-end latency. Version 1 (64-bit `media_time`), matching what ffmpeg's
/// `-write_prft wallclock` writes. Flags stay `0`, which DASH-IF maps to
/// `ProducerReferenceTime@type = encoder`: the time is read where the samples are
/// muxed, not carried from a capture device.
pub(crate) fn prft(reference_track_id: u32, ntp: u64, media_time: u64) -> Vec<u8> {
    let mut p = Vec::with_capacity(20);
    p.extend_from_slice(&reference_track_id.to_be_bytes());
    p.extend_from_slice(&ntp.to_be_bytes());
    p.extend_from_slice(&media_time.to_be_bytes());
    full_box(b"prft", 1, 0, &p)
}

#[cfg(feature = "dash")]
pub(crate) const UNKNOWN_EVENT_DURATION: u32 = u32::MAX;

#[cfg(feature = "dash")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct EventMessage<'a> {
    pub(crate) scheme_id_uri: &'a str,
    pub(crate) id: u32,
    pub(crate) timescale: u32,
    pub(crate) start: EventStart,
    pub(crate) duration: Option<u32>,
    pub(crate) message: &'a [u8],
}

// ISO/IEC 23009-1 5.10.3.3, with an empty value
#[cfg(feature = "dash")]
pub(crate) fn emsg(event: EventMessage<'_>) -> Vec<u8> {
    let mut times = event.timescale.to_be_bytes().to_vec();
    let version = match event.start {
        EventStart::AfterSegmentStart(delta) => {
            times.extend_from_slice(&delta.to_be_bytes());
            0
        }
        EventStart::MediaTime(time) => {
            times.extend_from_slice(&time.to_be_bytes());
            1
        }
    };
    times.extend_from_slice(
        &event
            .duration
            .unwrap_or(UNKNOWN_EVENT_DURATION)
            .to_be_bytes(),
    );
    times.extend_from_slice(&event.id.to_be_bytes());
    // the end of scheme_id_uri, then an empty value
    let strings = [event.scheme_id_uri.as_bytes(), &[0, 0]].concat();
    let mut p = match version {
        0 => [strings, times],
        _ => [times, strings],
    }
    .concat();
    p.extend_from_slice(event.message);
    full_box(b"emsg", version, 0, &p)
}

// --- readers ---------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EventStart {
    // version 0, counted from the earliest presentation time of the segment
    AfterSegmentStart(u32),
    // version 1, on the track's timeline
    MediaTime(u64),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedEventMessage<'a> {
    pub(crate) scheme_id_uri: &'a [u8],
    pub(crate) value: &'a [u8],
    pub(crate) timescale: u32,
    pub(crate) start: EventStart,
    pub(crate) duration: u32,
    pub(crate) id: u32,
    pub(crate) message: &'a [u8],
}

// ISO/IEC 23009-1 5.10.3.3: version 0 opens on the two strings, version 1 ends its fixed fields with them
pub(crate) fn parse_emsg(payload: &[u8]) -> Result<ParsedEventMessage<'_>, G2gError> {
    fn c_string(payload: &[u8], at: usize) -> Result<(&[u8], usize), G2gError> {
        let rest = payload.get(at..).ok_or(G2gError::CapsMismatch)?;
        let len = rest
            .iter()
            .position(|&byte| byte == 0)
            .ok_or(G2gError::CapsMismatch)?;
        Ok((&rest[..len], at + len + 1))
    }
    const VERSION_1_STRINGS_AT: usize = 24;
    let version = *payload.first().ok_or(G2gError::CapsMismatch)?;
    let strings_at = match version {
        0 => FULL_BOX_HEADER_LEN,
        _ => VERSION_1_STRINGS_AT,
    };
    let (scheme_id_uri, at) = c_string(payload, strings_at)?;
    let (value, strings_end) = c_string(payload, at)?;
    let (timescale_at, start, duration_at, message_at) = match version {
        0 => (
            strings_end,
            EventStart::AfterSegmentStart(be32(payload, strings_end + 4)?),
            strings_end + 8,
            strings_end + 16,
        ),
        _ => (
            FULL_BOX_HEADER_LEN,
            EventStart::MediaTime(be64(payload, 8)?),
            16,
            strings_end,
        ),
    };
    Ok(ParsedEventMessage {
        scheme_id_uri,
        value,
        timescale: be32(payload, timescale_at)?,
        start,
        duration: be32(payload, duration_at)?,
        id: be32(payload, duration_at + 4)?,
        message: payload.get(message_at..).ok_or(G2gError::CapsMismatch)?,
    })
}

/// Total length of the box at the start of `buf`. `Ok(None)` means the 8-byte
/// header (or the 64-bit large-size header) isn't fully buffered yet. Once the
/// size field is in hand, a value below 8 (including the size-0 "to end of
/// stream" form) is malformed and fails loud rather than stalling a streaming
/// reader with an unconsumable box.
pub(crate) fn next_box_len(buf: &[u8]) -> Result<Option<usize>, G2gError> {
    if buf.len() < 8 {
        return Ok(None);
    }
    let size = be_u32(buf, 0).expect("8 header bytes are buffered");
    let total = if size == LARGE_SIZE_MARKER {
        let Some(large_size) = be_u64(buf, 8) else {
            return Ok(None);
        };
        large_size as usize
    } else {
        size as usize
    };
    if total < 8 {
        return Err(G2gError::CapsMismatch);
    }
    Ok(Some(total))
}

pub(crate) fn be32(data: &[u8], at: usize) -> Result<u32, G2gError> {
    be_u32(data, at).ok_or(G2gError::CapsMismatch)
}

pub(crate) fn be64(data: &[u8], at: usize) -> Result<u64, G2gError> {
    be_u64(data, at).ok_or(G2gError::CapsMismatch)
}

/// Iterate the child boxes of `data`, yielding `(fourcc, payload)`.
pub(crate) fn boxes(data: &[u8]) -> impl Iterator<Item = (&[u8; 4], &[u8])> {
    boxes_at(data).map(|(kind, payload, _)| (kind, payload))
}

/// [`boxes`] plus each box's start offset in `data`, for the box whose contents
/// are addressed by offsets relative to its own header (`saio` inside a `moof`).
pub(crate) fn boxes_at(data: &[u8]) -> impl Iterator<Item = (&[u8; 4], &[u8], usize)> {
    box_spans(data).map(|span| (span.kind, span.payload, span.start))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxSpan<'a> {
    pub(crate) kind: &'a [u8; 4],
    pub(crate) payload: &'a [u8],
    pub(crate) start: usize,
    pub(crate) end: usize,
}

pub(crate) fn box_spans(data: &[u8]) -> impl Iterator<Item = BoxSpan<'_>> {
    let mut i = 0usize;
    core::iter::from_fn(move || {
        let (kind, payload, end) = box_at(data, i)?;
        let start = i;
        i = end;
        Some(BoxSpan {
            kind,
            payload,
            start,
            end,
        })
    })
}

fn box_at(data: &[u8], i: usize) -> Option<(&[u8; 4], &[u8], usize)> {
    const SIZE_TO_END: u32 = 0;
    let (size, header_len) = match be_u32(data, i)? {
        // ISO/IEC 14496-12 4.2: the last box can run to the end of the file
        SIZE_TO_END => (data.len().checked_sub(i)?, BOX_HEADER_LEN),
        LARGE_SIZE_MARKER => (
            usize::try_from(be_u64(data, i + BOX_HEADER_LEN)?).ok()?,
            LARGE_BOX_HEADER_LEN,
        ),
        size => (size as usize, BOX_HEADER_LEN),
    };
    if size < header_len || i.checked_add(size)? > data.len() {
        return None;
    }
    let kind: &[u8; 4] = data[i + 4..i + 8].try_into().expect("4 bytes");
    Some((kind, &data[i + header_len..i + size], i + size))
}

// the stsd entry list of a trak, past the stsd's version, flags and entry count
pub(crate) fn sample_entries(trak: &[u8]) -> Option<&[u8]> {
    find_path(trak, &[b"mdia", b"minf", b"stbl", b"stsd"])?.get(8..)
}

pub(crate) fn find_entry_child<'a>(children: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    let mut i = 0usize;
    loop {
        // blackmagic ATEM recorders write a zero-sized `bmdc` box ahead of `avcC`, gst steps over its header
        if be_u32(children, i)? == 0 {
            i += BOX_HEADER_LEN;
            continue;
        }
        let (child_kind, payload, end) = box_at(children, i)?;
        if child_kind == kind {
            return Some(payload);
        }
        i = end;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SampleEntryInfo {
    Video {
        codecs: String,
        width: u16,
        height: u16,
        supplemental_codec: Option<SupplementalCodec>,
    },
    Audio {
        codecs: String,
        sample_rate: u32,
        channels: u16,
    },
    Text {
        codecs: String,
    },
}

impl SampleEntryInfo {
    pub(crate) fn codecs(&self) -> &str {
        match self {
            SampleEntryInfo::Video { codecs, .. }
            | SampleEntryInfo::Audio { codecs, .. }
            | SampleEntryInfo::Text { codecs } => codecs,
        }
    }
}

// ISO/IEC 14496-12 VisualSampleEntry and AudioSampleEntry fixed parts, ahead of the child boxes
pub(crate) const VISUAL_SAMPLE_ENTRY_LEN: usize = 78;
pub(crate) const AUDIO_SAMPLE_ENTRY_LEN: usize = 28;

// ISO/IEC 23001-7 8.2: encv and enca carry a sinf whose frma keeps the original format
pub(crate) fn protected_entry_sinf(entries: &[u8]) -> Option<&[u8]> {
    let (fourcc, entry) = boxes(entries).next()?;
    let children_at = match fourcc {
        b"encv" => VISUAL_SAMPLE_ENTRY_LEN,
        b"enca" => AUDIO_SAMPLE_ENTRY_LEN,
        _ => return None,
    };
    find_entry_child(entry.get(children_at..)?, b"sinf")
}

// the RFC 6381 codecs string and geometry of the first entry in an stsd's entry list

pub(crate) fn sample_entry_info(entries: &[u8]) -> Result<SampleEntryInfo, G2gError> {
    let (stored_fourcc, entry) = boxes(entries).next().ok_or(G2gError::CapsMismatch)?;
    let fourcc: &[u8; 4] = match protected_entry_sinf(entries) {
        Some(sinf) => find_box(sinf, b"frma")
            .and_then(|frma| frma.try_into().ok())
            .ok_or(G2gError::CapsMismatch)?,
        None => stored_fourcc,
    };
    let video_child = |kind: &[u8; 4]| {
        entry
            .get(VISUAL_SAMPLE_ENTRY_LEN..)
            .and_then(|children| find_entry_child(children, kind))
            .ok_or(G2gError::CapsMismatch)
    };
    let audio_child = |kind: &[u8; 4]| {
        entry
            .get(AUDIO_SAMPLE_ENTRY_LEN..)
            .and_then(|children| find_entry_child(children, kind))
            .ok_or(G2gError::CapsMismatch)
    };
    let name = core::str::from_utf8(fourcc).map_err(|_| G2gError::CapsMismatch)?;
    let dolby_vision = entry
        .get(VISUAL_SAMPLE_ENTRY_LEN..)
        .and_then(DolbyVisionConfig::from_sample_entry_children);
    let video = |codecs: String| -> Result<SampleEntryInfo, G2gError> {
        Ok(SampleEntryInfo::Video {
            codecs,
            width: be_u16(entry, 24).ok_or(G2gError::CapsMismatch)?,
            height: be_u16(entry, 26).ok_or(G2gError::CapsMismatch)?,
            supplemental_codec: dolby_vision
                .and_then(|dolby_vision| dolby_vision.supplemental_codec(fourcc)),
        })
    };
    let audio = |codecs: String| -> Result<SampleEntryInfo, G2gError> {
        Ok(SampleEntryInfo::Audio {
            codecs,
            sample_rate: be_u32(entry, 24).ok_or(G2gError::CapsMismatch)? >> 16,
            channels: be_u16(entry, 16).ok_or(G2gError::CapsMismatch)?,
        })
    };
    match fourcc {
        b"avc1" | b"avc3" => {
            // avcC: configurationVersion, then profile, compatibility and level
            let avcc = video_child(b"avcC")?;
            let profile = avcc.get(1..4).ok_or(G2gError::CapsMismatch)?;
            video(alloc::format!(
                "{name}.{:02X}{:02X}{:02X}",
                profile[0],
                profile[1],
                profile[2]
            ))
        }
        b"hvc1" | b"hev1" | b"hvc2" => {
            let hvcc = video_child(b"hvcC")?;
            if hvcc.len() < 13 {
                return Err(G2gError::CapsMismatch);
            }
            let ptl = crate::h265parse::GeneralProfileTierLevel {
                profile_space: hvcc[1] >> 6,
                tier_flag: (hvcc[1] >> 5) & 1,
                profile_idc: hvcc[1] & 0x1F,
                compatibility_flags: be32(hvcc, 2)?,
                constraint_bytes: hvcc[6..12].try_into().expect("6 bytes"),
                level_idc: hvcc[12],
            };
            video(crate::h265parse::hevc_codec_string(name, &ptl).ok_or(G2gError::CapsMismatch)?)
        }
        b"dvh1" | b"dvhe" | b"dav1" | b"dva1" | b"dvav" => {
            let dolby_vision = dolby_vision.ok_or(G2gError::CapsMismatch)?;
            video(dolby_vision.codec_string(fourcc))
        }
        b"av01" => {
            // av1C: marker and version, then seq_profile and seq_level_idx_0,
            // then seq_tier_0, high_bitdepth and twelve_bit
            let av1c = video_child(b"av1C")?;
            let (profile_level, flags) = (
                *av1c.get(1).ok_or(G2gError::CapsMismatch)?,
                *av1c.get(2).ok_or(G2gError::CapsMismatch)?,
            );
            let tier = if flags & 0x80 != 0 { 'H' } else { 'M' };
            let bit_depth = match (flags & 0x40 != 0, flags & 0x20 != 0) {
                (true, true) => 12,
                (true, false) => 10,
                _ => 8,
            };
            video(alloc::format!(
                "av01.{}.{:02}{tier}.{bit_depth:02}",
                profile_level >> 5,
                profile_level & 0x1F
            ))
        }
        b"vp09" => {
            // vpcC v1: version and flags, then profile, level, and bitDepth in the high nibble
            let vpcc = video_child(b"vpcC")?;
            let fields = vpcc.get(4..7).ok_or(G2gError::CapsMismatch)?;
            video(alloc::format!(
                "vp09.{:02}.{:02}.{:02}",
                fields[0],
                fields[1],
                fields[2] >> 4
            ))
        }
        b"mp4a" => {
            let (object_type, decoder_specific_info) =
                parse_esds_decoder_config(audio_child(b"esds")?)?;
            // MPEG-4 audio: the AudioSpecificConfig's audioObjectType, 31 escaping to six more bits
            const MPEG4_AUDIO: u8 = 0x40;
            if object_type != MPEG4_AUDIO {
                return audio(alloc::format!("mp4a.{object_type:02X}"));
            }
            let first = *decoder_specific_info
                .first()
                .ok_or(G2gError::CapsMismatch)?;
            let audio_object_type = match first >> 3 {
                31 => {
                    let second = *decoder_specific_info.get(1).ok_or(G2gError::CapsMismatch)?;
                    32 + (((first & 0x07) << 3) | (second >> 5))
                }
                aot => aot,
            };
            audio(alloc::format!("mp4a.40.{audio_object_type}"))
        }
        b"Opus" => audio(String::from("opus")),
        b"ac-3" => audio(String::from("ac-3")),
        b"fLaC" => audio(String::from("fLaC")),
        b"ec-3" => audio(String::from("ec-3")),
        b"ac-4" => audio(
            crate::ac4::Ac4TrackConfig::from_specific_box(audio_child(b"dac4")?)
                .ok_or(G2gError::CapsMismatch)?
                .codec,
        ),
        b"wvtt" => Ok(SampleEntryInfo::Text {
            codecs: String::from("wvtt"),
        }),
        b"stpp" => Ok(SampleEntryInfo::Text {
            codecs: stpp_codecs(entry),
        }),
        _ => Err(G2gError::CapsMismatch),
    }
}

// ISO/IEC 14496-15 10.4: hvt1 has no hvcC, so its codecs string takes the tile base's profile, tier and level
#[cfg(feature = "dash")]
pub(crate) fn tile_sample_entry_info(
    entries: &[u8],
    tile_base: &SampleEntryInfo,
) -> Result<SampleEntryInfo, G2gError> {
    let (fourcc, entry) = boxes(entries).next().ok_or(G2gError::CapsMismatch)?;
    let SampleEntryInfo::Video { codecs, .. } = tile_base else {
        return Err(G2gError::CapsMismatch);
    };
    let (_, profile_tier_level) = codecs.split_once('.').ok_or(G2gError::CapsMismatch)?;
    if fourcc != b"hvt1" {
        return Err(G2gError::CapsMismatch);
    }
    Ok(SampleEntryInfo::Video {
        codecs: alloc::format!("hvt1.{profile_tier_level}"),
        width: be_u16(entry, 24).ok_or(G2gError::CapsMismatch)?,
        height: be_u16(entry, 26).ok_or(G2gError::CapsMismatch)?,
        supplemental_codec: None,
    })
}

// ISO/IEC 14496-15 10.4.2: the region of a tile track's first TileRegionGroupEntry, None when it states no region
#[cfg(feature = "dash")]
pub(crate) fn tile_region(trak: &[u8]) -> Option<crate::h265parse::H265TileRegion> {
    const TILE_REGION_FLAG: u8 = 0x80;
    let stbl = find_path(trak, &[b"mdia", b"minf", b"stbl"])?;
    let (_, sgpd) = boxes(stbl)
        .find(|(kind, payload)| *kind == b"sgpd" && payload.get(4..8) == Some(&b"trif"[..]))?;
    let version = *sgpd.first()?;
    // version and flags, then grouping_type
    let mut at = 8usize;
    let mut default_length = 0;
    if version >= 1 {
        default_length = be_u32(sgpd, at)?;
        at += 4;
    }
    if version >= 2 {
        // default_group_description_index
        at += 4;
    }
    if be_u32(sgpd, at)? == 0 {
        return None;
    }
    at += 4;
    if version == 1 && default_length == 0 {
        // description_length
        at += 4;
    }
    // groupID, then the flags byte, then the region
    let flags = *sgpd.get(at + 2)?;
    if flags & TILE_REGION_FLAG == 0 {
        return None;
    }
    let field = |index: usize| be_u16(sgpd, at + 3 + 2 * index).map(u32::from);
    Some(crate::h265parse::H265TileRegion {
        x: field(0)?,
        y: field(1)?,
        width: field(2)?,
        height: field(3)?,
    })
}

// ISO/IEC 14496-30: stpp.ttml, then the profile the MIMEBox content_type names in its codecs parameter
fn stpp_codecs(entry: &[u8]) -> String {
    const SAMPLE_ENTRY_HEADER_LEN: usize = 8;
    const XML_SUBTITLE_STRINGS: usize = 3;
    let children = entry.get(SAMPLE_ENTRY_HEADER_LEN..).and_then(|strings| {
        let (last, _) = strings
            .iter()
            .enumerate()
            .filter(|(_, byte)| **byte == 0)
            .nth(XML_SUBTITLE_STRINGS - 1)?;
        strings.get(last + 1..)
    });
    let profile = children
        .and_then(|children| find_entry_child(children, b"mime"))
        .and_then(|mime| mime.get(FULL_BOX_HEADER_LEN..))
        .and_then(|content_type| content_type.split(|&byte| byte == 0).next())
        .and_then(|content_type| core::str::from_utf8(content_type).ok())
        .and_then(|content_type| {
            content_type
                .split(';')
                .find_map(|parameter| parameter.trim().strip_prefix("codecs="))
        })
        .map(|codecs| codecs.trim_matches('"'))
        .filter(|codecs| !codecs.is_empty());
    match profile {
        Some(profile) => alloc::format!("stpp.ttml.{profile}"),
        None => String::from("stpp.ttml"),
    }
}

pub(crate) fn find_box<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data).find(|(k, _)| *k == kind).map(|(_, p)| p)
}

/// Descend a path of nested boxes.
pub(crate) fn find_path<'a>(mut data: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    for kind in path {
        data = find_box(data, kind)?;
    }
    Some(data)
}

/// Extract the AudioSpecificConfig from an `esds` payload by descending the
/// descriptor tree: ES (0x03) -> DecoderConfig (0x04) -> DecoderSpecific (0x05).
/// Shared by the audio MP4 source and the multi-track fMP4 parser.
pub(crate) fn parse_esds(esds: &[u8]) -> Result<Vec<u8>, G2gError> {
    // skip the full-box version/flags (4 bytes).
    let es = find_descriptor(esds.get(4..).ok_or(G2gError::CapsMismatch)?, 0x03)
        .ok_or(G2gError::CapsMismatch)?;
    // ES_Descriptor payload: ES_ID (2) + flags (1), then sub-descriptors.
    let dcd = find_descriptor(es.get(3..).ok_or(G2gError::CapsMismatch)?, 0x04)
        .ok_or(G2gError::CapsMismatch)?;
    // DecoderConfigDescriptor: 13 fixed bytes, then DecoderSpecificInfo.
    let asc = find_descriptor(dcd.get(13..).ok_or(G2gError::CapsMismatch)?, 0x05)
        .ok_or(G2gError::CapsMismatch)?;
    if asc.is_empty() {
        return Err(G2gError::CapsMismatch);
    }
    Ok(asc.to_vec())
}

/// Extract the objectTypeIndication and DecoderSpecificInfo from a video `esds`
/// (the `mp4v` sample entry's config), descending ES (0x03) -> DecoderConfig
/// (0x04). The objectTypeIndication is the first of the DecoderConfig's 13 fixed
/// bytes (`0x20` = Visual ISO/IEC 14496-2, i.e. MPEG-4 Part 2); the caller uses
/// it to confirm the codec before tagging. The DecoderSpecificInfo (0x05) is the
/// VOL header the software decoder wants as in-band config; some muxers omit it
/// and carry the config in-band, so its absence is tolerated (empty vec).
pub(crate) fn parse_esds_decoder_config(esds: &[u8]) -> Result<(u8, Vec<u8>), G2gError> {
    // skip the full-box version/flags (4 bytes).
    let es = find_descriptor(esds.get(4..).ok_or(G2gError::CapsMismatch)?, 0x03)
        .ok_or(G2gError::CapsMismatch)?;
    // ES_Descriptor payload: ES_ID (2) + flags (1), then sub-descriptors.
    let dcd = find_descriptor(es.get(3..).ok_or(G2gError::CapsMismatch)?, 0x04)
        .ok_or(G2gError::CapsMismatch)?;
    let oti = *dcd.first().ok_or(G2gError::CapsMismatch)?;
    // DecoderConfigDescriptor: 13 fixed bytes, then the optional DecoderSpecificInfo.
    let dsi = dcd
        .get(13..)
        .and_then(|rest| find_descriptor(rest, 0x05))
        .map(<[u8]>::to_vec)
        .unwrap_or_default();
    Ok((oti, dsi))
}

/// Find the first descriptor with `tag` among the descriptors laid out at the
/// start of `data`, returning its payload. Handles the expandable size encoding
/// (7 bits per byte, high bit a continuation flag).
pub(crate) fn find_descriptor(data: &[u8], tag: u8) -> Option<&[u8]> {
    let mut i = 0usize;
    while i < data.len() {
        let t = data[i];
        i += 1;
        let mut size = 0usize;
        loop {
            let b = *data.get(i)?;
            i += 1;
            size = (size << 7) | (b & 0x7F) as usize;
            if b & 0x80 == 0 {
                break;
            }
        }
        let end = i.checked_add(size)?;
        let payload = data.get(i..end)?;
        if t == tag {
            return Some(payload);
        }
        i = end;
    }
    None
}

/// iTunes-style metadata from a container's `udta/meta/ilst`, mapped to a
/// [`TagList`] (empty when it has none). The container is a `moov` for the
/// file's own tags or a `trak` for one track's. `meta` is a FullBox (a
/// 4-byte version/flags before its children), so its body is tried both with and
/// without that prefix for writers that omit it. Each `ilst` child is an item
/// box named by a 4cc (`©nam`, `©ART`, ...) holding a `data` box: UTF-8 text
/// items become tags with the 4cc mapped to a common key or kept verbatim in
/// [`Tag::Other`], the integer atoms become [`Tag::Number`]s, and a `----` item
/// becomes a [`Tag::Freeform`] under its `mean` namespace.
pub(crate) fn parse_ilst_tags(container: &[u8]) -> TagList {
    let mut list = TagList::new();
    let Some(ilst) = find_ilst(container) else {
        return list;
    };
    for (kind, item) in boxes(ilst) {
        if kind == b"----" {
            if let Some(tag) = freeform_tag(item) {
                list.push(tag);
            }
        } else if kind == b"covr" {
            for picture in cover_art(item) {
                list.push(picture);
            }
        } else if let Some(numbers) = ilst_numbers(kind, item) {
            for tag in numbers {
                list.push(tag);
            }
        } else if let Some(value) = ilst_text(item) {
            list.push(itunes_tag(kind, &value));
        }
    }
    list
}

fn find_ilst(container: &[u8]) -> Option<&[u8]> {
    let meta = find_box(find_box(container, b"udta")?, b"meta")?;
    let after_fullbox = meta.get(4..).unwrap_or(meta);
    find_box(after_fullbox, b"ilst").or_else(|| find_box(meta, b"ilst"))
}

const ITUNES_NAMESPACE: &str = "com.apple.iTunes";
const ITUNES_GAPLESS_KEY: &str = "iTunSMPB";

// The encoder priming and the presented length, in media timescale ticks, from
// the `iTunSMPB` item of a `moov`: hex fields of which the second is the
// priming, the third the padding and the fourth the length. `None` when there
// is none, it is malformed or it presents nothing.
pub(crate) fn itunes_gapless(moov: &[u8]) -> Option<Range<u64>> {
    let item = boxes(find_ilst(moov)?)
        .filter(|(kind, _)| *kind == b"----")
        .map(|(_, item)| item)
        .find(|item| freeform_name(item) == Some((ITUNES_NAMESPACE, ITUNES_GAPLESS_KEY)))?;
    // iTunes marks the value as text, other writers as implicit, and ffmpeg reads either
    let (_data_type, value) = ilst_data(item)?;
    let value = core::str::from_utf8(value).ok()?;
    let mut fields = value.split_whitespace().skip(1);
    let mut next = || u64::from_str_radix(fields.next()?, 16).ok();
    let priming = next()?;
    let _padding = next()?;
    let length = next()?;
    (length > 0).then_some(priming..priming.checked_add(length)?)
}

// the well-known `data` types of a cover-art item that name a still-image codec
const COVER_ART_CODECS: [(u32, VideoCodec); 2] = [(13, VideoCodec::Mjpeg), (14, VideoCodec::Png)];

// a `covr` item holds one `data` box per picture
fn cover_art(item: &[u8]) -> impl Iterator<Item = Tag> + '_ {
    boxes(item)
        .filter(|(kind, _)| *kind == b"data")
        .filter_map(|(_, data)| {
            let data_type = be32(data, 0).ok()?;
            let (_, codec) = COVER_ART_CODECS
                .iter()
                .find(|(known, _)| *known == data_type)?;
            Some(Tag::Image {
                codec: *codec,
                data: data.get(8..)?.to_vec(),
            })
        })
}

/// An item's `data` box as `(well-known type, value bytes)`. The body is
/// `[u32 type][u32 locale][value]`.
fn ilst_data(item: &[u8]) -> Option<(u32, &[u8])> {
    let data = find_box(item, b"data")?;
    Some((be32(data, 0).ok()?, data.get(8..)?))
}

/// The UTF-8 text out of an item's `data` box (well-known type 1). `None` for a
/// non-text or malformed item.
fn ilst_text(item: &[u8]) -> Option<String> {
    let (kind, value) = ilst_data(item)?;
    if kind != 1 {
        return None;
    }
    core::str::from_utf8(value).ok().map(String::from)
}

/// The integer iTunes atoms, as [`Tag::Number`]s. `trkn` / `disk` carry an
/// index and a total in one implicit-type (0) payload
/// `[u16 reserved][u16 index][u16 total][u16 reserved]`, so they yield up to two
/// tags (a zero total means "unknown", and is dropped). `tmpo` / `cpil` carry
/// one big-endian integer (well-known type 21). `None` for any other atom, so
/// the caller falls through to the text path.
fn ilst_numbers(kind: &[u8; 4], item: &[u8]) -> Option<Vec<Tag>> {
    let (_data_type, value) = ilst_data(item)?;
    let number = |key: &str, v: u64| Tag::Number {
        key: String::from(key),
        value: v,
    };
    if let Some((_, index_key, count_key)) =
        INT_PAIR_ATOMS.iter().find(|(atom, _, _)| kind == *atom)
    {
        let be16 = |at: usize| be_u16(value, at).map(u64::from);
        let mut out = Vec::new();
        out.push(number(index_key, be16(2)?));
        match be16(4) {
            Some(total) if total != 0 => out.push(number(count_key, total)),
            _ => {}
        }
        return Some(out);
    }
    let (_, key, _) = INT_ATOMS.iter().find(|(atom, _, _)| kind == *atom)?;
    Some(alloc::vec![number(key, be_int(value)?)])
}

/// A big-endian integer of 1 to 8 bytes (what a well-known-type-21 `data` box
/// holds). `None` for an empty or over-wide payload.
fn be_int(value: &[u8]) -> Option<u64> {
    if value.is_empty() || value.len() > 8 {
        return None;
    }
    Some(value.iter().fold(0u64, |acc, b| (acc << 8) | u64::from(*b)))
}

/// A freeform (`----`) item as a [`Tag::Freeform`]: a `mean` full box (the
/// reverse-DNS namespace, e.g. `com.apple.iTunes`), a `name` full box (the key)
/// and a UTF-8 `data` box. A ReplayGain item becomes a [`Tag::Other`] under the
/// key other containers use. `None` when any part is missing or not UTF-8.
fn freeform_tag(item: &[u8]) -> Option<Tag> {
    let (namespace, key) = freeform_name(item)?;
    let tag = Tag::Freeform {
        namespace: String::from(namespace),
        key: String::from(key),
        value: ilst_text(item)?,
    };
    Some(match replay_gain_key(&tag) {
        Some(key) => Tag::from_key_value(key, &tag.value_string()),
        None => tag,
    })
}

// a freeform item's namespace and key
fn freeform_name(item: &[u8]) -> Option<(&str, &str)> {
    fn text(full_box: &[u8]) -> Option<&str> {
        core::str::from_utf8(full_box.get(4..)?).ok()
    }
    Some((
        text(find_box(item, b"mean")?)?,
        text(find_box(item, b"name")?)?,
    ))
}

/// The index/total integer atoms and the tag keys the two halves carry.
const INT_PAIR_ATOMS: &[(&[u8; 4], &str, &str)] = &[
    (b"trkn", Tag::TRACK_NUMBER, Tag::TRACK_COUNT),
    (b"disk", Tag::DISC_NUMBER, Tag::DISC_COUNT),
];

/// The single-value integer atoms: their tag key and the payload width iTunes
/// writes (`tmpo` a u16, `cpil` a u8 flag).
const INT_ATOMS: &[(&[u8; 4], &str, usize)] = &[
    (b"tmpo", Tag::BEATS_PER_MINUTE, 2),
    (b"cpil", Tag::COMPILATION, 1),
];

/// Map an iTunes metadata 4cc to a tag. The `©`-prefixed (0xA9) atoms are the
/// common text keys; an unrecognized 4cc keeps its readable name in
/// [`Tag::Other`].
fn itunes_tag(kind: &[u8; 4], value: &str) -> Tag {
    let name = match kind {
        b"\xA9nam" => "title",
        b"\xA9ART" => "artist",
        b"\xA9alb" => "album",
        b"\xA9too" => "encoder",
        b"\xA9cmt" => "comment",
        _ => {
            // strip the non-ASCII © so a stray atom keeps a printable key.
            let key: String = kind
                .iter()
                .filter(|&&b| b.is_ascii())
                .map(|&b| b as char)
                .collect();
            return Tag::Other {
                key,
                value: value.into(),
            };
        }
    };
    Tag::from_key_value(name, value)
}

/// Build a `udta/meta/ilst` box carrying `tags` (the inverse of
/// [`parse_ilst_tags`]), or `None` when none of them map to an iTunes atom. The
/// `meta` box names the `mdir` handler; a typed tag writes its `©`-prefixed text
/// atom, a [`Tag::Number`] its integer atom, and a [`Tag::Freeform`] a `----`
/// item. JPEG and PNG images share one `covr` item. `Tag::Language` (an MP4
/// track field) and `Tag::Other` (no namespace to write a `----` under) are
/// skipped, except a ReplayGain tag, which is a `----` item.
/// `chapters` are written alongside as a Nero `chpl` list; pass `&[]`
/// for a per-track `udta`, which has no chapter slot.
pub(crate) fn udta_with_tags(tags: &TagList, chapters: &[Chapter]) -> Option<Vec<u8>> {
    let ilst = ilst_items(tags);
    let chpl = chpl_box(chapters);
    if ilst.is_empty() && chpl.is_none() {
        return None;
    }
    let mut body = Vec::new();
    if !ilst.is_empty() {
        let meta_body = [meta_hdlr(), mp4_box(b"ilst", &ilst)].concat();
        body.extend_from_slice(&full_box(b"meta", 0, 0, &meta_body));
    }
    if let Some(chpl) = chpl {
        body.extend_from_slice(&chpl);
    }
    Some(mp4_box(b"udta", &body))
}

/// A `chpl` entry counts 100 ns ticks.
const CHPL_TICK_NS: u64 = 100;

/// The `chpl` chapter count and each title's byte length are single bytes, so
/// this is the ceiling on both.
const CHPL_ONE_BYTE_MAX: usize = u8::MAX as usize;

/// Parse the Nero `chpl` chapter list out of `container`'s `udta` box.
/// Body layout: the full-box version / flags, then for a non-zero version a
/// reserved `u32`, then a one-byte chapter count, then per chapter a big-endian
/// `u64` start in 100 ns ticks, a one-byte title length, and that many UTF-8
/// bytes. `chpl` carries no end times and no nesting, so every chapter is flat
/// and open-ended. A truncated entry ends the list instead of failing the file.
pub(crate) fn parse_chpl(container: &[u8]) -> Vec<Chapter> {
    let mut out = Vec::new();
    let Some(chpl) = find_path(container, &[b"udta", b"chpl"]) else {
        return out;
    };
    let Some(&version) = chpl.first() else {
        return out;
    };
    // version / flags, plus the reserved word a version-1 box inserts.
    let mut at = if version == 0 { 4 } else { 8 };
    let Some(&count) = chpl.get(at) else {
        return out;
    };
    at += 1;
    for _ in 0..count {
        let Ok(ticks) = be64(chpl, at) else { break };
        at += 8;
        let Some(&title_len) = chpl.get(at) else {
            break;
        };
        at += 1;
        let Some(title) = chpl.get(at..at + title_len as usize) else {
            break;
        };
        at += title_len as usize;
        let Ok(title) = core::str::from_utf8(title) else {
            continue;
        };
        out.push(Chapter::new(ticks.saturating_mul(CHPL_TICK_NS), title));
    }
    out
}

/// The Nero `chpl` box for `chapters` (the inverse of [`parse_chpl`]), or `None`
/// when there are none. Written in the version-1 shape ffmpeg's `mov` muxer
/// produces. The box is a flat list of start times, so a chapter's end and its
/// nested chapters are not written.
fn chpl_box(chapters: &[Chapter]) -> Option<Vec<u8>> {
    let written = chapters.get(..CHPL_ONE_BYTE_MAX).unwrap_or(chapters);
    if written.is_empty() {
        return None;
    }
    let mut body = Vec::new();
    body.extend_from_slice(&[0u8; 4]); // the version-1 reserved word
    body.push(written.len() as u8);
    for chapter in written {
        body.extend_from_slice(&(chapter.start_ns / CHPL_TICK_NS).to_be_bytes());
        let title = chpl_title(&chapter.title);
        body.push(title.len() as u8);
        body.extend_from_slice(title.as_bytes());
    }
    Some(full_box(b"chpl", 1, 0, &body))
}

/// The longest prefix of `title` a one-byte length can measure, cut on a
/// character boundary so the written bytes stay valid UTF-8.
fn chpl_title(title: &str) -> &str {
    if title.len() <= CHPL_ONE_BYTE_MAX {
        return title;
    }
    let mut end = CHPL_ONE_BYTE_MAX;
    while end > 0 && !title.is_char_boundary(end) {
        end -= 1;
    }
    &title[..end]
}

/// The `ilst` children for `tags`, in tag order. The two halves of an index/total
/// atom (`track-number` + `track-count`) collapse into the one atom that carries
/// both, written where the first of them appears.
fn ilst_items(tags: &TagList) -> Vec<u8> {
    // rsgain writes this namespace, and gst's qtdemux reads it with the names in lowercase
    const REPLAY_GAIN_NAMESPACE: &str = "com.apple.iTunes";
    let number_of = |wanted: &str| {
        tags.tags().iter().find_map(|t| match t {
            Tag::Number { key, value } if key == wanted => Some(*value),
            _ => None,
        })
    };
    let mut cover_art = tags.tags().iter().filter_map(|tag| {
        let Tag::Image { codec, data } = tag else {
            return None;
        };
        let (data_type, _) = COVER_ART_CODECS.iter().find(|(_, known)| known == codec)?;
        Some(ilst_data_box(*data_type, data))
    });
    let mut out = Vec::new();
    let mut pairs_written: Vec<&[u8; 4]> = Vec::new();
    for t in tags.tags() {
        if let Some((key, value)) = written_replay_gain(t) {
            let name = key.to_ascii_lowercase();
            out.extend_from_slice(&freeform_item(REPLAY_GAIN_NAMESPACE, &name, &value));
            continue;
        }
        match t {
            Tag::Image { .. } => {
                if let Some(mut pictures) = cover_art.next() {
                    for picture in cover_art.by_ref() {
                        pictures.extend_from_slice(&picture);
                    }
                    out.extend_from_slice(&mp4_box(b"covr", &pictures));
                }
            }
            Tag::Freeform {
                namespace,
                key,
                value,
            } => out.extend_from_slice(&freeform_item(namespace, key, value)),
            Tag::Number { key, value } => {
                if let Some((atom, index_key, count_key)) = INT_PAIR_ATOMS
                    .iter()
                    .find(|(_, index, count)| key == index || key == count)
                {
                    if !pairs_written.contains(atom) {
                        pairs_written.push(atom);
                        out.extend_from_slice(&int_pair_item(
                            atom,
                            number_of(index_key).unwrap_or(0),
                            number_of(count_key).unwrap_or(0),
                        ));
                    }
                } else if let Some((atom, _, width)) = INT_ATOMS.iter().find(|(_, k, _)| key == k) {
                    out.extend_from_slice(&int_item(atom, *value, *width));
                }
                // any other integer key has no atom: dropped, like `Tag::Other`.
            }
            _ => {
                if let Some((atom, value)) = itunes_atom(t) {
                    out.extend_from_slice(&ilst_text_item(atom, value));
                }
            }
        }
    }
    out
}

/// An iTunes item box: a `©`-prefixed atom wrapping a UTF-8 (`type 1`) `data` box.
fn ilst_text_item(atom: &[u8; 4], value: &str) -> Vec<u8> {
    mp4_box(atom, &text_data_box(value))
}

/// A UTF-8 (well-known type 1) `data` box: `[u32 type][u32 locale][value]`.
fn text_data_box(value: &str) -> Vec<u8> {
    ilst_data_box(1, value.as_bytes())
}

fn ilst_data_box(data_type: u32, value: &[u8]) -> Vec<u8> {
    let mut data = data_type.to_be_bytes().to_vec();
    data.extend_from_slice(&0u32.to_be_bytes()); // locale
    data.extend_from_slice(value);
    mp4_box(b"data", &data)
}

/// A freeform item: `----` wrapping `mean` (the namespace), `name` (the key) and
/// a UTF-8 `data` box.
fn freeform_item(namespace: &str, key: &str, value: &str) -> Vec<u8> {
    let body = [
        full_box(b"mean", 0, 0, namespace.as_bytes()),
        full_box(b"name", 0, 0, key.as_bytes()),
        text_data_box(value),
    ]
    .concat();
    mp4_box(b"----", &body)
}

/// A `trkn` / `disk` item: the implicit-type (0) index+total payload iTunes and
/// ffmpeg write. Values wider than the 16-bit fields saturate.
fn int_pair_item(atom: &[u8; 4], index: u64, total: u64) -> Vec<u8> {
    let half = |v: u64| (v.min(u64::from(u16::MAX)) as u16).to_be_bytes();
    let mut data = 0u32.to_be_bytes().to_vec(); // well-known type 0 = implicit
    data.extend_from_slice(&0u32.to_be_bytes()); // locale
    data.extend_from_slice(&0u16.to_be_bytes()); // reserved
    data.extend_from_slice(&half(index));
    data.extend_from_slice(&half(total));
    data.extend_from_slice(&0u16.to_be_bytes()); // reserved
    mp4_box(atom, &mp4_box(b"data", &data))
}

/// A single-value integer item (`tmpo` / `cpil`): well-known type 21, the value
/// big-endian in `width` bytes (saturating).
fn int_item(atom: &[u8; 4], value: u64, width: usize) -> Vec<u8> {
    let max = if width >= 8 {
        u64::MAX
    } else {
        (1u64 << (width * 8)) - 1
    };
    let bytes = value.min(max).to_be_bytes();
    let mut data = 21u32.to_be_bytes().to_vec(); // well-known type 21 = BE integer
    data.extend_from_slice(&0u32.to_be_bytes()); // locale
    data.extend_from_slice(&bytes[8 - width..]);
    mp4_box(atom, &mp4_box(b"data", &data))
}

/// The metadata handler box naming the `mdir` (iTunes) handler that an `ilst`
/// lives under, with the `appl` manufacturer iTunes writes.
fn meta_hdlr() -> Vec<u8> {
    let mut p = 0u32.to_be_bytes().to_vec(); // pre_defined
    p.extend_from_slice(b"mdir"); // handler_type
    p.extend_from_slice(b"appl"); // reserved[0]: manufacturer
    p.extend_from_slice(&[0u8; 8]); // reserved[1..3]
    p.push(0); // empty name (null-terminated)
    full_box(b"hdlr", 0, 0, &p)
}

/// The iTunes `©`-prefixed atom and value for a text tag, or `None` when the tag
/// has no such atom (`Language` is an MP4 track field; `Other` has no namespace
/// to write a `----` under; `Number` / `Freeform` have their own item forms).
fn itunes_atom(tag: &Tag) -> Option<(&'static [u8; 4], &str)> {
    let pair: (&'static [u8; 4], &str) = match tag {
        Tag::Title(v) => (b"\xA9nam", v),
        Tag::Artist(v) => (b"\xA9ART", v),
        Tag::Album(v) => (b"\xA9alb", v),
        Tag::Encoder(v) => (b"\xA9too", v),
        Tag::Comment(v) => (b"\xA9cmt", v),
        _ => return None,
    };
    Some(pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_entry(fourcc: &[u8; 4], config: &[u8]) -> Vec<u8> {
        let geometry = crate::fmp4mux::VideoGeometry {
            width: 320,
            height: 192,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        crate::fmp4mux::visual_sample_entry(fourcc, &geometry, config, None)
    }

    #[test]
    fn sample_entry_info_names_each_codec_mp4mux_writes() {
        let stream = include_bytes!("../tests/fixtures/h264_320x192.h264");
        let nalus = crate::fmp4mux::split_annexb(stream);
        let sets = crate::annexb::parameter_sets(VideoCodec::H264, &nalus).unwrap();
        let sps = sets[0];
        let (fourcc, avcc) = crate::fmp4mux::h26x_sample_config(VideoCodec::H264, &sets);
        assert_eq!(
            sample_entry_info(&video_entry(fourcc, &avcc)).unwrap(),
            SampleEntryInfo::Video {
                codecs: alloc::format!("avc1.{:02X}{:02X}{:02X}", sps[1], sps[2], sps[3]),
                width: 320,
                height: 192,
                supplemental_codec: None,
            }
        );

        let stream = include_bytes!("../tests/fixtures/h265_320x192_main10.hevc");
        let nalus = crate::fmp4mux::split_annexb(stream);
        let sets = crate::annexb::parameter_sets(VideoCodec::H265, &nalus).unwrap();
        let (fourcc, hvcc) = crate::fmp4mux::h26x_sample_config(VideoCodec::H265, &sets);
        let from_sps = crate::h265parse::h265_codec_string(stream).unwrap();
        let SampleEntryInfo::Video { codecs, .. } =
            sample_entry_info(&video_entry(fourcc, &hvcc)).unwrap()
        else {
            panic!("hvc1 is a video entry");
        };
        assert_eq!(codecs, from_sps.replacen("hev1", "hvc1", 1));

        // seq_profile 0, seq_level_idx_0 8, main tier, high_bitdepth
        let av1c = mp4_box(b"av1C", &[0x81, 0x08, 0x40, 0x00]);
        let SampleEntryInfo::Video { codecs, .. } =
            sample_entry_info(&video_entry(b"av01", &av1c)).unwrap()
        else {
            panic!("av01 is a video entry");
        };
        assert_eq!(codecs, "av01.0.08M.10");

        let vpcc = full_box(b"vpcC", 1, 0, &[0, 31, 8 << 4, 2, 2, 2, 0, 0]);
        let SampleEntryInfo::Video { codecs, .. } =
            sample_entry_info(&video_entry(b"vp09", &vpcc)).unwrap()
        else {
            panic!("vp09 is a video entry");
        };
        assert_eq!(codecs, "vp09.00.31.08");

        // AudioSpecificConfig for AAC-LC (object type 2), 48 kHz, stereo
        let esds = crate::mp4audiosink::esds(
            crate::mp4audiosink::AAC_OBJECT_TYPE,
            crate::mp4audiosink::AUDIO_STREAM_TYPE,
            &[0x11, 0x90],
        );
        assert_eq!(
            sample_entry_info(&audio_sample_entry(b"mp4a", 2, 16, 48_000, &esds)).unwrap(),
            SampleEntryInfo::Audio {
                codecs: String::from("mp4a.40.2"),
                sample_rate: 48_000,
                channels: 2,
            }
        );
        assert!(sample_entry_info(&video_entry(b"mp4v", &[])).is_err());
    }

    #[cfg(all(feature = "dash", feature = "mp4-cenc"))]
    #[test]
    fn sample_entry_info_reads_an_encrypted_entry_as_its_original_codec() {
        let stream = include_bytes!("../tests/fixtures/h264_320x192.h264");
        let nalus = crate::fmp4mux::split_annexb(stream);
        let sets = crate::annexb::parameter_sets(VideoCodec::H264, &nalus).unwrap();
        let (fourcc, avcc) = crate::fmp4mux::h26x_sample_config(VideoCodec::H264, &sets);
        let clear = video_entry(fourcc, &avcc);
        let defaults = crate::cenc::CencDefaults {
            scheme: crate::cenc::CencScheme::Cbcs,
            is_protected: true,
            crypt_byte_block: 1,
            skip_byte_block: 9,
            per_sample_iv_size: 0,
            constant_iv: alloc::vec![0; 16],
            kid: [0; 16],
        };
        let mut encrypted = clear[BOX_HEADER_LEN..].to_vec();
        encrypted.extend_from_slice(&crate::cenc::sinf_box(fourcc, &defaults));
        let encrypted = mp4_box(b"encv", &encrypted);
        assert_eq!(
            sample_entry_info(&encrypted).unwrap(),
            sample_entry_info(&clear).unwrap()
        );
    }

    #[test]
    fn every_orientation_round_trips_through_a_tkhd_matrix() {
        for (orientation, _) in ORIENTATION_MATRICES {
            assert_eq!(
                matrix_orientation(&orientation_matrix(orientation)),
                Some(orientation)
            );
        }
        let mut scaled = MATRIX;
        scaled[0] = 2 * MATRIX_ONE;
        assert_eq!(matrix_orientation(&scaled), None);
    }

    #[test]
    fn mdhd_language_packs_three_letters_and_skips_the_rest() {
        assert_eq!(
            packed_mdhd_language("und"),
            Some(UNDETERMINED_MDHD_LANGUAGE)
        );
        let french = packed_mdhd_language("FRA").unwrap();
        assert_eq!(unpacked_mdhd_language(french).as_deref(), Some("fra"));
        assert_eq!(packed_mdhd_language("en"), None);
        assert_eq!(packed_mdhd_language("en-US"), None);
        assert_eq!(unpacked_mdhd_language(UNDETERMINED_MDHD_LANGUAGE), None);
        assert_eq!(unpacked_mdhd_language(0), None, "Macintosh English");
    }

    /// `parse_esds_decoder_config` returns the DecoderConfig objectTypeIndication and the
    /// DecoderSpecificInfo; a missing DSI yields an empty vec (config in-band).
    #[test]
    fn parse_esds_decoder_config_extracts_oti_and_dsi() {
        let descriptor = |tag: u8, body: &[u8]| {
            let mut v = alloc::vec![tag, body.len() as u8];
            v.extend_from_slice(body);
            v
        };
        let build = |oti: u8, dsi: Option<&[u8]>| {
            let mut dcd_body = alloc::vec![0u8; 13];
            dcd_body[0] = oti;
            if let Some(dsi) = dsi {
                dcd_body.extend_from_slice(&descriptor(0x05, dsi));
            }
            let dcd = descriptor(0x04, &dcd_body);
            let mut es_body = alloc::vec![0u8; 3];
            es_body.extend_from_slice(&dcd);
            // The esds box payload as `find_box` yields it: 4-byte version/flags
            // then the ES_Descriptor (0x03).
            let mut payload = alloc::vec![0u8; 4];
            payload.extend_from_slice(&descriptor(0x03, &es_body));
            payload
        };

        let vol: &[u8] = &[0x00, 0x00, 0x01, 0xB0, 0x08];
        let (oti, dsi) = parse_esds_decoder_config(&build(0x20, Some(vol))).expect("parse");
        assert_eq!(oti, 0x20);
        assert_eq!(dsi, vol);

        let (oti, dsi) = parse_esds_decoder_config(&build(0x20, None)).expect("parse without DSI");
        assert_eq!(oti, 0x20);
        assert!(dsi.is_empty(), "absent DecoderSpecificInfo is tolerated");
    }

    /// An iTunes item box: a 4cc atom wrapping a UTF-8 `data` box.
    fn text_item(kind: &[u8; 4], value: &str) -> Vec<u8> {
        let mut data = 1u32.to_be_bytes().to_vec(); // type 1 = UTF-8
        data.extend_from_slice(&0u32.to_be_bytes()); // locale
        data.extend_from_slice(value.as_bytes());
        mp4_box(kind, &mp4_box(b"data", &data))
    }

    /// A `moov` whose `udta/meta/ilst` carries `items`. `meta` is a full box.
    fn moov_with_tags(items: &[Vec<u8>]) -> Vec<u8> {
        let ilst = mp4_box(b"ilst", &items.concat());
        let meta = full_box(b"meta", 0, 0, &ilst);
        let udta = mp4_box(b"udta", &meta);
        mp4_box(b"moov", &udta)
    }

    #[test]
    fn a_last_box_of_size_zero_runs_to_the_end() {
        let mut file = mp4_box(b"ftyp", b"isom");
        let moov_payload = mp4_box(b"mvhd", &[0; 4]);
        file.extend_from_slice(&0u32.to_be_bytes());
        file.extend_from_slice(b"moov");
        file.extend_from_slice(&moov_payload);
        assert_eq!(find_box(&file, b"moov"), Some(moov_payload.as_slice()));
    }

    #[test]
    fn descriptor_reader_handles_single_byte_sizes() {
        // tag 0x05 with a 2-byte payload preceded by a 0x04 wrapper.
        let inner = [0x05u8, 2, 0xAA, 0xBB];
        let outer = {
            let mut v = alloc::vec![0x04u8, inner.len() as u8];
            v.extend_from_slice(&inner);
            v
        };
        let dcd = find_descriptor(&outer, 0x04).unwrap();
        let asc = find_descriptor(dcd, 0x05).unwrap();
        assert_eq!(asc, &[0xAA, 0xBB]);
    }

    #[test]
    fn descriptor_reader_handles_expandable_sizes() {
        // size 130 encoded as 0x81 0x02 (continuation).
        let mut payload = alloc::vec![0u8; 130];
        payload[0] = 1;
        let mut d = alloc::vec![0x03u8, 0x81, 0x02];
        d.extend_from_slice(&payload);
        let got = find_descriptor(&d, 0x03).unwrap();
        assert_eq!(got.len(), 130);
        assert_eq!(got[0], 1);
    }

    #[test]
    fn reads_itunes_text_tags() {
        let moov = moov_with_tags(&[
            text_item(b"\xA9nam", "My Song"),
            text_item(b"\xA9ART", "The Band"),
            text_item(b"\xA9too", "g2g"),
        ]);
        let tags = parse_ilst_tags(find_box(&moov, b"moov").unwrap());
        assert_eq!(
            tags.tags(),
            &[
                Tag::Title("My Song".into()),
                Tag::Artist("The Band".into()),
                Tag::Encoder("g2g".into()),
            ]
        );
    }

    #[test]
    fn reads_cover_art_and_keeps_unknown_text_atoms() {
        const JPEG_DATA_TYPE: u32 = 13;
        const BMP_DATA_TYPE: u32 = 27;
        let jpeg = [0xFF, 0xD8, 0xFF];
        let picture = |data_type: u32, body: &[u8]| {
            let mut data = data_type.to_be_bytes().to_vec();
            data.extend_from_slice(&0u32.to_be_bytes());
            data.extend_from_slice(body);
            mp4_box(b"data", &data)
        };
        // one `data` box per picture, and a BMP has no still-image codec to name
        let covr = mp4_box(
            b"covr",
            &[
                picture(JPEG_DATA_TYPE, &jpeg),
                picture(BMP_DATA_TYPE, b"BM"),
            ]
            .concat(),
        );
        let moov = moov_with_tags(&[covr, text_item(b"keyw", "rust")]);
        let tags = parse_ilst_tags(find_box(&moov, b"moov").unwrap());
        assert_eq!(
            tags.tags(),
            &[
                Tag::Image {
                    codec: VideoCodec::Mjpeg,
                    data: jpeg.to_vec()
                },
                Tag::Other {
                    key: "keyw".into(),
                    value: "rust".into()
                }
            ]
        );
    }

    /// The freeform (`----`) and integer atoms, in the byte layout ffmpeg writes:
    /// `trkn` / `disk` as an implicit-type index+total pair, `cpil` as a
    /// well-known-type-21 flag.
    #[test]
    fn reads_freeform_and_integer_atoms() {
        let data = |dtype: u32, body: &[u8]| {
            let mut d = dtype.to_be_bytes().to_vec();
            d.extend_from_slice(&0u32.to_be_bytes());
            d.extend_from_slice(body);
            mp4_box(b"data", &d)
        };
        let freeform = {
            let body = [
                full_box(b"mean", 0, 0, b"com.apple.iTunes"),
                full_box(b"name", 0, 0, b"MOOD"),
                data(1, b"calm"),
            ]
            .concat();
            mp4_box(b"----", &body)
        };
        let trkn = mp4_box(b"trkn", &data(0, &[0, 0, 0, 3, 0, 12, 0, 0]));
        // a zero total is "unknown": only the index becomes a tag.
        let disk = mp4_box(b"disk", &data(0, &[0, 0, 0, 1, 0, 0, 0, 0]));
        let cpil = mp4_box(b"cpil", &data(21, &[1]));
        let tmpo = mp4_box(b"tmpo", &data(21, &[0, 128]));
        let moov = moov_with_tags(&[freeform, trkn, disk, cpil, tmpo]);

        let tags = parse_ilst_tags(find_box(&moov, b"moov").unwrap());
        let number = |key: &str, value: u64| Tag::Number {
            key: key.into(),
            value,
        };
        assert_eq!(
            tags.tags(),
            &[
                Tag::Freeform {
                    namespace: "com.apple.iTunes".into(),
                    key: "MOOD".into(),
                    value: "calm".into()
                },
                number(Tag::TRACK_NUMBER, 3),
                number(Tag::TRACK_COUNT, 12),
                number(Tag::DISC_NUMBER, 1),
                number(Tag::COMPILATION, 1),
                number(Tag::BEATS_PER_MINUTE, 128),
            ]
        );
    }

    #[test]
    fn reads_the_itunes_gapless_tag_whatever_its_data_type() {
        let priming = 0x840;
        let length = 0x19000;
        let value = alloc::format!(" 00000000 {priming:08X} 000003C0 {length:016X} 00000000");
        for data_type in [0u32, 1] {
            let mut data = data_type.to_be_bytes().to_vec();
            data.extend_from_slice(&0u32.to_be_bytes());
            data.extend_from_slice(value.as_bytes());
            // QuickTime writes the name ahead of the namespace
            let item = [
                full_box(b"name", 0, 0, ITUNES_GAPLESS_KEY.as_bytes()),
                full_box(b"mean", 0, 0, ITUNES_NAMESPACE.as_bytes()),
                mp4_box(b"data", &data),
            ]
            .concat();
            let moov = moov_with_tags(&[mp4_box(b"----", &item)]);
            assert_eq!(
                itunes_gapless(find_box(&moov, b"moov").unwrap()),
                Some(priming..priming + length),
                "data type {data_type}"
            );
        }
    }

    #[test]
    fn writer_round_trips_freeform_and_integer_atoms() {
        let tags: TagList = [
            Tag::Freeform {
                namespace: "com.g2g".into(),
                key: "SCENE".into(),
                value: "42".into(),
            },
            Tag::Number {
                key: Tag::TRACK_NUMBER.into(),
                value: 3,
            },
            Tag::Number {
                key: Tag::TRACK_COUNT.into(),
                value: 12,
            },
            Tag::Number {
                key: Tag::COMPILATION.into(),
                value: 1,
            },
        ]
        .into_iter()
        .collect();
        let moov = mp4_box(b"moov", &udta_with_tags(&tags, &[]).expect("mappable tags"));
        let read = parse_ilst_tags(find_box(&moov, b"moov").unwrap());
        assert_eq!(
            read.tags(),
            tags.tags(),
            "both halves of the pair ride one trkn atom and come back in order"
        );
        // The index/total pair is one atom, not one per half.
        let ilst = find_path(
            find_box(&moov, b"moov").unwrap(),
            &[b"udta", b"meta", b"ilst"],
        );
        let ilst = ilst.or_else(|| {
            let meta = find_path(find_box(&moov, b"moov").unwrap(), &[b"udta", b"meta"])?;
            find_box(&meta[4..], b"ilst")
        });
        let kinds: Vec<[u8; 4]> = boxes(ilst.expect("ilst")).map(|(k, _)| *k).collect();
        assert_eq!(kinds, &[*b"----", *b"trkn", *b"cpil"]);
    }

    #[test]
    fn no_udta_is_empty() {
        let moov = mp4_box(b"moov", &mp4_box(b"trak", &[]));
        assert!(parse_ilst_tags(find_box(&moov, b"moov").unwrap()).is_empty());
    }

    #[test]
    fn udta_writer_round_trips_through_the_reader() {
        let tags: TagList = [
            Tag::Title("My Song".into()),
            Tag::Encoder("g2g".into()),
            Tag::Language("eng".into()), // dropped (no atom)
            Tag::Other {
                key: "x".into(),
                value: "y".into(),
            }, // dropped (freeform)
        ]
        .into_iter()
        .collect();
        let udta = udta_with_tags(&tags, &[]).expect("mappable tags present");
        // The reader recovers only the atom-mapped tags, in order.
        let moov = mp4_box(b"moov", &udta);
        let read = parse_ilst_tags(find_box(&moov, b"moov").unwrap());
        assert_eq!(
            read.tags(),
            &[Tag::Title("My Song".into()), Tag::Encoder("g2g".into())]
        );
    }

    #[test]
    fn udta_writer_none_without_mappable_tags() {
        let tags: TagList = [Tag::Other {
            key: "x".into(),
            value: "y".into(),
        }]
        .into_iter()
        .collect();
        assert!(udta_with_tags(&tags, &[]).is_none());
    }
}
