// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Fragmented-MP4 / CMAF parsing shared by [`Mp4Src`](crate::mp4src) (file
//! source) and [`Fmp4Demux`](crate::fmp4demux) (byte-stream demuxer). Pure
//! `no_std + alloc`: reads the `moov` init (codec, geometry, timescale,
//! parameter sets) and walks `moof`+`mdat` fragments into Annex-B samples.
//!
//! Supported profile: one video track, `trun` v0 with explicit sample sizes,
//! `default-base-is-moof` data offsets landing on the following `mdat`'s
//! payload (what `mp4mux` writes and CMAF single-track files share). Anything
//! else fails loud rather than emitting a corrupt bitstream.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::log::Target;
use g2g_core::meta::{CropRectangle, FrameMetaSet, Orientation};
use g2g_core::time::ticks_to_ns;

use g2g_core::{
    g2g_warn, AspectRatio, AudioFormat, Chapter, ClosedCaptionFormat, ColorRange, Colorimetry,
    FrameTiming, G2gError, LosslessCompression, PixelAspect, ProResVariant, RawVideoFormat,
    Segment, Tag, TagList, TextFormat, VideoCodec, ANY_CHANNELS,
};

use crate::ac4::{sync_frame, Ac4TrackConfig};
use crate::aiff::audio_from_comm;
use crate::annexb::{au_is_keyframe, intra_only};
use crate::avidemux::is_pcm;
use crate::bereader::be_u16;
use crate::cea::{parse_cdp, write_cc_data, CcTriple};
use crate::cenc::{
    fragment_sample_crypt, parse_movie_seig, parse_sinf, stored_sample_crypt, CencDefaults,
    CencTrack, FileWindow, SampleCrypt,
};
use crate::dolbyvision::DolbyVisionConfig;
use crate::flacparse::parse_streaminfo;
use crate::flactag::{metadata_blocks, FLAC_MARKER};
#[cfg(any(test, feature = "dash"))]
use crate::mp4box::next_box_len;
use crate::mp4box::{
    be32, be64, boxes, boxes_at, find_box, find_entry_child, find_path, itunes_gapless,
    matrix_orientation, parse_chpl, parse_esds, parse_esds_decoder_config, parse_ilst_tags,
    protected_entry_sinf, sample_entries, unpacked_mdhd_language, FULL_BOX_HEADER_LEN,
};
use crate::opusparse::{opus_head_from_dops, parse_opus_head};
use crate::pcmclip::clip_pcm_to_segment;
use crate::pcmendian::convert_wire_layout;
use crate::tilegridassembler::GridTile;
use crate::uncompressedvideo::{
    aligned_rows_are_tight, copy_raw_video_frame, quicktime_raw_video, RawVideoStorage,
};

#[derive(Debug, Clone)]
pub(crate) struct Header {
    // None when the moov has one track, whose fragments can name another track_ID
    fragment_track_id: Option<u32>,
    pub(crate) codec: VideoCodec,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) timescale: u32,
    // None when the stts deltas vary or the table is empty (a fragmented init)
    pub(crate) framerate_q16: Option<u32>,
    /// Parameter-set NALUs in container order (SPS,PPS for H.264; VPS,SPS,PPS
    /// for H.265), prepended to the first sample if it carries none in-band.
    pub(crate) param_sets: Vec<Vec<u8>>,
    /// Common-encryption metadata from the init's `tenc` (plus any movie-level
    /// `seig` table), `None` for a clear track.
    pub(crate) cenc: Option<CencTrack>,
    pub(crate) pixel_aspect: PixelAspect,
    pub(crate) colorimetry: Colorimetry,
    trex_defaults: SampleDefaults,
    // media ticks ahead of what the edit list presents, and how long after the movie the track starts
    media_start: u64,
    delay_ns: u64,
}

/// In-place sample decryptor: given the crypto resolved for a sample (scheme, IV,
/// pattern, KID, subsample map), the byte offset of its fragment in the source
/// stream, and the sample's bytes, rewrites the protected ranges. The demuxers
/// supply one that resolves the content key from the KID and that offset (a
/// rotating `#EXT-X-KEY` changes key by stream position); a sample whose key is
/// unavailable fails the parse rather than emitting garbage.
pub(crate) type SampleDecrypt<'a> =
    &'a mut dyn FnMut(&SampleCrypt, u64, &mut [u8]) -> Result<(), G2gError>;

#[derive(Debug)]
pub(crate) struct Sample {
    pub(crate) annexb: Vec<u8>,
    pub(crate) pts_ns: u64,
    /// When the sample decodes, which a reordered (B-frame) stream places ahead
    /// of its `pts_ns`.
    pub(crate) dts_ns: u64,
    pub(crate) duration_ns: u64,
    /// Whether the access unit carries an IDR picture (a seek snap point).
    pub(crate) keyframe: bool,
    pub(crate) start_discard_ns: u32,
    pub(crate) end_discard_ns: u32,
}

/// The index of the keyframe at or before `target_ns` (GStreamer `SNAP_BEFORE`,
/// so a decoder can resume from a clean reference); 0 when none precedes it.
pub(crate) fn keyframe_index_for(samples: &[Sample], target_ns: u64) -> usize {
    samples
        .iter()
        .enumerate()
        .rfind(|(_, s)| s.keyframe && s.pts_ns <= target_ns)
        .map(|(i, _)| i)
        .unwrap_or(0)
}

// seek targets and positions count from the earliest pts, as ffmpeg -ss counts from the start time
pub(crate) fn stream_start_ns(samples: &[Sample]) -> u64 {
    samples
        .iter()
        .map(|sample| sample.pts_ns)
        .min()
        .unwrap_or(0)
}

pub(crate) fn every_sample_ends_by(samples: &[Sample], target_ns: u64) -> bool {
    samples
        .iter()
        .all(|s| s.pts_ns.saturating_add(s.duration_ns) <= target_ns)
}

/// Parse the `moov` init box into a [`Header`] (codec, geometry, timescale,
/// parameter sets). `data` must contain the `moov` (a whole init segment or a
/// whole file).
pub(crate) fn parse_header(data: &[u8]) -> Result<Header, G2gError> {
    first_track_header(data, &HEVC_SAMPLE_ENTRIES)
}

// apart from parse_header, whose callers read one track and would take a base without its tiles for a picture
pub(crate) fn parse_tile_base_header(data: &[u8]) -> Result<Header, G2gError> {
    first_track_header(data, &HEVC_TILE_BASE_SAMPLE_ENTRIES)
}

fn first_track_header(data: &[u8], hevc_entries: &[&[u8; 4]]) -> Result<Header, G2gError> {
    let moov = find_box(data, b"moov").ok_or(G2gError::CapsMismatch)?;
    let trak = find_box(moov, b"trak").ok_or(G2gError::CapsMismatch)?;

    let tkhd = read_tkhd(find_box(trak, b"tkhd").ok_or(G2gError::CapsMismatch)?)?;
    let (width, height) = (tkhd.width, tkhd.height);

    let mdia = find_box(trak, b"mdia").ok_or(G2gError::CapsMismatch)?;
    let mdhd = read_mdhd(find_box(mdia, b"mdhd").ok_or(G2gError::CapsMismatch)?)?;
    let timescale = mdhd.timescale;

    // stsd's first entry is the visual sample entry: avc1/avcC (H.264) or
    // hvc1/hev1 with hvcC (H.265). Its config record carries the parameter sets.
    let stbl = find_path(mdia, &[b"minf", b"stbl"]).ok_or(G2gError::CapsMismatch)?;
    let stsd = find_box(stbl, b"stsd").ok_or(G2gError::CapsMismatch)?;
    // full box: version/flags + entry count, then the first sample entry.
    let entries = stsd.get(8..).ok_or(G2gError::CapsMismatch)?;
    let format_of_a_tile_set = [&HEVC_TILE_BASE_SAMPLE_ENTRIES[..], &[b"hvt1"]].concat();
    if has_format(entries, &format_of_a_tile_set) && !has_format(entries, hevc_entries) {
        return Err(G2gError::CapsMismatch);
    }
    // visual sample entry: 78 bytes of fixed fields before the nested boxes. An
    // encrypted track uses `encv`, carrying the original codec config plus a
    // `sinf` (frma original format + cbcs scheme + tenc defaults).
    let (codec, param_sets, cenc) =
        if let Some(avc1) = find_sample_entry(entries, &AVC_SAMPLE_ENTRIES) {
            let children = avc1.get(78..).ok_or(G2gError::CapsMismatch)?;
            let avcc = find_entry_child(children, b"avcC").ok_or(G2gError::CapsMismatch)?;
            (VideoCodec::H264, parse_avcc(avcc)?.parameter_sets, None)
        } else if let Some(hvc1) = find_sample_entry(entries, hevc_entries) {
            let children = hvc1.get(78..).ok_or(G2gError::CapsMismatch)?;
            let hvcc = find_entry_child(children, b"hvcC").ok_or(G2gError::CapsMismatch)?;
            (VideoCodec::H265, parse_hvcc(hvcc)?.parameter_sets, None)
        } else if let Some(vvc1) = find_vvc_entry(entries) {
            (VideoCodec::H266, vvc_entry_param_sets(vvc1)?, None)
        } else if let Some(mp4v) = find_box(entries, b"mp4v") {
            let (codec, sets) = mp4v_codec(mp4v)?.ok_or(G2gError::CapsMismatch)?;
            (codec, sets, None)
        } else if let Some(av01) = find_sample_entry(entries, &AV1_SAMPLE_ENTRIES) {
            (VideoCodec::Av1, parse_av1c_config(av01)?, None)
        } else if let Some(av02) = find_box(entries, b"av02") {
            (VideoCodec::Av2, parse_av2c_config(av02)?, None)
        } else if let Some(encv) = find_box(entries, b"encv") {
            let children = encv.get(78..).ok_or(G2gError::CapsMismatch)?;
            let sinf = find_entry_child(children, b"sinf").ok_or(G2gError::CapsMismatch)?;
            let cenc = parse_sinf(sinf)?;
            let frma = find_box(sinf, b"frma").ok_or(G2gError::CapsMismatch)?;
            let (codec, param_sets) = encrypted_video_codec(encv, frma)?;
            (codec, param_sets, Some(cenc))
        } else {
            return Err(G2gError::CapsMismatch);
        };

    let single_track = boxes(moov).filter(|(kind, _)| *kind == b"trak").count() == 1;
    let edits = edit_list(trak);
    // mvhd lays out its version and timescale the way mdhd does
    let movie = find_box(moov, b"mvhd").and_then(|mvhd| read_mdhd(mvhd).ok());
    Ok(Header {
        fragment_track_id: (!single_track).then_some(tkhd.track_id),
        codec,
        width,
        height,
        timescale,
        framerate_q16: constant_framerate_q16(stbl, timescale),
        param_sets,
        cenc: cenc_track(cenc, stbl)?,
        pixel_aspect: first_entry_pixel_aspect(entries),
        colorimetry: first_entry_colorimetry(entries),
        trex_defaults: trex_defaults(moov, tkhd.track_id),
        media_start: edit_media_start(&edits),
        delay_ns: movie.map_or(0, |movie| {
            ticks_to_ns(leading_empty_ticks(&edits), movie.timescale)
        }),
    })
}

#[derive(Debug)]
pub(crate) struct TrackHeaderBox {
    pub(crate) track_id: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    orientation: Option<Orientation>,
}

// a version 1 tkhd / mdhd widens the creation and modification times to 64 bits
const VERSION_1_TIME_WIDENING: usize = 8;
const VERSION_1_DURATION_WIDENING: usize = 4;

pub(crate) fn read_tkhd(tkhd: &[u8]) -> Result<TrackHeaderBox, G2gError> {
    const MATRIX_ENTRY_LEN: usize = 4;
    let (track_id_at, matrix_at) = match tkhd.first() {
        Some(0) => (12, 40),
        Some(1) => (
            12 + VERSION_1_TIME_WIDENING,
            40 + VERSION_1_TIME_WIDENING + VERSION_1_DURATION_WIDENING,
        ),
        _ => return Err(G2gError::CapsMismatch),
    };
    let mut matrix = [0u32; 9];
    for (index, entry) in matrix.iter_mut().enumerate() {
        *entry = be32(tkhd, matrix_at + index * MATRIX_ENTRY_LEN)?;
    }
    let width_at = matrix_at + matrix.len() * MATRIX_ENTRY_LEN;
    Ok(TrackHeaderBox {
        track_id: be32(tkhd, track_id_at)?,
        width: be32(tkhd, width_at)? >> 16,
        height: be32(tkhd, width_at + 4)? >> 16,
        orientation: matrix_orientation(&matrix),
    })
}

#[derive(Debug)]
pub(crate) struct MediaHeaderBox {
    pub(crate) timescale: u32,
    pub(crate) duration: u64,
    pub(crate) language: Option<String>,
}

pub(crate) fn read_mdhd(mdhd: &[u8]) -> Result<MediaHeaderBox, G2gError> {
    let (timescale, duration, language_at) = match mdhd.first() {
        Some(0) => (be32(mdhd, 12)?, u64::from(be32(mdhd, 16)?), 20),
        Some(1) => (
            be32(mdhd, 12 + VERSION_1_TIME_WIDENING)?,
            be64(mdhd, 16 + VERSION_1_TIME_WIDENING)?,
            20 + VERSION_1_TIME_WIDENING + VERSION_1_DURATION_WIDENING,
        ),
        _ => return Err(G2gError::CapsMismatch),
    };
    // mvhd shares this reader and has a rate where mdhd has the language
    let language = mdhd
        .get(language_at..language_at + 2)
        .and_then(|packed| unpacked_mdhd_language(u16::from_be_bytes([packed[0], packed[1]])));
    if timescale == 0 {
        return Err(G2gError::CapsMismatch);
    }
    Ok(MediaHeaderBox {
        timescale,
        duration,
        language,
    })
}

// stts: a 4-byte version/flags and a 4-byte entry count, then (count, delta) pairs
const STTS_FIRST_ENTRY: usize = 8;
const STTS_ENTRY_LEN: usize = 8;
const STTS_DELTA_OFFSET: usize = 4;

// timescale / delta when every sample in the stts lasts the same delta
fn constant_framerate_q16(stbl: &[u8], timescale: u32) -> Option<u32> {
    let stts = find_box(stbl, b"stts")?;
    let entries = be32(stts, 4).ok()?;
    let mut constant_delta = None;
    for entry in 0..entries as usize {
        let offset = entry
            .checked_mul(STTS_ENTRY_LEN)?
            .checked_add(STTS_FIRST_ENTRY)?;
        let count = be32(stts, offset).ok()?;
        let delta = be32(stts, offset.checked_add(STTS_DELTA_OFFSET)?).ok()?;
        if count == 0 {
            continue;
        }
        if *constant_delta.get_or_insert(delta) != delta {
            return None;
        }
    }
    framerate_q16_from_fraction(timescale, constant_delta?).filter(|&q16| q16 > 0)
}

// a fragmented init leaves stts empty, so the fragment's tfhd or the trex declares the sample duration
pub(crate) fn fragment_framerate_q16(moof: &[u8], header: &Header) -> Option<u32> {
    let tfhd = find_path(moof, &[b"traf", b"tfhd"])?;
    let defaults = tfhd_defaults(tfhd).ok()?.or_trex(header.trex_defaults);
    framerate_q16_from_fraction(header.timescale, defaults.duration).filter(|&q16| q16 > 0)
}

// tfhd payload: version/flags, then track_ID
const TFHD_TRACK_ID_AT: usize = 4;

// the constant frame rate of one track of a whole file, from its stts or its first fragment's tfhd
pub(crate) fn track_framerate_q16(data: &[u8], track: &TrackHeader) -> Option<u32> {
    let moov = find_box(data, b"moov")?;
    let stbl = find_path(
        find_trak_by_id(moov, track.track_id)?,
        &[b"mdia", b"minf", b"stbl"],
    )?;
    constant_framerate_q16(stbl, track.timescale)
        .or_else(|| track_fragment_framerate_q16(data, track))
}

// from the tfhd of the first fragment in `data`, else the moov's trex
pub(crate) fn track_fragment_framerate_q16(data: &[u8], track: &TrackHeader) -> Option<u32> {
    let tfhd_duration = find_box(data, b"moof")
        .and_then(|moof| {
            boxes(moof)
                .filter(|(kind, _)| *kind == b"traf")
                .filter_map(|(_, traf)| find_box(traf, b"tfhd"))
                .find(|tfhd| be32(tfhd, TFHD_TRACK_ID_AT).ok() == Some(track.track_id))
        })
        .and_then(|tfhd| tfhd_defaults(tfhd).ok())
        .map_or(0, |defaults| defaults.duration);
    let duration = if tfhd_duration == 0 {
        track.trex_defaults.duration
    } else {
        tfhd_duration
    };
    framerate_q16_from_fraction(track.timescale, duration).filter(|&q16| q16 > 0)
}

/// Pair a track's `tenc` defaults with the movie-level `seig` table its `stbl`
/// carries, which a fragment's `sbgp` can index instead of a `traf`-local one.
fn cenc_track(defaults: Option<CencDefaults>, stbl: &[u8]) -> Result<Option<CencTrack>, G2gError> {
    match defaults {
        Some(defaults) => {
            let movie_seig = parse_movie_seig(stbl, defaults.scheme)?;
            Ok(Some(CencTrack {
                defaults,
                movie_seig,
            }))
        }
        None => Ok(None),
    }
}

/// What one track carries: a video elementary stream (codec + geometry +
/// parameter sets), an audio elementary stream (format + channel layout + codec
/// config), or a timed-text stream (subtitle format). The multi-track read-side
/// analog of `TrackInit` in the muxer; clear tracks only (encryption stays
/// single-track via [`parse_header`]).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TrackKind {
    Video {
        codec: VideoCodec,
        width: u32,
        height: u32,
        pixel_aspect: PixelAspect,
        colorimetry: Colorimetry,
        param_sets: Vec<Vec<u8>>,
        // the samples are stored with start codes instead of NAL lengths
        stored_as_annexb: bool,
    },
    // geometry from the sample entry, which the stored frames follow whatever tkhd displays
    RawVideo {
        format: RawVideoFormat,
        width: u32,
        height: u32,
        pixel_aspect: PixelAspect,
        colorimetry: Colorimetry,
        storage: RawVideoStorage,
        // samples a lossless compressor wrapped, which pass through for a decompressor to restore
        compression: Option<LosslessCompression>,
    },
    Audio {
        format: AudioFormat,
        channels: u8,
        sample_rate: u32,
        /// The track's out-of-band codec config, in the form the elementary
        /// stream carries it: AAC's AudioSpecificConfig (`esds`), or an Opus
        /// `OpusHead` rebuilt from the `dOps`. Empty when there is none.
        config: Vec<u8>,
        /// How a PCM track stores its samples, `None` for a coded format.
        stored_pcm: Option<StoredPcm>,
    },
    /// A timed-text subtitle track. The container carries the per-cue timing
    /// (sample PTS + duration); `format` names the elementary cue payload's syntax
    /// downstream, and `sample` the on-disk sample-entry framing (which selects
    /// de-framing): `tx3g` / `wvtt` cues are plain UTF-8 ([`TextFormat::Utf8`]),
    /// `stpp` samples are TTML documents ([`TextFormat::Ttml`]).
    Text {
        format: TextFormat,
        sample: TextSampleFormat,
    },
    /// A raw closed-caption track (`c608` / `c708`): the caption data is its own
    /// elementary stream rather than SEI inside the video. Samples de-frame from
    /// their container atoms to the `cc_data` triple stream
    /// [`Caps::ClosedCaption`](g2g_core::Caps::ClosedCaption) carries.
    ClosedCaption {
        format: ClosedCaptionFormat,
    },
    // one ONVIF XML document per sample
    OnvifMetadata,
}

/// How a QuickTime PCM track's stored samples differ from its graph format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoredPcm {
    /// AIFF's layout: 8-bit samples signed, wider ones in `big_endian` order.
    Aiff { big_endian: bool },
    /// `raw `: unsigned 8-bit, already the graph layout.
    Unsigned8,
}

impl StoredPcm {
    fn to_graph(self, samples: &mut [u8], format: AudioFormat) {
        if let StoredPcm::Aiff { big_endian } = self {
            convert_wire_layout(samples, format, big_endian);
        }
    }
}

/// The on-disk timed-text sample format an MP4 text `trak` stores. Distinct from
/// the elementary [`TextFormat`] the de-framed cue carries: both `tx3g` and `wvtt`
/// de-frame to plain UTF-8, but by different framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextSampleFormat {
    /// 3GPP / QuickTime timed text: 2-byte length prefix + UTF-8 cue + style boxes.
    Tx3g,
    /// WebVTT-in-MP4 (ISO 14496-30): per-sample `vttc` / `vtte` boxes; the `payl`
    /// payloads concatenate to the cue's UTF-8 text.
    Wvtt,
    /// TTML-in-MP4 (`stpp`): each sample is a complete XML document, passed through.
    Stpp,
}

/// One track's init data parsed from a `moov/trak`: the `track_ID` (which keys
/// the fragments in [`parse_fragments_multi`]), the media timescale, the
/// elementary-stream kind, the common-encryption metadata for an encrypted track
/// (`None` for a clear one), and the track's own `udta/meta/ilst` metadata
/// (empty when it carries none).
#[derive(Debug, Clone)]
pub(crate) struct TrackHeader {
    pub(crate) track_id: u32,
    pub(crate) timescale: u32,
    pub(crate) kind: TrackKind,
    pub(crate) cenc: Option<CencTrack>,
    pub(crate) tags: TagList,
    /// Where the presentation starts in the track's media timeline (timescale
    /// ticks): the `edts/elst` first edit's `media_time`, e.g. an AAC encoder's
    /// 1024-sample priming. `0` when there is no edit list or it has no media
    /// edit.
    pub(crate) media_start: u64,
    // how long after the movie the track starts, the elst's leading empty edits
    delay_ns: u64,
    // timescale ticks, exclusive: the end of the elst's last edit
    pub(crate) media_stop: Option<u64>,
    // the media between consecutive edits that neither presents, in order
    pub(crate) edit_gaps: Vec<EditGap>,
    // a video edit list that replays or reorders media, laid out one edit after another
    pub(crate) replayed_edits: Vec<ReplayedEdit>,
    /// The `mvex/trex` default sample duration, size and flags, which a
    /// fragment falls back to when its `tfhd` does not declare them.
    pub(crate) trex_defaults: SampleDefaults,
    pub(crate) clean_aperture: Option<CropRectangle>,
    // the tile of a grid image item that the samples carry
    pub(crate) grid_tile: Option<GridTile>,
    // an hvt1 track's tile base, whose stream the track's samples join
    pub(crate) tile_base: Option<u32>,
    // Dolby Vision samples that complete another track's pictures, and show nothing decoded alone
    pub(crate) is_enhancement_layer: bool,
    // ticks the edit list has moved by to follow its fragments' composition shift
    composition_shift: u64,
}

// media ticks: where the edit starts presenting, counted from the first edit's start, and the media it presents
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReplayedEdit {
    presented_from: u64,
    media: Range<u64>,
}

// media time between two edits, in ns
#[derive(Debug, Clone)]
pub(crate) struct EditGap {
    media_ns: Range<u64>,
    // the media all the gaps before this one cut
    earlier_gaps_ns: u64,
}

#[cfg(feature = "metadata")]
pub(crate) fn track_frame_meta(
    clean_aperture: Option<CropRectangle>,
    grid_tile: Option<GridTile>,
) -> FrameMetaSet {
    let mut meta = FrameMetaSet::new();
    if let Some(rectangle) = clean_aperture {
        meta.attach(g2g_core::meta::CropMeta { rectangle });
    }
    if let Some(tile) = grid_tile {
        meta.attach(tile);
    }
    meta
}

#[cfg(not(feature = "metadata"))]
pub(crate) fn track_frame_meta(
    _clean_aperture: Option<CropRectangle>,
    _grid_tile: Option<GridTile>,
) -> FrameMetaSet {
    FrameMetaSet::new()
}

impl TrackHeader {
    pub(crate) fn image_item(
        item_id: u32,
        kind: TrackKind,
        orientation: Orientation,
        clean_aperture: Option<CropRectangle>,
    ) -> Self {
        Self {
            track_id: item_id,
            timescale: 1,
            kind,
            cenc: None,
            tags: track_tags(&[], None, Some(orientation)),
            media_start: 0,
            delay_ns: 0,
            media_stop: None,
            edit_gaps: Vec::new(),
            replayed_edits: Vec::new(),
            trex_defaults: SampleDefaults::default(),
            clean_aperture,
            grid_tile: None,
            tile_base: None,
            is_enhancement_layer: false,
            composition_shift: 0,
        }
    }

    // false for a track whose samples form pictures only with another track's
    pub(crate) fn stands_alone(&self) -> bool {
        self.tile_base.is_none() && !self.is_enhancement_layer
    }

    // gst's qtdemux moves a track's segment by the shift its samples take, so A/V stay in sync
    pub(crate) fn follow_composition_shift(&mut self, shift: u64) {
        let added = shift as i64 - self.composition_shift as i64;
        if added == 0 {
            return;
        }
        self.composition_shift = shift;
        let added_ns = ticks_to_ns(added.unsigned_abs(), self.timescale) as i64 * added.signum();
        let moved = |ticks: u64| ticks.saturating_add_signed(added);
        let moved_ns = |ns: u64| ns.saturating_add_signed(added_ns);
        self.media_start = moved(self.media_start);
        self.media_stop = self.media_stop.map(moved);
        for gap in &mut self.edit_gaps {
            gap.media_ns = moved_ns(gap.media_ns.start)..moved_ns(gap.media_ns.end);
        }
        for edit in &mut self.replayed_edits {
            edit.media = moved(edit.media.start)..moved(edit.media.end);
        }
    }

    // the stream time the edit list presents, on the timeline `edited_sample` moves samples to
    fn edit_segment(&self) -> Segment {
        Segment {
            start: ticks_to_ns(self.media_start, self.timescale),
            stop: self.media_stop.map(|stop| {
                let stop_ns = ticks_to_ns(stop, self.timescale);
                (stop_ns - self.cut_before_ns(stop_ns)).saturating_add(self.delay_ns)
            }),
            ..Segment::new()
        }
    }

    // `None` when the edit list has no end
    pub(crate) fn presented_duration_ns(&self) -> Option<u64> {
        let segment = self.presentation_segment();
        let undelayed_start_ns = segment.start.saturating_add(self.delay_ns);
        segment
            .stop
            .map(|stop| stop.saturating_sub(undelayed_start_ns))
    }

    // the last edit gap that starts at or before `media_ns`
    fn gap_from(&self, media_ns: u64) -> Option<&EditGap> {
        let later = self
            .edit_gaps
            .partition_point(|gap| gap.media_ns.start <= media_ns);
        later.checked_sub(1).map(|index| &self.edit_gaps[index])
    }

    // the media the edit gaps cut before `media_ns`, counting a gap it falls in up to it
    fn cut_before_ns(&self, media_ns: u64) -> u64 {
        self.gap_from(media_ns).map_or(0, |gap| {
            gap.earlier_gaps_ns + (media_ns.min(gap.media_ns.end) - gap.media_ns.start)
        })
    }

    // the segment's start cuts this audio itself when no delay moves the samples past it
    fn audio_before_first_edit_ns(&self, sample: &Sample) -> u32 {
        if self.delay_ns == 0 || !matches!(self.kind, TrackKind::Audio { .. }) {
            return 0;
        }
        let ahead_ns = self
            .presentation_segment()
            .start
            .saturating_sub(sample.pts_ns);
        u32::try_from(ahead_ns).unwrap_or(u32::MAX)
    }

    // Moves a sample onto the timeline the edits present, with the gaps between
    // them cut out. A sample no edit presents still has to be decoded, as a
    // reference, so it stays ahead of the segment's start or goes past its stop,
    // where the decoder drops it.
    pub(crate) fn edited_sample(&self, sample: Sample) -> Sample {
        let delay_ns = self.delay_ns;
        let segment = self.presentation_segment();
        // decoders drop a picture by its pts, and cut audio at the exact sample
        let ends_before_first_edit = match self.kind {
            TrackKind::Audio { .. } => {
                sample.pts_ns.saturating_add(sample.duration_ns) <= segment.start
            }
            _ => sample.pts_ns < segment.start,
        };
        if ends_before_first_edit {
            return Sample {
                dts_ns: sample.dts_ns.saturating_add(delay_ns),
                ..sample
            };
        }
        let sample = Sample {
            start_discard_ns: self.audio_before_first_edit_ns(&sample),
            ..sample
        };
        let Some(stop) = segment.stop else {
            return Sample {
                pts_ns: sample.pts_ns.saturating_add(delay_ns),
                dts_ns: sample.dts_ns.saturating_add(delay_ns),
                ..sample
            };
        };
        let gap = self
            .gap_from(sample.pts_ns)
            .filter(|gap| sample.pts_ns < gap.media_ns.end);
        let pts_ns = match gap {
            Some(gap) => stop.saturating_add(sample.pts_ns - gap.media_ns.start),
            None => (sample.pts_ns - self.cut_before_ns(sample.pts_ns)).saturating_add(delay_ns),
        };
        Sample {
            pts_ns,
            dts_ns: (sample.dts_ns - self.cut_before_ns(sample.dts_ns)).saturating_add(delay_ns),
            ..sample
        }
    }

    // An audio edit presents its media span to the sample: the frames it starts
    // and ends inside drop the decoded audio outside it, and the frame before
    // the span decodes only to give the first one its overlap.
    fn edited_audio_samples(&self, samples: Vec<Sample>) -> Vec<Sample> {
        // aac and mp3 decoders overlap each frame with the one before
        const PREROLL_FRAMES: usize = 1;
        let mut edited: Vec<Sample> = Vec::new();
        for edit in &self.replayed_edits {
            let media_ns = ticks_to_ns(edit.media.start, self.timescale)
                ..ticks_to_ns(edit.media.end, self.timescale);
            let presented_ns = ticks_to_ns(
                self.media_start.saturating_add(edit.presented_from),
                self.timescale,
            )
            .saturating_add(self.delay_ns);
            let overlaps = |sample: &Sample| {
                sample.pts_ns < media_ns.end
                    && sample.pts_ns.saturating_add(sample.duration_ns) > media_ns.start
            };
            let (Some(first), Some(last)) = (
                samples.iter().position(overlaps),
                samples.iter().rposition(overlaps),
            ) else {
                continue;
            };
            let from = first.saturating_sub(PREROLL_FRAMES);
            for (index, sample) in samples.iter().enumerate().take(last + 1).skip(from) {
                let start_discard_ns = if index < first {
                    sample.duration_ns
                } else {
                    media_ns.start.saturating_sub(sample.pts_ns)
                };
                let end_discard_ns = sample
                    .pts_ns
                    .saturating_add(sample.duration_ns)
                    .saturating_sub(media_ns.end);
                let start_discard_ns = u32::try_from(start_discard_ns).unwrap_or(u32::MAX);
                let end_discard_ns = u32::try_from(end_discard_ns).unwrap_or(u32::MAX);
                let pts_ns = presented_ns
                    .saturating_add(sample.pts_ns)
                    .saturating_sub(media_ns.start);
                // the frames an edit starts with present before the previous edit's last ones, and decode after them
                let dts_ns = edited
                    .last()
                    .map_or(pts_ns, |previous| pts_ns.max(previous.dts_ns));
                edited.push(Sample {
                    annexb: sample.annexb.clone(),
                    pts_ns,
                    dts_ns,
                    start_discard_ns,
                    end_discard_ns,
                    ..*sample
                });
            }
        }
        edited
    }

    // An edit presents the samples its media span holds, decoded from the
    // keyframe before them. The ones decoded only as references go past the
    // segment's stop, where the decoder drops them.
    pub(crate) fn edited_samples(&self, samples: Vec<Sample>) -> Vec<Sample> {
        if self.replayed_edits.is_empty() {
            return samples
                .into_iter()
                .map(|sample| self.edited_sample(sample))
                .collect();
        }
        let Some(stop_ns) = self.presentation_segment().stop else {
            return samples;
        };
        if matches!(self.kind, TrackKind::Audio { .. }) {
            return self.edited_audio_samples(samples);
        }
        let mut edited = Vec::new();
        for edit in &self.replayed_edits {
            let media_ns = ticks_to_ns(edit.media.start, self.timescale)
                ..ticks_to_ns(edit.media.end, self.timescale);
            let presented_ns = ticks_to_ns(
                self.media_start.saturating_add(edit.presented_from),
                self.timescale,
            )
            .saturating_add(self.delay_ns);
            let presented = |sample: &Sample| media_ns.contains(&sample.pts_ns);
            let (Some(first), Some(last)) = (
                samples.iter().position(presented),
                samples.iter().rposition(presented),
            ) else {
                continue;
            };
            let from = samples[..=first]
                .iter()
                .rposition(|sample| sample.keyframe)
                .unwrap_or(0);
            for sample in &samples[from..=last] {
                let pts_ns = if presented(sample) {
                    presented_ns.saturating_add(sample.pts_ns - media_ns.start)
                } else {
                    stop_ns.saturating_add(sample.pts_ns)
                };
                edited.push(Sample {
                    annexb: sample.annexb.clone(),
                    pts_ns,
                    dts_ns: presented_ns
                        .saturating_add(sample.dts_ns)
                        .saturating_sub(media_ns.start),
                    ..*sample
                });
            }
        }
        edited
    }

    // An audio edit list trims the encoder's priming and padding off the
    // presentation: the segment starts past the one and stops before the other,
    // so the decoder clips them and a remux writes the start back as an edit
    // list. Opus is left out: its pre-skip rides in the `OpusHead`, which
    // `OpusDec` already trims.
    pub(crate) fn presentation_segment(&self) -> Segment {
        match self.kind {
            TrackKind::Audio { format, .. } if format != AudioFormat::Opus => self.edit_segment(),
            TrackKind::Video { .. } | TrackKind::RawVideo { .. } => self.edit_segment(),
            _ => Segment::new(),
        }
    }
}

// A track that replays media takes its samples out of file order, so the tracks then interleave by decode time.
pub(crate) fn edit_track_samples(
    tracks: &[TrackHeader],
    samples: Vec<(u32, Sample)>,
) -> Vec<(u32, Sample)> {
    let track_of = |track_id: u32| tracks.iter().find(|track| track.track_id == track_id);
    if tracks.iter().all(|track| track.replayed_edits.is_empty()) {
        return samples
            .into_iter()
            .map(|(track_id, sample)| match track_of(track_id) {
                Some(track) => (track_id, track.edited_sample(sample)),
                None => (track_id, sample),
            })
            .collect();
    }
    let mut by_track: Vec<(u32, Vec<Sample>)> = Vec::new();
    for (track_id, sample) in samples {
        match by_track.iter_mut().find(|(id, _)| *id == track_id) {
            Some((_, own)) => own.push(sample),
            None => by_track.push((track_id, Vec::from([sample]))),
        }
    }
    let mut edited: Vec<(u32, Sample)> = by_track
        .into_iter()
        .flat_map(|(track_id, own)| {
            let own = match track_of(track_id) {
                Some(track) => track.edited_samples(own),
                None => own,
            };
            own.into_iter().map(move |sample| (track_id, sample))
        })
        .collect();
    edited.sort_by_key(|(_, sample)| sample.dts_ns);
    edited
}

// PCM reaches no decoder, so the demuxers drop the samples outside the segment themselves
pub(crate) fn clip_stored_pcm(
    kind: &TrackKind,
    segment: &Segment,
    timing: FrameTiming,
    data: Vec<u8>,
) -> Result<Option<(FrameTiming, Vec<u8>)>, G2gError> {
    let TrackKind::Audio {
        format,
        channels,
        sample_rate,
        ..
    } = kind
    else {
        return Ok(Some((timing, data)));
    };
    let Some(sample_bytes) = format.bytes_per_sample().filter(|_| is_pcm(*format)) else {
        return Ok(Some((timing, data)));
    };
    clip_pcm_to_segment(
        segment,
        timing,
        data,
        sample_bytes * usize::from(*channels),
        *sample_rate,
    )
}

pub(crate) fn movie_duration_ns(moov: &[u8]) -> Option<u64> {
    // mvhd lays out its version, timescale and duration the way mdhd does
    header_duration_ns(find_box(moov, b"mvhd")?)
}

pub(crate) fn first_track_duration_ns(data: &[u8]) -> Option<u64> {
    header_duration_ns(find_path(data, &[b"moov", b"trak", b"mdia", b"mdhd"])?)
}

// None for the 0 of a fragmented init
fn header_duration_ns(header: &[u8]) -> Option<u64> {
    let header = read_mdhd(header).ok()?;
    (header.duration != 0).then(|| ticks_to_ns(header.duration, header.timescale))
}

// whether the first track, the one parse_header reads, is the base of an H.265 tile set
pub(crate) fn starts_with_tile_base(data: &[u8]) -> bool {
    find_box(data, b"moov")
        .and_then(|moov| find_box(moov, b"trak"))
        .and_then(sample_entries)
        .is_some_and(|entries| has_format(entries, &HEVC_TILE_BASE_SAMPLE_ENTRIES))
}

/// Parse every forwardable (`vide` / `soun` / timed-text) track out of a `moov`
/// into a [`TrackHeader`]. The single-track [`parse_header`] reads only the first
/// `trak`; this walks them all (what an A/V `.mp4` carries). Tracks with an
/// unrecognized handler, or whose sample entry names a codec we do not read
/// (`tx3g` / `wvtt` / `stpp` text, `c608` / `c708` captions, and the video codecs
/// [`parse_video_entry`] handles are read, others decline) are skipped, not
/// errors; a malformed video / audio track fails the parse. Errors if no track is
/// forwardable.
pub(crate) fn parse_all_tracks(data: &[u8]) -> Result<Vec<TrackHeader>, G2gError> {
    parse_leading_tracks(data, usize::MAX)
}

pub(crate) fn parse_first_track(data: &[u8]) -> Result<TrackHeader, G2gError> {
    parse_leading_tracks(data, 1).map(|mut tracks| tracks.remove(0))
}

fn parse_leading_tracks(data: &[u8], trak_count: usize) -> Result<Vec<TrackHeader>, G2gError> {
    let moov = find_box(data, b"moov").ok_or(G2gError::CapsMismatch)?;
    // mvhd lays out its version and timescale the way mdhd does
    let movie_timescale = find_box(moov, b"mvhd")
        .and_then(|mvhd| read_mdhd(mvhd).ok())
        .map(|header| header.timescale);
    let gapless = itunes_gapless(moov);
    let mut tracks = Vec::new();
    let mut needs_tiles = Vec::new();
    let traks = boxes(moov).filter(|(kind, _)| *kind == b"trak");
    for (_, trak) in traks.take(trak_count) {
        if let Some(mut header) = parse_trak(trak)? {
            if sample_entries(trak)
                .is_some_and(|entries| has_format(entries, &HEVC_TILE_BASE_SAMPLE_ENTRIES))
            {
                needs_tiles.push(header.track_id);
            }
            header.trex_defaults = trex_defaults(moov, header.track_id);
            let mdia = find_box(trak, b"mdia").ok_or(G2gError::CapsMismatch)?;
            let stbl = find_path(mdia, &[b"minf", b"stbl"]).ok_or(G2gError::CapsMismatch)?;
            // gst's qtdemux moves a track's segment by the shift its samples take, so A/V stay in sync
            let shift = composition_shift(stbl, declared_media_duration(mdia)?)?;
            header.media_start = header.media_start.saturating_add(shift);
            let edits: Vec<Edit> = edit_list(trak)
                .into_iter()
                .map(|edit| Edit {
                    media_time: match edit.media_time {
                        media_time if media_time >= 0 => media_time.saturating_add_unsigned(shift),
                        empty => empty,
                    },
                    ..edit
                })
                .collect();
            if let Some(movie) = movie_timescale {
                header.delay_ns = ticks_to_ns(leading_empty_ticks(&edits), movie);
            }
            let spans =
                movie_timescale.and_then(|movie| presented_spans(&edits, movie, header.timescale));
            let is_video = matches!(header.kind, TrackKind::Video { .. });
            let is_audio = matches!(header.kind, TrackKind::Audio { .. });
            let replayed = movie_timescale
                .filter(|_| spans.is_none() && (is_video || is_audio))
                .and_then(|movie| replayed_edits(&edits, movie, header.timescale));
            if let Some(spans) = spans {
                header.media_stop = spans.last().map(|span| span.end);
                header.edit_gaps = edit_gaps(&spans, header.timescale);
                if let Some(movie) = movie_timescale.filter(|_| is_audio) {
                    // an edit's length is in movie ticks, often whole milliseconds, so it ends up to one of them away from the media
                    let movie_tick = u64::from(header.timescale.div_ceil(movie));
                    let media_end = stts_duration(stbl)?;
                    header.media_stop = header.media_stop.map(|stop| {
                        if stop.abs_diff(media_end) < movie_tick {
                            media_end
                        } else {
                            stop
                        }
                    });
                }
            } else if let Some((replayed, stop)) = replayed.and_then(|replayed| {
                let stop = replayed_media_stop(header.media_start, &replayed)?;
                Some((replayed, stop))
            }) {
                header.media_stop = Some(stop);
                header.replayed_edits = replayed;
            }
            // iTunes writes an AAC encoder's priming and padding as metadata instead of an edit list
            if let Some(presented) = gapless.clone().filter(|_| is_audio && edits.is_empty()) {
                header.media_start = presented.start.saturating_add(shift);
                header.media_stop = Some(presented.end.saturating_add(shift));
            }
            tracks.push(header);
        }
    }
    // an hvc2 track's samples and an hvt1 track's samples form pictures only together
    let track_ids: Vec<u32> = tracks.iter().map(|track| track.track_id).collect();
    let tile_bases: Vec<u32> = tracks.iter().filter_map(|track| track.tile_base).collect();
    tracks.retain(|track| match track.kind {
        TrackKind::Video {
            codec: VideoCodec::H265Tile,
            ..
        } => track
            .tile_base
            .is_some_and(|base| track_ids.contains(&base)),
        _ => !needs_tiles.contains(&track.track_id) || tile_bases.contains(&track.track_id),
    });
    if tracks.is_empty() {
        return Err(G2gError::CapsMismatch);
    }
    Ok(tracks)
}

/// Parse one `trak`. Returns `None` for a handler we do not forward (skip it),
/// `Err` for a malformed video / audio track.
fn parse_trak(trak: &[u8]) -> Result<Option<TrackHeader>, G2gError> {
    let TrackHeaderBox {
        track_id,
        width,
        height,
        orientation,
    } = read_tkhd(find_box(trak, b"tkhd").ok_or(G2gError::CapsMismatch)?)?;
    let mdia = find_box(trak, b"mdia").ok_or(G2gError::CapsMismatch)?;
    let MediaHeaderBox {
        timescale,
        language,
        ..
    } = read_mdhd(find_box(mdia, b"mdhd").ok_or(G2gError::CapsMismatch)?)?;

    // hdlr handler_type at payload offset 8 (4 version/flags + 4 pre_defined)
    // selects how to read the sample entry.
    let hdlr = find_box(mdia, b"hdlr").ok_or(G2gError::CapsMismatch)?;
    let handler = hdlr.get(8..12).ok_or(G2gError::CapsMismatch)?;

    let stbl = find_path(mdia, &[b"minf", b"stbl"]).ok_or(G2gError::CapsMismatch)?;
    let stsd = find_box(stbl, b"stsd").ok_or(G2gError::CapsMismatch)?;
    let entries = stsd.get(8..).ok_or(G2gError::CapsMismatch)?;

    let clean_aperture = match handler {
        b"vide" | b"pict" => clean_aperture(entries),
        _ => None,
    };
    let mut tags = track_tags(trak, language, orientation);
    if handler == b"vide" {
        for tag in visual_entry_children(entries)
            .map(crate::spherical::spherical_video_tags)
            .unwrap_or_default()
        {
            tags.push(tag);
        }
    }
    let (kind, cenc) = match handler {
        // A video sample entry we have no reader for is skipped like an unknown
        // handler: one unsupported track must not fail the whole file.
        // `pict` is a HEIF / AVIF image sequence, coded like a video track
        b"vide" | b"pict" => match parse_video_entry(entries, width, height)? {
            Some(entry) => entry,
            None => return Ok(None),
        },
        b"soun" => match parse_audio_entry(entries, timescale)? {
            Some(entry) => entry,
            None => return Ok(None),
        },
        // A subtitle / timed-text handler (`text` = 3GPP/QuickTime timed text,
        // `sbtl` / `subt` = MP4 / ISO subtitle). Forwarded only when its sample
        // entry is one we de-frame (`tx3g`); an unrecognized text codec is skipped.
        b"text" | b"sbtl" | b"subt" => match parse_text_entry(entries) {
            Some(kind) => (kind, None),
            None => return Ok(None),
        },
        // A closed-caption handler (`clcp`), whose sample entry names the caption
        // carriage: `c608` / `c708` are read, anything else is skipped.
        b"clcp" => match parse_cc_entry(entries) {
            Some(kind) => (kind, None),
            None => return Ok(None),
        },
        b"meta" if is_onvif_metadata_entry(entries) => (TrackKind::OnvifMetadata, None),
        _ => return Ok(None), // hint / other metadata / unknown handler: not forwarded
    };
    Ok(Some(TrackHeader {
        track_id,
        timescale,
        kind,
        cenc: cenc_track(cenc, stbl)?,
        tags,
        media_start: edit_media_start(&edit_list(trak)),
        delay_ns: 0,
        media_stop: None,
        edit_gaps: Vec::new(),
        replayed_edits: Vec::new(),
        trex_defaults: SampleDefaults::default(),
        clean_aperture,
        grid_tile: None,
        tile_base: tile_base_track(trak, entries),
        is_enhancement_layer: find_path(trak, &[b"tref", b"vdep"]).is_some()
            && visual_entry_children(entries)
                .and_then(DolbyVisionConfig::from_sample_entry_children)
                .is_some_and(|config| config.is_enhancement_track()),
        composition_shift: 0,
    }))
}

// the boxes in the first sample entry behind the fields every visual entry has
fn visual_entry_children(entries: &[u8]) -> Option<&[u8]> {
    let (_, entry) = boxes(entries).next()?;
    entry.get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)
}

// ISO/IEC 14496-15 10.4.1: the tbas reference of an hvt1 track names the track with its parameter sets
fn tile_base_track(trak: &[u8], entries: &[u8]) -> Option<u32> {
    if !has_format(entries, &[b"hvt1"]) {
        return None;
    }
    be32(find_path(trak, &[b"tref", b"tbas"])?, 0).ok()
}

// gst's qtdemux leaves an unturned track without an image-orientation tag
fn track_tags(trak: &[u8], language: Option<String>, orientation: Option<Orientation>) -> TagList {
    let mut tags = parse_ilst_tags(trak);
    if let Some(code) = language {
        tags.push(Tag::Language(code));
    }
    if let Some(turned) = orientation.filter(|turn| *turn != Orientation::Identity) {
        tags.push(Tag::ImageOrientation(turned));
    }
    tags
}

// trex payload: version/flags, track_ID, sample description index, then the defaults
const TREX_TRACK_ID_AT: usize = 4;
const TREX_DURATION_AT: usize = 12;
const TREX_SIZE_AT: usize = 16;
const TREX_FLAGS_AT: usize = 20;

pub(crate) fn trex_defaults(moov: &[u8], track_id: u32) -> SampleDefaults {
    let Some(mvex) = find_box(moov, b"mvex") else {
        return SampleDefaults::default();
    };
    boxes(mvex)
        .filter(|(kind, _)| *kind == b"trex")
        .find(|(_, trex)| be32(trex, TREX_TRACK_ID_AT).ok() == Some(track_id))
        .and_then(|(_, trex)| {
            Some(SampleDefaults {
                duration: be32(trex, TREX_DURATION_AT).ok()?,
                size: be32(trex, TREX_SIZE_AT).ok()?,
                flags: Some(be32(trex, TREX_FLAGS_AT).ok()?),
            })
        })
        .unwrap_or_default()
}

/// The `media_time` of a `trak`'s first media edit (`edts/elst`), in media
/// timescale ticks: where its presentation starts, which is how MP4 records an
/// encoder's priming. `0` for no edit list, no media edit (an empty edit,
/// `media_time` -1, is a presentation delay, not a trim), or a malformed box: the
/// edit list is untrusted, so anything unreadable falls back to presenting from
/// the start.
pub(crate) fn edit_media_start(edits: &[Edit]) -> u64 {
    edits
        .iter()
        .find(|edit| edit.media_time >= 0)
        .map_or(0, |edit| edit.media_time as u64)
}

// movie timescale
fn leading_empty_ticks(edits: &[Edit]) -> u64 {
    edits
        .iter()
        .take_while(|edit| edit.media_time < 0)
        .fold(0, |total, edit| total.saturating_add(edit.segment_duration))
}

// The media spans the edits after the leading empty ones present, in media
// ticks. `None` unless each is a media edit with a duration that starts at or
// after the end of the one before: a zero segment_duration is a fragmented
// file's "until the end".
fn presented_spans(
    edits: &[Edit],
    movie_timescale: u32,
    media_timescale: u32,
) -> Option<Vec<Range<u64>>> {
    let mut spans: Vec<Range<u64>> = Vec::new();
    for edit in edits.iter().skip_while(|edit| edit.media_time < 0) {
        let media_time = u64::try_from(edit.media_time).ok()?;
        if edit.segment_duration == 0 {
            return None;
        }
        let duration = segment_media_ticks(edit, movie_timescale, media_timescale)?;
        let end = media_time.checked_add(duration)?;
        if spans.last().is_some_and(|last| media_time < last.end) {
            return None;
        }
        spans.push(media_time..end);
    }
    (!spans.is_empty()).then_some(spans)
}

// segment_duration counts movie ticks, rounded to the nearest media tick
fn segment_media_ticks(edit: &Edit, movie_timescale: u32, media_timescale: u32) -> Option<u64> {
    let duration = (u128::from(edit.segment_duration) * u128::from(media_timescale)
        + u128::from(movie_timescale / 2))
    .checked_div(u128::from(movie_timescale))?;
    u64::try_from(duration).ok()
}

// The media edits after the leading empty ones, laid out one after another,
// for a list presented_spans cannot read because an edit goes back in the media.
fn replayed_edits(
    edits: &[Edit],
    movie_timescale: u32,
    media_timescale: u32,
) -> Option<Vec<ReplayedEdit>> {
    let mut replayed: Vec<ReplayedEdit> = Vec::new();
    let mut presented_from = 0u64;
    for edit in edits.iter().skip_while(|edit| edit.media_time < 0) {
        let media_time = u64::try_from(edit.media_time).ok()?;
        let duration = segment_media_ticks(edit, movie_timescale, media_timescale)
            .filter(|duration| *duration > 0)?;
        replayed.push(ReplayedEdit {
            presented_from,
            media: media_time..media_time.checked_add(duration)?,
        });
        presented_from = presented_from.checked_add(duration)?;
    }
    (!replayed.is_empty()).then_some(replayed)
}

fn replayed_media_stop(media_start: u64, replayed: &[ReplayedEdit]) -> Option<u64> {
    let last = replayed.last()?;
    media_start
        .checked_add(last.presented_from)?
        .checked_add(last.media.end - last.media.start)
}

fn edit_gaps(spans: &[Range<u64>], timescale: u32) -> Vec<EditGap> {
    let mut gaps = Vec::new();
    let mut earlier_gaps_ns = 0;
    for pair in spans.windows(2) {
        let media_ns = ticks_to_ns(pair[0].end, timescale)..ticks_to_ns(pair[1].start, timescale);
        if media_ns.is_empty() {
            continue;
        }
        let gap_ns = media_ns.end - media_ns.start;
        gaps.push(EditGap {
            media_ns,
            earlier_gaps_ns,
        });
        earlier_gaps_ns += gap_ns;
    }
    gaps
}

#[derive(Debug)]
pub(crate) struct Edit {
    // movie timescale ticks
    segment_duration: u64,
    // media timescale ticks, -1 for an empty edit
    media_time: i64,
}

// the entries that fit the box, as ffmpeg reads them, none when it is missing or malformed
pub(crate) fn edit_list(trak: &[u8]) -> Vec<Edit> {
    let Some(elst) = find_path(trak, &[b"edts", b"elst"]) else {
        return Vec::new();
    };
    let Ok(entry_count) = be32(elst, 4) else {
        return Vec::new();
    };
    // v0: u32 segment_duration + i32 media_time; v1: u64 + i64, each then a
    // 32-bit rate. The entries start after version/flags (4) and entry_count (4).
    let version_1 = match elst.first() {
        Some(0) => false,
        Some(1) => true,
        _ => return Vec::new(),
    };
    let entry_len = if version_1 { 20 } else { 12 };
    let read_entry = |at: usize| {
        Some(if version_1 {
            Edit {
                segment_duration: be64(elst, at).ok()?,
                media_time: be64(elst, at + 8).ok()? as i64,
            }
        } else {
            Edit {
                segment_duration: u64::from(be32(elst, at).ok()?),
                media_time: i64::from(be32(elst, at + 4).ok()? as i32),
            }
        })
    };
    (0..entry_count as usize)
        .map_while(|index| read_entry(8 + index * entry_len))
        .collect()
}

// visual sample entry: the fixed fields before its child boxes
pub(crate) const VISUAL_SAMPLE_ENTRY_CHILDREN_AT: usize = 78;

// the first sample entry's `clap` against the entry's own size, None for no box or one that cuts nothing
// pasp holds hSpacing then vSpacing, a pixel's relative width and height
fn pixel_aspect(entry: &[u8]) -> PixelAspect {
    entry
        .get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)
        .and_then(|children| find_entry_child(children, b"pasp"))
        .map_or(PixelAspect::Any, pasp_pixel_aspect)
}

pub(crate) fn pasp_pixel_aspect(pasp: &[u8]) -> PixelAspect {
    let spacing = be32(pasp, 0).ok().zip(be32(pasp, 4).ok());
    spacing
        .and_then(|(horizontal, vertical)| AspectRatio::new(horizontal, vertical))
        .map_or(PixelAspect::Any, PixelAspect::Exact)
}

fn first_entry_pixel_aspect(entries: &[u8]) -> PixelAspect {
    boxes(entries)
        .next()
        .map_or(PixelAspect::Any, |(_, entry)| pixel_aspect(entry))
}

fn sample_entry_colorimetry(entry: &[u8]) -> Colorimetry {
    entry
        .get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)
        .and_then(stated_colorimetry)
        .unwrap_or(Colorimetry::UNKNOWN)
}

fn first_entry_colorimetry(entries: &[u8]) -> Colorimetry {
    boxes(entries)
        .next()
        .map_or(Colorimetry::UNKNOWN, |(_, entry)| {
            sample_entry_colorimetry(entry)
        })
}

// None for sample entry children with no vpcC and no colr of code points
pub(crate) fn stated_colorimetry(children: &[u8]) -> Option<Colorimetry> {
    let colr = boxes(children)
        .find_map(|(kind, colr)| (kind == b"colr").then(|| colr_colorimetry(colr)).flatten());
    let vpcc = find_entry_child(children, b"vpcC").and_then(vpcc_colorimetry);
    match (colr, vpcc) {
        // ISO/IEC 14496-12: a colr counts over what the bitstream states, which a vpcC repeats
        (Some(colr), Some(vpcc)) => Some(colr.intersect(&vpcc).unwrap_or(colr)),
        (colr, vpcc) => colr.or(vpcc),
    }
}

fn vpcc_colorimetry(vpcc: &[u8]) -> Option<Colorimetry> {
    const FULL_RANGE_FLAG: u8 = 1;
    // version 0 has other fields at these places
    let [1, _, _, _, _profile, _level, depth_chroma_range, primaries, transfer, matrix, ..] = vpcc
    else {
        return None;
    };
    Some(Colorimetry::from_cicp(
        *primaries,
        *transfer,
        *matrix,
        depth_chroma_range & FULL_RANGE_FLAG != 0,
    ))
}

// None for a colr that carries an ICC profile instead of code points
pub(crate) fn colr_colorimetry(colr: &[u8]) -> Option<Colorimetry> {
    const FULL_RANGE_FLAG: u8 = 0x80;
    const CICP_UNSPECIFIED: u8 = 2;
    let (colour_type, fields) = colr.split_first_chunk::<4>()?;
    let codepoint = |index: usize| {
        be_u16(fields, index * 2)
            .map(|codepoint| u8::try_from(codepoint).unwrap_or(CICP_UNSPECIFIED))
    };
    let (primaries, transfer, matrix) = (codepoint(0)?, codepoint(1)?, codepoint(2)?);
    match colour_type {
        b"nclx" => {
            let full_range = fields.get(6)? & FULL_RANGE_FLAG != 0;
            Some(Colorimetry::from_cicp(
                primaries, transfer, matrix, full_range,
            ))
        }
        // QuickTime's form has no range
        b"nclc" => Some(Colorimetry {
            range: ColorRange::Unknown,
            ..Colorimetry::from_cicp(primaries, transfer, matrix, false)
        }),
        _ => None,
    }
}

fn clean_aperture(entries: &[u8]) -> Option<CropRectangle> {
    let (_, entry) = boxes(entries).next()?;
    let clap = find_entry_child(entry.get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)?, b"clap")?;
    let dimension = |at: usize| {
        let bytes = entry.get(at..at + 2)?;
        Some(u32::from(u16::from_be_bytes([bytes[0], bytes[1]])))
    };
    let width = dimension(VISUAL_SAMPLE_ENTRY_WIDTH_AT)?;
    let height = dimension(VISUAL_SAMPLE_ENTRY_HEIGHT_AT)?;
    match clap_rectangle(clap, width, height) {
        Ok(rectangle) => rectangle,
        Err(_) => {
            g2g_warn!(
                Target::category("qtdemux"),
                "ignored a clap box that does not fit the {width}x{height} picture"
            );
            None
        }
    }
}

// clap holds numerator and denominator pairs: aperture width, aperture height, horizontal and vertical centre offset
pub(crate) fn clap_rectangle(
    clap: &[u8],
    width: u32,
    height: u32,
) -> Result<Option<CropRectangle>, G2gError> {
    let field = |index: usize| be32(clap, index * 4).map(|value| value as i32);
    let fraction =
        |index: usize| -> Result<(i32, i32), G2gError> { Ok((field(index)?, field(index + 1)?)) };
    let (left, right) =
        clap_axis(width, fraction(0)?, fraction(4)?).ok_or(G2gError::CapsMismatch)?;
    let (top, bottom) =
        clap_axis(height, fraction(2)?, fraction(6)?).ok_or(G2gError::CapsMismatch)?;
    if left == 0 && right == 0 && top == 0 && bottom == 0 {
        return Ok(None);
    }
    Ok(Some(CropRectangle {
        left,
        top,
        width: width - left - right,
        height: height - top - bottom,
    }))
}

// the pixels one axis of the aperture cuts before and after it, each edge truncated as ffmpeg's mov_read_clap does
fn clap_axis(picture: u32, aperture: (i32, i32), offset: (i32, i32)) -> Option<(u32, u32)> {
    let (aperture_numerator, aperture_denominator) =
        (i128::from(aperture.0), i128::from(aperture.1));
    let (offset_numerator, offset_denominator) = (i128::from(offset.0), i128::from(offset.1));
    if aperture_numerator < 0 || aperture_denominator <= 0 || offset_denominator <= 0 {
        return None;
    }
    let picture = i128::from(picture);
    let denominator = 2 * aperture_denominator * offset_denominator;
    let shift = 2 * aperture_denominator * offset_numerator;
    let first = ((picture * aperture_denominator - aperture_numerator) * offset_denominator
        + shift)
        / denominator;
    let last = (((picture - 2) * aperture_denominator + aperture_numerator) * offset_denominator
        + shift)
        / denominator;
    if first < 0 || last < 0 || last > picture - 1 {
        return None;
    }
    let after = picture - 1 - last;
    if first + after >= picture {
        return None;
    }
    Some((u32::try_from(first).ok()?, u32::try_from(after).ok()?))
}

// Dolby Vision streams with no backward-compatible base layer name the codec's config under their own fourccs
const AVC_SAMPLE_ENTRIES: [&[u8; 4]; 4] = [b"avc1", b"avc3", b"dva1", b"dvav"];
const HEVC_SAMPLE_ENTRIES: [&[u8; 4]; 4] = [b"hvc1", b"hev1", b"dvh1", b"dvhe"];
const HEVC_TILE_BASE_SAMPLE_ENTRIES: [&[u8; 4]; 2] = [b"hvc2", b"hev2"];
const AVC_INTRA_SAMPLE_ENTRIES: [&[u8; 4]; 12] = [
    b"ai12", b"ai13", b"ai15", b"ai16", b"ai1p", b"ai1q", b"ai52", b"ai53", b"ai55", b"ai56",
    b"ai5p", b"ai5q",
];
const AV1_SAMPLE_ENTRIES: [&[u8; 4]; 2] = [b"av01", b"dav1"];

fn find_sample_entry<'a>(entries: &'a [u8], fourccs: &[&[u8; 4]]) -> Option<&'a [u8]> {
    fourccs.iter().find_map(|fourcc| find_box(entries, fourcc))
}

// whether the samples have one of these formats, which an encv entry has in its frma
fn has_format(entries: &[u8], fourccs: &[&[u8; 4]]) -> bool {
    let encrypted_format = || {
        let children = find_box(entries, b"encv")?.get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)?;
        find_box(find_entry_child(children, b"sinf")?, b"frma")?.get(..4)
    };
    find_sample_entry(entries, fourccs).is_some()
        || encrypted_format()
            .is_some_and(|format| fourccs.iter().any(|fourcc| fourcc.as_slice() == format))
}

// an encv entry keeps the codec config of the entry its frma names
fn encrypted_video_codec(encv: &[u8], frma: &[u8]) -> Result<(VideoCodec, Vec<Vec<u8>>), G2gError> {
    let children = encv.get(78..).ok_or(G2gError::CapsMismatch)?;
    Ok(match frma.get(0..4) {
        Some(fourcc)
            if AVC_SAMPLE_ENTRIES
                .iter()
                .any(|entry| entry.as_slice() == fourcc) =>
        {
            let avcc = find_entry_child(children, b"avcC").ok_or(G2gError::CapsMismatch)?;
            (VideoCodec::H264, parse_avcc(avcc)?.parameter_sets)
        }
        Some(fourcc)
            if HEVC_SAMPLE_ENTRIES
                .iter()
                .chain(&HEVC_TILE_BASE_SAMPLE_ENTRIES)
                .any(|entry| entry.as_slice() == fourcc) =>
        {
            let hvcc = find_entry_child(children, b"hvcC").ok_or(G2gError::CapsMismatch)?;
            (VideoCodec::H265, parse_hvcc(hvcc)?.parameter_sets)
        }
        Some(b"hvt1") => (VideoCodec::H265Tile, Vec::new()),
        Some(b"av01") => (VideoCodec::Av1, parse_av1c_config(encv)?),
        Some(b"vp08") => (VideoCodec::Vp8, Vec::new()),
        Some(b"vp09") => (VideoCodec::Vp9, Vec::new()),
        _ => return Err(G2gError::CapsMismatch),
    })
}

/// The out-of-band config from an `av01` sample entry's `av1C` record:
/// the trailing configOBUs (typically the sequence header), verbatim, as the
/// one "parameter set". Samples are plain low-overhead OBUs, so an empty
/// configOBUs just means the sequence header rides in-band.
fn parse_av1c_config(av01: &[u8]) -> Result<Vec<Vec<u8>>, G2gError> {
    let children = av01.get(78..).ok_or(G2gError::CapsMismatch)?;
    let av1c = find_entry_child(children, b"av1C").ok_or(G2gError::CapsMismatch)?;
    // marker/version, profile/level, tier/depth flags, delay byte: 4 fixed
    // bytes, then configOBUs.
    let config = av1c.get(4..).unwrap_or_default();
    Ok(if config.is_empty() {
        Vec::new()
    } else {
        Vec::from([config.to_vec()])
    })
}

fn parse_av2c_config(av02: &[u8]) -> Result<Vec<Vec<u8>>, G2gError> {
    let children = av02
        .get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)
        .ok_or(G2gError::CapsMismatch)?;
    let av2c = find_entry_child(children, b"av2C").ok_or(G2gError::CapsMismatch)?;
    crate::av2obu::parse_decoder_config_record(av2c)
}

// `vvi1` leaves parameter sets in the samples, `vvc1` keeps them all in the vvcC
fn find_vvc_entry(entries: &[u8]) -> Option<&[u8]> {
    find_box(entries, b"vvc1").or_else(|| find_box(entries, b"vvi1"))
}

// vvcC is a full box, the record follows its version and flags
fn vvc_entry_param_sets(entry: &[u8]) -> Result<Vec<Vec<u8>>, G2gError> {
    let children = entry.get(78..).ok_or(G2gError::CapsMismatch)?;
    let vvcc = find_entry_child(children, b"vvcC").ok_or(G2gError::CapsMismatch)?;
    let record = vvcc.get(4..).ok_or(G2gError::CapsMismatch)?;
    Ok(crate::annexb::parse_vvcc(record)?.parameter_sets)
}

/// Read a video sample entry (`avc1` / `avc3` / `hvc1` / `hev1` / `vvc1` / `vvi1` / `mp4v` / `av01` / `av02` /
/// `vp08` / `vp09` / `jpeg`, or the encrypted `encv`)
/// into a [`TrackKind::Video`] plus the cbcs `cenc` defaults for an encrypted
/// track. An `encv` carries the original codec config (`avcC` / `hvcC`) alongside
/// a `sinf` (original format + `cbcs` scheme + `tenc`), the same shape
/// [`parse_header`] reads. Returns `None` for an entry that is well-formed but
/// names a codec with no reader here (VP6 in MOV, say), so that track is
/// skipped; malformed entry data is still an error.
fn parse_video_entry(
    entries: &[u8],
    width: u32,
    height: u32,
) -> Result<Option<(TrackKind, Option<CencDefaults>)>, G2gError> {
    // ahead of a clear entry, so ciphertext never decodes as clear
    let (codec, param_sets, cenc) = if let Some(encv) = find_box(entries, b"encv") {
        let children = encv.get(78..).ok_or(G2gError::CapsMismatch)?;
        let sinf = find_entry_child(children, b"sinf").ok_or(G2gError::CapsMismatch)?;
        let cenc = parse_sinf(sinf)?;
        let frma = find_box(sinf, b"frma").ok_or(G2gError::CapsMismatch)?;
        let (codec, param_sets) = encrypted_video_codec(encv, frma)?;
        (codec, param_sets, Some(cenc))
    } else if let Some(avc1) = find_sample_entry(entries, &AVC_SAMPLE_ENTRIES) {
        let children = avc1.get(78..).ok_or(G2gError::CapsMismatch)?;
        let avcc = find_entry_child(children, b"avcC").ok_or(G2gError::CapsMismatch)?;
        (VideoCodec::H264, parse_avcc(avcc)?.parameter_sets, None)
    } else if let Some(entry) = find_sample_entry(entries, &AVC_INTRA_SAMPLE_ENTRIES) {
        return Ok(Some((avc_intra_track(entry)?, None)));
    } else if let Some(hvc1) = find_sample_entry(entries, &HEVC_SAMPLE_ENTRIES)
        .or_else(|| find_sample_entry(entries, &HEVC_TILE_BASE_SAMPLE_ENTRIES))
    {
        let children = hvc1.get(78..).ok_or(G2gError::CapsMismatch)?;
        let hvcc = find_entry_child(children, b"hvcC").ok_or(G2gError::CapsMismatch)?;
        (VideoCodec::H265, parse_hvcc(hvcc)?.parameter_sets, None)
    } else if find_box(entries, b"hvt1").is_some() {
        (VideoCodec::H265Tile, Vec::new(), None)
    } else if let Some(vvc1) = find_vvc_entry(entries) {
        (VideoCodec::H266, vvc_entry_param_sets(vvc1)?, None)
    } else if find_box(entries, b"vp08").is_some() {
        (VideoCodec::Vp8, Vec::new(), None)
    } else if find_box(entries, b"vp09").is_some() {
        (VideoCodec::Vp9, Vec::new(), None)
    } else if find_box(entries, b"jpeg")
        .or_else(|| find_box(entries, b"AVDJ"))
        .is_some()
    {
        (VideoCodec::Mjpeg, Vec::new(), None)
    } else if let Some(mp4v) = find_box(entries, b"mp4v") {
        match mp4v_codec(mp4v)? {
            Some((codec, sets)) => (codec, sets, None),
            // a valid entry we have no reader for
            None => return Ok(None),
        }
    } else if let Some(av01) = find_sample_entry(entries, &AV1_SAMPLE_ENTRIES) {
        (VideoCodec::Av1, parse_av1c_config(av01)?, None)
    } else if let Some(av02) = find_box(entries, b"av02") {
        (VideoCodec::Av2, parse_av2c_config(av02)?, None)
    } else if let Some((fourcc, entry)) =
        boxes(entries).find(|(fourcc, _)| matches!(*fourcc, b"uncv" | b"resv"))
    {
        return match uncv_track(fourcc, entry)? {
            Some(kind) => Ok(Some((kind, None))),
            None => Ok(unread_video_entry(entries, width, height)),
        };
    } else if let Some(codec) = boxes(entries).find_map(|(fourcc, _)| mezzanine_codec(*fourcc)) {
        (codec, Vec::new(), None)
    } else if boxes(entries).any(|(fourcc, _)| is_quicktime_mpeg_video(fourcc)) {
        (VideoCodec::Mpeg2, Vec::new(), None)
    } else if let Some((format, entry)) = boxes(entries).find_map(|(fourcc, entry)| {
        Some((crate::uncompressedvideo::raw_video_format(*fourcc)?, entry))
    }) {
        return Ok(Some((
            raw_video_track(format, RawVideoStorage::Tight, None, entry)?,
            None,
        )));
    } else if let Some((format, storage, entry)) = find_box(entries, b"raw ").and_then(|entry| {
        let depth = entry.get(VISUAL_SAMPLE_ENTRY_DEPTH_AT..VISUAL_SAMPLE_ENTRY_DEPTH_AT + 2)?;
        let (format, storage) = quicktime_raw_video(u16::from_be_bytes([depth[0], depth[1]]))?;
        Some((format, storage, entry))
    }) {
        return Ok(Some((raw_video_track(format, storage, None, entry)?, None)));
    } else if visual_sample_entry(entries) {
        // A well-formed VisualSampleEntry naming a codec we do not read: decline
        // so the rest of the file still demuxes.
        return Ok(unread_video_entry(entries, width, height));
    } else {
        return Err(G2gError::CapsMismatch);
    };
    Ok(Some((
        TrackKind::Video {
            codec,
            width,
            height,
            pixel_aspect: first_entry_pixel_aspect(entries),
            colorimetry: first_entry_colorimetry(entries),
            param_sets,
            stored_as_annexb: false,
        },
        cenc,
    )))
}

fn avc_intra_track(entry: &[u8]) -> Result<TrackKind, G2gError> {
    let (width, height) = entry_dimensions(entry)?;
    Ok(TrackKind::Video {
        codec: VideoCodec::H264,
        width,
        height,
        pixel_aspect: pixel_aspect(entry),
        colorimetry: sample_entry_colorimetry(entry),
        param_sets: Vec::new(),
        stored_as_annexb: true,
    })
}

// ISO/IEC 14496-1 objectTypeIndication values of an `mp4v` entry's decoder config
pub(crate) const MPEG4_VISUAL_OBJECT_TYPE: u8 = 0x20;
// the simple, main, SNR, spatial, high and 4:2:2 profiles
const MPEG2_VISUAL_OBJECT_TYPES: core::ops::RangeInclusive<u8> = 0x60..=0x65;
const MPEG1_VISUAL_OBJECT_TYPE: u8 = 0x6A;

// a sample entry's codec and the config blobs it carries out of band
type EntryCodec = (VideoCodec, Vec<Vec<u8>>);

// None for an objectTypeIndication g2g has no codec for (ffmpeg writes MJPEG-in-MP4 as 0x6C)
fn mp4v_codec(mp4v: &[u8]) -> Result<Option<EntryCodec>, G2gError> {
    let children = mp4v
        .get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)
        .ok_or(G2gError::CapsMismatch)?;
    let esds = find_entry_child(children, b"esds").ok_or(G2gError::CapsMismatch)?;
    let (object_type, decoder_config) = parse_esds_decoder_config(esds)?;
    let codec = match object_type {
        MPEG4_VISUAL_OBJECT_TYPE => VideoCodec::Mpeg4Part2,
        // one codec in g2g, as one decoder plays both
        MPEG1_VISUAL_OBJECT_TYPE => VideoCodec::Mpeg2,
        object_type if MPEG2_VISUAL_OBJECT_TYPES.contains(&object_type) => VideoCodec::Mpeg2,
        _ => return Ok(None),
    };
    // the VOL or sequence header, empty when the stream carries it in-band
    let sets = match decoder_config.is_empty() {
        true => Vec::new(),
        false => Vec::from([decoder_config]),
    };
    Ok(Some((codec, sets)))
}

// the intra-only editing codecs, each frame decodable alone
fn mezzanine_codec(fourcc: [u8; 4]) -> Option<VideoCodec> {
    if let Some(variant) = ProResVariant::from_fourcc(fourcc) {
        return Some(VideoCodec::ProRes { variant });
    }
    matches!(&fourcc, b"AVdn" | b"AVdh").then_some(VideoCodec::DnxHd)
}

// MPEG-1 and MPEG-2 have one codec in g2g, as one decoder plays both
fn is_quicktime_mpeg_video(fourcc: &[u8; 4]) -> bool {
    // the QuickTime tags of libavformat's isom_tags.c: MPEG-1, camcorder MPEG-2 and Avid IMX, HDV, IMX, XDCAM
    matches!(
        fourcc,
        b"mpeg" | b"mpg1" | b"m1v " | b"m1v1" | b"mp1v" | b"m2v1" | b"mpg2" | b"mp2v" | b"AVmp"
            | [b'h', b'd', b'v', b'1'..=b'9' | b'a']
            | [b'm', b'x', b'3'..=b'5', b'n' | b'p']
            | [b'x', b'd', b'v', b'1'..=b'9' | b'a'..=b'f']
            | [b'x', b'd', b'5', b'1' | b'4' | b'5' | b'9' | b'a'..=b'f']
            | b"xdhd"
            | b"xdh2"
    )
}

// VisualSampleEntry: reserved, data_reference_index and pre_defined fields, then width and height
const VISUAL_SAMPLE_ENTRY_WIDTH_AT: usize = 24;
const VISUAL_SAMPLE_ENTRY_HEIGHT_AT: usize = 26;
// past the resolutions, frame count and 32-byte compressor name
const VISUAL_SAMPLE_ENTRY_DEPTH_AT: usize = 74;

fn uncv_track(fourcc: &[u8; 4], entry: &[u8]) -> Result<Option<TrackKind>, G2gError> {
    let children = entry
        .get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..)
        .ok_or(G2gError::CapsMismatch)?;
    let Some(frames) = crate::uncv::parse_sample_entry(fourcc, children)? else {
        return Ok(None);
    };
    let (width, height) = entry_dimensions(entry)?;
    let storage = match frames.storage {
        RawVideoStorage::AlignedRows {
            row_align,
            plane_order: None,
            bit_packed: false,
            row_interleaved: false,
        } if aligned_rows_are_tight(frames.format, width, height, row_align)
            .ok_or(G2gError::CapsMismatch)? =>
        {
            RawVideoStorage::Tight
        }
        storage => storage,
    };
    // Compressed layouts can only be repacked after a decompressor restores the bytes.
    if frames.compression.is_some() && storage != RawVideoStorage::Tight {
        return Ok(None);
    }
    raw_video_track(frames.format, storage, frames.compression, entry).map(Some)
}

pub(crate) fn entry_dimensions(entry: &[u8]) -> Result<(u32, u32), G2gError> {
    let dimension = |at: usize| -> Result<u32, G2gError> {
        let bytes = entry.get(at..at + 2).ok_or(G2gError::CapsMismatch)?;
        match u16::from_be_bytes([bytes[0], bytes[1]]) {
            0 => Err(G2gError::CapsMismatch),
            pixels => Ok(u32::from(pixels)),
        }
    };
    Ok((
        dimension(VISUAL_SAMPLE_ENTRY_WIDTH_AT)?,
        dimension(VISUAL_SAMPLE_ENTRY_HEIGHT_AT)?,
    ))
}

fn raw_video_track(
    format: RawVideoFormat,
    storage: RawVideoStorage,
    compression: Option<LosslessCompression>,
    entry: &[u8],
) -> Result<TrackKind, G2gError> {
    let (width, height) = entry_dimensions(entry)?;
    Ok(TrackKind::RawVideo {
        format,
        width,
        height,
        pixel_aspect: pixel_aspect(entry),
        colorimetry: sample_entry_colorimetry(entry),
        storage,
        compression,
    })
}

// Repack the sample, leaving short legacy samples for the demuxer to drop.
fn raw_video_sample(stored: &[u8], framing: RawVideoFraming) -> Option<Vec<u8>> {
    let RawVideoFraming {
        format,
        storage,
        width,
        height,
    } = framing;
    copy_raw_video_frame(format, storage, width, height, stored).or_else(|| {
        if matches!(
            storage,
            RawVideoStorage::AlignedRows { .. }
                | RawVideoStorage::MixedChromaRows(_)
                | RawVideoStorage::PackedYuv422Rows { .. }
        ) {
            g2g_warn!(
                Target::category("qtdemux"),
                "dropped a {}-byte {} sample with invalid storage for {width}x{height} pixels",
                stored.len(),
                format.gst_name()
            );
            return None;
        }
        Some(stored.to_vec())
    })
}

#[derive(Debug, Clone, Copy)]
struct RawVideoFraming {
    format: RawVideoFormat,
    storage: RawVideoStorage,
    width: u32,
    height: u32,
}

// a sample entry no reader here takes goes on under its fourcc, its whole entry leading the samples
#[cfg(feature = "ffmpeg-long-tail")]
fn unread_video_entry(
    entries: &[u8],
    width: u32,
    height: u32,
) -> Option<(TrackKind, Option<CencDefaults>)> {
    let (fourcc, payload) = boxes(entries).next()?;
    let kind = TrackKind::Video {
        codec: VideoCodec::Tagged(mov_tag(fourcc)),
        width,
        height,
        pixel_aspect: pixel_aspect(payload),
        colorimetry: sample_entry_colorimetry(payload),
        param_sets: Vec::from([crate::mp4box::mp4_box(fourcc, payload)]),
        stored_as_annexb: false,
    };
    Some((kind, None))
}

#[cfg(not(feature = "ffmpeg-long-tail"))]
fn unread_video_entry(
    _entries: &[u8],
    _width: u32,
    _height: u32,
) -> Option<(TrackKind, Option<CencDefaults>)> {
    None
}

#[cfg(feature = "ffmpeg-long-tail")]
fn mov_tag(fourcc: &[u8; 4]) -> g2g_core::CodecTag {
    g2g_core::CodecTag {
        namespace: g2g_core::TagNamespace::Mov,
        tag: u32::from_le_bytes(*fourcc),
    }
}

// a sound description that does not parse leaves the track skipped, as before tagged codecs
#[cfg(feature = "ffmpeg-long-tail")]
fn unread_audio_entry(
    entries: &[u8],
    timescale: u32,
) -> Result<Option<(TrackKind, Option<CencDefaults>)>, G2gError> {
    let Some((fourcc, payload)) = boxes(entries).next() else {
        return Ok(None);
    };
    let tag = mov_tag(fourcc);
    let Ok(description) = SoundDescription::parse(payload, tag.tag) else {
        return Ok(None);
    };
    // TS 102 366 F.4 and F.6: an AC-3 or E-AC-3 entry's channel count is ignored for its dac3 or dec3
    let declared_channels = ac3_specific_channels(fourcc, payload).or_else(|| {
        u8::try_from(description.channels)
            .ok()
            .filter(|channels| *channels > 0)
    });
    let Some(channels) = declared_channels else {
        return Ok(None);
    };
    let kind = TrackKind::Audio {
        format: AudioFormat::Tagged(tag),
        channels,
        sample_rate: match description.sample_rate {
            0 => timescale,
            rate => rate,
        },
        config: crate::mp4box::mp4_box(fourcc, payload),
        stored_pcm: None,
    };
    Ok(Some((kind, None)))
}

fn find_sound_entry_child<'a>(children: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    // QuickTime nests the codec config in a `wave` box
    find_entry_child(children, kind).or_else(|| find_path(children, &[b"wave", kind]))
}

fn ac3_specific_channels(fourcc: &[u8; 4], entry: &[u8]) -> Option<u8> {
    let children = entry.get(sound_entry_children_at(entry).ok()?..)?;
    let mut br = match fourcc {
        b"ac-3" => {
            let mut br = crate::annexb::BitReader::new(find_sound_entry_child(children, b"dac3")?);
            br.skip_bits(2 + 5 + 3)?; // fscod, bsid, bsmod
            br
        }
        b"ec-3" => {
            let mut br = crate::annexb::BitReader::new(find_sound_entry_child(children, b"dec3")?);
            br.skip_bits(13)?; // data_rate
            br.skip_bits(3)?; // num_ind_sub, whose first substream is the program decoders output
            br.skip_bits(2 + 5 + 1 + 1 + 3)?; // fscod, bsid, reserved, asvc, bsmod
            br
        }
        _ => return None,
    };
    let acmod = br.read_bits(3)? as usize;
    let lfeon = br.read_bits(1)? as u8;
    let mut chan_loc = 0;
    if fourcc == b"ec-3" {
        br.skip_bits(3)?; // reserved
        if br.read_bits(4)? != 0 {
            chan_loc = br.read_bits(9)? as u16;
        }
    }
    Some(
        crate::audioframe::AC3_ACMOD_CHANNELS[acmod]
            + lfeon
            + crate::audioframe::eac3_location_channels(chan_loc),
    )
}

#[cfg(not(feature = "ffmpeg-long-tail"))]
fn unread_audio_entry(
    _entries: &[u8],
    _timescale: u32,
) -> Result<Option<(TrackKind, Option<CencDefaults>)>, G2gError> {
    Ok(None)
}

// The QuickTime sound description fields mov.c reads to cut a track into
// packets, lay out its PCM and set up its decoder. Offsets count from the entry payload.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SoundDescription {
    pub version: u16,
    pub channels: u16,
    pub sample_bits: u16,
    // 0 when the entry leaves the rate to the media timescale
    pub sample_rate: u32,
    pub samples_per_frame: u32,
    pub bytes_per_frame: u32,
    // the version 2 formatSpecificFlags, 0 for the older versions
    pub format_flags: u32,
    pub children_at: usize,
}

impl SoundDescription {
    pub(crate) fn parse(payload: &[u8], fourcc: u32) -> Result<Self, G2gError> {
        const V1_SAMPLES_PER_FRAME: usize = 28;
        const V1_BYTES_PER_FRAME: usize = 36;
        const V2_SAMPLE_RATE: usize = 32;
        const V2_CHANNELS: usize = 40;
        const V2_SAMPLE_BITS: usize = 48;
        const V2_FORMAT_FLAGS: usize = 52;
        const V2_BYTES_PER_FRAME: usize = 56;
        const V2_SAMPLES_PER_FRAME: usize = 60;
        let mut description = SoundDescription {
            version: sound_entry_u16(payload, SOUND_ENTRY_VERSION)?,
            channels: sound_entry_u16(payload, SOUND_ENTRY_CHANNELS)?,
            sample_bits: sound_entry_u16(payload, SOUND_ENTRY_SAMPLE_BITS)?,
            sample_rate: u32::from(sound_entry_u16(payload, SOUND_ENTRY_SAMPLE_RATE)?),
            samples_per_frame: 0,
            bytes_per_frame: 0,
            format_flags: 0,
            children_at: sound_entry_children_at(payload)?,
        };
        match description.version {
            1 => {
                description.samples_per_frame = be32(payload, V1_SAMPLES_PER_FRAME)?;
                description.bytes_per_frame = be32(payload, V1_BYTES_PER_FRAME)?;
            }
            SOUND_ENTRY_VERSION_2 => {
                let rate = f64::from_bits(be64(payload, V2_SAMPLE_RATE)?);
                // a NaN or out-of-range rate saturates, and a zero one falls back to the timescale
                description.sample_rate = rate as u32;
                description.channels = u16::try_from(be32(payload, V2_CHANNELS)?)
                    .map_err(|_| G2gError::CapsMismatch)?;
                description.sample_bits = u16::try_from(be32(payload, V2_SAMPLE_BITS)?)
                    .map_err(|_| G2gError::CapsMismatch)?;
                description.format_flags = be32(payload, V2_FORMAT_FLAGS)?;
                description.bytes_per_frame = be32(payload, V2_BYTES_PER_FRAME)?;
                description.samples_per_frame = be32(payload, V2_SAMPLES_PER_FRAME)?;
            }
            _ => {}
        }
        // mov.c's fixed framing for the codecs that predate version 1, which wins over the entry's
        let channels = u32::from(description.channels);
        let fixed = match &fourcc.to_le_bytes() {
            b"MAC3" => Some((6, channels.saturating_mul(2))),
            b"MAC6" => Some((6, channels)),
            b"ima4" => Some((64, channels.saturating_mul(34))),
            b"agsm" => Some((160, 33)),
            _ => None,
        };
        if let Some((samples, bytes)) = fixed {
            description.samples_per_frame = samples;
            description.bytes_per_frame = bytes;
        }
        Ok(description)
    }
}

/// Whether `entries` (an `stsd`'s sample-entry list) holds at least one entry
/// well-formed enough to be a VisualSampleEntry: a parseable box carrying its 78
/// fixed bytes. Truncated or garbage entry data is not, and fails the parse
/// rather than being silently skipped.
fn visual_sample_entry(entries: &[u8]) -> bool {
    boxes(entries).any(|(_, payload)| payload.len() >= 78)
}

fn dts_track(channels: u8, sample_rate: u32) -> TrackKind {
    TrackKind::Audio {
        format: AudioFormat::Dts,
        channels,
        sample_rate,
        config: Vec::new(),
        stored_pcm: None,
    }
}

/// Read an audio sample entry into a [`TrackKind::Audio`] plus the `cenc`
/// defaults for an encrypted track, whose `enca` entry is read as the format
/// its `frma` names. The sample rate is the media
/// timescale (matching `Mp4AudioSrc`). `None` for a well-formed entry naming a
/// codec with no reader here, so that track is skipped.
fn parse_audio_entry(
    entries: &[u8],
    timescale: u32,
) -> Result<Option<(TrackKind, Option<CencDefaults>)>, G2gError> {
    if let Some(sinf) = protected_entry_sinf(entries) {
        let (_, entry) = boxes(entries).next().ok_or(G2gError::CapsMismatch)?;
        let original: &[u8; 4] = find_box(sinf, b"frma")
            .and_then(|frma| frma.try_into().ok())
            .filter(|original: &&[u8; 4]| !matches!(*original, b"enca" | b"encv"))
            .ok_or(G2gError::CapsMismatch)?;
        let cenc = parse_sinf(sinf)?;
        let track = parse_audio_entry(&crate::mp4box::mp4_box(original, entry), timescale)?;
        return Ok(track.map(|(kind, _)| (kind, Some(cenc))));
    }
    // Opus: the `dOps` carries the same fields as an `OpusHead`, so it is
    // rebuilt into one and forwarded in-band (M791), the convention `OggDemux`
    // already uses, so the decoder trims the pre-skip and a remux keeps it. The
    // `dOps` OutputChannelCount is authoritative over the sample-entry
    // channelcount. A `dOps` that does not parse leaves the track without config
    // (playable, untrimmed) rather than failing the whole file.
    if let Some(opus) = find_box(entries, b"Opus") {
        let entry_channels = u16::from_be_bytes(
            opus.get(16..18)
                .ok_or(G2gError::CapsMismatch)?
                .try_into()
                .expect("2 bytes"),
        ) as u8;
        let config = find_box(opus.get(28..).unwrap_or(&[]), b"dOps")
            .and_then(opus_head_from_dops)
            .unwrap_or_default();
        let channels = parse_opus_head(&config)
            .map(|(c, _)| c)
            .unwrap_or(entry_channels);
        if channels == 0 {
            return Err(G2gError::CapsMismatch);
        }
        return Ok(Some((
            TrackKind::Audio {
                format: AudioFormat::Opus,
                channels,
                sample_rate: timescale,
                config,
                stored_pcm: None,
            },
            None,
        )));
    }
    if let Some((pcm, description)) = quicktime_pcm_entry(entries) {
        // a layout no AudioFormat carries skips the track, which `unsupported_pcm_layout` names
        let Ok((format, stored_pcm)) = pcm else {
            return Ok(None);
        };
        let kind = quicktime_pcm_track(format, stored_pcm, &description)?;
        return Ok(Some((kind, None)));
    }
    if let Some(vorbis) = find_box(entries, b"msVo") {
        return Ok(Some((vorbis_track(vorbis, timescale)?, None)));
    }
    for (entry_type, format) in [(b"ac-3", AudioFormat::Ac3), (b"ec-3", AudioFormat::Eac3)] {
        let Some(entry) = find_box(entries, entry_type) else {
            continue;
        };
        let channels = ac3_specific_channels(entry_type, entry).ok_or(G2gError::CapsMismatch)?;
        return Ok(Some((
            TrackKind::Audio {
                format,
                channels,
                sample_rate: timescale,
                config: Vec::new(),
                stored_pcm: None,
            },
            None,
        )));
    }
    const DTS_ENTRY_TYPES: [&[u8; 4]; 5] = [b"dtsc", b"dtsh", b"dtsl", b"dtse", b"DTS "];
    if let Some(entry) = DTS_ENTRY_TYPES
        .iter()
        .find_map(|entry_type| find_box(entries, entry_type))
    {
        return Ok(Some((
            dts_track(sound_entry_channels(entry)?, timescale),
            None,
        )));
    }
    if let Some(entry) = find_box(entries, b"ac-4") {
        let record = entry
            .get(sound_entry_children_at(entry)?..)
            .and_then(|children| find_entry_child(children, b"dac4"))
            .ok_or(G2gError::CapsMismatch)?;
        if !Ac4TrackConfig::reads_version_of(record) {
            return Ok(None);
        }
        let track = Ac4TrackConfig::from_specific_box(record).ok_or(G2gError::CapsMismatch)?;
        let entry_channels = sound_entry_u16(entry, SOUND_ENTRY_CHANNELS)?;
        let channels = track.channels.or_else(|| u8::try_from(entry_channels).ok());
        return Ok(Some((
            TrackKind::Audio {
                format: AudioFormat::Ac4,
                channels: channels.ok_or(G2gError::CapsMismatch)?,
                sample_rate: track.sample_rate,
                config: record.to_vec(),
                stored_pcm: None,
            },
            None,
        )));
    }
    if let Some(entry) = find_box(entries, b"alac") {
        let children = entry
            .get(sound_entry_children_at(entry)?..)
            .ok_or(G2gError::CapsMismatch)?;
        let payload = find_sound_entry_child(children, b"alac").ok_or(G2gError::CapsMismatch)?;
        let config = crate::mp4box::mp4_box(b"alac", payload);
        let alac = crate::alac::alac_config(&config)?;
        if alac.channels == 0 || alac.sample_rate == 0 {
            return Err(G2gError::CapsMismatch);
        }
        return Ok(Some((
            TrackKind::Audio {
                format: AudioFormat::Alac,
                channels: alac.channels,
                sample_rate: alac.sample_rate,
                config,
                stored_pcm: None,
            },
            None,
        )));
    }
    if let Some(entry) = find_box(entries, b"fLaC") {
        return Ok(Some((flac_track(entry)?, None)));
    }
    for (entry_type, format) in [
        (b"mha1", AudioFormat::MpeghRaw),
        (b"mhm1", AudioFormat::MpeghMhas),
    ] {
        if let Some(entry) = find_box(entries, entry_type) {
            return Ok(Some((mpegh_track(entry, format, timescale)?, None)));
        }
    }
    if let Some(mp3) = find_box(entries, b".mp3") {
        let channels = sound_entry_channels(mp3)?;
        return Ok(Some((
            TrackKind::Audio {
                format: AudioFormat::Mp3,
                channels,
                sample_rate: timescale,
                config: Vec::new(),
                stored_pcm: None,
            },
            None,
        )));
    }
    let Some(entry) = find_box(entries, b"mp4a") else {
        // a codec we have no reader for (ALAC, ...): skip the track
        if boxes(entries).next().is_some() {
            return unread_audio_entry(entries, timescale);
        }
        return Err(G2gError::CapsMismatch);
    };
    let declared_channels = sound_entry_channels(entry).ok();
    let children = entry
        .get(sound_entry_children_at(entry)?..)
        .ok_or(G2gError::CapsMismatch)?;
    let Some(esds) = find_sound_entry_child(children, b"esds") else {
        // gst's qtdemux builds an AAC-LC config from the entry when an old writer left out the esds
        const AAC_LC_OBJECT_TYPE: u8 = 2;
        const SEVEN_POINT_ONE_CHANNEL_CONFIG: u8 = 7;
        let channels = declared_channels.ok_or(G2gError::CapsMismatch)?;
        let channel_config = match channels {
            1..=6 => channels,
            8 => SEVEN_POINT_ONE_CHANNEL_CONFIG,
            _ => return Err(G2gError::CapsMismatch),
        };
        let sample_rate_index =
            crate::aacparse::sample_rate_index(timescale).ok_or(G2gError::CapsMismatch)?;
        let config = crate::aacparse::audio_specific_config(
            AAC_LC_OBJECT_TYPE,
            sample_rate_index,
            channel_config,
        );
        return Ok(Some((
            TrackKind::Audio {
                format: AudioFormat::Aac,
                channels,
                sample_rate: timescale,
                config: config.to_vec(),
                stored_pcm: None,
            },
            None,
        )));
    };
    let object_type = parse_esds_decoder_config(esds)?.0;
    if object_type == DTS_OBJECT_TYPE {
        let channels = declared_channels.ok_or(G2gError::CapsMismatch)?;
        return Ok(Some((dts_track(channels, timescale), None)));
    }
    if MPEG_AUDIO_OBJECT_TYPES.contains(&object_type) {
        let channels = declared_channels.ok_or(G2gError::CapsMismatch)?;
        return Ok(Some((
            TrackKind::Audio {
                format: AudioFormat::Mp3,
                channels,
                sample_rate: timescale,
                config: Vec::new(),
                stored_pcm: None,
            },
            None,
        )));
    }
    let config = parse_esds(esds)?;
    // some writers leave the sample entry's channel count at 0 and state it in the config only
    let channels = declared_channels
        .or_else(|| crate::aacparse::audio_specific_config_info(&config).map(|info| info.channels))
        .ok_or(G2gError::CapsMismatch)?;
    Ok(Some((
        TrackKind::Audio {
            format: AudioFormat::Aac,
            channels,
            sample_rate: timescale,
            config,
            stored_pcm: None,
        },
        None,
    )))
}

// SoundDescription fields, from the entry payload start
const SOUND_ENTRY_VERSION: core::ops::Range<usize> = 8..10;
const SOUND_ENTRY_CHANNELS: core::ops::Range<usize> = 16..18;
const SOUND_ENTRY_SAMPLE_BITS: core::ops::Range<usize> = 18..20;
// the integer half of the 16.16 sample rate
const SOUND_ENTRY_SAMPLE_RATE: core::ops::Range<usize> = 24..26;
// version 2 moves the real channel count, depth and rate into fields of its own
const SOUND_ENTRY_VERSION_2: u16 = 2;

fn sound_entry_u16(entry: &[u8], field: core::ops::Range<usize>) -> Result<u16, G2gError> {
    let bytes = entry.get(field).ok_or(G2gError::CapsMismatch)?;
    Ok(u16::from_be_bytes(bytes.try_into().expect("2 bytes")))
}

fn sound_entry_channels(entry: &[u8]) -> Result<u8, G2gError> {
    match u8::try_from(sound_entry_u16(entry, SOUND_ENTRY_CHANNELS)?) {
        Ok(0) | Err(_) => Err(G2gError::CapsMismatch),
        Ok(channels) => Ok(channels),
    }
}

// the graph format a QuickTime PCM entry carries, or its layout when no AudioFormat does
type PcmGraphFormat = Result<(AudioFormat, StoredPcm), PcmLayout>;

// the first PCM sample entry in an `stsd`'s list
fn quicktime_pcm_entry(entries: &[u8]) -> Option<(PcmGraphFormat, SoundDescription)> {
    boxes(entries).find_map(|(fourcc, entry)| {
        let description = SoundDescription::parse(entry, u32::from_le_bytes(*fourcc)).ok()?;
        Some((
            quicktime_pcm_format(fourcc, &description, entry)?,
            description,
        ))
    })
}

// the PCM layout of a QuickTime sound entry that no AudioFormat carries
pub(crate) fn unsupported_pcm_layout(entries: &[u8]) -> Option<PcmLayout> {
    quicktime_pcm_entry(entries)?.0.err()
}

// a QuickTime PCM track, at its sound description's rate rather than the media timescale
fn quicktime_pcm_track(
    format: AudioFormat,
    stored_pcm: StoredPcm,
    description: &SoundDescription,
) -> Result<TrackKind, G2gError> {
    let channels = u8::try_from(description.channels)
        .ok()
        .filter(|channels| *channels > 0)
        .ok_or(G2gError::CapsMismatch)?;
    if description.sample_rate == 0 {
        return Err(G2gError::CapsMismatch);
    }
    Ok(TrackKind::Audio {
        format,
        channels,
        sample_rate: description.sample_rate,
        config: Vec::new(),
        stored_pcm: Some(stored_pcm),
    })
}

// QuickTime names its PCM entries with AIFC's compression types, `twos`, `raw `, the `in` / `fl` types and `lpcm`
fn quicktime_pcm_format(
    fourcc: &[u8; 4],
    description: &SoundDescription,
    entry: &[u8],
) -> Option<PcmGraphFormat> {
    const RAW_UNSIGNED_BITS: u16 = 8;
    const RAW_BIG_ENDIAN_BITS: u16 = 16;
    let bits = description.sample_bits;
    let aiff = |compression: [u8; 4]| {
        let (format, big_endian) = audio_from_comm(bits, Some(compression))?;
        Some(Ok((format, StoredPcm::Aiff { big_endian })))
    };
    // the fourcc fixes the sample type, which ffmpeg writes in a version 1 entry whose bit depth field says 16
    let typed = |bits: u32, float: bool| {
        let layout = PcmLayout {
            bits,
            float,
            signed: true,
            big_endian: !enda_little_endian(entry, description),
            packed: true,
        };
        Some(layout.graph_format())
    };
    match fourcc {
        b"raw " if bits == RAW_UNSIGNED_BITS => {
            Some(Ok((AudioFormat::PcmU8, StoredPcm::Unsigned8)))
        }
        // AIFC's `NONE` is signed big-endian
        b"raw " if bits == RAW_BIG_ENDIAN_BITS => aiff(*b"NONE"),
        b"twos" => aiff(*b"NONE"),
        b"sowt" | b"alaw" | b"ulaw" => aiff(*fourcc),
        b"in24" => typed(24, false),
        b"in32" => typed(32, false),
        b"fl32" => typed(32, true),
        b"fl64" => typed(64, true),
        b"lpcm" => Some(lpcm_layout(description).graph_format()),
        _ => None,
    }
}

// an `enda` atom inside the entry's `wave` atom holding 1 marks little-endian samples, as mov.c reads it
fn enda_little_endian(entry: &[u8], description: &SoundDescription) -> bool {
    entry
        .get(description.children_at..)
        .and_then(|children| find_path(children, &[b"wave", b"enda"]))
        .is_some_and(|enda| enda.get(1) == Some(&1))
}

// kAudioFormatFlagIsFloat, IsBigEndian and IsSignedInteger in a version 2 entry's formatSpecificFlags
const LPCM_FLAG_FLOAT: u32 = 0x1;
const LPCM_FLAG_BIG_ENDIAN: u32 = 0x2;
const LPCM_FLAG_SIGNED: u32 = 0x4;

fn lpcm_layout(description: &SoundDescription) -> PcmLayout {
    let bits = u32::from(description.sample_bits);
    let flags = description.format_flags;
    let frame_bytes = bits / 8 * u32::from(description.channels);
    PcmLayout {
        bits,
        float: flags & LPCM_FLAG_FLOAT != 0,
        signed: flags & LPCM_FLAG_SIGNED != 0,
        big_endian: flags & LPCM_FLAG_BIG_ENDIAN != 0,
        // the packet sizes say whether samples sit back to back, whatever the IsPacked flag claims
        packed: bits % 8 == 0
            && description.bytes_per_frame == frame_bytes
            && description.samples_per_frame == 1,
    }
}

// how a QuickTime PCM entry stores its samples
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PcmLayout {
    bits: u32,
    float: bool,
    signed: bool,
    big_endian: bool,
    // one frame per packet, each frame its samples back to back
    packed: bool,
}

impl PcmLayout {
    fn graph_format(self) -> PcmGraphFormat {
        let format = match (self.float, self.signed, self.bits) {
            _ if !self.packed => return Err(self),
            (true, _, 32) => AudioFormat::PcmF32Le,
            (false, _, 8) => AudioFormat::PcmU8,
            (false, true, 16) => AudioFormat::PcmS16Le,
            (false, true, 24) => AudioFormat::PcmS24Le,
            (false, true, 32) => AudioFormat::PcmS32Le,
            _ => return Err(self),
        };
        let stored = match (format, self.signed) {
            (AudioFormat::PcmU8, false) => StoredPcm::Unsigned8,
            _ => StoredPcm::Aiff {
                big_endian: self.big_endian,
            },
        };
        Ok((format, stored))
    }
}

impl core::fmt::Display for PcmLayout {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let kind = match (self.float, self.signed) {
            (true, _) => "float",
            (false, true) => "signed",
            (false, false) => "unsigned",
        };
        let order = if self.big_endian {
            "big-endian"
        } else {
            "little-endian"
        };
        write!(f, "{}-bit {kind} {order} PCM", self.bits)?;
        if !self.packed {
            f.write_str(" in padded frames")?;
        }
        Ok(())
    }
}

// ffmpeg's QuickTime Vorbis entry keeps the Xiph-laced headers in a `glbl` atom, as Matroska's CodecPrivate does
fn vorbis_track(entry: &[u8], timescale: u32) -> Result<TrackKind, G2gError> {
    let description = SoundDescription::parse(entry, u32::from_le_bytes(*b"msVo"))?;
    let channels = u8::try_from(description.channels)
        .ok()
        .filter(|channels| *channels > 0)
        .ok_or(G2gError::CapsMismatch)?;
    let config = entry
        .get(description.children_at..)
        .and_then(|children| find_entry_child(children, b"glbl"))
        .filter(|laced| vorbis_headers(laced).is_some())
        .ok_or(G2gError::CapsMismatch)?;
    Ok(TrackKind::Audio {
        format: AudioFormat::Vorbis,
        channels,
        sample_rate: timescale,
        config: config.to_vec(),
        stored_pcm: None,
    })
}

// the identification, comment and setup headers of a Xiph-laced Vorbis config, none when it holds anything else
pub(crate) fn vorbis_headers(laced: &[u8]) -> Option<Vec<&[u8]>> {
    const HEADER_TYPES: [u8; 3] = [0x01, 0x03, 0x05];
    let packets = crate::matroska::split_xiph_codec_private(laced)?;
    let well_formed = packets.len() == HEADER_TYPES.len()
        && packets.iter().zip(HEADER_TYPES).all(|(packet, kind)| {
            packet.first() == Some(&kind) && packet[1..].starts_with(b"vorbis")
        });
    well_formed.then_some(packets)
}

// esds objectTypeIndication of DTS in an `mp4a` entry
const DTS_OBJECT_TYPE: u8 = 0xA9;
// esds objectTypeIndication of MPEG-2 and MPEG-1 audio (MP3) in an `mp4a` entry
const MPEG_AUDIO_OBJECT_TYPES: [u8; 2] = [0x69, MPEG1_AUDIO_OBJECT_TYPE];
pub(crate) const MPEG1_AUDIO_OBJECT_TYPE: u8 = 0x6B;

// QuickTime sound description versions 1 and 2 add fields before the child boxes
const SOUND_ENTRY_V0_CHILDREN_AT: usize = 28;
const SOUND_ENTRY_V1_CHILDREN_AT: usize = 44;
const SOUND_ENTRY_V2_CHILDREN_AT: usize = 64;

fn flac_track(entry: &[u8]) -> Result<TrackKind, G2gError> {
    // dfLa: version and flags, then the metadata blocks of a native header without its marker
    let blocks = entry
        .get(sound_entry_children_at(entry)?..)
        .and_then(|children| find_entry_child(children, b"dfLa"))
        .and_then(|dfla| dfla.get(FULL_BOX_HEADER_LEN..))
        .ok_or(G2gError::CapsMismatch)?;
    let config = [FLAC_MARKER.as_slice(), blocks].concat();
    if metadata_blocks(&config).is_none() {
        return Err(G2gError::CapsMismatch);
    }
    let info = parse_streaminfo(&config).ok_or(G2gError::CapsMismatch)?;
    Ok(TrackKind::Audio {
        format: AudioFormat::Flac,
        channels: info.channels,
        sample_rate: info.sample_rate,
        config,
        stored_pcm: None,
    })
}

// `mha1` samples are raw access units whose decoder config is only in the `mhaC`, `mhm1`
// samples are MHAS packets carrying their own config, so their `mhaC` is optional
fn mpegh_track(entry: &[u8], format: AudioFormat, timescale: u32) -> Result<TrackKind, G2gError> {
    let children = entry
        .get(sound_entry_children_at(entry)?..)
        .ok_or(G2gError::CapsMismatch)?;
    let mhac = find_entry_child(children, b"mhaC");
    let record = mhac
        .map(|payload| crate::mpeghconfig::mha_config_record(payload).ok_or(G2gError::CapsMismatch))
        .transpose()?;
    let config = match (format, mhac) {
        (AudioFormat::MpeghRaw, Some(payload)) => crate::mp4box::mp4_box(b"mhaC", payload),
        (AudioFormat::MpeghRaw, None) => return Err(G2gError::CapsMismatch),
        _ => Vec::new(),
    };
    let channels = record
        .as_ref()
        .and_then(|record| crate::mpeghconfig::cicp_channel_count(record.reference_channel_layout))
        .unwrap_or(ANY_CHANNELS);
    let sample_rate = record
        .as_ref()
        .and_then(|record| crate::mpeghconfig::mpegh_config_sample_rate(record.config))
        .unwrap_or(timescale);
    Ok(TrackKind::Audio {
        format,
        channels,
        sample_rate,
        config,
        stored_pcm: None,
    })
}

fn sound_entry_children_at(entry: &[u8]) -> Result<usize, G2gError> {
    let version = entry.get(8..10).ok_or(G2gError::CapsMismatch)?;
    Ok(match version {
        [0, 1] => SOUND_ENTRY_V1_CHILDREN_AT,
        [0, 2] => SOUND_ENTRY_V2_CHILDREN_AT,
        _ => SOUND_ENTRY_V0_CHILDREN_AT,
    })
}

/// Recognize a timed-text sample entry and map it to the [`TrackKind::Text`] the
/// cue payload carries: `tx3g` (3GPP timed text) and `wvtt` (WebVTT-in-MP4) cues
/// de-frame to plain UTF-8, and `stpp` (TTML-in-MP4) samples are TTML documents.
/// An unrecognized text codec declines (the track is skipped, not an error).
fn parse_text_entry(entries: &[u8]) -> Option<TrackKind> {
    if find_box(entries, b"tx3g").is_some() {
        Some(TrackKind::Text {
            format: TextFormat::Utf8,
            sample: TextSampleFormat::Tx3g,
        })
    } else if find_box(entries, b"wvtt").is_some() {
        Some(TrackKind::Text {
            format: TextFormat::Utf8,
            sample: TextSampleFormat::Wvtt,
        })
    } else if find_box(entries, b"stpp").is_some() {
        Some(TrackKind::Text {
            format: TextFormat::Ttml,
            sample: TextSampleFormat::Stpp,
        })
    } else {
        None
    }
}

/// Recognize a closed-caption sample entry (QuickTime `c608` / `c708`, under a
/// `clcp` handler) and map it to the [`TrackKind::ClosedCaption`] carriage. An
/// unrecognized caption codec declines (the track is skipped, not an error).
fn parse_cc_entry(entries: &[u8]) -> Option<TrackKind> {
    if find_box(entries, b"c608").is_some() {
        Some(TrackKind::ClosedCaption {
            format: ClosedCaptionFormat::Cea608,
        })
    } else if find_box(entries, b"c708").is_some() {
        Some(TrackKind::ClosedCaption {
            format: ClosedCaptionFormat::Cea708,
        })
    } else {
        None
    }
}

const ONVIF_NAMESPACE: &[u8] = b"http://www.onvif.org/ver10/schema";
// ISO/IEC 14496-12 8.5.2: six reserved bytes and the data reference index
const SAMPLE_ENTRY_FIELDS: usize = 8;

// a `metx` entry of plain ONVIF XML documents, as gst's qtdemux accepts it
fn is_onvif_metadata_entry(entries: &[u8]) -> bool {
    let Some(fields) =
        find_box(entries, b"metx").and_then(|entry| entry.get(SAMPLE_ENTRY_FIELDS..))
    else {
        return false;
    };
    let mut strings = fields.split(|&byte| byte == 0);
    let (Some(content_encoding), Some(namespaces)) = (strings.next(), strings.next()) else {
        return false;
    };
    (content_encoding.is_empty() || content_encoding.eq_ignore_ascii_case(b"xml"))
        && namespaces
            .split(|&byte| byte == b' ')
            .any(|namespace| namespace == ONVIF_NAMESPACE)
}

/// De-frame one raw-caption sample to the `cc_data` triple stream a
/// [`Caps::ClosedCaption`](g2g_core::Caps::ClosedCaption) link carries, so a
/// container caption track and an SEI caption block feed the same decoder.
fn deframe_cc(raw: &[u8], format: ClosedCaptionFormat) -> Vec<u8> {
    match format {
        ClosedCaptionFormat::Cea608 => deframe_c608(raw),
        ClosedCaptionFormat::Cea708 => deframe_c708(raw),
        // Only the two carriages above are ever surfaced as a track, so a future
        // third yields no caption data rather than a guessed framing.
        _ => Vec::new(),
    }
}

/// De-frame a `c608` sample: a sequence of `cdat` (line-21 field 1) / `cdt2`
/// (field 2) atoms whose payloads are raw CEA-608 byte pairs, re-tagged as
/// `cc_data` triples (`cc_type` 0 for field 1, 1 for field 2). Atom sizes are
/// untrusted: a size below the 8-byte header, past the sample end, or an odd
/// payload length stops the scan, and an atom that is neither `cdat` nor `cdt2` is
/// skipped, so a malformed sample yields the pairs read so far rather than
/// panicking.
fn deframe_c608(raw: &[u8]) -> Vec<u8> {
    let mut triples: Vec<CcTriple> = Vec::new();
    let mut off = 0usize;
    while off.saturating_add(8) <= raw.len() {
        let size =
            u32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize;
        if size < 8 || off.saturating_add(size) > raw.len() {
            break;
        }
        let cc_type = match &raw[off + 4..off + 8] {
            b"cdat" => Some(0u8),
            b"cdt2" => Some(1u8),
            _ => None,
        };
        let body = &raw[off + 8..off + size];
        if let Some(cc_type) = cc_type {
            if !body.len().is_multiple_of(2) {
                break;
            }
            for pair in body.as_chunks::<2>().0 {
                triples.push(CcTriple {
                    cc_type,
                    b0: pair[0],
                    b1: pair[1],
                });
            }
        }
        off += size;
    }
    write_cc_data(&triples)
}

/// De-frame a `c708` sample: `ccdp` atoms each holding a SMPTE ST 334-2 caption
/// distribution packet, unwrapped to the `cc_data` triples the CDP's ccdata
/// section carries. A CDP that fails to parse (bad identifier, length, or
/// checksum) contributes nothing; atom sizes are untrusted, so a bad one stops the
/// scan.
fn deframe_c708(raw: &[u8]) -> Vec<u8> {
    let mut triples: Vec<CcTriple> = Vec::new();
    let mut off = 0usize;
    while off.saturating_add(8) <= raw.len() {
        let size =
            u32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize;
        if size < 8 || off.saturating_add(size) > raw.len() {
            break;
        }
        if &raw[off + 4..off + 8] == b"ccdp" {
            if let Some(mut got) = parse_cdp(&raw[off + 8..off + size]) {
                triples.append(&mut got);
            }
        }
        off += size;
    }
    write_cc_data(&triples)
}

/// Strip a 3GPP timed-text (`tx3g`) sample to its UTF-8 cue bytes: a 2-byte
/// big-endian text length, that many UTF-8 bytes, then optional style / modifier
/// boxes (ignored). A zero-length sample is the gap between cues and forwards as
/// an empty string, so a downstream overlay clears. The length is untrusted: a
/// prefix longer than the sample yields an empty cue rather than panicking.
fn deframe_tx3g(raw: &[u8]) -> Vec<u8> {
    let Some(len) = raw
        .get(0..2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]) as usize)
    else {
        return Vec::new();
    };
    raw.get(2..2usize.saturating_add(len))
        .map(<[u8]>::to_vec)
        .unwrap_or_default()
}

/// Strip a WebVTT-in-MP4 (`wvtt`) sample to its UTF-8 cue text (ISO 14496-30). A
/// sample is a sequence of boxes: each `vttc` (cue) carries a `payl` sub-box with
/// the UTF-8 payload, and a `vtte` (empty cue) carries nothing. The `payl`
/// payloads of every `vttc` in the sample concatenate (newline-separated) to the
/// text shown for the sample's time window; an empty / `vtte`-only sample forwards
/// as an empty string so a downstream overlay clears. Box sizes are untrusted: a
/// size below the 8-byte header or past the sample end stops the scan rather than
/// panicking. `sttg` cue settings (placement) are ignored for now.
fn deframe_wvtt(raw: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut off = 0usize;
    while off.saturating_add(8) <= raw.len() {
        let size =
            u32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize;
        if size < 8 || off.saturating_add(size) > raw.len() {
            break;
        }
        let body = &raw[off + 8..off + size];
        if &raw[off + 4..off + 8] == b"vttc" {
            if let Some(payl) = find_box(body, b"payl") {
                if !out.is_empty() {
                    out.push(b'\n');
                }
                out.extend_from_slice(payl);
            }
        }
        off += size;
    }
    out
}

/// One sample of a `moof`+`mdat` fragment as stored: still framed, and still
/// encrypted when its track is.
#[derive(Debug)]
pub(crate) struct MoofSample<'a> {
    /// The `tfhd` `track_ID`, `None` for a `traf` with no `tfhd`.
    pub(crate) track_id: Option<u32>,
    pub(crate) bytes: &'a [u8],
    pub(crate) timing: FragmentSampleTiming,
    /// `None` for a clear track, or for a sample past the ones the fragment's
    /// crypto describes.
    pub(crate) crypt: Option<SampleCrypt>,
    /// Where the fragment's `moof` sits in the source byte stream, which keys a
    /// rotating content key.
    pub(crate) fragment_at: u64,
}

// a traf waiting for its mdat
struct OpenTraf {
    // None for a track the caller skips
    fragment: Option<OpenFragment>,
    // where its trun data offsets count from, None when that is the end of the previous traf's data
    base: Option<usize>,
    runs: Vec<DataRun>,
}

struct OpenFragment {
    track_id: Option<u32>,
    timings: Vec<FragmentSampleTiming>,
    crypt: Vec<SampleCrypt>,
    fragment_at: u64,
}

struct DataRun {
    data_offset: Option<i32>,
    sample_count: usize,
    // None when a skipped track's trun leaves its sample sizes to the trex
    byte_len: Option<usize>,
}

const BASE_DATA_OFFSET_PRESENT: u32 = 0x01;
const DEFAULT_BASE_IS_MOOF: u32 = 0x02_0000;

/// Walk the `moof`+`mdat` pairs in `data` and split every sample out of its
/// `mdat`, timed in its track's timescale. `track` maps a fragment's `track_ID`
/// to that track's timescale, encryption and `trex` defaults, and a fragment it returns `None`
/// for is skipped. `base_offset` is where `data` sits in the source byte stream.
///
/// A `trun` with a `data_offset` starts there, counted from its `traf`'s base
/// data offset. One without starts where the previous `trun` ended, the first
/// at the start of the following `mdat` payload.
// per track, kept across the fragments of one stream
#[derive(Debug, Clone, Default)]
pub(crate) struct FragmentStarts(Vec<TrackFragmentStart>);

impl FragmentStarts {
    // ticks, `None` until a fragment of the track arrives
    pub(crate) fn composition_shift(&self, track_id: u32) -> Option<u64> {
        self.0
            .iter()
            .find(|start| start.track_id == Some(track_id))
            .map(|start| start.composition_shift)
    }
}

#[derive(Debug, Clone)]
struct TrackFragmentStart {
    track_id: Option<u32>,
    // where the next fragment starts when it carries no tfdt
    next_decode_ticks: u64,
    // gst's qtdemux moves presentation times up until the most negative composition offset lands on its decode time
    composition_shift: u64,
}

pub(crate) fn moof_samples<'a, 't>(
    data: &'a [u8],
    base_offset: u64,
    fragment_starts: &mut FragmentStarts,
    mut track: impl FnMut(Option<u32>) -> Option<(u32, Option<&'t CencTrack>, SampleDefaults)>,
) -> Result<Vec<MoofSample<'a>>, G2gError> {
    let mut out = Vec::new();
    let mut open: Option<Vec<OpenTraf>> = None;
    let track_starts = &mut fragment_starts.0;
    for (kind, payload, box_at) in boxes_at(data) {
        match kind {
            b"moof" => {
                let mut trafs = Vec::new();
                for (index, (_, traf)) in boxes(payload)
                    .filter(|(kind, _)| *kind == b"traf")
                    .enumerate()
                {
                    let tfhd = find_box(traf, b"tfhd");
                    let tfhd_flags = tfhd.map(|tfhd| be32(tfhd, 0)).transpose()?.unwrap_or(0);
                    let base = match tfhd.filter(|_| tfhd_flags & BASE_DATA_OFFSET_PRESENT != 0) {
                        Some(tfhd) => Some(
                            be64(tfhd, 8)?
                                .checked_sub(base_offset)
                                .and_then(|at| usize::try_from(at).ok())
                                .ok_or(G2gError::CapsMismatch)?,
                        ),
                        None if index == 0 || tfhd_flags & DEFAULT_BASE_IS_MOOF != 0 => {
                            Some(box_at)
                        }
                        None => None,
                    };
                    // tfhd: track_ID at payload offset 4 (after version/flags).
                    let track_id = tfhd.map(|tfhd| be32(tfhd, 4)).transpose()?;
                    let truns = boxes(traf)
                        .filter(|(kind, _)| *kind == b"trun")
                        .map(|(_, trun)| trun);
                    let Some((timescale, cenc, trex)) = track(track_id) else {
                        // a skipped track's sizes still place the traf after it
                        let defaults = tfhd
                            .and_then(|tfhd| tfhd_defaults(tfhd).ok())
                            .unwrap_or_default();
                        let runs = truns
                            .map(|trun| DataRun {
                                data_offset: trun_data_offset(trun).ok().flatten(),
                                sample_count: 0,
                                byte_len: parse_trun(trun, defaults, data.len())
                                    .ok()
                                    .and_then(|samples| run_byte_len(&samples)),
                            })
                            .collect();
                        trafs.push(OpenTraf {
                            fragment: None,
                            base,
                            runs,
                        });
                        continue;
                    };
                    let previous = track_starts
                        .iter()
                        .position(|start| start.track_id == track_id);
                    let base_time = match tfdt_base_decode_time(traf)? {
                        Some(time) => time,
                        None => previous.map_or(0, |at| track_starts[at].next_decode_ticks),
                    };
                    // The `tfhd` is where a CMAF fragment declares the sample duration
                    // its `trun` then omits.
                    let defaults = tfhd
                        .map(tfhd_defaults)
                        .transpose()?
                        .unwrap_or_default()
                        .or_trex(trex);
                    let mut trun_samples = Vec::new();
                    let mut runs = Vec::new();
                    for trun in truns {
                        let samples = parse_trun(trun, defaults, data.len())?;
                        runs.push(DataRun {
                            data_offset: trun_data_offset(trun)?,
                            sample_count: samples.len(),
                            byte_len: run_byte_len(&samples),
                        });
                        trun_samples.extend(samples);
                    }
                    if runs.is_empty() {
                        return Err(G2gError::CapsMismatch);
                    }
                    let end = trun_samples.iter().fold(base_time, |end, sample| {
                        end.saturating_add(u64::from(sample.duration))
                    });
                    // latched from the track's first fragment, so a later fragment without reordering keeps its place
                    let composition_shift = match previous {
                        Some(at) => {
                            track_starts[at].next_decode_ticks = end;
                            track_starts[at].composition_shift
                        }
                        None => {
                            let least = trun_samples
                                .iter()
                                .map(|sample| sample.composition_offset)
                                .fold(0, i64::min);
                            track_starts.push(TrackFragmentStart {
                                track_id,
                                next_decode_ticks: end,
                                composition_shift: least.unsigned_abs(),
                            });
                            least.unsigned_abs()
                        }
                    };
                    // An encrypted track's per-sample IVs / subsample maps live in the
                    // fragment's aux info, addressed from the start of this `moof`.
                    let crypt = match cenc {
                        Some(c) => {
                            let from_moof = data.get(box_at..).ok_or(G2gError::CapsMismatch)?;
                            fragment_sample_crypt(traf, from_moof, c, trun_samples.len())?
                        }
                        None => Vec::new(),
                    };
                    trafs.push(OpenTraf {
                        fragment: Some(OpenFragment {
                            track_id,
                            timings: fragment_sample_timings(
                                base_time,
                                &trun_samples,
                                timescale,
                                composition_shift,
                            ),
                            crypt,
                            fragment_at: base_offset.saturating_add(box_at as u64),
                        }),
                        base,
                        runs,
                    });
                }
                if trafs.is_empty() {
                    return Err(G2gError::CapsMismatch);
                }
                open = Some(trafs);
            }
            b"mdat" => {
                let Some(trafs) = open.take() else {
                    return Err(G2gError::CapsMismatch); // mdat without moof
                };
                let payload_at = payload.as_ptr() as usize - data.as_ptr() as usize;
                let mut cursor = Some(payload_at);
                for traf in trafs {
                    let base = traf.base.or(cursor);
                    let mut run_starts = Vec::with_capacity(traf.runs.len());
                    for run in &traf.runs {
                        let start = match run.data_offset {
                            Some(offset) => {
                                base.and_then(|base| base.checked_add_signed(offset as isize))
                            }
                            None => cursor,
                        };
                        run_starts.push(start);
                        cursor = start
                            .zip(run.byte_len)
                            .and_then(|(start, len)| start.checked_add(len));
                    }
                    let Some(fragment) = traf.fragment else {
                        continue;
                    };
                    let mut timings = fragment.timings.into_iter();
                    let mut crypt = fragment.crypt.into_iter();
                    for (run, start) in traf.runs.iter().zip(run_starts) {
                        let mut at = start
                            .and_then(|start| start.checked_sub(payload_at))
                            .ok_or(G2gError::CapsMismatch)?;
                        for timing in timings.by_ref().take(run.sample_count) {
                            let end = at
                                .checked_add(timing.size as usize)
                                .ok_or(G2gError::CapsMismatch)?;
                            let bytes = payload.get(at..end).ok_or(G2gError::CapsMismatch)?;
                            at = end;
                            out.push(MoofSample {
                                track_id: fragment.track_id,
                                bytes,
                                timing,
                                crypt: crypt.next(),
                                fragment_at: fragment.fragment_at,
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if open.is_some() {
        return Err(G2gError::CapsMismatch); // trailing moof without mdat
    }
    Ok(out)
}

fn run_byte_len(samples: &[TrunSample]) -> Option<usize> {
    samples
        .iter()
        .try_fold(0usize, |len, sample| len.checked_add(sample.size as usize))
}

/// A stored sample's clear bytes. A protected sample of an `encrypted` track is
/// decrypted in a copy, one a `seig` group declares clear needs no key at all.
fn clear_sample_bytes<'a>(
    sample: &MoofSample<'a>,
    encrypted: bool,
    decrypt: &mut Option<SampleDecrypt<'_>>,
) -> Result<Cow<'a, [u8]>, G2gError> {
    if !encrypted {
        return Ok(Cow::Borrowed(sample.bytes));
    }
    decrypted_sample_bytes(
        sample.bytes,
        sample.crypt.as_ref(),
        sample.fragment_at,
        decrypt,
    )
}

// an encrypted track's sample, in a copy unless its crypto marks it clear
fn decrypted_sample_bytes<'a>(
    bytes: &'a [u8],
    crypt: Option<&SampleCrypt>,
    stream_at: u64,
    decrypt: &mut Option<SampleDecrypt<'_>>,
) -> Result<Cow<'a, [u8]>, G2gError> {
    // Fewer crypto records than samples: fail rather than emit ciphertext.
    let crypt = crypt.ok_or(G2gError::CapsMismatch)?;
    if !crypt.protected {
        return Ok(Cow::Borrowed(bytes));
    }
    let decrypt = decrypt.as_deref_mut().ok_or(G2gError::CapsMismatch)?;
    let mut buf = bytes.to_vec();
    decrypt(crypt, stream_at, &mut buf)?;
    Ok(Cow::Owned(buf))
}

/// Split every sample of a multi-track fMP4 out, keyed by its `track_ID`, for
/// the tracks in `tracks` (fragments of any other track are skipped): video
/// samples are de-framed AVCC->Annex-B with a keyframe scan, audio samples pass
/// through (each is a sync sample), AC-4 ones behind a sync header.
///
/// An encrypted track's samples are decrypted via `decrypt` before de-framing,
/// using the crypto the fragment's sample auxiliary information and `seig`
/// groups resolve (see [`fragment_sample_crypt`]); an encrypted track with no
/// `decrypt` supplied fails loud (`CapsMismatch`), so a keyless build never
/// emits garbage. `base_offset` is where `data` sits in the source byte stream,
/// so a rotating key can be selected by fragment position.
pub(crate) fn parse_fragments_multi(
    data: &[u8],
    tracks: &[TrackHeader],
    base_offset: u64,
    fragment_starts: &mut FragmentStarts,
    mut decrypt: Option<SampleDecrypt<'_>>,
) -> Result<Vec<(u32, Sample)>, G2gError> {
    let track_of = |track_id: Option<u32>| tracks.iter().find(|t| Some(t.track_id) == track_id);
    let stored = moof_samples(data, base_offset, fragment_starts, |track_id| {
        track_of(track_id).map(|t| (t.timescale, t.cenc.as_ref(), t.trex_defaults))
    })?;
    let mut out = Vec::with_capacity(stored.len());
    for sample in &stored {
        let track = track_of(sample.track_id).expect("the walk kept only known tracks");
        let bytes = clear_sample_bytes(sample, track.cenc.is_some(), &mut decrypt)?;
        let (annexb, keyframe) = match &track.kind {
            TrackKind::Video {
                codec,
                stored_as_annexb,
                ..
            } => {
                let annexb = if *stored_as_annexb {
                    bytes.into_owned()
                } else {
                    elementary_video_sample(*codec, bytes)?
                };
                let keyframe = fragment_video_keyframe(*codec, sample.timing.sync, &annexb);
                (annexb, keyframe)
            }
            TrackKind::RawVideo {
                compression: Some(_),
                ..
            } => (bytes.into_owned(), true),
            TrackKind::RawVideo {
                format,
                width,
                height,
                storage,
                ..
            } => {
                let framing = RawVideoFraming {
                    format: *format,
                    storage: *storage,
                    width: *width,
                    height: *height,
                };
                let Some(frame) = raw_video_sample(&bytes, framing) else {
                    continue;
                };
                (frame, true)
            }
            // Audio access units are stored verbatim, and each but AC-4's is a sync point.
            TrackKind::Audio {
                format: AudioFormat::Ac4,
                ..
            } => (
                sync_frame(&bytes).ok_or(G2gError::CapsMismatch)?,
                sample.timing.sync != Some(false),
            ),
            TrackKind::Audio {
                format,
                stored_pcm: Some(stored),
                ..
            } => {
                let mut samples = bytes.into_owned();
                stored.to_graph(&mut samples, *format);
                (samples, true)
            }
            TrackKind::Audio { .. } | TrackKind::OnvifMetadata => (bytes.into_owned(), true),
            // A caption sample de-frames to the cc_data triple stream.
            TrackKind::ClosedCaption { format } => (deframe_cc(&bytes, *format), true),
            // A timed-text cue is independent; strip its sample framing
            // (tx3g / wvtt) or pass the whole TTML document (stpp).
            TrackKind::Text { sample, .. } => {
                let cue = match SampleFraming::of_text(*sample) {
                    SampleFraming::WvttText => deframe_wvtt(&bytes),
                    SampleFraming::PassThrough => bytes.into_owned(),
                    _ => deframe_tx3g(&bytes),
                };
                (cue, true)
            }
        };
        out.push((
            track.track_id,
            Sample {
                annexb,
                pts_ns: sample.timing.pts_ns,
                dts_ns: sample.timing.dts_ns,
                duration_ns: sample.timing.duration_ns,
                keyframe,
                start_discard_ns: 0,
                end_discard_ns: 0,
            },
        ));
    }
    Ok(out)
}

// libavformat keys every sample of an intra-only codec whatever its flags say
fn fragment_video_keyframe(codec: VideoCodec, sync: Option<bool>, au: &[u8]) -> bool {
    match sync {
        Some(sync) => sync || intra_only(codec),
        None => au_is_keyframe(codec, au),
    }
}

// `parse_hvcc` moved to `annexb` (shared with the no_std Matroska demuxer).
pub(crate) use crate::annexb::parse_hvcc;

// The avcC / parameter-set helpers moved to the ungated `annexb` module (M662,
// the no_std FLV demuxer shares them); re-exported so this module's users keep
// their import path.
pub(crate) use crate::annexb::{parse_avcc, prepend_param_sets, starts_with_param_set};

// the track whose samples `parse_fragments` takes, `track_id` None for the first traf's
#[derive(Debug, Clone, Copy)]
pub(crate) struct FragmentTrack<'a> {
    track_id: Option<u32>,
    timescale: u32,
    codec: VideoCodec,
    pub(crate) cenc: Option<&'a CencTrack>,
    trex_defaults: SampleDefaults,
}

impl Header {
    // what the edit list adds to the sample times read with `fragment_starts` to present them
    pub(crate) fn edit_shift_ns(&self, fragment_starts: &FragmentStarts) -> i128 {
        let first = fragment_starts.0.first();
        let shift = first.map_or(0, |start| start.composition_shift);
        let media_start_ns = ticks_to_ns(self.media_start.saturating_add(shift), self.timescale);
        i128::from(self.delay_ns) - i128::from(media_start_ns)
    }

    pub(crate) fn fragment_track(&self) -> FragmentTrack<'_> {
        FragmentTrack {
            track_id: self.fragment_track_id,
            timescale: self.timescale,
            codec: self.codec,
            cenc: self.cenc.as_ref(),
            trex_defaults: self.trex_defaults,
        }
    }
}

/// Split every sample of a single-track fMP4 out of its `mdat`, converting AVCC
/// framing back to Annex-B. `codec` selects the IDR NAL type used to flag
/// keyframes (the seek snap points).
pub(crate) fn parse_fragments(
    data: &[u8],
    track: FragmentTrack<'_>,
    base_offset: u64,
    fragment_starts: &mut FragmentStarts,
    mut decrypt: Option<SampleDecrypt<'_>>,
) -> Result<Vec<Sample>, G2gError> {
    let FragmentTrack {
        timescale,
        codec,
        cenc,
        trex_defaults,
        ..
    } = track;
    let mut own_track = track.track_id.map(Some);
    let stored = moof_samples(data, base_offset, fragment_starts, |track_id| {
        (*own_track.get_or_insert(track_id) == track_id).then_some((timescale, cenc, trex_defaults))
    })?;
    let mut samples = Vec::with_capacity(stored.len());
    for sample in &stored {
        let bytes = clear_sample_bytes(sample, cenc.is_some(), &mut decrypt)?;
        let annexb = elementary_video_sample(codec, bytes)?;
        let keyframe = fragment_video_keyframe(codec, sample.timing.sync, &annexb);
        samples.push(Sample {
            annexb,
            pts_ns: sample.timing.pts_ns,
            dts_ns: sample.timing.dts_ns,
            duration_ns: sample.timing.duration_ns,
            keyframe,
            start_discard_ns: 0,
            end_discard_ns: 0,
        });
    }
    Ok(samples)
}

/// How a progressive track's stored samples map to the elementary bytes the
/// pipeline carries: video de-frames AVCC -> Annex-B, audio passes through
/// verbatim (each is a sync sample), and a `tx3g` timed-text sample strips its
/// 2-byte length prefix to the UTF-8 cue.
#[derive(Debug, Clone, Copy)]
enum SampleFraming {
    Video(VideoCodec),
    PassThrough,
    // a long-tail video track, which also keeps a sample cut short by the end of a truncated file
    TaggedVideo,
    Tx3gText,
    WvttText,
    ClosedCaption(ClosedCaptionFormat),
    Pcm(PcmFraming),
    // raw_ac4_frame, which the graph carries behind a sync header
    Ac4,
    RawVideo(RawVideoFraming),
    // a coded QuickTime sound track, which an stts of unit durations stores by chunk
    #[cfg(feature = "ffmpeg-long-tail")]
    QuickTimeChunks(SoundDescription),
}

// a QuickTime PCM track stores one frame per sample, whatever size its stsz gives
#[derive(Debug, Clone, Copy)]
struct PcmFraming {
    format: AudioFormat,
    frame_bytes: usize,
    stored: StoredPcm,
}

impl SampleFraming {
    /// The de-framing a track's [`TrackKind`] selects.
    fn of(kind: &TrackKind) -> Self {
        match kind {
            TrackKind::Video {
                stored_as_annexb: true,
                ..
            } => SampleFraming::PassThrough,
            TrackKind::Video { codec, .. } if is_reframed(*codec) => SampleFraming::Video(*codec),
            TrackKind::Video {
                codec: VideoCodec::Tagged(_),
                ..
            } => SampleFraming::TaggedVideo,
            TrackKind::Video { .. }
            | TrackKind::RawVideo {
                compression: Some(_),
                ..
            } => SampleFraming::PassThrough,
            TrackKind::RawVideo {
                format,
                width,
                height,
                storage,
                ..
            } => SampleFraming::RawVideo(RawVideoFraming {
                format: *format,
                storage: *storage,
                width: *width,
                height: *height,
            }),
            TrackKind::Audio {
                format,
                channels,
                stored_pcm: Some(stored),
                ..
            } => match format.bytes_per_sample() {
                Some(width) => SampleFraming::Pcm(PcmFraming {
                    format: *format,
                    frame_bytes: width * usize::from(*channels),
                    stored: *stored,
                }),
                None => SampleFraming::PassThrough,
            },
            TrackKind::Audio {
                format: AudioFormat::Ac4,
                ..
            } => SampleFraming::Ac4,
            #[cfg(feature = "ffmpeg-long-tail")]
            TrackKind::Audio {
                format: AudioFormat::Tagged(tag),
                config,
                ..
            } => match config
                .get(crate::mp4box::BOX_HEADER_LEN..)
                .map(|payload| SoundDescription::parse(payload, tag.tag))
            {
                Some(Ok(sound)) => SampleFraming::QuickTimeChunks(sound),
                _ => SampleFraming::PassThrough,
            },
            TrackKind::Audio { .. } | TrackKind::OnvifMetadata => SampleFraming::PassThrough,
            TrackKind::Text { sample, .. } => Self::of_text(*sample),
            TrackKind::ClosedCaption { format } => SampleFraming::ClosedCaption(*format),
        }
    }

    /// The de-framing a timed-text sample format selects: a `stpp` sample is the
    /// whole TTML document (pass through), `tx3g` / `wvtt` strip their framing.
    fn of_text(sample: TextSampleFormat) -> Self {
        match sample {
            TextSampleFormat::Tx3g => SampleFraming::Tx3gText,
            TextSampleFormat::Wvtt => SampleFraming::WvttText,
            TextSampleFormat::Stpp => SampleFraming::PassThrough,
        }
    }
}

/// Parse the samples of one progressive track from its `stbl` sample tables,
/// addressing the elementary data in `data` by the absolute chunk offsets. The
/// chapter track is read this way. `framing` selects how a stored sample maps to
/// the elementary bytes (AVCC->Annex-B, pass-through, or tx3g text de-framing).
fn parse_progressive_track(
    data: &[u8],
    stbl: &[u8],
    timescale: u32,
    framing: SampleFraming,
) -> Result<Vec<Sample>, G2gError> {
    ProgressiveTrackIndex::read(stbl, timescale, framing, data.len() as u64, 0)?
        .unpack_all(data, &mut None)
}

#[derive(Debug, Clone)]
pub(crate) struct StoredSample {
    pub(crate) offset: u64,
    pub(crate) len: u64,
    pub(crate) pts_ns: u64,
    pub(crate) dts_ns: u64,
    pub(crate) duration_ns: u64,
    pub(crate) keyframe: bool,
    // the stsz number of the first sample stored here, a PCM chunk stores several
    first_sample: usize,
    // a sample that switches to another sample description carries that description's parameter sets in-band
    switched_description: Option<u32>,
}

impl StoredSample {
    pub(crate) fn without_bytes(&self) -> Sample {
        Sample {
            annexb: Vec::new(),
            pts_ns: self.pts_ns,
            dts_ns: self.dts_ns,
            duration_ns: self.duration_ns,
            keyframe: self.keyframe,
            start_discard_ns: 0,
            end_discard_ns: 0,
        }
    }
}

#[derive(Debug)]
pub(crate) struct ProgressiveTrackIndex {
    framing: SampleFraming,
    timescale: u32,
    pub(crate) samples: Vec<StoredSample>,
    // an encrypted track's crypto per stsz sample
    crypts: Option<Vec<SampleCrypt>>,
    description_param_sets: Vec<Option<EntryParamSets>>,
    // libavformat parses the keyframes from the video headers when the stss lists no sample
    keyframes_unlisted: bool,
    // stts (count, delta) runs, which give a PCM chunk cut short by the end of the file its duration
    stts_runs: Vec<(u32, u32)>,
}

impl ProgressiveTrackIndex {
    fn of_samples(
        framing: SampleFraming,
        timescale: u32,
        samples: Vec<StoredSample>,
        stts_runs: Vec<(u32, u32)>,
    ) -> Self {
        Self {
            framing,
            timescale,
            samples,
            crypts: None,
            description_param_sets: Vec::new(),
            keyframes_unlisted: false,
            stts_runs,
        }
    }

    fn read(
        stbl: &[u8],
        timescale: u32,
        framing: SampleFraming,
        stream_len: u64,
        declared_duration: u64,
    ) -> Result<Self, G2gError> {
        // stsz: per-sample sizes. A non-zero `default_size` means every sample is
        // that size (no table); otherwise a `sample_count`-long table follows.
        let stsz = find_box(stbl, b"stsz").ok_or(G2gError::CapsMismatch)?;
        let default_size = be32(stsz, 4)?;
        // stsz counts PCM samples here, many to a stored byte, so the per-sample walk below does not apply
        #[cfg(feature = "ffmpeg-long-tail")]
        if let SampleFraming::QuickTimeChunks(sound) = framing {
            let stts = find_box(stbl, b"stts").ok_or(G2gError::CapsMismatch)?;
            if be32(stts, 4)? == 1 && be32(stts, 12)? == 1 {
                let chunks = chunk_sample_counts(stbl, &chunk_offsets(stbl)?)?;
                return Ok(Self::of_samples(
                    framing,
                    timescale,
                    quicktime_chunk_samples(&chunks, timescale, sound, default_size),
                    Vec::new(),
                ));
            }
        }
        if be32(stsz, 8)? == 0 {
            // muxers write every table empty for a track that got no sample
            return Ok(Self::of_samples(framing, timescale, Vec::new(), Vec::new()));
        }
        // A sample needs at least one byte of media data, so no sample past the
        // stream length is ever read, whether the stsz lies or the file was cut short.
        // Clamp before the per-sample allocations below (the default_size branch
        // fills the Vec, committing physical pages).
        let sample_count =
            (be32(stsz, 8)? as usize).min(usize::try_from(stream_len).unwrap_or(usize::MAX));
        let stts = find_box(stbl, b"stts").ok_or(G2gError::CapsMismatch)?;
        let stts_runs = (0..be32(stts, 4)? as usize)
            .map(|e| Ok((be32(stts, 8 + e * 8)?, be32(stts, 12 + e * 8)?)))
            .collect::<Result<Vec<_>, G2gError>>()?;
        // stsz counts every PCM frame, gigabytes of per-sample tables for a two hour track
        if let SampleFraming::Pcm(pcm) = framing {
            let chunks = chunk_sample_counts(stbl, &chunk_offsets(stbl)?)?;
            let samples = pcm_chunk_samples(&chunks, sample_count, &stts_runs, timescale, pcm)?;
            return Ok(Self::of_samples(framing, timescale, samples, stts_runs));
        }
        let sizes: Vec<u32> = if default_size != 0 {
            alloc::vec![default_size; sample_count]
        } else {
            (0..sample_count)
                .map(|i| be32(stsz, 12 + i * 4))
                .collect::<Result<_, _>>()?
        };

        // stts: decode durations, run-length encoded, expanded to one per sample.
        let mut durations: Vec<u32> = Vec::with_capacity(sample_count);
        for &(count, delta) in &stts_runs {
            durations.resize(
                durations
                    .len()
                    .saturating_add(count as usize)
                    .min(sample_count),
                delta,
            );
        }
        durations.resize(sample_count, 0);

        let media_duration = media_duration(stbl, declared_duration)?;
        let ctts_offsets = composition_offsets(stbl, sample_count, media_duration)?;
        let shift = composition_shift(stbl, declared_duration)?;

        let chunk_offsets = chunk_offsets(stbl)?;

        // stsc: how many samples sit in each chunk, run-length over chunk ranges.
        // Resolve to a samples-per-chunk count for every chunk.
        let stsc = find_box(stbl, b"stsc").ok_or(G2gError::CapsMismatch)?;
        let stsc_n = be32(stsc, 4)? as usize;
        if stsc_n == 0 {
            return Err(G2gError::CapsMismatch);
        }
        let stsc_entry = |i: usize| -> Result<(u32, u32, u32), G2gError> {
            Ok((
                be32(stsc, 8 + i * 12)?,
                be32(stsc, 12 + i * 12)?,
                be32(stsc, 16 + i * 12)?,
            ))
        };
        // Place each sample at its file offset: within a chunk samples are
        // contiguous, so offset advances by the running sample size.
        let mut sample_offsets: Vec<u64> = Vec::with_capacity(sample_count);
        let mut sample_descriptions: Vec<u32> = Vec::with_capacity(sample_count);
        let mut si = 0usize;
        // Chunks ascend, so the stsc cursor only moves forward.
        let mut next_entry = 0usize;
        let mut spc = 0u32;
        let mut description = FIRST_SAMPLE_DESCRIPTION;
        'chunks: for (ci, &chunk_off) in chunk_offsets.iter().enumerate() {
            // The samples-per-chunk for this chunk is the last stsc entry whose
            // (1-based) first_chunk does not exceed it.
            let chunk_1based = (ci + 1) as u32;
            while next_entry < stsc_n {
                let (first_chunk, samples_per_chunk, sample_description) = stsc_entry(next_entry)?;
                if first_chunk > chunk_1based {
                    break;
                }
                spc = samples_per_chunk;
                description = sample_description;
                next_entry += 1;
            }
            let mut at = chunk_off;
            for _ in 0..spc {
                if si >= sample_count {
                    break 'chunks;
                }
                sample_offsets.push(at);
                sample_descriptions.push(description);
                at = at.saturating_add(sizes[si] as u64);
                si += 1;
            }
        }
        if sample_offsets.len() != sample_count {
            return Err(G2gError::CapsMismatch); // stsc/stco disagree with stsz
        }
        let mut index = Self::of_samples(framing, timescale, Vec::new(), stts_runs);

        // stss: 1-based sync-sample numbers (ascending). Absent => every sample is a
        // sync sample (e.g. all-intra). Used as the keyframe flag (seek snap points).
        // Short-circuit on the first out-of-range entry (like stco/stsz) so a bogus
        // count fails loud instead of spinning the full untrusted range.
        let sync: Option<Vec<u32>> = match find_box(stbl, b"stss") {
            Some(stss) => Some(
                (0..be32(stss, 4)? as usize)
                    .map(|i| be32(stss, 8 + i * 4))
                    .collect::<Result<_, _>>()?,
            ),
            None => None,
        };
        index.keyframes_unlisted = sync.as_ref().is_some_and(Vec::is_empty);

        // a sample description switch carries its own parameter sets, so they go in-band
        if let SampleFraming::Video(_) = framing {
            index.description_param_sets = video_entry_param_sets(stbl)?;
        }
        let mut previous_description = FIRST_SAMPLE_DESCRIPTION;
        index.samples = Vec::with_capacity(sample_count);
        let mut dts: u64 = 0;
        for i in 0..sample_count {
            // a corrupt ctts the shift ignores can still reach below 0
            let pts = dts.saturating_add_signed(ctts_offsets[i].saturating_add_unsigned(shift));
            let keyframe = match &sync {
                Some(list) => list.binary_search(&((i + 1) as u32)).is_ok(),
                None => true,
            };
            let description = sample_descriptions[i];
            let switched_description = (description != previous_description).then_some(description);
            previous_description = description;
            index.samples.push(StoredSample {
                offset: sample_offsets[i],
                len: u64::from(sizes[i]),
                pts_ns: ticks_to_ns(pts, timescale),
                dts_ns: ticks_to_ns(dts, timescale),
                duration_ns: ticks_to_ns(durations[i] as u64, timescale),
                keyframe,
                first_sample: i,
                switched_description,
            });
            dts = dts.saturating_add(durations[i] as u64);
        }
        Ok(index)
    }

    // every sample `data` holds, in decode order: a truncated file ends the track at its last whole sample
    fn unpack_all(
        &self,
        data: &[u8],
        decrypt: &mut Option<SampleDecrypt<'_>>,
    ) -> Result<Vec<Sample>, G2gError> {
        let mut samples = Vec::with_capacity(self.samples.len());
        for stored in &self.samples {
            let bytes = usize::try_from(stored.offset)
                .ok()
                .and_then(|offset| data.get(offset..))
                .unwrap_or_default();
            if let Some(sample) = self.unpack(stored, bytes, decrypt)? {
                samples.push(sample);
            }
            if (bytes.len() as u64) < stored.len {
                break;
            }
        }
        Ok(samples)
    }

    // the sample from `bytes`, which start at its offset and may run past it or stop short of its end
    pub(crate) fn unpack(
        &self,
        stored: &StoredSample,
        bytes: &[u8],
        decrypt: &mut Option<SampleDecrypt<'_>>,
    ) -> Result<Option<Sample>, G2gError> {
        if let SampleFraming::Pcm(pcm) = self.framing {
            return Ok(self.unpack_pcm_frames(stored, pcm, bytes));
        }
        // `offset` comes from an untrusted co64/stco chunk offset
        stored
            .offset
            .checked_add(stored.len)
            .ok_or(G2gError::CapsMismatch)?;
        let whole = usize::try_from(stored.len)
            .ok()
            .and_then(|len| bytes.get(..len));
        // libavcodec also decodes what remains of a long-tail video sample cut short by the end of the file
        let cut = (!bytes.is_empty() && matches!(self.framing, SampleFraming::TaggedVideo))
            .then_some(bytes);
        let Some(raw) = whole.or(cut) else {
            return Ok(None);
        };
        let raw = match &self.crypts {
            Some(crypts) => decrypted_sample_bytes(
                raw,
                crypts.get(stored.first_sample),
                stored.offset,
                decrypt,
            )?,
            None => Cow::Borrowed(raw),
        };
        let annexb = match self.framing {
            SampleFraming::Video(codec) => {
                let annexb = elementary_video_sample(codec, raw)?;
                let switched_sets = stored.switched_description.and_then(|description| {
                    self.description_param_sets
                        .get(description.wrapping_sub(1) as usize)
                });
                match switched_sets {
                    Some(Some((codec, sets))) => prepend_param_sets(&annexb, sets, *codec),
                    _ => annexb,
                }
            }
            SampleFraming::PassThrough | SampleFraming::TaggedVideo => raw.into_owned(),
            SampleFraming::Ac4 => sync_frame(&raw).ok_or(G2gError::CapsMismatch)?,
            SampleFraming::Tx3gText => deframe_tx3g(&raw),
            SampleFraming::WvttText => deframe_wvtt(&raw),
            SampleFraming::ClosedCaption(format) => deframe_cc(&raw, format),
            SampleFraming::RawVideo(framing) => match raw_video_sample(&raw, framing) {
                Some(frame) => frame,
                None => return Ok(None),
            },
            SampleFraming::Pcm(_) => unreachable!("PCM tracks return per chunk above"),
            #[cfg(feature = "ffmpeg-long-tail")]
            SampleFraming::QuickTimeChunks(_) => raw.into_owned(),
        };
        let keyframe = match self.framing {
            SampleFraming::Video(codec) if self.keyframes_unlisted => {
                au_is_keyframe(codec, &annexb)
            }
            _ => stored.keyframe,
        };
        Ok(Some(Sample {
            annexb,
            keyframe,
            ..stored.without_bytes()
        }))
    }

    // a chunk cut short by the end of a truncated file keeps its whole frames
    fn unpack_pcm_frames(
        &self,
        stored: &StoredSample,
        pcm: PcmFraming,
        bytes: &[u8],
    ) -> Option<Sample> {
        let frames = (stored.len / pcm.frame_bytes as u64) as usize;
        let whole_frames = frames.min(bytes.len() / pcm.frame_bytes);
        if whole_frames == 0 {
            return None;
        }
        let mut annexb = bytes[..whole_frames * pcm.frame_bytes].to_vec();
        pcm.stored.to_graph(&mut annexb, pcm.format);
        let duration_ns = if whole_frames == frames {
            stored.duration_ns
        } else {
            let ticks = self.stts_ticks(stored.first_sample..stored.first_sample + whole_frames);
            ticks_to_ns(ticks, self.timescale)
        };
        Some(Sample {
            annexb,
            duration_ns,
            ..stored.without_bytes()
        })
    }

    fn stts_ticks(&self, samples: Range<usize>) -> u64 {
        let mut run_start = 0usize;
        let mut ticks = 0u64;
        for &(count, delta) in &self.stts_runs {
            let run_end = run_start.saturating_add(count as usize);
            let overlap = run_end
                .min(samples.end)
                .saturating_sub(run_start.max(samples.start));
            ticks = ticks.saturating_add(overlap as u64 * u64::from(delta));
            if run_end >= samples.end {
                break;
            }
            run_start = run_end;
        }
        ticks
    }
}

// one sample per chunk of PCM frames, `frame_count` of them in all
fn pcm_chunk_samples(
    chunks: &[(u64, usize)],
    frame_count: usize,
    stts_runs: &[(u32, u32)],
    timescale: u32,
    pcm: PcmFraming,
) -> Result<Vec<StoredSample>, G2gError> {
    if pcm.frame_bytes == 0 {
        return Err(G2gError::CapsMismatch);
    }
    let mut samples = Vec::with_capacity(chunks.len());
    let mut first_frame = 0usize;
    let mut dts: u64 = 0;
    let mut runs = stts_runs.iter().copied();
    let (mut run_left, mut delta) = (0usize, 0u32);
    for &(offset, stored_frames) in chunks {
        let frames = stored_frames.min(frame_count - first_frame);
        if frames == 0 {
            continue;
        }
        let mut duration: u64 = 0;
        let mut untimed = frames;
        while untimed > 0 {
            if run_left == 0 {
                let Some((count, ticks)) = runs.next() else {
                    break;
                };
                (run_left, delta) = (count as usize, ticks);
                continue;
            }
            let timed = untimed.min(run_left);
            duration = duration.saturating_add(timed as u64 * u64::from(delta));
            untimed -= timed;
            run_left -= timed;
        }
        samples.push(StoredSample {
            offset,
            len: (frames as u64).saturating_mul(pcm.frame_bytes as u64),
            pts_ns: ticks_to_ns(dts, timescale),
            dts_ns: ticks_to_ns(dts, timescale),
            duration_ns: ticks_to_ns(duration, timescale),
            keyframe: true,
            first_sample: first_frame,
            switched_description: None,
        });
        first_frame += frames;
        dts = dts.saturating_add(duration);
    }
    if first_frame != frame_count {
        return Err(G2gError::CapsMismatch); // stsc/stco disagree with stsz
    }
    Ok(samples)
}

// stco (32-bit) or co64 (64-bit): per-chunk file offsets
fn chunk_offsets(stbl: &[u8]) -> Result<Vec<u64>, G2gError> {
    if let Some(stco) = find_box(stbl, b"stco") {
        return (0..be32(stco, 4)? as usize)
            .map(|c| be32(stco, 8 + c * 4).map(u64::from))
            .collect();
    }
    let co64 = find_box(stbl, b"co64").ok_or(G2gError::CapsMismatch)?;
    (0..be32(co64, 4)? as usize)
        .map(|c| be64(co64, 8 + c * 8))
        .collect()
}

// each chunk's file offset and the samples stsc puts in it
fn chunk_sample_counts(stbl: &[u8], offsets: &[u64]) -> Result<Vec<(u64, usize)>, G2gError> {
    const STSC_ENTRY_LEN: usize = 12;
    let stsc = find_box(stbl, b"stsc").ok_or(G2gError::CapsMismatch)?;
    let entries = be32(stsc, 4)? as usize;
    let mut next_entry = 0;
    let mut samples_per_chunk = 0;
    let mut chunks = Vec::with_capacity(offsets.len());
    for (index, &offset) in offsets.iter().enumerate() {
        // stsc numbers chunks from 1, and an entry runs until the next one's first chunk
        while next_entry < entries
            && be32(stsc, 8 + next_entry * STSC_ENTRY_LEN)? as usize <= index + 1
        {
            samples_per_chunk = be32(stsc, 12 + next_entry * STSC_ENTRY_LEN)? as usize;
            next_entry += 1;
        }
        chunks.push((offset, samples_per_chunk));
    }
    Ok(chunks)
}

// One sample per chunk, its bytes what mov.c reads for the chunk's sample count:
// whole frames of the sound description, or stsz's size per sample.
#[cfg(feature = "ffmpeg-long-tail")]
fn quicktime_chunk_samples(
    chunks: &[(u64, usize)],
    timescale: u32,
    sound: SoundDescription,
    sample_size: u32,
) -> Vec<StoredSample> {
    let mut samples = Vec::with_capacity(chunks.len());
    let mut first_sample = 0usize;
    let mut dts: u64 = 0;
    for &(offset, count) in chunks.iter().filter(|(_, count)| *count > 0) {
        let len = if sound.samples_per_frame > 1 {
            count as u64 / u64::from(sound.samples_per_frame) * u64::from(sound.bytes_per_frame)
        } else {
            (count as u64).saturating_mul(u64::from(sample_size))
        };
        // a chunk too short for a whole frame ends the track
        if len == 0 || offset.checked_add(len).is_none() {
            break;
        }
        samples.push(StoredSample {
            offset,
            len,
            pts_ns: ticks_to_ns(dts, timescale),
            dts_ns: ticks_to_ns(dts, timescale),
            duration_ns: ticks_to_ns(count as u64, timescale),
            keyframe: true,
            first_sample,
            switched_description: None,
        });
        first_sample += count;
        dts = dts.saturating_add(count as u64);
    }
    samples
}

// stsc numbers sample descriptions from 1, and the demuxers prepend the first one's sets
const FIRST_SAMPLE_DESCRIPTION: u32 = 1;

// one sample entry's codec and config-record parameter sets
type EntryParamSets = (VideoCodec, Vec<Vec<u8>>);

// encoders write negative offsets into version 0 too, so both versions read signed, as in ffmpeg
fn composition_offsets(
    stbl: &[u8],
    sample_count: usize,
    media_duration: u64,
) -> Result<Vec<i64>, G2gError> {
    let no_offsets = alloc::vec![0i64; sample_count];
    let Some(ctts) = find_box(stbl, b"ctts") else {
        return Ok(no_offsets);
    };
    let mut out: Vec<i64> = Vec::with_capacity(sample_count);
    for e in 0..be32(ctts, 4)? as usize {
        let cnt = be32(ctts, 8 + e * 8)? as usize;
        let off = read_composition_offset(be32(ctts, 12 + e * 8)?);
        if composition_offset_is_corrupt(off, media_duration) {
            return Ok(no_offsets);
        }
        let target = out.len().saturating_add(cnt).min(sample_count);
        out.resize(target, off);
    }
    out.resize(sample_count, 0);
    Ok(out)
}

fn composition_offset_is_corrupt(offset: i64, media_duration: u64) -> bool {
    // gst's qtdemux drops a ctts whose offset passes twice the track duration as corrupt
    offset.unsigned_abs() / 2 > media_duration
}

fn stts_duration(stbl: &[u8]) -> Result<u64, G2gError> {
    let stts = find_box(stbl, b"stts").ok_or(G2gError::CapsMismatch)?;
    let mut media_duration: u64 = 0;
    for e in 0..be32(stts, 4)? as usize {
        let count = u64::from(be32(stts, 8 + e * 8)?);
        let delta = u64::from(be32(stts, 12 + e * 8)?);
        media_duration = media_duration.saturating_add(count.saturating_mul(delta));
    }
    Ok(media_duration)
}

fn declared_media_duration(mdia: &[u8]) -> Result<u64, G2gError> {
    let mdhd = find_box(mdia, b"mdhd").ok_or(G2gError::CapsMismatch)?;
    Ok(read_mdhd(mdhd)?.duration)
}

// Dolby's muxer counts the composition offset in the mdhd duration alone, a fragmented file's mdhd declares 0
fn media_duration(stbl: &[u8], declared_duration: u64) -> Result<u64, G2gError> {
    Ok(stts_duration(stbl)?.max(declared_duration))
}

fn composition_shift(stbl: &[u8], declared_duration: u64) -> Result<u64, G2gError> {
    // gst's qtdemux moves every presentation time up until the most negative composition offset lands on its decode time
    let Some(ctts) = find_box(stbl, b"ctts") else {
        return Ok(0);
    };
    let media_duration = media_duration(stbl, declared_duration)?;
    let mut least: i64 = 0;
    for e in 0..be32(ctts, 4)? as usize {
        let offset = read_composition_offset(be32(ctts, 12 + e * 8)?);
        if composition_offset_is_corrupt(offset, media_duration) {
            return Ok(0);
        }
        least = least.min(offset);
    }
    Ok(least.unsigned_abs())
}

fn read_composition_offset(field: u32) -> i64 {
    // ISO/IEC 14496-12 8.6.1.3: i32::MIN marks a sample that is never presented, gst places it at 0
    match field as i32 {
        i32::MIN => 0,
        offset => i64::from(offset),
    }
}

// the parameter sets of each H.264 / H.265 / H.266 / AV2 sample entry, in stsd order
fn video_entry_param_sets(stbl: &[u8]) -> Result<Vec<Option<EntryParamSets>>, G2gError> {
    let Some(entries) = find_box(stbl, b"stsd").and_then(|stsd| stsd.get(8..)) else {
        return Ok(Vec::new());
    };
    boxes(entries)
        .map(|(kind, entry)| {
            let children = entry.get(78..).unwrap_or_default();
            Ok(match kind {
                kind if AVC_SAMPLE_ENTRIES.contains(&kind) => {
                    match find_entry_child(children, b"avcC") {
                        Some(avcc) => Some((VideoCodec::H264, parse_avcc(avcc)?.parameter_sets)),
                        None => None,
                    }
                }
                kind if HEVC_SAMPLE_ENTRIES.contains(&kind)
                    || HEVC_TILE_BASE_SAMPLE_ENTRIES.contains(&kind) =>
                {
                    match find_entry_child(children, b"hvcC") {
                        Some(hvcc) => Some((VideoCodec::H265, parse_hvcc(hvcc)?.parameter_sets)),
                        None => None,
                    }
                }
                b"av02" => Some((VideoCodec::Av2, parse_av2c_config(entry)?)),
                b"vvc1" | b"vvi1" => Some((VideoCodec::H266, vvc_entry_param_sets(entry)?)),
                _ => None,
            })
        })
        .collect()
}

/// Parse a progressive (`moov`+`mdat`, no `moof`) multi-track file: every A/V /
/// text track's samples, keyed by `track_ID`, interleaved in decode-time order. The progressive analog
/// of [`parse_fragments_multi`], for files that carry several tracks in classic sample-table layout rather than
/// fragments. Each track's `stbl` is walked independently against its own
/// timescale and de-framing; tracks absent from `tracks` are skipped.
// ffmpeg's frag_keyframe without empty_moov keeps the first fragment's samples in the moov
pub(crate) fn moov_holds_samples(moov: &[u8]) -> bool {
    find_box(moov, b"mvex").is_none()
        || boxes(moov)
            .filter(|(kind, _)| *kind == b"trak")
            .filter_map(|(_, trak)| find_path(trak, &[b"mdia", b"minf", b"stbl", b"stsz"]))
            .any(|stsz| be32(stsz, 8).is_ok_and(|count| count > 0))
}

pub(crate) fn parse_progressive_multi(
    data: &[u8],
    tracks: &[TrackHeader],
    mut decrypt: Option<SampleDecrypt<'_>>,
) -> Result<Vec<(u32, Sample)>, G2gError> {
    let moov = find_box(data, b"moov").ok_or(G2gError::CapsMismatch)?;
    let mut out = Vec::new();
    let file = FileWindow {
        bytes: data,
        start: 0,
    };
    let indexes = progressive_track_indexes(moov, file, tracks, data.len() as u64)?
        .ok_or(G2gError::CapsMismatch)?;
    for (track_id, index) in indexes {
        out.extend(
            index
                .unpack_all(data, &mut decrypt)?
                .into_iter()
                .map(|sample| (track_id, sample)),
        );
    }
    // Stable, so each track keeps its own sample order.
    out.sort_by_key(|(_, sample)| sample.dts_ns);
    Ok(out)
}

// each track's samples in the order the file stores them, the moov's ahead of the fragments'
pub(crate) fn parse_whole_file(
    data: &[u8],
    tracks: &[TrackHeader],
    base_offset: u64,
    fragment_starts: &mut FragmentStarts,
    mut decrypt: Option<SampleDecrypt<'_>>,
) -> Result<Vec<(u32, Sample)>, G2gError> {
    let moov = find_box(data, b"moov").ok_or(G2gError::CapsMismatch)?;
    let mut samples = Vec::new();
    if moov_holds_samples(moov) {
        let decrypt = decrypt.as_mut().map(|decrypt| &mut **decrypt as _);
        samples = parse_progressive_multi(data, tracks, decrypt)?;
    }
    let first_moof = boxes_at(data).find_map(|(kind, _, at)| (kind == b"moof").then_some(at));
    if let Some(first_moof) = first_moof {
        // the moov's own samples sit in an mdat no moof describes
        samples.extend(parse_fragments_multi(
            &data[first_moof..],
            tracks,
            base_offset.saturating_add(first_moof as u64),
            fragment_starts,
            decrypt,
        )?);
    }
    Ok(samples)
}

// in `tracks` order, without the tracks the moov has no trak for
// None when an encrypted track's sample aux info lies outside the window
pub(crate) fn progressive_track_indexes(
    moov: &[u8],
    file: FileWindow<'_>,
    tracks: &[TrackHeader],
    stream_len: u64,
) -> Result<Option<Vec<(u32, ProgressiveTrackIndex)>>, G2gError> {
    let mut indexes = Vec::new();
    for track in tracks {
        let Some(trak) = find_trak_by_id(moov, track.track_id) else {
            continue;
        };
        let mdia = find_box(trak, b"mdia").ok_or(G2gError::CapsMismatch)?;
        let stbl = find_path(mdia, &[b"minf", b"stbl"]).ok_or(G2gError::CapsMismatch)?;
        let framing = SampleFraming::of(&track.kind);
        let mut index = ProgressiveTrackIndex::read(
            stbl,
            track.timescale,
            framing,
            stream_len,
            declared_media_duration(mdia)?,
        )?;
        if let Some(cenc) = &track.cenc {
            let chunk_sample_counts: Vec<usize> = chunk_sample_counts(stbl, &chunk_offsets(stbl)?)?
                .into_iter()
                .map(|(_, count)| count)
                .collect();
            let crypts =
                stored_sample_crypt(stbl, file, &chunk_sample_counts, cenc, index.samples.len())?;
            let Some(crypts) = crypts else {
                return Ok(None);
            };
            index.crypts = Some(crypts);
        }
        // an stss listing only some samples does not make an intra-only codec's other samples depend on them
        let every_sample_sync = match &track.kind {
            TrackKind::Video { codec, .. } => intra_only(*codec),
            TrackKind::RawVideo { .. } => true,
            _ => false,
        };
        for stored in &mut index.samples {
            stored.keyframe |= every_sample_sync;
        }
        indexes.push((track.track_id, index));
    }
    Ok(Some(indexes))
}

/// Cap on the chapters a QuickTime chapter track yields. Its sample count is
/// the file's claim, and each sample costs a whole [`Chapter`], so the walk
/// stops rather than sizing the list from the file. (The `chpl` path needs no
/// cap: its count field is one byte.)
const MAX_CHAPTER_TRACK_CHAPTERS: usize = 4096;

/// The chapters a progressive MP4 declares: the QuickTime chapter text
/// track when the file has one and `data` holds its samples, else the Nero
/// `chpl` list in `moov/udta`. The text track is preferred because it carries a
/// duration per chapter, which `chpl` cannot express; a `moov`-first (faststart)
/// file being read before its `mdat` lands falls back to `chpl`.
pub(crate) fn parse_chapters(data: &[u8]) -> Vec<Chapter> {
    let Some(moov) = find_box(data, b"moov") else {
        return Vec::new();
    };
    let from_track = chapter_track_chapters(data, moov);
    if !from_track.is_empty() {
        return from_track;
    }
    parse_chpl(moov)
}

/// The chapters of the QuickTime chapter text track, empty when the file has
/// none. A media `trak` points at it with a `tref/chap` naming its `track_ID`;
/// that track's samples are the chapter titles, timed by its own sample table,
/// so one sample is one chapter running for that sample's duration.
fn chapter_track_chapters(data: &[u8], moov: &[u8]) -> Vec<Chapter> {
    let chapter_track_id = boxes(moov)
        .filter(|(kind, _)| *kind == b"trak")
        // A `tref/chap` may name several tracks; the first is the chapter track.
        .find_map(|(_, trak)| be32(find_path(trak, &[b"tref", b"chap"])?, 0).ok());
    let Some(chapter_track_id) = chapter_track_id else {
        return Vec::new();
    };
    let Some(trak) = find_trak_by_id(moov, chapter_track_id) else {
        return Vec::new();
    };
    let Some(mdia) = find_box(trak, b"mdia") else {
        return Vec::new();
    };
    // mdhd v0: timescale at payload offset 12, like every other track here.
    let Some(mdhd) = find_box(mdia, b"mdhd").filter(|m| m.first() == Some(&0)) else {
        return Vec::new();
    };
    let Ok(timescale) = be32(mdhd, 12) else {
        return Vec::new();
    };
    if timescale == 0 {
        return Vec::new();
    }
    let Some(stbl) = find_path(mdia, &[b"minf", b"stbl"]) else {
        return Vec::new();
    };
    let Ok(samples) = parse_progressive_track(data, stbl, timescale, SampleFraming::PassThrough)
    else {
        return Vec::new();
    };
    samples
        .iter()
        .take(MAX_CHAPTER_TRACK_CHAPTERS)
        .filter_map(|sample| {
            let title = chapter_sample_title(&sample.annexb)?;
            Some(Chapter {
                start_ns: sample.pts_ns,
                end_ns: Some(sample.pts_ns.saturating_add(sample.duration_ns)),
                title,
                language: None,
                sub_chapters: Vec::new(),
            })
        })
        .collect()
}

/// The title out of one QuickTime chapter-track sample: a big-endian `u16` byte
/// length, the text, then trailing atoms (an `encd` text encoding) this ignores.
/// The text is UTF-8 unless it opens with a byte-order mark, which is how
/// QuickTime and iTunes store a non-ASCII title.
fn chapter_sample_title(sample: &[u8]) -> Option<String> {
    let length = u16::from_be_bytes(sample.get(0..2)?.try_into().ok()?) as usize;
    let text = sample.get(2..2 + length)?;
    match text {
        [0xFE, 0xFF, rest @ ..] => decode_utf16(rest, true),
        [0xFF, 0xFE, rest @ ..] => decode_utf16(rest, false),
        _ => core::str::from_utf8(text).ok().map(String::from),
    }
}

/// Decode UTF-16 code units of the given endianness, or `None` for an odd byte
/// count or an unpaired surrogate.
fn decode_utf16(bytes: &[u8], big_endian: bool) -> Option<String> {
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units = bytes.as_chunks::<2>().0.iter().map(|pair| {
        let pair = [pair[0], pair[1]];
        if big_endian {
            u16::from_be_bytes(pair)
        } else {
            u16::from_le_bytes(pair)
        }
    });
    char::decode_utf16(units)
        .collect::<Result<String, _>>()
        .ok()
}

/// The `trak` box (payload) in `moov` whose `tkhd` carries `track_id`, or `None`.
pub(crate) fn find_trak_by_id(moov: &[u8], track_id: u32) -> Option<&[u8]> {
    boxes(moov)
        .filter(|(k, _)| *k == b"trak")
        .map(|(_, t)| t)
        .find(|trak| {
            find_box(trak, b"tkhd")
                .and_then(|tkhd| read_tkhd(tkhd).ok())
                .map(|tkhd| tkhd.track_id)
                == Some(track_id)
        })
}

// the sample duration and size a tfhd or trex declares, each 0 when undeclared
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SampleDefaults {
    pub(crate) duration: u32,
    pub(crate) size: u32,
    pub(crate) flags: Option<u32>,
}

impl SampleDefaults {
    // a field the tfhd declares overrides the trex one
    fn or_trex(self, trex: SampleDefaults) -> SampleDefaults {
        SampleDefaults {
            duration: if self.duration == 0 {
                trex.duration
            } else {
                self.duration
            },
            size: if self.size == 0 { trex.size } else { self.size },
            flags: self.flags.or(trex.flags),
        }
    }
}

// `None` when the traf carries no tfdt
pub(crate) fn tfdt_base_decode_time(traf: &[u8]) -> Result<Option<u64>, G2gError> {
    find_box(traf, b"tfdt").map(read_tfdt).transpose()
}

pub(crate) fn read_tfdt(tfdt: &[u8]) -> Result<u64, G2gError> {
    match tfdt.first() {
        Some(1) => be64(tfdt, 4),
        Some(0) => Ok(u64::from(be32(tfdt, 4)?)),
        _ => Err(G2gError::CapsMismatch),
    }
}

/// A `traf`'s `tfhd` `default_sample_duration`, `default_sample_size` and
/// `default_sample_flags` (ISO 14496-12 8.8.7), each absent when the box does not
/// declare it. A `trun` may
/// lean on any of them instead of repeating it per sample, which is what ffmpeg's
/// fragmented and CMAF output does (a constant-bitrate audio fragment often
/// carries neither field in its `trun`).
pub(crate) fn tfhd_defaults(tfhd: &[u8]) -> Result<SampleDefaults, G2gError> {
    let flags = be32(tfhd, 0)? & 0x00FF_FFFF;
    // version/flags + track_ID, then the optional fields in declaration order.
    let mut at = 8usize;
    if flags & 0x01 != 0 {
        at += 8; // base_data_offset
    }
    if flags & 0x02 != 0 {
        at += 4; // sample_description_index
    }
    let duration = if flags & 0x08 != 0 {
        let d = be32(tfhd, at)?;
        at += 4;
        d
    } else {
        0
    };
    let size = if flags & 0x10 != 0 {
        let s = be32(tfhd, at)?;
        at += 4;
        s
    } else {
        0
    };
    let sample_flags = if flags & 0x20 != 0 {
        Some(be32(tfhd, at)?)
    } else {
        None
    };
    Ok(SampleDefaults {
        duration,
        size,
        flags: sample_flags,
    })
}

/// `sample_flags` bit 16: the sample is *not* a sync sample (ISO/IEC 14496-12).
const NON_SYNC: u32 = 0x0001_0000;
// sample_depends_on 1: the sample references other samples
const DEPENDS_ON_OTHERS: u32 = 0x0100_0000;

// libavformat reads either bit as a non-keyframe
fn sample_flags_sync(flags: u32) -> bool {
    flags & (NON_SYNC | DEPENDS_ON_OTHERS) == 0
}

/// Whether the first sample a `trun` describes is a sync sample, i.e. whether
/// the fragment it belongs to opens at a random access point. A `trun` that
/// states no flags at all (neither the first-sample override nor per-sample
/// flags) is taken to open at one, which is what a fragment without sample
/// dependency information implies.
pub(crate) fn trun_data_offset(trun: &[u8]) -> Result<Option<i32>, G2gError> {
    let flags = be32(trun, 0)? & 0x00FF_FFFF;
    if flags & 0x001 == 0 {
        return Ok(None);
    }
    Ok(Some(be32(trun, 8)? as i32))
}

pub(crate) fn trun_first_sample_flags(trun: &[u8]) -> Result<Option<u32>, G2gError> {
    let flags = be32(trun, 0)? & 0x00FF_FFFF;
    if flags & 0x004 == 0 {
        return Ok(None);
    }
    let at = if flags & 0x001 != 0 { 12 } else { 8 };
    Ok(Some(be32(trun, at)?))
}

pub(crate) fn trun_first_sample_is_sync(trun: &[u8]) -> Result<bool, G2gError> {
    let flags = be32(trun, 0)? & 0x00FF_FFFF;
    // version/flags + sample_count, then the optional fields in declaration order.
    let mut at = 8usize;
    if flags & 0x001 != 0 {
        at += 4; // data_offset
    }
    if let Some(first_sample_flags) = trun_first_sample_flags(trun)? {
        return Ok(first_sample_flags & NON_SYNC == 0);
    }
    if flags & 0x400 != 0 {
        if flags & 0x100 != 0 {
            at += 4; // sample_duration
        }
        if flags & 0x200 != 0 {
            at += 4; // sample_size
        }
        return Ok(be32(trun, at)? & NON_SYNC == 0);
    }
    Ok(true)
}

// durations and offsets in track timescale ticks
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrunSample {
    pub(crate) size: u32,
    pub(crate) duration: u32,
    pub(crate) composition_offset: i64,
    // None when neither the trun nor the defaults carry sample flags
    pub(crate) sync: Option<bool>,
}

pub(crate) const TRUN_SAMPLE_DURATION: u32 = 0x100;
pub(crate) const TRUN_SAMPLE_SIZE: u32 = 0x200;
pub(crate) const TRUN_SAMPLE_FLAGS: u32 = 0x400;
pub(crate) const TRUN_COMPOSITION_OFFSET: u32 = 0x800;

// the fields a `trun` states for one sample, the first one's flags also from its first_sample_flags
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrunRecord {
    pub(crate) duration: Option<u32>,
    pub(crate) size: Option<u32>,
    pub(crate) flags: Option<u32>,
    pub(crate) composition_offset: Option<i64>,
}

/// The records of a `trun` (v0 or v1). Both versions read the per-sample
/// composition-time offset signed, as ffmpeg does, since encoders write negative
/// offsets into v0 too. A `trun` without per-sample fields does not bound its
/// own sample count, so `fragment_len` does (each sample occupies bytes there).
pub(crate) fn trun_records(
    trun: &[u8],
    fragment_len: usize,
) -> Result<impl Iterator<Item = TrunRecord> + '_, G2gError> {
    if !matches!(trun.first(), Some(0 | 1)) {
        return Err(G2gError::CapsMismatch); // unknown trun version
    }
    let flags = be32(trun, 0)? & 0x00FF_FFFF;
    let count = be32(trun, 4)? as usize;
    let mut at = 8usize;
    if flags & 0x1 != 0 {
        at += 4; // data offset, read by `trun_data_offset`
    }
    let first_sample_flags = trun_first_sample_flags(trun)?;
    if first_sample_flags.is_some() {
        at += 4;
    }
    let per_sample = [
        TRUN_SAMPLE_DURATION,
        TRUN_SAMPLE_SIZE,
        TRUN_SAMPLE_FLAGS,
        TRUN_COMPOSITION_OFFSET,
    ]
    .iter()
    .filter(|&&field| flags & field != 0)
    .count()
        * 4;
    let records = trun.get(at..).ok_or(G2gError::CapsMismatch)?;
    let bound = records
        .len()
        .checked_div(per_sample)
        .unwrap_or(fragment_len);
    if count > bound {
        return Err(G2gError::CapsMismatch);
    }
    Ok((0..count).map(move |index| {
        let mut fields = records[index * per_sample..][..per_sample]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|field| u32::from_be_bytes(*field));
        let mut stated = |field: u32| (flags & field != 0).then(|| fields.next()).flatten();
        TrunRecord {
            duration: stated(TRUN_SAMPLE_DURATION),
            size: stated(TRUN_SAMPLE_SIZE),
            flags: stated(TRUN_SAMPLE_FLAGS).or(first_sample_flags.filter(|_| index == 0)),
            composition_offset: stated(TRUN_COMPOSITION_OFFSET).map(read_composition_offset),
        }
    }))
}

/// A `trun` that omits the per-sample duration, size or flags takes them from
/// `defaults`; a duration neither carries is `0`, but a *size* neither carries is
/// fatal (the samples could not be split).
pub(crate) fn parse_trun(
    trun: &[u8],
    defaults: SampleDefaults,
    fragment_len: usize,
) -> Result<Vec<TrunSample>, G2gError> {
    if be32(trun, 0)? & TRUN_SAMPLE_SIZE == 0 && defaults.size == 0 {
        return Err(G2gError::CapsMismatch); // no sample sizes anywhere
    }
    let samples = trun_records(trun, fragment_len)?.map(|record| TrunSample {
        size: record.size.unwrap_or(defaults.size),
        duration: record.duration.unwrap_or(defaults.duration),
        composition_offset: record.composition_offset.unwrap_or(0),
        sync: record.flags.or(defaults.flags).map(sample_flags_sync),
    });
    Ok(samples.collect())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FragmentSampleTiming {
    pub(crate) size: u32,
    pub(crate) sync: Option<bool>,
    pub(crate) dts_ns: u64,
    pub(crate) pts_ns: u64,
    pub(crate) duration_ns: u64,
}

fn fragment_sample_timings(
    base_time: u64,
    samples: &[TrunSample],
    timescale: u32,
    composition_shift: u64,
) -> Vec<FragmentSampleTiming> {
    let mut decode_time = base_time;
    samples
        .iter()
        .map(|sample| {
            let timing = FragmentSampleTiming {
                size: sample.size,
                sync: sample.sync,
                dts_ns: ticks_to_ns(decode_time, timescale),
                pts_ns: ticks_to_ns(
                    decode_time
                        .saturating_add(composition_shift)
                        .saturating_add_signed(sample.composition_offset),
                    timescale,
                ),
                duration_ns: ticks_to_ns(u64::from(sample.duration), timescale),
            };
            // base_time and durations are untrusted
            decode_time = decode_time.saturating_add(u64::from(sample.duration));
            timing
        })
        .collect()
}

fn is_reframed(codec: VideoCodec) -> bool {
    matches!(
        codec,
        VideoCodec::H264
            | VideoCodec::H265
            | VideoCodec::H265Tile
            | VideoCodec::H266
            | VideoCodec::Av2
    )
}

fn elementary_video_sample(codec: VideoCodec, stored: Cow<'_, [u8]>) -> Result<Vec<u8>, G2gError> {
    match codec {
        VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H265Tile | VideoCodec::H266 => {
            avcc_to_annexb(&stored)
        }
        VideoCodec::Av2 => Ok(crate::av2obu::with_delimiter(&stored)),
        _ => Ok(stored.into_owned()),
    }
}

/// 4-byte-length-prefixed AVCC NALUs back to Annex-B start codes.
fn avcc_to_annexb(avcc: &[u8]) -> Result<Vec<u8>, G2gError> {
    crate::annexb::length_prefixed_to_annexb(avcc, crate::annexb::AVCC_LENGTH_SIZE)
        .ok_or(G2gError::CapsMismatch)
}

/// Incremental CMAF chunk splitter for a segment still being written: fed
/// a segment response as its bytes arrive, it yields each complete chunk (the run
/// of boxes up to and including an `mdat`), so a low-latency packager's
/// `styp`+`moof`+`mdat` chunks flow downstream while the rest of the segment is
/// still on the wire. Every fed byte comes back out exactly once and in order
/// ([`CmafChunker::next_chunk`], then the [`CmafChunker::finish`] remainder), so
/// chunked and whole-response consumption hand a demuxer the same byte stream.
///
/// `max` bounds what may be held for one chunk: a box declaring more than that,
/// or a pending run growing past it, fails loud instead of buffering on an
/// attacker-chosen length.
#[cfg(any(test, feature = "dash"))]
#[derive(Debug)]
pub(crate) struct CmafChunker {
    /// Fed bytes not yet yielded.
    buf: Vec<u8>,
    /// How much of `buf`'s front is already framed as whole boxes (none of them
    /// an `mdat`), so a rescan resumes at the box still arriving.
    framed: usize,
    max: usize,
}

#[cfg(any(test, feature = "dash"))]
impl CmafChunker {
    pub(crate) fn new(max: usize) -> Self {
        Self {
            buf: Vec::new(),
            framed: 0,
            max,
        }
    }

    /// Take newly arrived body bytes.
    pub(crate) fn feed(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        if self.buf.len().saturating_add(bytes.len()) > self.max {
            return Err(G2gError::CapsMismatch);
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// The next complete chunk, or `None` while it is still arriving. Call until
    /// it yields `None` after every [`CmafChunker::feed`].
    pub(crate) fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, G2gError> {
        loop {
            let Some(total) = next_box_len(&self.buf[self.framed..])? else {
                return Ok(None);
            };
            if total > self.max {
                return Err(G2gError::CapsMismatch);
            }
            let end = self.framed.saturating_add(total);
            if self.buf.len() < end {
                return Ok(None); // the rest of this box is still in flight
            }
            let mdat = &self.buf[self.framed + 4..self.framed + 8] == b"mdat";
            self.framed = end;
            if mdat {
                let chunk: Vec<u8> = self.buf.drain(..self.framed).collect();
                self.framed = 0;
                return Ok(Some(chunk));
            }
        }
    }

    /// Whatever is left when the body ends: a chunkless response (an init
    /// segment's `ftyp`+`moov`), a trailing box after the last `mdat`, or the tail
    /// of a truncated transfer. Verbatim, so what reaches the demuxer is the
    /// response body either way.
    pub(crate) fn finish(&mut self) -> Option<Vec<u8>> {
        self.framed = 0;
        (!self.buf.is_empty()).then(|| core::mem::take(&mut self.buf))
    }
}

#[cfg(test)]
pub(crate) fn parse_progressive(
    data: &[u8],
    timescale: u32,
    codec: VideoCodec,
) -> Result<Vec<Sample>, G2gError> {
    let stbl = find_path(data, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"])
        .ok_or(G2gError::CapsMismatch)?;
    parse_progressive_track(data, stbl, timescale, SampleFraming::Video(codec))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `trak` holding only an `edts/elst` built from raw entry bytes.
    fn trak_with_elst(version: u8, entries: u32, entry: &[u8]) -> Vec<u8> {
        use crate::mp4box::{full_box, mp4_box};
        let mut p = entries.to_be_bytes().to_vec();
        p.extend_from_slice(entry);
        mp4_box(b"edts", &full_box(b"elst", version, 0, &p))
    }

    fn stts_box(entry_count: u32, entries: &[(u32, u32)]) -> Vec<u8> {
        let mut payload = entry_count.to_be_bytes().to_vec();
        for (count, delta) in entries {
            payload.extend_from_slice(&count.to_be_bytes());
            payload.extend_from_slice(&delta.to_be_bytes());
        }
        crate::mp4box::full_box(b"stts", 0, 0, &payload)
    }

    #[test]
    fn constant_framerate_needs_one_nonzero_sample_delta() {
        const TIMESCALE: u32 = 1_200_000;
        let table = |entries: &[(u32, u32)]| stts_box(entries.len() as u32, entries);
        assert_eq!(
            constant_framerate_q16(&table(&[(10, 50_000)]), TIMESCALE),
            Some(24 << 16)
        );
        assert_eq!(
            constant_framerate_q16(&table(&[(9, 50_000), (1, 40_000)]), TIMESCALE),
            None,
            "a varying delta"
        );
        assert_eq!(constant_framerate_q16(&table(&[(10, 0)]), TIMESCALE), None);
        assert_eq!(
            constant_framerate_q16(&table(&[(10, 1)]), u32::MAX),
            None,
            "a rate past the Q16 range"
        );
        assert_eq!(constant_framerate_q16(&table(&[]), TIMESCALE), None);
        assert_eq!(
            constant_framerate_q16(&stts_box(u32::MAX, &[(10, 50_000)]), TIMESCALE),
            None,
            "an entry count past the box"
        );
    }

    fn start(trak: &[u8]) -> u64 {
        edit_media_start(&edit_list(trak))
    }

    #[test]
    fn edit_media_start_reads_the_first_edit() {
        // v0: segment_duration u32, media_time i32, rate.
        let v0 = [
            48_000u32.to_be_bytes(),
            1024u32.to_be_bytes(),
            0x0001_0000u32.to_be_bytes(),
        ]
        .concat();
        assert_eq!(start(&trak_with_elst(0, 1, &v0)), 1024);
        // v1: segment_duration u64, media_time i64, rate.
        let v1 = [
            48_000u64.to_be_bytes().as_slice(),
            &2048u64.to_be_bytes(),
            &0x0001_0000u32.to_be_bytes(),
        ]
        .concat();
        assert_eq!(start(&trak_with_elst(1, 1, &v1)), 2048);
    }

    #[test]
    fn edit_media_start_ignores_delays_and_malformed_lists() {
        assert_eq!(start(&[]), 0, "no edit list");
        // An empty edit (media_time -1) delays the presentation; it trims nothing.
        let empty = [
            1000u32.to_be_bytes(),
            u32::MAX.to_be_bytes(),
            0x0001_0000u32.to_be_bytes(),
        ]
        .concat();
        assert_eq!(start(&trak_with_elst(0, 1, &empty)), 0);
        // No entries, a truncated entry, and an unknown version all fall back.
        assert_eq!(start(&trak_with_elst(0, 0, &[])), 0);
        assert_eq!(start(&trak_with_elst(0, 1, &[0, 0, 1])), 0);
        assert_eq!(start(&trak_with_elst(2, 1, &[0; 20])), 0);
    }

    #[test]
    fn edit_media_stop_ends_the_only_media_edit() {
        const MOVIE_TIMESCALE: u32 = 1000;
        const MEDIA_TIMESCALE: u32 = 12_800;
        let edit = |duration: u32, media_time: u32| {
            [
                duration.to_be_bytes(),
                media_time.to_be_bytes(),
                0x0001_0000u32.to_be_bytes(),
            ]
            .concat()
        };
        let stop = |trak: &[u8]| {
            presented_spans(&edit_list(trak), MOVIE_TIMESCALE, MEDIA_TIMESCALE)
                .and_then(|spans| spans.last().map(|span| span.end))
        };
        // 710 ms is 9088 media ticks past the edit's start
        assert_eq!(stop(&trak_with_elst(0, 1, &edit(710, 3584))), Some(12_672));
        assert_eq!(stop(&[]), None, "no edit list");
        assert_eq!(stop(&trak_with_elst(0, 1, &edit(0, 3584))), None, "open");
        assert_eq!(
            stop(&trak_with_elst(0, 1, &edit(710, u32::MAX))),
            None,
            "an empty edit"
        );
        let two_edits = [edit(710, 3584), edit(710, 0)].concat();
        assert_eq!(stop(&trak_with_elst(0, 2, &two_edits)), None);
        assert_eq!(
            presented_spans(
                &edit_list(&trak_with_elst(0, 1, &edit(710, 3584))),
                0,
                MEDIA_TIMESCALE
            ),
            None,
            "a zero movie timescale"
        );
    }

    #[test]
    fn two_edits_present_their_media_back_to_back() {
        const MOVIE_TIMESCALE: u32 = 1000;
        const MEDIA_TIMESCALE: u32 = 12_288;
        const FIRST_EDIT_MEDIA: u32 = 1024;
        const FIRST_EDIT_MS: u32 = 750;
        const SECOND_EDIT_MEDIA: u32 = 13_312;
        const SECOND_EDIT_MS: u32 = 1000;
        const EMPTY_EDIT_MS: u32 = 500;
        // every duration here is a whole number of media ticks
        let ticks_in =
            |ms: u32| u64::from(ms) * u64::from(MEDIA_TIMESCALE) / u64::from(MOVIE_TIMESCALE);
        let ns = |ticks: u64| ticks_to_ns(ticks, MEDIA_TIMESCALE);
        let edit = |duration: u32, media_time: u32| {
            [
                duration.to_be_bytes(),
                media_time.to_be_bytes(),
                0x0001_0000u32.to_be_bytes(),
            ]
            .concat()
        };
        let elst = [
            edit(EMPTY_EDIT_MS, u32::MAX),
            edit(FIRST_EDIT_MS, FIRST_EDIT_MEDIA),
            edit(SECOND_EDIT_MS, SECOND_EDIT_MEDIA),
        ]
        .concat();
        let edits = edit_list(&trak_with_elst(0, 3, &elst));
        let spans =
            presented_spans(&edits, MOVIE_TIMESCALE, MEDIA_TIMESCALE).expect("two media edits");
        let first_end = u64::from(FIRST_EDIT_MEDIA) + ticks_in(FIRST_EDIT_MS);
        let second_end = u64::from(SECOND_EDIT_MEDIA) + ticks_in(SECOND_EDIT_MS);
        assert_eq!(
            spans,
            [
                u64::from(FIRST_EDIT_MEDIA)..first_end,
                u64::from(SECOND_EDIT_MEDIA)..second_end
            ]
        );
        let track = TrackHeader {
            track_id: 1,
            timescale: MEDIA_TIMESCALE,
            kind: TrackKind::Video {
                codec: VideoCodec::H264,
                width: 64,
                height: 48,
                pixel_aspect: PixelAspect::Any,
                colorimetry: Colorimetry::UNKNOWN,
                param_sets: Vec::new(),
                stored_as_annexb: false,
            },
            cenc: None,
            tags: TagList::default(),
            media_start: edit_media_start(&edits),
            delay_ns: 0,
            media_stop: Some(second_end),
            edit_gaps: edit_gaps(&spans, MEDIA_TIMESCALE),
            replayed_edits: Vec::new(),
            trex_defaults: SampleDefaults::default(),
            clean_aperture: None,
            grid_tile: None,
            tile_base: None,
            is_enhancement_layer: false,
            composition_shift: 0,
        };
        let gap_ns = ns(u64::from(SECOND_EDIT_MEDIA)) - ns(first_end);
        let segment = track.presentation_segment();
        assert_eq!(segment.start, ns(u64::from(FIRST_EDIT_MEDIA)));
        let stop = ns(second_end) - gap_ns;
        assert_eq!(segment.stop, Some(stop));
        let sample = |pts: u64, dts: u64| Sample {
            annexb: Vec::new(),
            pts_ns: ns(pts),
            dts_ns: ns(dts),
            duration_ns: 0,
            keyframe: false,
            start_discard_ns: 0,
            end_discard_ns: 0,
        };
        let late_track = TrackHeader {
            delay_ns: ns(MEDIA_TIMESCALE.into()),
            ..track.clone()
        };
        let first_media = u64::from(FIRST_EDIT_MEDIA);
        assert!(late_track.edited_sample(sample(first_media - 1, 0)).pts_ns < segment.start);
        assert_eq!(
            late_track.edited_sample(sample(first_media, 0)).pts_ns,
            segment.start + late_track.delay_ns
        );
        let in_first = track.edited_sample(sample(first_end - 1, first_end - 2));
        assert_eq!(
            (in_first.pts_ns, in_first.dts_ns),
            (ns(first_end - 1), ns(first_end - 2))
        );
        let in_second = track.edited_sample(sample(u64::from(SECOND_EDIT_MEDIA), first_end + 1));
        assert_eq!(
            in_second.pts_ns,
            ns(first_end),
            "the second edit follows the first"
        );
        assert_eq!(
            in_second.dts_ns,
            ns(first_end),
            "a decode time in the gap closes up"
        );
        let in_gap = track.edited_sample(sample(first_end, first_end));
        assert!(!segment.presents(in_gap.pts_ns), "the gap is cut");
        assert_eq!(in_gap.dts_ns, ns(first_end));
    }
    #[test]
    fn a_replayed_edit_list_presents_its_media_again() {
        // Airplane.mov's timescale and frame spacing
        const TIMESCALE: u32 = 600;
        const FRAME_TICKS: u32 = 40;
        let edit = |duration: u32, media_time: u32| {
            [
                duration.to_be_bytes(),
                media_time.to_be_bytes(),
                0x0001_0000u32.to_be_bytes(),
            ]
            .concat()
        };
        // both frames, the second again, then the third
        let elst = [
            edit(2 * FRAME_TICKS, 0),
            edit(FRAME_TICKS, FRAME_TICKS),
            edit(FRAME_TICKS, 2 * FRAME_TICKS),
        ]
        .concat();
        let edits = edit_list(&trak_with_elst(0, 3, &elst));
        assert_eq!(presented_spans(&edits, TIMESCALE, TIMESCALE), None);
        let replayed = replayed_edits(&edits, TIMESCALE, TIMESCALE).expect("three media edits");
        let track = TrackHeader {
            track_id: 1,
            timescale: TIMESCALE,
            kind: TrackKind::Video {
                codec: VideoCodec::H264,
                width: 64,
                height: 48,
                pixel_aspect: PixelAspect::Any,
                colorimetry: Colorimetry::UNKNOWN,
                param_sets: Vec::new(),
                stored_as_annexb: false,
            },
            cenc: None,
            tags: TagList::default(),
            media_start: edit_media_start(&edits),
            delay_ns: 0,
            media_stop: replayed_media_stop(edit_media_start(&edits), &replayed),
            edit_gaps: Vec::new(),
            replayed_edits: replayed,
            trex_defaults: SampleDefaults::default(),
            clean_aperture: None,
            grid_tile: None,
            tile_base: None,
            is_enhancement_layer: false,
            composition_shift: 0,
        };
        let ns = |ticks: u32| ticks_to_ns(u64::from(ticks), TIMESCALE);
        let sample = |index: u32, keyframe: bool| Sample {
            annexb: Vec::from([index as u8]),
            pts_ns: ns(index * FRAME_TICKS),
            dts_ns: ns(index * FRAME_TICKS),
            duration_ns: ns(FRAME_TICKS),
            keyframe,
            start_discard_ns: 0,
            end_discard_ns: 0,
        };
        let samples = Vec::from([sample(0, true), sample(1, false), sample(2, true)]);
        let segment = track.presentation_segment();
        assert_eq!(segment.stop, Some(ns(4 * FRAME_TICKS)));

        let edited = track.edited_samples(samples);
        let order: Vec<u8> = edited.iter().map(|sample| sample.annexb[0]).collect();
        assert_eq!(
            order,
            [0, 1, 0, 1, 2],
            "the second edit decodes from the keyframe"
        );
        let presented: Vec<u64> = edited
            .iter()
            .map(|sample| sample.pts_ns)
            .filter(|pts| segment.presents(*pts))
            .collect();
        assert_eq!(
            presented,
            [0, 1, 2, 3].map(|frame| ns(frame * FRAME_TICKS)),
            "the reference decoded again for the replay is not shown"
        );
    }

    const CLAP_PICTURE: (u16, u16) = (64, 48);

    fn clap_payload(fields: [i32; 8]) -> Vec<u8> {
        fields
            .iter()
            .flat_map(|field| field.to_be_bytes())
            .collect()
    }

    // one avc1 entry of the picture size, holding only the given clap payload
    fn avc1_entries_with(child: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let (width, height) = CLAP_PICTURE;
        let mut entry = alloc::vec![0u8; VISUAL_SAMPLE_ENTRY_CHILDREN_AT];
        entry[VISUAL_SAMPLE_ENTRY_WIDTH_AT..VISUAL_SAMPLE_ENTRY_WIDTH_AT + 2]
            .copy_from_slice(&width.to_be_bytes());
        entry[VISUAL_SAMPLE_ENTRY_HEIGHT_AT..VISUAL_SAMPLE_ENTRY_HEIGHT_AT + 2]
            .copy_from_slice(&height.to_be_bytes());
        entry.extend_from_slice(&crate::mp4box::mp4_box(child, payload));
        crate::mp4box::mp4_box(b"avc1", &entry)
    }

    #[test]
    fn a_zero_sized_box_ahead_of_the_avcc_is_stepped_over() {
        const SPS: [u8; 4] = [0x67, 0x42, 0x00, 0x1e];
        const PPS: [u8; 2] = [0x68, 0xce];
        let mut avcc = alloc::vec![1, 0x42, 0x00, 0x1e, 0xFF, 0xE1];
        avcc.extend_from_slice(&(SPS.len() as u16).to_be_bytes());
        avcc.extend_from_slice(&SPS);
        avcc.push(1);
        avcc.extend_from_slice(&(PPS.len() as u16).to_be_bytes());
        avcc.extend_from_slice(&PPS);
        let mut entry = alloc::vec![0u8; VISUAL_SAMPLE_ENTRY_CHILDREN_AT];
        entry.extend_from_slice(&[0, 0, 0, 0]);
        entry.extend_from_slice(b"bmdc");
        entry.extend_from_slice(&crate::mp4box::mp4_box(b"avcC", &avcc));
        let entries = crate::mp4box::mp4_box(b"avc1", &entry);
        let (kind, _) = parse_video_entry(&entries, 320, 240)
            .expect("the entry parses")
            .expect("h264 is read");
        let TrackKind::Video { param_sets, .. } = kind else {
            panic!("{kind:?}");
        };
        assert_eq!(param_sets, [SPS.to_vec(), PPS.to_vec()]);
    }

    #[test]
    fn a_colr_with_bad_fields_leaves_them_unknown() {
        let read = |colr: &[u8]| first_entry_colorimetry(&avc1_entries_with(b"colr", colr));
        assert_eq!(
            read(b"nclx\0\x09\0\x10\0\x09\x80"),
            Colorimetry {
                range: ColorRange::Full,
                ..Colorimetry::BT2100_PQ
            }
        );
        assert_eq!(
            read(b"nclc\0\x01\0\x01\0\x01"),
            Colorimetry {
                range: ColorRange::Unknown,
                ..Colorimetry::BT709
            }
        );
        // primaries 0x0109, transfer 0xffff
        assert_eq!(
            read(b"nclx\x01\x09\xff\xff\0\x01\0"),
            Colorimetry {
                range: ColorRange::Limited,
                matrix: g2g_core::MatrixCoefficients::Bt709,
                ..Colorimetry::UNKNOWN
            }
        );
        for unreadable in [
            &b""[..],
            b"ncl",
            b"nclx",
            b"nclx\0\x01\0\x01\0\x01",
            b"nclc\0\x01\0\x01\0",
            b"prof\0\x01\0\x01\0\x01\0",
        ] {
            assert_eq!(read(unreadable), Colorimetry::UNKNOWN, "{unreadable:?}");
        }
    }

    #[test]
    fn a_vpcc_gives_the_colour_a_colr_does_not_state() {
        let vpcc = crate::mp4box::mp4_box(b"vpcC", &[1, 0, 0, 0, 0, 0, 0x83, 1, 1, 1, 0, 0]);
        let bt709_full = Colorimetry {
            range: ColorRange::Full,
            ..Colorimetry::BT709
        };
        assert_eq!(stated_colorimetry(&vpcc), Some(bt709_full));
        let with_colr = |colr: &[u8]| {
            stated_colorimetry(&[&vpcc, &crate::mp4box::mp4_box(b"colr", colr)[..]].concat())
        };
        assert_eq!(
            with_colr(b"nclc\0\x02\0\x02\0\x01"),
            Some(bt709_full),
            "an unspecified code point and no range"
        );
        assert_eq!(
            with_colr(b"nclx\0\x09\0\x10\0\x09\0"),
            Some(Colorimetry::BT2100_PQ),
            "the colr counts where the two differ"
        );
        let version_0 = crate::mp4box::mp4_box(b"vpcC", &[0, 0, 0, 0, 0, 0, 0x83, 1, 1, 1, 0, 0]);
        assert_eq!(stated_colorimetry(&version_0), None);
        let truncated = crate::mp4box::mp4_box(b"vpcC", &[1, 0, 0, 0, 0, 0, 0x83, 1, 1]);
        assert_eq!(stated_colorimetry(&truncated), None);
    }

    #[test]
    fn reads_the_pasp_pixel_aspect() {
        let pasp = [40u32.to_be_bytes(), 33u32.to_be_bytes()].concat();
        assert_eq!(
            first_entry_pixel_aspect(&avc1_entries_with(b"pasp", &pasp)),
            PixelAspect::Exact(AspectRatio::new(40, 33).expect("nonzero"))
        );
        let zero_spacing = [0u32.to_be_bytes(), 1u32.to_be_bytes()].concat();
        assert_eq!(
            first_entry_pixel_aspect(&avc1_entries_with(b"pasp", &zero_spacing)),
            PixelAspect::Any
        );
        assert_eq!(
            first_entry_pixel_aspect(&avc1_entries_with(b"pasp", &[0, 0, 0, 40])),
            PixelAspect::Any,
            "a truncated pasp"
        );
    }

    #[test]
    fn reads_the_clean_aperture_as_ffmpeg_crops_it() {
        // 45 columns centred on (64 - 1) / 2 + 3 = 34.5 span 12.5 to 56.5, truncated to 12 and 56,
        // so 12 columns go on the left and 63 - 56 = 7 on the right.
        // 33 rows centred on (48 - 1) / 2 - 2 = 21.5 span 5.5 to 37.5, so 5 rows go on top and 10 below.
        let entries = avc1_entries_with(b"clap", &clap_payload([45, 1, 33, 1, 3, 1, -2, 1]));
        assert_eq!(
            clean_aperture(&entries),
            Some(CropRectangle {
                left: 12,
                top: 5,
                width: 45,
                height: 33
            })
        );
        // the same aperture in halves: 90/2 columns and 66/2 rows, offsets 6/2 and -4/2
        let halves = avc1_entries_with(b"clap", &clap_payload([90, 2, 66, 2, 6, 2, -4, 2]));
        assert_eq!(clean_aperture(&halves), clean_aperture(&entries));
    }

    #[test]
    fn a_clean_aperture_of_the_whole_picture_cuts_nothing() {
        let (width, height) = CLAP_PICTURE;
        let whole = [i32::from(width), 1, i32::from(height), 1, 0, 1, 0, 1];
        assert_eq!(
            clean_aperture(&avc1_entries_with(b"clap", &clap_payload(whole))),
            None
        );
    }

    #[test]
    fn refuses_a_clean_aperture_that_does_not_fit() {
        let (width, height) = (u32::from(CLAP_PICTURE.0), u32::from(CLAP_PICTURE.1));
        let wider_than_the_picture = i32::from(CLAP_PICTURE.0) + 2;
        for (fields, case) in [
            ([45, 0, 33, 1, 0, 1, 0, 1], "a zero aperture denominator"),
            ([45, 1, 33, 1, 0, 0, 0, 1], "a zero offset denominator"),
            ([45, 1, 33, 1, 0, -1, 0, 1], "a negative offset denominator"),
            ([-45, 1, 33, 1, 0, 1, 0, 1], "a negative aperture"),
            (
                [wider_than_the_picture, 1, 33, 1, 0, 1, 0, 1],
                "an aperture wider than the picture",
            ),
            ([45, 1, 33, 1, 20, 1, 0, 1], "an offset past the right edge"),
            ([45, 1, 33, 1, 0, 1, -20, 1], "an offset past the top edge"),
            ([0, 1, 33, 1, 0, 1, 0, 1], "an empty aperture"),
        ] {
            let clap = clap_payload(fields);
            assert!(
                clap_rectangle(&clap, width, height).is_err(),
                "{case} is refused"
            );
            assert_eq!(
                clean_aperture(&avc1_entries_with(b"clap", &clap)),
                None,
                "{case} crops nothing"
            );
        }
        let truncated = clap_payload([45, 1, 33, 1, 3, 1, -2, 1]);
        let truncated = &truncated[..truncated.len() - 1];
        assert!(clap_rectangle(truncated, width, height).is_err());
        assert_eq!(clean_aperture(&avc1_entries_with(b"clap", truncated)), None);
    }

    use alloc::vec;

    /// The chunk splitter cuts a CMAF segment after every `mdat` whatever the
    /// arrival boundaries (fed one byte at a time here, the worst case), hands
    /// every fed byte back exactly once and in order, and leaves a trailing box
    /// for `finish`.
    #[test]
    fn cmaf_chunker_splits_after_every_mdat() {
        use crate::mp4box::mp4_box;
        let styp = mp4_box(b"styp", b"cmfscmff");
        let chunk = |n: u8| [mp4_box(b"moof", &[n; 12]), mp4_box(b"mdat", &[n; 20])].concat();
        let mfra = mp4_box(b"mfra", &[0u8; 8]);
        let segment = [styp.clone(), chunk(1), chunk(2), chunk(3), mfra.clone()].concat();

        let mut chunker = CmafChunker::new(1024);
        let mut got = Vec::new();
        for byte in &segment {
            chunker.feed(&[*byte]).expect("under the cap");
            while let Some(c) = chunker.next_chunk().expect("well-formed boxes") {
                got.push(c);
            }
        }
        assert_eq!(
            got,
            vec![[styp, chunk(1)].concat(), chunk(2), chunk(3)],
            "the leading styp rides the first chunk, then one chunk per moof+mdat"
        );
        assert_eq!(
            chunker.finish(),
            Some(mfra),
            "the trailing box comes out last"
        );
        assert_eq!(chunker.finish(), None, "and only once");
        assert_eq!(
            got.concat().len() + 16,
            segment.len(),
            "no byte was dropped"
        );
    }

    /// The cap is the splitter's DoS bound: a box declaring more than it fails
    /// before the bytes are waited on, and so does a pending run growing past it.
    #[test]
    fn cmaf_chunker_bounds_declared_and_pending_sizes() {
        let mut chunker = CmafChunker::new(64);
        // An mdat claiming 1 MiB: rejected on the header, not buffered toward.
        chunker
            .feed(&[0x00, 0x10, 0x00, 0x00, b'm', b'd', b'a', b't'])
            .expect("8 bytes fit");
        assert!(
            chunker.next_chunk().is_err(),
            "over-cap box size fails loud"
        );

        let mut chunker = CmafChunker::new(64);
        assert!(
            chunker.feed(&[0u8; 65]).is_err(),
            "over-cap pending run fails"
        );
    }

    #[test]
    fn avcc_to_annexb_round_trips_length_prefixes() {
        let avcc = [0, 0, 0, 3, 0x67, 1, 2, 0, 0, 0, 2, 0x65, 3];
        let annexb = avcc_to_annexb(&avcc).unwrap();
        assert_eq!(annexb, vec![0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x65, 3]);
        // a truncated NALU fails loud
        assert!(avcc_to_annexb(&[0, 0, 0, 9, 1]).is_err());
    }

    #[test]
    fn trun_parser_reads_the_writer_profile() {
        // flags 0x701: data offset + duration + size + flags, one sample.
        let mut p = vec![0u8, 0, 7, 1];
        p.extend_from_slice(&1u32.to_be_bytes()); // count
        p.extend_from_slice(&120u32.to_be_bytes()); // data offset
        p.extend_from_slice(&3000u32.to_be_bytes()); // duration
        p.extend_from_slice(&77u32.to_be_bytes()); // size
        p.extend_from_slice(&0x0200_0000u32.to_be_bytes()); // sample flags
        let samples = parse_trun(&p, SampleDefaults::default(), 0).unwrap();
        assert_eq!(
            samples,
            vec![TrunSample {
                size: 77,
                duration: 3000,
                composition_offset: 0,
                sync: Some(true),
            }]
        );
    }

    #[test]
    fn sps_detection_reads_the_first_nal_type() {
        assert!(starts_with_param_set(
            &[0, 0, 0, 1, 0x67, 0xAA],
            VideoCodec::H264
        ));
        assert!(!starts_with_param_set(
            &[0, 0, 0, 1, 0x65, 0xAA],
            VideoCodec::H264
        ));
        assert!(starts_with_param_set(
            &[0, 0, 0, 1, 0x40, 0x01],
            VideoCodec::H265
        ));
        assert!(!starts_with_param_set(
            &[0, 0, 0, 1, 0x26, 0x01],
            VideoCodec::H265
        ));
    }

    #[test]
    fn hvcc_parser_recovers_arrays_in_order() {
        let vps: &[u8] = &[0x40, 0x01, 0xAA];
        let sps: &[u8] = &[0x42, 0x01, 0xBB, 0xCC];
        let pps: &[u8] = &[0x44, 0x01, 0xDD];
        let mut p = vec![0u8; 22];
        p[0] = 1; // configuration version
        p.push(3); // numOfArrays at offset 22
        for (ty, nalu) in [(32u8, vps), (33u8, sps), (34u8, pps)] {
            p.push(0x80 | ty);
            p.extend_from_slice(&1u16.to_be_bytes());
            p.extend_from_slice(&(nalu.len() as u16).to_be_bytes());
            p.extend_from_slice(nalu);
        }
        let sets = parse_hvcc(&p).unwrap().parameter_sets;
        assert_eq!(sets, vec![vps.to_vec(), sps.to_vec(), pps.to_vec()]);
    }

    // ffmpeg testsrc 64x48, libx264 -bf 2 -g 6, -movflags frag_keyframe+empty_moov
    const BFRAME_FRAGMENTED: &[u8] =
        include_bytes!("../tests/fixtures/h264_64x48_bframes_frag.mp4");
    // ffprobe -show_entries packet=pts,dts -of csv=p=0, in track timescale ticks
    const BFRAME_FRAGMENTED_PTS_DTS: &str =
        include_str!("../tests/fixtures/h264_64x48_bframes_frag.mp4.pts_dts");

    fn probed_pts_dts_ns(probe: &str, timescale: u32) -> Vec<(u64, u64)> {
        let ticks_ns = |ticks: &str| ticks_to_ns(ticks.parse().unwrap(), timescale);
        probe
            .lines()
            .map(|line| {
                let (pts, dts) = line.split_once(',').unwrap();
                (ticks_ns(pts), ticks_ns(dts))
            })
            .collect()
    }

    #[test]
    fn parse_fragments_applies_composition_offsets() {
        let header = parse_header(BFRAME_FRAGMENTED).unwrap();
        let samples = parse_fragments(
            BFRAME_FRAGMENTED,
            header.fragment_track(),
            0,
            &mut FragmentStarts::default(),
            None,
        )
        .unwrap();
        let pts_dts: Vec<(u64, u64)> = samples.iter().map(|s| (s.pts_ns, s.dts_ns)).collect();
        assert_eq!(
            pts_dts,
            probed_pts_dts_ns(BFRAME_FRAGMENTED_PTS_DTS, header.timescale)
        );
    }

    #[test]
    fn parse_fragments_multi_applies_composition_offsets() {
        let tracks = parse_all_tracks(BFRAME_FRAGMENTED).unwrap();
        let samples = parse_fragments_multi(
            BFRAME_FRAGMENTED,
            &tracks,
            0,
            &mut FragmentStarts::default(),
            None,
        )
        .unwrap();
        let pts_dts: Vec<(u64, u64)> = samples.iter().map(|(_, s)| (s.pts_ns, s.dts_ns)).collect();
        assert_eq!(
            pts_dts,
            probed_pts_dts_ns(BFRAME_FRAGMENTED_PTS_DTS, tracks[0].timescale)
        );
    }

    // ffmpeg testsrc 64x48, libx264 -bf 2 -g 6, -movflags frag_keyframe+empty_moov+negative_cts_offsets
    const NEGATIVE_CTS_FRAGMENTED: &[u8] =
        include_bytes!("../tests/fixtures/h264_64x48_negative_cts_frag.mp4");
    // ffmpeg's mov demuxer shifts these by the most negative trun offset, as gst's qtdemux does
    const NEGATIVE_CTS_FRAGMENTED_PTS_DTS: &str =
        include_str!("../tests/fixtures/h264_64x48_negative_cts_frag.mp4.pts_dts");

    #[test]
    fn negative_trun_offsets_shift_presentation_times() {
        let tracks = parse_all_tracks(NEGATIVE_CTS_FRAGMENTED).unwrap();
        let samples = parse_fragments_multi(
            NEGATIVE_CTS_FRAGMENTED,
            &tracks,
            0,
            &mut FragmentStarts::default(),
            None,
        )
        .unwrap();
        let pts_dts: Vec<(u64, u64)> = samples.iter().map(|(_, s)| (s.pts_ns, s.dts_ns)).collect();
        assert_eq!(
            pts_dts,
            probed_pts_dts_ns(NEGATIVE_CTS_FRAGMENTED_PTS_DTS, tracks[0].timescale)
        );
    }

    #[test]
    fn parse_trun_reads_composition_offset_signed_in_both_versions() {
        // flags 0xA01: data offset + sample size + composition offset.
        const OFFSET_FIELD: u32 = 0xFFFF_FE00;
        let build = |version: u8| {
            let mut t = alloc::vec![version, 0x00, 0x0A, 0x01];
            t.extend_from_slice(&1u32.to_be_bytes()); // sample count
            t.extend_from_slice(&0u32.to_be_bytes()); // data offset
            t.extend_from_slice(&1000u32.to_be_bytes()); // sample size
            t.extend_from_slice(&OFFSET_FIELD.to_be_bytes());
            t
        };
        let v0 = parse_trun(&build(0), SampleDefaults::default(), 0).expect("v0 parses");
        let v1 = parse_trun(&build(1), SampleDefaults::default(), 0).expect("v1 parses");
        let sample = |composition_offset| TrunSample {
            size: 1000,
            duration: 0,
            composition_offset,
            sync: None,
        };
        let expected = alloc::vec![sample(i64::from(OFFSET_FIELD as i32))];
        assert_eq!(v0, expected);
        assert_eq!(v1, expected);
    }

    #[test]
    fn parse_trun_rejects_oversized_count() {
        // flags 0x201 (data-offset + sizes), a huge count but only one sample's
        // worth of bytes: reject instead of reserving gigabytes.
        let mut t = alloc::vec![0u8, 0x00, 0x02, 0x01];
        t.extend_from_slice(&u32::MAX.to_be_bytes()); // count
        t.extend_from_slice(&0u32.to_be_bytes()); // data offset
        t.extend_from_slice(&16u32.to_be_bytes()); // a single sample size
        assert!(parse_trun(&t, SampleDefaults::default(), 0).is_err());
    }

    #[test]
    fn parse_trun_takes_first_sample_flags_then_the_defaults() {
        // flags 0x205: data offset + first sample flags + sizes, three samples.
        const DEPENDS_ON_NONE: u32 = 0x0200_0000;
        let mut t = alloc::vec![0u8, 0x00, 0x02, 0x05];
        t.extend_from_slice(&3u32.to_be_bytes()); // count
        t.extend_from_slice(&0u32.to_be_bytes()); // data offset
        t.extend_from_slice(&DEPENDS_ON_NONE.to_be_bytes()); // first sample flags
        for _ in 0..3 {
            t.extend_from_slice(&16u32.to_be_bytes());
        }
        let defaults = SampleDefaults {
            flags: Some(NON_SYNC),
            ..SampleDefaults::default()
        };
        let sync: Vec<_> = parse_trun(&t, defaults, 0)
            .unwrap()
            .iter()
            .map(|s| s.sync)
            .collect();
        assert_eq!(sync, vec![Some(true), Some(false), Some(false)]);
    }

    #[test]
    fn sample_that_depends_on_others_is_not_sync() {
        assert!(sample_flags_sync(0x0200_0000));
        assert!(!sample_flags_sync(DEPENDS_ON_OTHERS));
        assert!(!sample_flags_sync(NON_SYNC));
    }

    #[test]
    fn fragment_keyframe_follows_the_flags_except_for_intra_only_codecs() {
        let idr = [0, 0, 0, 1, 0x65, 0x88];
        assert!(!fragment_video_keyframe(
            VideoCodec::H264,
            Some(false),
            &idr
        ));
        assert!(fragment_video_keyframe(VideoCodec::H264, None, &idr));
        assert!(fragment_video_keyframe(
            VideoCodec::Mjpeg,
            Some(false),
            &[0xFF, 0xD8]
        ));
        assert!(fragment_video_keyframe(VideoCodec::DnxHd, None, &[0; 4]));
    }

    /// A minimal progressive (`moov` + `mdat`, no `moof`) file with two AVCC
    /// samples in one chunk parses to two Annex-B samples with the right sizes,
    /// timing, and sync flag (sample 1 only, from `stss`).
    #[test]
    fn a_negative_composition_offset_shifts_the_track_and_its_segment() {
        // ffprobe -show_entries packet=pts, in the track's 1/12800 timebase
        const FFPROBE_PTS_TICKS: [u64; 10] =
            [0, 1536, 512, 1024, 3072, 2048, 2560, 4608, 3584, 4096];
        let file = include_bytes!("../tests/fixtures/h264_64x48_negative_cts.mp4");
        let tracks = parse_all_tracks(file).expect("moov parses");
        let start_ns = tracks[0].presentation_segment().start;
        let samples = parse_progressive_multi(file, &tracks, None).expect("samples parse");
        let running: Vec<u64> = samples
            .iter()
            .map(|(_, sample)| sample.pts_ns - start_ns)
            .collect();
        let expected: Vec<u64> = FFPROBE_PTS_TICKS
            .iter()
            .map(|&ticks| ticks_to_ns(ticks, tracks[0].timescale))
            .collect();
        assert_eq!(running, expected, "the segment moves with the samples");
        assert!(
            samples
                .iter()
                .all(|(_, sample)| sample.pts_ns >= sample.dts_ns),
            "no sample presents before it decodes"
        );
    }

    #[test]
    fn parse_progressive_reads_stbl_sample_tables() {
        use crate::mp4box::{full_box, mp4_box};
        // Two AVCC samples: [len=2][0x65 IDR][0xAA], [len=2][0x41 non-IDR][0xBB].
        let mut mdat_body = Vec::new();
        for nal in [[0x65u8, 0xAA], [0x41, 0xBB]] {
            mdat_body.extend_from_slice(&2u32.to_be_bytes());
            mdat_body.extend_from_slice(&nal);
        }
        let sample_size = 6u32; // 4-byte length prefix + 2-byte NAL

        let stsz = {
            let mut b = alloc::vec![0u8; 8]; // default_size = 0, then count
            b[4..8].copy_from_slice(&2u32.to_be_bytes());
            b.extend_from_slice(&sample_size.to_be_bytes());
            b.extend_from_slice(&sample_size.to_be_bytes());
            full_box(b"stsz", 0, 0, &b)
        };
        let stts = {
            let mut b = 1u32.to_be_bytes().to_vec(); // one run
            b.extend_from_slice(&2u32.to_be_bytes()); // count
            b.extend_from_slice(&1000u32.to_be_bytes()); // delta
            full_box(b"stts", 0, 0, &b)
        };
        let stsc = {
            let mut b = 1u32.to_be_bytes().to_vec(); // one entry
            b.extend_from_slice(&1u32.to_be_bytes()); // first_chunk = 1
            b.extend_from_slice(&2u32.to_be_bytes()); // samples_per_chunk = 2
            b.extend_from_slice(&1u32.to_be_bytes()); // sample_desc_index
            full_box(b"stsc", 0, 0, &b)
        };
        let stss = {
            let mut b = 1u32.to_be_bytes().to_vec(); // one sync sample
            b.extend_from_slice(&1u32.to_be_bytes()); // sample number 1 (1-based)
            full_box(b"stss", 0, 0, &b)
        };
        // stco offset is filled once the moov length is known (it is constant in
        // the offset value, so a placeholder build gives the right length).
        let build = |chunk_off: u32, stss: &[u8]| {
            let mut stco_body = 1u32.to_be_bytes().to_vec();
            stco_body.extend_from_slice(&chunk_off.to_be_bytes());
            let stco = full_box(b"stco", 0, 0, &stco_body);
            let mut stbl = Vec::new();
            for t in [&stsz[..], &stts, &stsc, &stco, stss] {
                stbl.extend_from_slice(t);
            }
            let stbl = mp4_box(b"stbl", &stbl);
            let minf = mp4_box(b"minf", &stbl);
            let mdia = mp4_box(b"mdia", &minf);
            let trak = mp4_box(b"trak", &mdia);
            mp4_box(b"moov", &trak)
        };
        let file_with = |stss: &[u8]| {
            let moov_len = build(0, stss).len();
            let chunk_off = (moov_len + 8) as u32; // mdat payload starts after its header
            let mut file = build(chunk_off, stss);
            file.extend_from_slice(&mp4_box(b"mdat", &mdat_body));
            file
        };
        let file = file_with(&stss);

        let samples = parse_progressive(&file, 1000, VideoCodec::H264).expect("progressive parse");
        assert_eq!(samples.len(), 2);
        // AVCC length prefixes became Annex-B start codes.
        assert_eq!(samples[0].annexb, alloc::vec![0, 0, 0, 1, 0x65, 0xAA]);
        assert_eq!(samples[1].annexb, alloc::vec![0, 0, 0, 1, 0x41, 0xBB]);
        assert!(samples[0].keyframe, "sample 1 is in stss");
        assert!(!samples[1].keyframe, "sample 2 is not in stss");
        assert_eq!(samples[0].pts_ns, 0);
        assert_eq!(samples[1].pts_ns, 1_000_000_000); // 1000 / timescale 1000 s

        // a file cut inside the last sample keeps the whole ones
        let truncated = parse_progressive(&file[..file.len() - 1], 1000, VideoCodec::H264)
            .expect("truncated parse");
        assert_eq!(truncated.len(), 1);
        assert_eq!(truncated[0].annexb, samples[0].annexb);

        let no_sync_samples = file_with(&full_box(b"stss", 0, 0, &0u32.to_be_bytes()));
        let sniffed =
            parse_progressive(&no_sync_samples, 1000, VideoCodec::H264).expect("progressive parse");
        let keyframes: Vec<bool> = sniffed.iter().map(|sample| sample.keyframe).collect();
        assert_eq!(
            keyframes,
            [true, false],
            "an empty stss keys the IDR from its NAL type"
        );

        // a long-tail video track also keeps what remains of the cut sample
        let cut_file = &file[..file.len() - 1];
        let stbl = find_path(cut_file, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]).unwrap();
        let tagged =
            parse_progressive_track(cut_file, stbl, 1000, SampleFraming::TaggedVideo).unwrap();
        let second_sample_at = sample_size as usize;
        assert_eq!(tagged.len(), 2);
        assert_eq!(
            tagged[1].annexb,
            mdat_body[second_sample_at..mdat_body.len() - 1]
        );
    }

    #[test]
    fn a_ctts_offset_beyond_twice_the_duration_drops_the_table() {
        use crate::mp4box::full_box;
        const MEDIA_DURATION: u64 = 4 * 3003;
        let ctts = |offset: i32| {
            let mut runs = 1u32.to_be_bytes().to_vec();
            runs.extend_from_slice(&2u32.to_be_bytes());
            runs.extend_from_slice(&offset.to_be_bytes());
            full_box(b"ctts", 0, 0, &runs)
        };
        let corrupt = ctts((3 * MEDIA_DURATION) as i32);
        assert_eq!(
            composition_offsets(&corrupt, 2, MEDIA_DURATION).expect("ctts parses"),
            alloc::vec![0, 0]
        );
        let never_presented = ctts(i32::MIN);
        assert_eq!(
            composition_offsets(&never_presented, 2, MEDIA_DURATION).expect("ctts parses"),
            alloc::vec![0, 0]
        );
    }

    #[test]
    fn composition_offsets_read_signed_in_version_0() {
        use crate::mp4box::full_box;
        const NEGATIVE_OFFSET: i32 = -3003;
        let mut runs = 2u32.to_be_bytes().to_vec();
        for (count, offset) in [(1u32, 3003i32), (2, NEGATIVE_OFFSET)] {
            runs.extend_from_slice(&count.to_be_bytes());
            runs.extend_from_slice(&offset.to_be_bytes());
        }
        let stbl = full_box(b"ctts", 0, 0, &runs);
        assert_eq!(
            composition_offsets(&stbl, 4, 4 * 3003).expect("ctts parses"),
            alloc::vec![
                3003,
                i64::from(NEGATIVE_OFFSET),
                i64::from(NEGATIVE_OFFSET),
                0
            ]
        );
    }

    #[test]
    fn parse_progressive_walks_a_large_stsc() {
        use crate::mp4box::{full_box, mp4_box};
        const CHUNKS: u32 = 20_000;
        const SAMPLE_LEN: u32 = 5;
        // One stsc entry per chunk, alternating one and two samples per chunk.
        let samples_in = |chunk: u32| 1 + chunk % 2;
        let sample_count: u32 = (0..CHUNKS).map(samples_in).sum();
        let mut mdat_body = Vec::new();
        for sample in 0..sample_count {
            mdat_body.extend_from_slice(&1u32.to_be_bytes());
            mdat_body.push(sample as u8);
        }
        let stsz = {
            let mut b = 0u32.to_be_bytes().to_vec();
            b.extend_from_slice(&sample_count.to_be_bytes());
            for _ in 0..sample_count {
                b.extend_from_slice(&SAMPLE_LEN.to_be_bytes());
            }
            full_box(b"stsz", 0, 0, &b)
        };
        let stts = {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&sample_count.to_be_bytes());
            b.extend_from_slice(&1u32.to_be_bytes());
            full_box(b"stts", 0, 0, &b)
        };
        let stsc = {
            let mut b = CHUNKS.to_be_bytes().to_vec();
            for chunk in 0..CHUNKS {
                b.extend_from_slice(&(chunk + 1).to_be_bytes());
                b.extend_from_slice(&samples_in(chunk).to_be_bytes());
                b.extend_from_slice(&1u32.to_be_bytes());
            }
            full_box(b"stsc", 0, 0, &b)
        };
        let build = |mdat_start: u32| {
            let mut stco_body = CHUNKS.to_be_bytes().to_vec();
            let mut at = mdat_start;
            for chunk in 0..CHUNKS {
                stco_body.extend_from_slice(&at.to_be_bytes());
                at += samples_in(chunk) * SAMPLE_LEN;
            }
            let stco = full_box(b"stco", 0, 0, &stco_body);
            let stbl = mp4_box(b"stbl", &[&stsz[..], &stts, &stsc, &stco].concat());
            let trak = mp4_box(b"trak", &mp4_box(b"mdia", &mp4_box(b"minf", &stbl)));
            mp4_box(b"moov", &trak)
        };
        let mdat_start = (build(0).len() + 8) as u32;
        let mut file = build(mdat_start);
        file.extend_from_slice(&mp4_box(b"mdat", &mdat_body));

        let samples = parse_progressive(&file, 1, VideoCodec::H264).expect("progressive parse");
        assert_eq!(samples.len(), sample_count as usize);
        for (index, sample) in samples.iter().enumerate() {
            assert_eq!(sample.annexb, alloc::vec![0, 0, 0, 1, index as u8]);
        }
    }

    /// An `mp4v` visual sample entry whose esds objectTypeIndication is 0x20
    /// (Visual ISO/IEC 14496-2) parses to `VideoCodec::Mpeg4Part2` with the VOL
    /// header (the DecoderSpecificInfo) as its single parameter set; a different
    /// objectTypeIndication in an mp4v box is rejected so another codec is not
    /// mistagged as MPEG-4 Part 2.
    #[cfg(feature = "ffmpeg-long-tail")]
    #[test]
    fn an_ac3_entry_takes_its_channel_count_from_dac3() {
        use crate::annexb::BitWriter;
        use crate::mp4box::mp4_box;
        const ACMOD_3_2: u32 = 7;
        let mut w = BitWriter::default();
        w.write_bits(0, 2); // fscod
        w.write_bits(8, 5); // bsid
        w.write_bits(0, 3); // bsmod
        w.write_bits(ACMOD_3_2, 3);
        w.write_bit(1); // lfeon
        w.write_bits(0, 5 + 5); // bit_rate_code, reserved
        let mut entry = vec![0u8; 28];
        // the stereo count gst's qtmux once wrote for every AC-3 track
        entry[16..18].copy_from_slice(&2u16.to_be_bytes());
        entry.extend_from_slice(&mp4_box(b"dac3", &w.into_bytes()));
        assert_eq!(ac3_specific_channels(b"ac-3", &entry), Some(6));
    }

    #[test]
    fn an_encrypted_entry_that_names_another_encrypted_entry_is_refused() {
        use crate::mp4box::{mp4_box, VISUAL_SAMPLE_ENTRY_LEN};
        const SOUND_ENTRY_LEN: usize = 28;
        const MEDIA_TIMESCALE: u32 = 48_000;
        let defaults = CencDefaults {
            scheme: crate::cenc::CencScheme::Cenc,
            is_protected: true,
            crypt_byte_block: 0,
            skip_byte_block: 0,
            per_sample_iv_size: 8,
            constant_iv: Vec::new(),
            kid: [0; 16],
        };
        for original in [b"enca", b"encv"] {
            let sinf = crate::cenc::sinf_box(original, &defaults);
            // one sinf where a sound entry has its children and one where a picture entry has them
            let mut entry = [vec![0; SOUND_ENTRY_LEN], sinf.clone()].concat();
            assert!(entry.len() > VISUAL_SAMPLE_ENTRY_LEN);
            entry.extend_from_slice(&sinf);
            let entry = mp4_box(b"enca", &entry);
            assert!(parse_audio_entry(&entry, MEDIA_TIMESCALE).is_err());
        }
    }

    #[test]
    fn mpegh_entries_read_the_mhac_and_only_mha1_requires_it() {
        use crate::mp4box::mp4_box;
        const CICP_5_1: u8 = 6;
        const MEDIA_TIMESCALE: u32 = 600;
        let [profile, rate] = crate::mpeghconfig::MPEGH_CONFIG_48K_PREFIX;
        let mhac = mp4_box(b"mhaC", &[1, profile, CICP_5_1, 0, 2, profile, rate]);
        let sound_entry_fields = [0u8; 28];
        let read = |kind: &[u8; 4], children: &[u8]| {
            let entry = mp4_box(kind, &[&sound_entry_fields[..], children].concat());
            parse_audio_entry(&entry, MEDIA_TIMESCALE)
        };
        for (kind, format, lead_config) in [
            (b"mha1", AudioFormat::MpeghRaw, mhac.clone()),
            (b"mhm1", AudioFormat::MpeghMhas, Vec::new()),
        ] {
            let Ok(Some((
                TrackKind::Audio {
                    format: read_format,
                    channels,
                    sample_rate,
                    config,
                    ..
                },
                None,
            ))) = read(kind, &mhac)
            else {
                panic!("an {format:?} track");
            };
            assert_eq!(read_format, format);
            assert_eq!(channels, 6, "CICP 6 is 5.1");
            assert_eq!(sample_rate, 48_000, "the config's rate, not the timescale");
            assert_eq!(config, lead_config);
        }
        assert!(matches!(
            read(b"mhm1", &[]),
            Ok(Some((
                TrackKind::Audio {
                    format: AudioFormat::MpeghMhas,
                    channels: ANY_CHANNELS,
                    ..
                },
                None
            )))
        ));
        assert!(
            read(b"mha1", &[]).is_err(),
            "mha1 cannot decode without its mhaC"
        );
    }

    #[test]
    fn an_mp4a_entry_without_esds_or_channel_count_still_decodes() {
        use crate::mp4box::{full_box, mp4_box};
        const SAMPLE_RATE: u32 = 48_000;
        const STEREO_LC_AT_48_KHZ: [u8; 2] = [0x11, 0x90];
        let descriptor = |tag: u8, body: &[u8]| {
            let mut v = vec![tag, body.len() as u8];
            v.extend_from_slice(body);
            v
        };
        let esds = |asc: &[u8]| {
            let mut dcd_body = vec![0u8; 13];
            dcd_body[0] = 0x40; // objectTypeIndication: MPEG-4 audio
            dcd_body.extend_from_slice(&descriptor(0x05, asc));
            let mut es_body = vec![0u8; 3];
            es_body.extend_from_slice(&descriptor(0x04, &dcd_body));
            full_box(b"esds", 0, 0, &descriptor(0x03, &es_body))
        };
        let mp4a = |channels: u16, child: &[u8]| {
            let mut p = vec![0u8; 28];
            p[16..18].copy_from_slice(&channels.to_be_bytes());
            p.extend_from_slice(child);
            mp4_box(b"mp4a", &p)
        };
        let audio = |entry: Vec<u8>| match parse_audio_entry(&entry, SAMPLE_RATE) {
            Ok(Some((
                TrackKind::Audio {
                    channels, config, ..
                },
                _,
            ))) => (channels, config),
            other => panic!("expected an AAC track, got {other:?}"),
        };
        assert_eq!(audio(mp4a(2, &[])), (2, STEREO_LC_AT_48_KHZ.to_vec()));
        assert_eq!(
            audio(mp4a(0, &esds(&STEREO_LC_AT_48_KHZ))),
            (2, STEREO_LC_AT_48_KHZ.to_vec())
        );
    }

    #[test]
    fn parse_header_reads_mp4v_mpeg4_part2() {
        use crate::mp4box::{full_box, mp4_box};

        let descriptor = |tag: u8, body: &[u8]| {
            let mut v = vec![tag, body.len() as u8];
            v.extend_from_slice(body);
            v
        };
        // esds with a chosen objectTypeIndication (first DCD byte) and DSI.
        let esds = |oti: u8, dsi_bytes: &[u8]| {
            let dsi = descriptor(0x05, dsi_bytes);
            let mut dcd_body = vec![0u8; 13];
            dcd_body[0] = oti;
            dcd_body.extend_from_slice(&dsi);
            let dcd = descriptor(0x04, &dcd_body);
            let mut es_body = vec![0u8; 3];
            es_body.extend_from_slice(&dcd);
            full_box(b"esds", 0, 0, &descriptor(0x03, &es_body))
        };
        let tkhd = {
            let mut c = vec![0u8; 80];
            c[72..76].copy_from_slice(&(320u32 << 16).to_be_bytes());
            c[76..80].copy_from_slice(&(240u32 << 16).to_be_bytes());
            full_box(b"tkhd", 0, 0, &c)
        };
        let mdhd = {
            let mut c = vec![0u8; 16];
            c[8..12].copy_from_slice(&1000u32.to_be_bytes()); // timescale
            c[12..16].copy_from_slice(&1000u32.to_be_bytes()); // duration
            full_box(b"mdhd", 0, 0, &c)
        };
        // The VOL header carries its own 3-byte start code (VOS start code 0xB0).
        let vol: &[u8] = &[0x00, 0x00, 0x01, 0xB0, 0x08];
        let build = |oti: u8| {
            let mp4v = {
                let mut p = vec![0u8; 78];
                p.extend_from_slice(&esds(oti, vol));
                mp4_box(b"mp4v", &p)
            };
            let mut stsd_body = 1u32.to_be_bytes().to_vec(); // entry count
            stsd_body.extend_from_slice(&mp4v);
            let stsd = full_box(b"stsd", 0, 0, &stsd_body);
            let stbl = mp4_box(b"stbl", &stsd);
            let minf = mp4_box(b"minf", &stbl);
            let mdia = mp4_box(b"mdia", &[mdhd.clone(), minf].concat());
            let trak = mp4_box(b"trak", &[tkhd.clone(), mdia].concat());
            mp4_box(b"moov", &trak)
        };

        let header = parse_header(&build(0x20)).expect("mp4v/esds OTI 0x20 parses");
        assert_eq!(header.codec, VideoCodec::Mpeg4Part2);
        assert_eq!(header.width, 320);
        assert_eq!(header.height, 240);
        assert_eq!(
            header.param_sets,
            vec![vol.to_vec()],
            "VOL header is the config"
        );

        assert!(
            parse_header(&build(0x21)).is_err(),
            "non-Visual objectTypeIndication rejected"
        );
        // the MPEG-2 Visual profiles of ISO/IEC 14496-1, then MPEG-1 Visual
        for object_type in [0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x6A] {
            let header = parse_header(&build(object_type))
                .unwrap_or_else(|e| panic!("objectTypeIndication {object_type:#x}: {e:?}"));
            assert_eq!(header.codec, VideoCodec::Mpeg2, "{object_type:#x}");
        }
    }

    /// MPEG-4 Part 2 config framing differs from H.264/H.265: the VOL header
    /// already carries 3-byte start codes, so it is prepended verbatim (no
    /// injected 4-byte Annex-B start code), and an access unit already opening
    /// with a VOS/VOL start code counts as carrying its parameter set.
    #[test]
    fn mpeg4_part2_config_framing() {
        let vol: Vec<u8> = vec![0x00, 0x00, 0x01, 0xB0, 0x08];
        let frame: Vec<u8> = vec![0x00, 0x00, 0x01, 0xB6, 0x00]; // I-VOP

        let out = prepend_param_sets(&frame, core::slice::from_ref(&vol), VideoCodec::Mpeg4Part2);
        assert_eq!(
            out,
            [vol.clone(), frame.clone()].concat(),
            "VOL prepended verbatim"
        );

        // H.264 param sets still get a 4-byte start code injected.
        let sps: Vec<u8> = vec![0x67, 0x42];
        let h264 = prepend_param_sets(&frame, core::slice::from_ref(&sps), VideoCodec::H264);
        assert_eq!(
            h264[..4],
            [0, 0, 0, 1],
            "H.264 set gets an Annex-B start code"
        );

        assert!(
            starts_with_param_set(&vol, VideoCodec::Mpeg4Part2),
            "VOS start code detected"
        );
        assert!(
            !starts_with_param_set(&frame, VideoCodec::Mpeg4Part2),
            "an I-VOP is not config"
        );
    }

    /// A two-track fragmented file (an H.264 `vide` trak + an AAC `soun` trak,
    /// then one `moof`+`mdat` per track) parses to two [`TrackHeader`]s with the
    /// right codec/geometry/timescale, and [`parse_fragments_multi`] routes each
    /// fragment to its `track_ID`, de-framing video to Annex-B and passing audio
    /// through. Builds the boxes directly so the test stays a lib unit test.
    #[test]
    fn parse_all_tracks_and_fragments_route_by_track_id() {
        use crate::mp4box::{ftyp, full_box, mp4_box};

        // --- box builders the parser's offsets expect ---------------------
        // tkhd v0: track_ID at payload offset 12, width/height 16.16 at 76/80.
        let tkhd = |track_id: u32, w: u32, h: u32| {
            let mut c = alloc::vec![0u8; 80]; // content after the version/flags
            c[8..12].copy_from_slice(&track_id.to_be_bytes());
            c[72..76].copy_from_slice(&(w << 16).to_be_bytes());
            c[76..80].copy_from_slice(&(h << 16).to_be_bytes());
            full_box(b"tkhd", 0, 0, &c)
        };
        // mdhd v0: timescale at payload offset 12, duration at 16.
        let mdhd = |timescale: u32, duration: u32| {
            let mut c = alloc::vec![0u8; 16];
            c[8..12].copy_from_slice(&timescale.to_be_bytes());
            c[12..16].copy_from_slice(&duration.to_be_bytes());
            full_box(b"mdhd", 0, 0, &c)
        };
        // hdlr: handler_type at payload offset 8.
        let hdlr = |handler: &[u8; 4]| {
            let mut c = alloc::vec![0u8; 20];
            c[4..8].copy_from_slice(handler);
            full_box(b"hdlr", 0, 0, &c)
        };
        let descriptor = |tag: u8, body: &[u8]| {
            let mut v = alloc::vec![tag, body.len() as u8];
            v.extend_from_slice(body);
            v
        };
        let esds = |asc: &[u8]| {
            let dsi = descriptor(0x05, asc);
            let mut dcd_body = alloc::vec![0u8; 13];
            dcd_body.extend_from_slice(&dsi);
            let dcd = descriptor(0x04, &dcd_body);
            let mut es_body = alloc::vec![0u8; 3];
            es_body.extend_from_slice(&dcd);
            let es = descriptor(0x03, &es_body);
            full_box(b"esds", 0, 0, &es)
        };
        let avcc = |sps: &[u8], pps: &[u8]| {
            let mut p = alloc::vec![0u8; 5]; // fixed config bytes
            p.push(0xE1); // reserved bits + sps_count = 1
            p.extend_from_slice(&(sps.len() as u16).to_be_bytes());
            p.extend_from_slice(sps);
            p.push(1); // pps_count
            p.extend_from_slice(&(pps.len() as u16).to_be_bytes());
            p.extend_from_slice(pps);
            mp4_box(b"avcC", &p)
        };
        let stsd = |entry: &[u8]| {
            let mut p = 1u32.to_be_bytes().to_vec(); // entry count
            p.extend_from_slice(entry);
            full_box(b"stsd", 0, 0, &p)
        };
        let trak = |tkhd: &[u8], mdhd: &[u8], hdlr: &[u8], stsd: &[u8]| {
            let minf = mp4_box(b"minf", &mp4_box(b"stbl", stsd));
            let mdia = mp4_box(b"mdia", &[mdhd, hdlr, &minf].concat());
            mp4_box(b"trak", &[tkhd, &mdia].concat())
        };

        let sps: &[u8] = &[0x67, 0x42, 0x00, 0x1e];
        let pps: &[u8] = &[0x68, 0xce];
        let asc: &[u8] = &[0x12, 0x10];

        // avc1 sample entry: 78 fixed bytes then the avcC.
        let avc1 = {
            let mut p = alloc::vec![0u8; 78];
            p.extend_from_slice(&avcc(sps, pps));
            mp4_box(b"avc1", &p)
        };
        // mp4a sample entry: channelcount at offset 16, then 28 bytes before esds.
        let mp4a = {
            let mut p = alloc::vec![0u8; 28];
            p[16..18].copy_from_slice(&2u16.to_be_bytes());
            p.extend_from_slice(&esds(asc));
            mp4_box(b"mp4a", &p)
        };

        let video_trak = trak(
            &tkhd(1, 320, 240),
            &mdhd(90_000, 90_000), // 1 s
            &hdlr(b"vide"),
            &stsd(&avc1),
        );
        let audio_trak = trak(
            &tkhd(2, 0, 0),
            &mdhd(48_000, 48_000), // 1 s
            &hdlr(b"soun"),
            &stsd(&mp4a),
        );
        let moov = mp4_box(b"moov", &[video_trak, audio_trak].concat());

        // --- fragments: one per track, keyed by track_ID via tfhd ---------
        let tfhd = |track_id: u32| full_box(b"tfhd", 0, 0, &track_id.to_be_bytes());
        let tfdt = |base: u64| full_box(b"tfdt", 1, 0, &base.to_be_bytes());
        let trun = |dur: u32, size: u32| {
            let mut p = 1u32.to_be_bytes().to_vec(); // sample count
            p.extend_from_slice(&dur.to_be_bytes());
            p.extend_from_slice(&size.to_be_bytes());
            full_box(b"trun", 0, 0x000300, &p) // duration | size
        };
        let moof = |track_id: u32, dur: u32, size: u32| {
            let traf = mp4_box(
                b"traf",
                &[tfhd(track_id), tfdt(0), trun(dur, size)].concat(),
            );
            mp4_box(b"moof", &traf)
        };

        // Video sample: one AVCC NALU (4-byte length + IDR), de-frames to Annex-B.
        let video_sample = alloc::vec![0, 0, 0, 2, 0x65, 0xAA];
        let audio_sample = alloc::vec![0x01u8, 0x02, 0x03]; // raw AAC, passed through

        let mut file = ftyp(&[]);
        file.extend_from_slice(&moov);
        file.extend_from_slice(&moof(1, 3000, video_sample.len() as u32));
        file.extend_from_slice(&mp4_box(b"mdat", &video_sample));
        file.extend_from_slice(&moof(2, 1024, audio_sample.len() as u32));
        file.extend_from_slice(&mp4_box(b"mdat", &audio_sample));

        // --- assert: two tracks parsed with the right kinds ---------------
        let tracks = parse_all_tracks(&file).expect("two-track parse");
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].track_id, 1);
        match &tracks[0].kind {
            TrackKind::Video {
                codec,
                width,
                height,
                param_sets,
                ..
            } => {
                assert_eq!(*codec, VideoCodec::H264);
                assert_eq!((*width, *height), (320, 240));
                assert_eq!(param_sets, &alloc::vec![sps.to_vec(), pps.to_vec()]);
            }
            other => panic!("track 0 should be video, got {other:?}"),
        }
        assert_eq!(tracks[1].track_id, 2);
        match &tracks[1].kind {
            TrackKind::Audio {
                format,
                channels,
                sample_rate,
                config: got,
                ..
            } => {
                assert_eq!(*format, AudioFormat::Aac);
                assert_eq!(*channels, 2);
                assert_eq!(*sample_rate, 48_000);
                assert_eq!(got, asc);
            }
            other => panic!("track 1 should be audio, got {other:?}"),
        }

        // --- assert: fragments route to their track and de-frame correctly -
        let samples =
            parse_fragments_multi(&file, &tracks, 0, &mut FragmentStarts::default(), None)
                .expect("fragment routing");
        assert_eq!(samples.len(), 2);
        let (vid_id, vid) = &samples[0];
        assert_eq!(*vid_id, 1);
        assert_eq!(vid.annexb, alloc::vec![0, 0, 0, 1, 0x65, 0xAA]);
        assert!(vid.keyframe, "IDR is a keyframe");
        let (aud_id, aud) = &samples[1];
        assert_eq!(*aud_id, 2);
        assert_eq!(aud.annexb, audio_sample, "audio passes through verbatim");
        assert!(aud.keyframe, "every audio AU is a sync sample");
    }

    /// A progressive (`moov`+`mdat`, no `moof`) two-track file (an H.264 `vide`
    /// trak + an AAC `soun` trak, each with classic `stbl` sample tables sharing a
    /// single `mdat`) parses to two tracks and `parse_progressive_multi` routes
    /// each track's samples by `track_ID`, de-framing video to Annex-B and passing
    /// audio through. The progressive analog of the fragmented test above.
    #[test]
    fn parse_progressive_multi_routes_each_track_by_id() {
        use crate::mp4box::{full_box, mp4_box};

        // --- shared leaf box builders (same offsets the parser reads) ------
        let tkhd = |track_id: u32, w: u32, h: u32| {
            let mut c = alloc::vec![0u8; 80];
            c[8..12].copy_from_slice(&track_id.to_be_bytes());
            c[72..76].copy_from_slice(&(w << 16).to_be_bytes());
            c[76..80].copy_from_slice(&(h << 16).to_be_bytes());
            full_box(b"tkhd", 0, 0, &c)
        };
        let mdhd = |timescale: u32| {
            let mut c = alloc::vec![0u8; 16];
            c[8..12].copy_from_slice(&timescale.to_be_bytes());
            full_box(b"mdhd", 0, 0, &c)
        };
        let hdlr = |handler: &[u8; 4]| {
            let mut c = alloc::vec![0u8; 20];
            c[4..8].copy_from_slice(handler);
            full_box(b"hdlr", 0, 0, &c)
        };
        let descriptor = |tag: u8, body: &[u8]| {
            let mut v = alloc::vec![tag, body.len() as u8];
            v.extend_from_slice(body);
            v
        };
        let esds = |asc: &[u8]| {
            let dsi = descriptor(0x05, asc);
            let mut dcd_body = alloc::vec![0u8; 13];
            dcd_body.extend_from_slice(&dsi);
            let dcd = descriptor(0x04, &dcd_body);
            let mut es_body = alloc::vec![0u8; 3];
            es_body.extend_from_slice(&dcd);
            full_box(b"esds", 0, 0, &descriptor(0x03, &es_body))
        };
        let avcc = |sps: &[u8], pps: &[u8]| {
            let mut p = alloc::vec![0u8; 5];
            p.push(0xE1);
            p.extend_from_slice(&(sps.len() as u16).to_be_bytes());
            p.extend_from_slice(sps);
            p.push(1);
            p.extend_from_slice(&(pps.len() as u16).to_be_bytes());
            p.extend_from_slice(pps);
            mp4_box(b"avcC", &p)
        };
        let stsd = |entry: &[u8]| {
            let mut p = 1u32.to_be_bytes().to_vec();
            p.extend_from_slice(entry);
            full_box(b"stsd", 0, 0, &p)
        };
        // sample-table builders (one chunk holding all of a track's samples).
        let stsz = |sizes: &[u32]| {
            let mut b = alloc::vec![0u8; 8]; // default_size 0, then count
            b[4..8].copy_from_slice(&(sizes.len() as u32).to_be_bytes());
            for s in sizes {
                b.extend_from_slice(&s.to_be_bytes());
            }
            full_box(b"stsz", 0, 0, &b)
        };
        let stts = |count: u32, delta: u32| {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&count.to_be_bytes());
            b.extend_from_slice(&delta.to_be_bytes());
            full_box(b"stts", 0, 0, &b)
        };
        let stsc = |spc: u32| {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&1u32.to_be_bytes()); // first_chunk = 1
            b.extend_from_slice(&spc.to_be_bytes()); // samples_per_chunk
            b.extend_from_slice(&1u32.to_be_bytes()); // sample_desc_index
            full_box(b"stsc", 0, 0, &b)
        };
        let stco = |offset: u32| {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&offset.to_be_bytes());
            full_box(b"stco", 0, 0, &b)
        };
        let stss = |sample_no: u32| {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&sample_no.to_be_bytes());
            full_box(b"stss", 0, 0, &b)
        };
        let trak = |tkhd: &[u8], mdhd: &[u8], hdlr: &[u8], stbl: &[u8]| {
            let minf = mp4_box(b"minf", &mp4_box(b"stbl", stbl));
            let mdia = mp4_box(b"mdia", &[mdhd, hdlr, &minf].concat());
            mp4_box(b"trak", &[tkhd, &mdia].concat())
        };

        let sps: &[u8] = &[0x67, 0x42, 0x00, 0x1e];
        let pps: &[u8] = &[0x68, 0xce];
        let asc: &[u8] = &[0x12, 0x10];

        let avc1 = {
            let mut p = alloc::vec![0u8; 78];
            p.extend_from_slice(&avcc(sps, pps));
            mp4_box(b"avc1", &p)
        };
        let mp4a = {
            let mut p = alloc::vec![0u8; 28];
            p[16..18].copy_from_slice(&2u16.to_be_bytes());
            p.extend_from_slice(&esds(asc));
            mp4_box(b"mp4a", &p)
        };

        // Two AVCC video samples + two raw AAC samples, in one mdat each track.
        let video_samples: [&[u8]; 2] = [&[0, 0, 0, 2, 0x65, 0xAA], &[0, 0, 0, 2, 0x41, 0xBB]];
        let audio_samples: [&[u8]; 2] = [&[0xC1, 0xC2, 0xC3], &[0xD1, 0xD2]];
        let v_sizes: Vec<u32> = video_samples.iter().map(|s| s.len() as u32).collect();
        let a_sizes: Vec<u32> = audio_samples.iter().map(|s| s.len() as u32).collect();
        let v_total: u32 = v_sizes.iter().sum();

        // The moov length is constant in the (u32) chunk-offset values, so a
        // placeholder build gives the offsets to fill into the real one.
        let build = |off_v: u32, off_a: u32| {
            let v_stbl = [
                stsd(&avc1),
                stsz(&v_sizes),
                stts(2, 3000),
                stsc(2),
                stco(off_v),
                stss(1),
            ]
            .concat();
            let a_stbl = [
                stsd(&mp4a),
                stsz(&a_sizes),
                stts(2, 1024),
                stsc(2),
                stco(off_a),
            ]
            .concat();
            let video_trak = trak(&tkhd(1, 320, 240), &mdhd(90_000), &hdlr(b"vide"), &v_stbl);
            let audio_trak = trak(&tkhd(2, 0, 0), &mdhd(48_000), &hdlr(b"soun"), &a_stbl);
            mp4_box(b"moov", &[video_trak, audio_trak].concat())
        };
        let moov_len = build(0, 0).len();
        let off_v = (moov_len + 8) as u32; // mdat payload starts after its header
        let off_a = off_v + v_total;
        let mut file = build(off_v, off_a);
        let mut mdat_body = Vec::new();
        for s in video_samples.iter().chain(audio_samples.iter()) {
            mdat_body.extend_from_slice(s);
        }
        file.extend_from_slice(&mp4_box(b"mdat", &mdat_body));

        // No moof: the multi-track progressive path must split both tracks.
        assert!(find_box(&file, b"moof").is_none(), "fixture is progressive");
        let tracks = parse_all_tracks(&file).expect("two tracks");
        assert_eq!(tracks.len(), 2);
        let samples =
            parse_progressive_multi(&file, &tracks, None).expect("progressive multi parse");
        assert_eq!(samples.len(), 4, "two video + two audio samples");
        let order: Vec<u32> = samples.iter().map(|(id, _)| *id).collect();
        assert_eq!(order, [1, 2, 2, 1], "interleaved by decode time");

        let video: Vec<_> = samples.iter().filter(|(id, _)| *id == 1).collect();
        let audio: Vec<_> = samples.iter().filter(|(id, _)| *id == 2).collect();
        assert_eq!(video.len(), 2);
        assert_eq!(audio.len(), 2);
        // Video de-framed AVCC -> Annex-B; sample 1 (in stss) is the keyframe.
        assert_eq!(video[0].1.annexb, alloc::vec![0, 0, 0, 1, 0x65, 0xAA]);
        assert!(video[0].1.keyframe, "sample 1 is in stss");
        assert!(!video[1].1.keyframe, "sample 2 is not in stss");
        // Audio passed through verbatim; no stss means every sample is a sync point.
        assert_eq!(audio[0].1.annexb, audio_samples[0]);
        assert_eq!(audio[1].1.annexb, audio_samples[1]);
        assert!(audio[0].1.keyframe && audio[1].1.keyframe);
    }

    #[test]
    fn parse_text_entry_recognizes_tx3g_wvtt_stpp() {
        use crate::mp4box::mp4_box;
        // tx3g + wvtt -> plain UTF-8; stpp -> TTML document. The parser only needs
        // the sample-entry box to be present in the stsd entries.
        let tx3g = mp4_box(b"tx3g", &[0u8; 8]);
        assert!(matches!(
            parse_text_entry(&tx3g),
            Some(TrackKind::Text {
                format: TextFormat::Utf8,
                sample: TextSampleFormat::Tx3g
            })
        ));
        let wvtt = mp4_box(b"wvtt", &mp4_box(b"vttC", b"WEBVTT"));
        assert!(matches!(
            parse_text_entry(&wvtt),
            Some(TrackKind::Text {
                format: TextFormat::Utf8,
                sample: TextSampleFormat::Wvtt
            })
        ));
        let stpp = mp4_box(b"stpp", &[0u8; 8]);
        assert!(matches!(
            parse_text_entry(&stpp),
            Some(TrackKind::Text {
                format: TextFormat::Ttml,
                sample: TextSampleFormat::Stpp
            })
        ));
        // A caption codec is not a text codec (it goes through parse_cc_entry).
        assert!(parse_text_entry(&mp4_box(b"c608", &[0u8; 8])).is_none());
    }

    #[test]
    fn parse_cc_entry_recognizes_c608_and_c708() {
        use crate::mp4box::mp4_box;
        assert!(matches!(
            parse_cc_entry(&mp4_box(b"c608", &[0u8; 8])),
            Some(TrackKind::ClosedCaption {
                format: ClosedCaptionFormat::Cea608
            })
        ));
        assert!(matches!(
            parse_cc_entry(&mp4_box(b"c708", &[0u8; 8])),
            Some(TrackKind::ClosedCaption {
                format: ClosedCaptionFormat::Cea708
            })
        ));
        // Another codec under the same handler declines (the track is skipped).
        assert!(parse_cc_entry(&mp4_box(b"tx3g", &[0u8; 8])).is_none());
    }

    #[test]
    fn deframe_c608_tags_cdat_and_cdt2_pairs() {
        use crate::mp4box::mp4_box;
        // cdat pairs are field 1 (cc_type 0), cdt2 pairs field 2 (cc_type 1); the
        // pairs keep their order within each atom, atoms in sample order.
        let mut sample = mp4_box(b"cdat", &[0x94, 0x20, b'H', b'I']);
        sample.extend_from_slice(&mp4_box(b"cdt2", &[0x15, 0x2C]));
        assert_eq!(
            crate::cea::parse_cc_data(&deframe_c608(&sample)),
            alloc::vec![
                CcTriple {
                    cc_type: 0,
                    b0: 0x94,
                    b1: 0x20
                },
                CcTriple {
                    cc_type: 0,
                    b0: b'H',
                    b1: b'I'
                },
                CcTriple {
                    cc_type: 1,
                    b0: 0x15,
                    b1: 0x2C
                },
            ]
        );
        // An unknown atom is skipped, not fatal.
        let mut mixed = mp4_box(b"junk", &[1, 2, 3, 4]);
        mixed.extend_from_slice(&mp4_box(b"cdat", b"OK"));
        assert_eq!(deframe_c608(&mixed).len(), 3);
    }

    #[test]
    fn deframe_c608_survives_a_lying_atom_size() {
        // A size past the sample end, a size below the 8-byte header, an odd
        // payload length, and a truncated header all yield no caption data.
        let mut lying = Vec::from(0x7FFF_FFFFu32.to_be_bytes());
        lying.extend_from_slice(b"cdat");
        lying.extend_from_slice(&[0x94, 0x20]);
        assert!(deframe_c608(&lying).is_empty());
        let mut tiny = Vec::from(4u32.to_be_bytes());
        tiny.extend_from_slice(b"cdat");
        assert!(deframe_c608(&tiny).is_empty());
        let mut odd = Vec::from(11u32.to_be_bytes());
        odd.extend_from_slice(b"cdat");
        odd.extend_from_slice(&[0x94, 0x20, 0x00]);
        assert!(deframe_c608(&odd).is_empty());
        assert!(deframe_c608(&[0, 0, 0]).is_empty());
    }

    #[test]
    fn deframe_c708_unwraps_a_ccdp_packet() {
        use crate::mp4box::mp4_box;
        let triples = alloc::vec![
            CcTriple {
                cc_type: 3,
                b0: 0x21,
                b1: 0x40
            },
            CcTriple {
                cc_type: 2,
                b0: 0x41,
                b1: 0x42
            },
        ];
        let sample = mp4_box(b"ccdp", &crate::cea::build_cdp(&triples, 4, 7));
        assert_eq!(
            crate::cea::parse_cc_data(&deframe_c708(&sample)),
            triples,
            "the CDP's ccdata triples come back out"
        );
        // A CDP whose checksum is wrong contributes nothing, and a lying atom size
        // stops the scan rather than reading past the sample.
        let mut bad = mp4_box(b"ccdp", &crate::cea::build_cdp(&triples, 4, 7));
        *bad.last_mut().expect("checksum byte") ^= 0xFF;
        assert!(deframe_c708(&bad).is_empty());
        let mut lying = Vec::from(0x7FFF_FFFFu32.to_be_bytes());
        lying.extend_from_slice(b"ccdp");
        assert!(deframe_c708(&lying).is_empty());
    }

    #[test]
    fn deframe_wvtt_extracts_payl_payloads() {
        use crate::mp4box::mp4_box;
        // A vttc cue carries a payl payload; multiple cues in one sample join with
        // a newline. A vtte (empty cue) and unknown boxes contribute nothing.
        let cue = |id: &[u8], payl: &str| {
            let mut body = mp4_box(b"iden", id);
            body.extend_from_slice(&mp4_box(b"sttg", b"align:center"));
            body.extend_from_slice(&mp4_box(b"payl", payl.as_bytes()));
            mp4_box(b"vttc", &body)
        };
        let mut sample = cue(b"1", "Hello");
        sample.extend_from_slice(&cue(b"2", "World"));
        assert_eq!(deframe_wvtt(&sample), b"Hello\nWorld");

        // A pure empty-cue sample yields an empty string (clears the overlay).
        let empty = mp4_box(b"vtte", &[]);
        assert!(deframe_wvtt(&empty).is_empty());

        // A truncated box (size past the end) stops the scan, no panic.
        let truncated = [0, 0, 0, 0xFF, b'v', b't', b't', b'c'];
        assert!(deframe_wvtt(&truncated).is_empty());
    }

    #[test]
    fn fragments_read_version_1_headers_large_boxes_and_trex_defaults() {
        use crate::mp4box::{ftyp, full_box, mp4_box};
        const TRACK_ID: u32 = 1;
        const TIMESCALE: u32 = 90_000;
        const SAMPLE_TICKS: u32 = 3000;
        const LARGE_SIZE_MARKER: u32 = 1;
        let (width, height) = (320u32, 240u32);
        let sample: &[u8] = &[0, 0, 0, 2, 0x65, 0xAA];

        // version 1 tkhd / mdhd: 64-bit times and duration
        let mut tkhd = alloc::vec![0u8; 92];
        tkhd[16..20].copy_from_slice(&TRACK_ID.to_be_bytes());
        tkhd[84..88].copy_from_slice(&(width << 16).to_be_bytes());
        tkhd[88..92].copy_from_slice(&(height << 16).to_be_bytes());
        let mut mdhd = alloc::vec![0u8; 28];
        mdhd[16..20].copy_from_slice(&TIMESCALE.to_be_bytes());
        let mut hdlr = alloc::vec![0u8; 20];
        hdlr[4..8].copy_from_slice(b"vide");
        // one 2-byte SPS and one 2-byte PPS
        let avcc = [
            1, 0x42, 0, 0x1e, 0xFF, 0xE1, 0, 2, 0x67, 0x42, 1, 0, 2, 0x68, 0xce,
        ];
        let mut avc1 = alloc::vec![0u8; 78];
        avc1.extend_from_slice(&mp4_box(b"avcC", &avcc));
        let mut stsd = 1u32.to_be_bytes().to_vec();
        stsd.extend_from_slice(&mp4_box(b"avc1", &avc1));
        let stbl = mp4_box(b"stbl", &full_box(b"stsd", 0, 0, &stsd));
        let mdia = mp4_box(
            b"mdia",
            &[
                full_box(b"mdhd", 1, 0, &mdhd),
                full_box(b"hdlr", 0, 0, &hdlr),
                mp4_box(b"minf", &stbl),
            ]
            .concat(),
        );
        let trak = mp4_box(b"trak", &[full_box(b"tkhd", 1, 0, &tkhd), mdia].concat());
        let trex = full_box(
            b"trex",
            0,
            0,
            &[TRACK_ID, 1, SAMPLE_TICKS, sample.len() as u32, 0]
                .iter()
                .flat_map(|field| field.to_be_bytes())
                .collect::<Vec<u8>>(),
        );
        let moov = mp4_box(b"moov", &[trak, mp4_box(b"mvex", &trex)].concat());

        // no tfdt, and a trun that leaves duration and size to the trex
        let moof = mp4_box(
            b"moof",
            &mp4_box(
                b"traf",
                &[
                    full_box(b"tfhd", 0, 0, &TRACK_ID.to_be_bytes()),
                    full_box(b"trun", 0, 0, &1u32.to_be_bytes()),
                ]
                .concat(),
            ),
        );
        let mut large_mdat = LARGE_SIZE_MARKER.to_be_bytes().to_vec();
        large_mdat.extend_from_slice(b"mdat");
        large_mdat.extend_from_slice(&(16 + sample.len() as u64).to_be_bytes());
        large_mdat.extend_from_slice(sample);

        let mut file = ftyp(&[]);
        file.extend_from_slice(&moov);
        for _ in 0..2 {
            file.extend_from_slice(&moof);
            file.extend_from_slice(&large_mdat);
        }

        let tracks = parse_all_tracks(&file).expect("version 1 headers parse");
        assert_eq!(tracks[0].timescale, TIMESCALE);
        assert!(matches!(
            tracks[0].kind,
            TrackKind::Video { width: w, height: h, .. } if (w, h) == (width, height)
        ));
        let samples =
            parse_fragments_multi(&file, &tracks, 0, &mut FragmentStarts::default(), None)
                .expect("fragments parse");
        let decode_times: Vec<u64> = samples.iter().map(|(_, s)| s.dts_ns).collect();
        let sample_ns = ticks_to_ns(u64::from(SAMPLE_TICKS), TIMESCALE);
        assert_eq!(decode_times, alloc::vec![0, sample_ns]);
        assert_eq!(samples[1].1.duration_ns, sample_ns);
    }

    #[cfg(feature = "ffmpeg-long-tail")]
    #[test]
    fn an_unread_sample_entry_goes_on_under_its_fourcc() {
        const VISUAL_SAMPLE_ENTRY_LEN: usize = 78;
        let entry = crate::mp4box::mp4_box(b"rpza", &[0; VISUAL_SAMPLE_ENTRY_LEN]);
        let Some((
            TrackKind::Video {
                codec, param_sets, ..
            },
            _,
        )) = parse_video_entry(&entry, 128, 96).expect("the entry parses")
        else {
            panic!("rpza is read as a video track");
        };
        assert_eq!(
            codec,
            VideoCodec::Tagged(g2g_core::CodecTag {
                namespace: g2g_core::TagNamespace::Mov,
                tag: u32::from_le_bytes(*b"rpza"),
            })
        );
        assert_eq!(
            param_sets,
            [entry],
            "the whole sample entry leads the stream"
        );
    }

    #[cfg(feature = "ffmpeg-long-tail")]
    #[test]
    fn a_mace_track_is_cut_into_whole_frames_per_chunk() {
        const SOUND_ENTRY_V0_LEN: usize = 28;
        const CHANNELS: u16 = 2;
        const SAMPLE_RATE: u16 = 22_050;
        const CHUNK_SAMPLES: usize = 36;
        let mut payload = [0u8; SOUND_ENTRY_V0_LEN];
        payload[SOUND_ENTRY_CHANNELS].copy_from_slice(&CHANNELS.to_be_bytes());
        payload[SOUND_ENTRY_SAMPLE_RATE].copy_from_slice(&SAMPLE_RATE.to_be_bytes());
        let mac3 = u32::from_le_bytes(*b"MAC3");
        let sound = SoundDescription::parse(&payload, mac3).expect("the entry parses");
        // MACE 3:1 packs 6 samples per channel into 2 bytes
        assert_eq!((sound.samples_per_frame, sound.bytes_per_frame), (6, 4));
        let stored_bytes = CHUNK_SAMPLES / 6 * 4;
        let data: Vec<u8> = (0..2 * stored_bytes as u8).collect();
        let chunks = [(0u64, CHUNK_SAMPLES), (stored_bytes as u64, CHUNK_SAMPLES)];
        let index = ProgressiveTrackIndex {
            framing: SampleFraming::QuickTimeChunks(sound),
            timescale: u32::from(SAMPLE_RATE),
            samples: quicktime_chunk_samples(&chunks, u32::from(SAMPLE_RATE), sound, 1),
            description_param_sets: Vec::new(),
            crypts: None,
            keyframes_unlisted: false,
            stts_runs: Vec::new(),
        };
        let samples = index
            .unpack_all(&data, &mut None)
            .expect("the chunks unpack");
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[1].annexb, data[stored_bytes..]);
        assert_eq!(
            samples[1].pts_ns,
            ticks_to_ns(CHUNK_SAMPLES as u64, u32::from(SAMPLE_RATE))
        );
    }

    #[test]
    fn reads_a_2vuy_entry_as_raw_video_at_its_coded_size() {
        const VISUAL_SAMPLE_ENTRY_LEN: usize = 78;
        const CODED_WIDTH: u16 = 320;
        const CODED_HEIGHT: u16 = 240;
        let mut fields = [0u8; VISUAL_SAMPLE_ENTRY_LEN];
        fields[VISUAL_SAMPLE_ENTRY_WIDTH_AT..VISUAL_SAMPLE_ENTRY_WIDTH_AT + 2]
            .copy_from_slice(&CODED_WIDTH.to_be_bytes());
        fields[VISUAL_SAMPLE_ENTRY_HEIGHT_AT..VISUAL_SAMPLE_ENTRY_HEIGHT_AT + 2]
            .copy_from_slice(&CODED_HEIGHT.to_be_bytes());
        let entry = crate::mp4box::mp4_box(b"2vuy", &fields);
        let Some((kind, _)) = parse_video_entry(&entry, 640, 480).expect("the entry parses") else {
            panic!("2vuy is read as a video track");
        };
        let TrackKind::RawVideo {
            format,
            width,
            height,
            ..
        } = kind
        else {
            panic!("2vuy is uncompressed");
        };
        assert_eq!(format, RawVideoFormat::Uyvy);
        assert_eq!((width, height), (CODED_WIDTH.into(), CODED_HEIGHT.into()));
        let no_geometry = crate::mp4box::mp4_box(b"2vuy", &[0; VISUAL_SAMPLE_ENTRY_LEN]);
        assert!(parse_video_entry(&no_geometry, 640, 480).is_err());
    }

    #[test]
    fn a_short_reordered_raw_sample_does_not_end_the_progressive_track() {
        // I420 at 6x2, stored V, Y, U with each row padded to four bytes.
        let y = [[1, 2, 3, 4, 5, 6, 0, 0], [7, 8, 9, 10, 11, 12, 0, 0]];
        let (u, v) = ([21, 22, 23, 0], [31, 32, 33, 0]);
        let stored = [v.as_slice(), &y.concat(), &u].concat();
        let expected = [&y[0][..6], &y[1][..6], &u[..3], &v[..3]].concat();
        // Short of the aligned layout, but long enough to look like tight I420.
        let short = &stored[..stored.len() - 2];
        assert!(short.len() > expected.len());
        let index = ProgressiveTrackIndex {
            framing: SampleFraming::RawVideo(RawVideoFraming {
                format: RawVideoFormat::I420,
                storage: RawVideoStorage::AlignedRows {
                    row_align: 4,
                    plane_order: Some([2, 0, 1]),
                    bit_packed: false,
                    row_interleaved: false,
                },
                width: 6,
                height: 2,
            }),
            timescale: 1_000,
            samples: [(0, short.len()), (short.len(), stored.len())]
                .into_iter()
                .enumerate()
                .map(|(i, (offset, len))| StoredSample {
                    offset: offset as u64,
                    len: len as u64,
                    pts_ns: i as u64 * 1_000_000,
                    dts_ns: i as u64 * 1_000_000,
                    duration_ns: 1_000_000,
                    keyframe: true,
                    first_sample: i,
                    switched_description: None,
                })
                .collect(),
            description_param_sets: Vec::new(),
            crypts: None,
            keyframes_unlisted: false,
            stts_runs: Vec::new(),
        };
        let samples = index
            .unpack_all(&[short, &stored].concat(), &mut None)
            .unwrap();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].pts_ns, 1_000_000);
        assert_eq!(samples[0].annexb, expected);
    }

    #[test]
    fn reads_the_prores_and_dnxhd_sample_entries() {
        const VISUAL_SAMPLE_ENTRY_LEN: usize = 78;
        for (fourcc, want) in [
            (
                b"apch",
                VideoCodec::ProRes {
                    variant: ProResVariant::Hq,
                },
            ),
            (
                b"ap4h",
                VideoCodec::ProRes {
                    variant: ProResVariant::FourFourFourFour,
                },
            ),
            (b"AVdh", VideoCodec::DnxHd),
        ] {
            let entry = crate::mp4box::mp4_box(fourcc, &[0; VISUAL_SAMPLE_ENTRY_LEN]);
            let Some((TrackKind::Video { codec, .. }, _)) =
                parse_video_entry(&entry, 1920, 1080).expect("the entry parses")
            else {
                panic!("{fourcc:?} is read as a video track");
            };
            assert_eq!(codec, want);
        }
    }

    #[test]
    fn reads_avid_motion_jpeg_as_mjpeg() {
        const VISUAL_SAMPLE_ENTRY_LEN: usize = 78;
        let entry = crate::mp4box::mp4_box(b"AVDJ", &[0; VISUAL_SAMPLE_ENTRY_LEN]);
        let Some((TrackKind::Video { codec, .. }, _)) =
            parse_video_entry(&entry, 720, 486).expect("the entry parses")
        else {
            panic!("AVDJ is read as a video track");
        };
        assert_eq!(codec, VideoCodec::Mjpeg);
    }
}
