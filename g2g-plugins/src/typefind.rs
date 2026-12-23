// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Content sniffing: guess a media type from the first
//! bytes of a stream, the `typefind` analog.
//!
//! The typed `Caps` model has no "untyped bytes" variant, so a byte source must
//! declare what it carries before a demuxer / parser can negotiate. This lets
//! `FileSrc` (and a future HTTP source) pick that automatically instead of the
//! caller naming it: read a header, match a magic signature, and emit the
//! matching `Caps` ([`sniff_caps`]). Container magic yields a
//! `Caps::ByteStream{encoding}`; a raw Annex-B H.264/H.265 elementary stream or
//! AV1 OBU stream yields a `Caps::CompressedVideo{..}` (so `filesrc ! decodebin`
//! types a bare `.264` / `.jsv` / `.obu` recording by content), as does a still image (PNG / WebP, one
//! frame per file); a subtitle document yields a
//! `Caps::Text{format}` (so `filesrc ! subparse` types without an explicit
//! source). The sniff functions themselves are pure `no_std`, and only the
//! SPS read behind an Annex-B match allocates.
//!
//! [`TypeFind`] is the same sniff as a mid-graph element, for a byte stream that
//! did not come from a file: it holds back the leading frames, sniffs them, and
//! re-declares its output caps with a `CapsChanged` before letting the data
//! through, so a source that could only guess its type is corrected downstream.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_error, g2g_info, AsyncElement, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint,
    ConfigureOutcome, Dim, ElementMetadata, G2gError, OutputSink, PipelinePacket, Rate, TextFormat,
    VideoCodec,
};

use crate::aacparse::adts_header;
use crate::ac4::Ac4Header;
use crate::audioframe::{
    ac3_header, eac3_header, mpa_header, MpaHeader, MpaLayer, SyncFrameHeader, AC3_MAX_FRAME_LEN,
};
use crate::dcaparse::DcaHeader;
use crate::h264parse::H264Codec;
use crate::h265parse::H265Codec;
use crate::h266parse::H266Codec;
use crate::id3::ID3V2_HEADER_LEN;
use crate::mpegts::{sniff_packet_stride, SYNC_BYTE, TS_PACKET_LEN};
use crate::nalparse::NalCodec;
use crate::stillframe::{JP2_SIGNATURE, JPEG_2000_CODESTREAM_SIGNATURE};
use crate::wavpackparse::WavpackHeader;

/// MPEG-TS packet stride; the sync byte recurs at this interval.
/// EBML magic (Matroska / WebM): the leading bytes of the EBML header element.
const EBML_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];
/// Ogg page capture pattern.
const OGG_MAGIC: [u8; 4] = *b"OggS";
/// FLV signature: the first three bytes of an FLV header.
const FLV_MAGIC: [u8; 3] = *b"FLV";
/// IVF file signature (the first 4 bytes of the 32-byte `DKIF` header).
const IVF_MAGIC: [u8; 4] = *b"DKIF";
// the first video packet header ffmpeg's iv8 probe matches: type 257, size 952, flags 0x8060
const IV8_MAGIC: [u8; 6] = [0x01, 0x01, 0x03, 0xB8, 0x80, 0x60];
/// MPEG program stream: a pack header start code. Every PS (MPEG-1 `.mpg`,
/// MPEG-2 `.vob`) opens on one, and packs recur throughout.
const PS_PACK_MAGIC: [u8; 4] = [0x00, 0x00, 0x01, 0xBA];
/// RIFF/WAVE: the `RIFF` container magic, with `WAVE` after the 4-byte size.
pub(crate) const RIFF_MAGIC: [u8; 4] = *b"RIFF";
/// AVI rides the same RIFF header as WAVE, tagged `AVI ` after the size.
const AVI_MAGIC: [u8; 4] = *b"AVI ";
/// WebP rides the same RIFF header as WAVE, tagged `WEBP` after the size.
pub(crate) const WEBP_MAGIC: [u8; 4] = *b"WEBP";
/// YUV4MPEG2 (`.y4m`) stream signature, the separating space included so a file
/// that merely starts with the word does not match.
const Y4M_MAGIC: [u8; 10] = *b"YUV4MPEG2 ";
// RFC 4867 section 5: a single-channel AMR storage file opens on one of these
pub(crate) const AMR_NB_MAGIC: &[u8] = b"#!AMR\n";
pub(crate) const AMR_WB_MAGIC: &[u8] = b"#!AMR-WB\n";
// the sample entry fourccs MP4 stores AMR under, which libavformat's MOV table decodes
pub(crate) const AMR_NB_TAG: g2g_core::CodecTag = g2g_core::CodecTag {
    namespace: g2g_core::TagNamespace::Mov,
    tag: u32::from_le_bytes(*b"samr"),
};
pub(crate) const AMR_WB_TAG: g2g_core::CodecTag = g2g_core::CodecTag {
    namespace: g2g_core::TagNamespace::Mov,
    tag: u32::from_le_bytes(*b"sawb"),
};
/// PNG signature (ISO/IEC 15948 5.2): the 8 bytes every PNG opens with.
const PNG_MAGIC: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

/// `SOI` then a marker prefix: two bytes alone are a common byte pair, so the
/// third is required before a file is called a JPEG.
const JPEG_MAGIC: [u8; 3] = [0xFF, 0xD8, 0xFF];
/// Every RIFF tag is a four-character code, and the 4-byte size sits between the
/// magic and the form type, so a complete RIFF header is three of them.
const FOURCC_LEN: usize = 4;
pub(crate) const RIFF_FORM_OFFSET: usize = FOURCC_LEN * 2;
pub(crate) const RIFF_HEADER_LEN: usize = RIFF_FORM_OFFSET + FOURCC_LEN;

/// Header bytes [`sniff_caps`] needs to decide. The AC-3 sniff is the hungriest:
/// it confirms a syncframe against the header behind it, so two frames at the
/// largest size AC-3 codes have to fit. That covers the MPEG-TS stride check's
/// several packets many times over.
pub const SNIFF_LEN: usize = 2 * AC3_MAX_FRAME_LEN;

/// Read the [`SNIFF_LEN`] bytes [`sniff_caps`] types `file` from: the file's
/// head, or the bytes behind a leading ID3v2 tag, which carries artwork often
/// enough to be longer than the window.
#[cfg(feature = "std")]
pub(crate) fn read_sniff_window(file: &mut std::fs::File) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut window = Vec::new();
    file.by_ref()
        .take(SNIFF_LEN as u64)
        .read_to_end(&mut window)?;
    let Some(tag_len) = crate::id3::id3v2_len(&window) else {
        return Ok(window);
    };
    file.seek(SeekFrom::Start(tag_len as u64))?;
    window.clear();
    file.take(SNIFF_LEN as u64).read_to_end(&mut window)?;
    Ok(window)
}

/// Guess a media type from a stream's leading bytes, or `None` if nothing matches
/// (a `typefind` failure). Tries container magic first (binary signatures), then a
/// raw Annex-B or AV1 OBU video elementary stream, then a subtitle-document text sniff. Pass
/// at least a few hundred bytes so MPEG-TS can be confirmed across packet
/// boundaries (a lone `0x47` is too weak to trust).
pub fn sniff_caps(header: &[u8]) -> Option<Caps> {
    // GDP timestamps hold byte runs other sniffs take for start codes
    if let Some(original) = crate::gdp::sniff_original_caps(header) {
        return Some(Caps::Gdp {
            original: Some(Box::new(original)),
        });
    }
    if let Some(encoding) = sniff(header) {
        return Some(Caps::ByteStream { encoding });
    }
    // Native FLAC: the `fLaC` stream marker (M774); `flacparse` frames it.
    let behind_id3v2 = header
        .get(crate::id3::id3v2_len(header).unwrap_or(0)..)
        .unwrap_or_default();
    if behind_id3v2.starts_with(b"fLaC") {
        return Some(elementary_audio_caps(AudioFormat::Flac));
    }
    if WavpackHeader::parse(header).is_some() {
        return Some(elementary_audio_caps(AudioFormat::Wavpack));
    }
    if header.starts_with(AMR_NB_MAGIC) {
        return Some(elementary_audio_caps(AudioFormat::Tagged(AMR_NB_TAG)));
    }
    if header.starts_with(AMR_WB_MAGIC) {
        return Some(elementary_audio_caps(AudioFormat::Tagged(AMR_WB_TAG)));
    }
    if let Some(codec) = sniff_still_image(header) {
        return Some(elementary_video_caps(codec));
    }
    if let Some(codec) = sniff_annexb_video(header) {
        let placeholder = elementary_video_caps(codec);
        return Some(sized_by_sps(&placeholder, header).unwrap_or(placeholder));
    }
    if sniff_mpeg4_visual(header) {
        return Some(elementary_video_caps(VideoCodec::Mpeg4Part2));
    }
    if sniff_mpeg_video(header) {
        return Some(elementary_video_caps(VideoCodec::Mpeg2));
    }
    if crate::av1parse::opens_obu_stream(header) || crate::av1parse::opens_annexb_stream(header) {
        return Some(elementary_video_caps(VideoCodec::Av1));
    }
    if crate::av2obu::opens_obu_stream(header) {
        return Some(elementary_video_caps(VideoCodec::Av2));
    }
    // The self-syncing audio streams last of the binary sniffs: their sync
    // patterns occur inside the formats above, so each of those claims the
    // stream first. ADTS leads MPEG audio because `0xFFF` is inside MPEG audio's
    // `0xFFE` sync space (an ADTS header carries layer bits 00, which
    // `mpa_header` rejects, so the two cannot both match either way).
    if sniff_adts_aac(header) {
        return Some(elementary_audio_caps(AudioFormat::Aac));
    }
    if sniff_ac3(header) {
        return Some(elementary_audio_caps(AudioFormat::Ac3));
    }
    if sniff_eac3(header) {
        return Some(elementary_audio_caps(AudioFormat::Eac3));
    }
    if sniff_long_frames::<DcaHeader>(header) {
        return Some(elementary_audio_caps(AudioFormat::Dts));
    }
    if sniff_long_frames::<Ac4Header>(header) {
        return Some(elementary_audio_caps(AudioFormat::Ac4));
    }
    if let Some(format) = sniff_mpeg_audio(header) {
        return Some(elementary_audio_caps(format));
    }
    if let Some(format) = sniff_text(header) {
        return Some(Caps::Text { format });
    }
    sniff_behind_leading_bytes(header)
}

// a stream cut mid-frame or padded out has bytes ahead of its first whole frame or pack
fn sniff_behind_leading_bytes(header: &[u8]) -> Option<Caps> {
    let start = crate::id3::id3v2_len(header).unwrap_or(0);
    let rest = header.get(start..)?;
    (0..rest.len().min(SNIFF_LEN)).find_map(|skip| sniff_resumed_stream(&rest[skip..]))
}

fn sniff_resumed_stream(data: &[u8]) -> Option<Caps> {
    if opens_program_stream(data) {
        return Some(Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegPs,
        });
    }
    if chained_frames(
        data,
        adts_header,
        |h| h.frame_len,
        |a, b| a.same_configuration(b),
    )
    .is_some()
    {
        return Some(elementary_audio_caps(AudioFormat::Aac));
    }
    if chained_frames(data, ac3_header, |h| h.frame_len, |a, b| a.same_stream(b)).is_some() {
        return Some(elementary_audio_caps(AudioFormat::Ac3));
    }
    if chained_frames(
        data,
        eac3_header,
        |h| h.frame_len,
        |a, b| a.sample_rate == b.sample_rate,
    )
    .is_some()
    {
        return Some(elementary_audio_caps(AudioFormat::Eac3));
    }
    if chained_frames(
        data,
        DcaHeader::parse,
        DcaHeader::coded_bytes,
        DcaHeader::confirms_sync,
    )
    .is_some()
    {
        return Some(elementary_audio_caps(AudioFormat::Dts));
    }
    if chained_frames(
        data,
        Ac4Header::parse,
        Ac4Header::coded_bytes,
        Ac4Header::confirms_sync,
    )
    .is_some()
    {
        return Some(elementary_audio_caps(AudioFormat::Ac4));
    }
    chained_frames(data, mpa_header, |h| h.frame_len, |a, b| a.same_stream(b))
        .and_then(|first| mpeg_audio_format(&first))
        .map(elementary_audio_caps)
}

// texture and video payloads hit two chained audio headers by chance, gst's MP3 typefind asks for five
const RESUMED_STREAM_FRAMES: usize = 5;

// the first header when frames of one stream chain for RESUMED_STREAM_FRAMES, or until the window ends
fn chained_frames<H>(
    data: &[u8],
    header: impl Fn(&[u8]) -> Option<H>,
    frame_len: impl Fn(&H) -> usize,
    same_stream: impl Fn(&H, &H) -> bool,
) -> Option<H> {
    let first = header(data)?;
    let mut at = frame_len(&first);
    let mut frames = 1;
    while frames < RESUMED_STREAM_FRAMES {
        let rest = data.get(at..).unwrap_or_default();
        if rest.len() < frame_len(&first) {
            break;
        }
        let next = header(rest).filter(|next| same_stream(&first, next))?;
        at += frame_len(&next);
        frames += 1;
    }
    (frames > 1).then_some(first)
}

// a valid pack header with another program stream start code right behind it
fn opens_program_stream(data: &[u8]) -> bool {
    const LOWEST_SYSTEM_START_CODE: u8 = 0xB9;
    if !data.starts_with(&PS_PACK_MAGIC) {
        return false;
    }
    let Some(Some(pack_len)) = crate::psdemux::pack_header_len(data) else {
        return false;
    };
    data.get(pack_len..pack_len + PS_PACK_MAGIC.len())
        .is_some_and(|next| next[..3] == PS_PACK_MAGIC[..3] && next[3] >= LOWEST_SYSTEM_START_CODE)
}

/// Caps for a compressed audio elementary stream at the channels/rate
/// placeholders (its parser refines them from the frame header). Shared by
/// content sniffing, `FileSrc`'s extension typing and the parsers' own caps so
/// the three never drift.
pub fn elementary_audio_caps(format: AudioFormat) -> Caps {
    Caps::Audio {
        format,
        channels: 0,
        sample_rate: 0,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

/// Sniff an ADTS AAC elementary stream (`.aac`), or `false` when the header is
/// not one. A valid ADTS header at offset 0 is trusted only when the header at
/// its frame length is valid too and declares the same profile, sampling
/// frequency index and channel configuration, the same two-header rule the other
/// self-syncing audio sniffs use. A leading ID3v2 tag is skipped.
fn sniff_adts_aac(header: &[u8]) -> bool {
    let tag_len = crate::id3::id3v2_len(header).unwrap_or(0);
    let header = header.get(tag_len..).unwrap_or_default();
    let Some(first) = adts_header(header) else {
        return false;
    };
    header
        .get(first.frame_len..)
        .and_then(adts_header)
        .is_some_and(|second| first.same_configuration(&second))
}

/// Sniff an AC-3 elementary stream (`.ac3`), or `false` when the header is not
/// one: the `0x0B77` syncword with a usable `fscod` / `frmsizecod`, confirmed by
/// a second syncframe at the frame size those two code for.
fn sniff_ac3(header: &[u8]) -> bool {
    let Some(first) = ac3_header(header) else {
        return false;
    };
    header
        .get(first.frame_len..)
        .and_then(ac3_header)
        .is_some_and(|second| first.same_stream(&second))
}

// a 7.1 Blu-ray stream opens on an AC-3 syncframe with an E-AC-3 dependent substream behind it
fn sniff_eac3(header: &[u8]) -> bool {
    let Some(first) = eac3_header(header) else {
        return false;
    };
    header
        .get(first.frame_len..)
        .and_then(eac3_header)
        .is_some_and(|second| first.sample_rate == second.sample_rate)
}

// a DTS-HD or AC-4 frame can be longer than the window, so one header is enough when the next frame is outside it
fn sniff_long_frames<H: SyncFrameHeader>(header: &[u8]) -> bool {
    let Some(first) = H::parse(header) else {
        return false;
    };
    let next = header.get(first.coded_bytes()..).unwrap_or_default();
    next.len() < H::HEADER_LEN || H::parse(next).is_some_and(|second| first.confirms_sync(&second))
}

/// Sniff an MPEG audio elementary stream (`.mp3` / `.mp2`), or `None` when the
/// header is not one.
///
/// Two entries: an ID3v2 tag, and a bare frame stream. A bare stream is typed
/// only when a valid frame header at offset 0 is confirmed by a second valid
/// header at its frame length describing the same stream, the same two-header
/// rule `mpegaudioparse` resynchronizes with; one header alone is 11 sync bits
/// and a handful of field values, which unrelated data hits often.
///
/// Behind an ID3v2 tag a single valid header is enough: the tag has already
/// said the stream is tagged audio. A tag longer than the header leaves no audio
/// to look at, and the stream is not typed: FLAC is tagged with ID3v2 too, so
/// the tag alone does not say MP3. [`read_sniff_window`] and [`TypeFind`] skip a
/// leading tag so the window holds the audio behind it.
fn sniff_mpeg_audio(header: &[u8]) -> Option<AudioFormat> {
    if let Some(tag_len) = crate::id3::id3v2_len(header) {
        let audio = header.get(tag_len..)?;
        return mpa_header(audio).and_then(|h| mpeg_audio_format(&h));
    }
    let first = mpa_header(header)?;
    let second = mpa_header(header.get(first.frame_len..)?)?;
    second
        .same_stream(&first)
        .then(|| mpeg_audio_format(&first))
        .flatten()
}

/// The caps format a frame header codes to, or `None` for Layer I (which
/// nothing here decodes, so typing a stream as it would only plug a decoder
/// that fails).
fn mpeg_audio_format(header: &MpaHeader) -> Option<AudioFormat> {
    match header.layer {
        MpaLayer::Three => Some(AudioFormat::Mp3),
        MpaLayer::Two => Some(AudioFormat::Mp2),
        MpaLayer::One => None,
    }
}

/// The form type of a RIFF file (`WAVE`, `WEBP`, ...), or `None` when the header
/// is not RIFF or is too short to carry one.
pub(crate) fn riff_form(header: &[u8]) -> Option<[u8; 4]> {
    if !header.starts_with(&RIFF_MAGIC) {
        return None;
    }
    header
        .get(RIFF_FORM_OFFSET..RIFF_HEADER_LEN)?
        .try_into()
        .ok()
}

pub(crate) const EXR_MAGIC: [u8; 4] = [0x76, 0x2F, 0x31, 0x01];
pub(crate) const BMP_MAGIC: [u8; 2] = *b"BM";
// big-endian and little-endian
pub(crate) const TIFF_MAGICS: [&[u8]; 2] = [b"MM\0*", b"II*\0"];
pub(crate) const DPX_MAGICS: [&[u8]; 2] = [b"SDPX", b"XPDS"];

// "BM" alone opens plenty of text, so the size of the header behind it has to be a known one
pub(crate) fn opens_bmp(header: &[u8]) -> bool {
    const HEADER_SIZE: usize = 14;
    const HEADER_SIZES: [u32; 8] = [12, 16, 40, 52, 56, 64, 108, 124];
    let size = header
        .get(HEADER_SIZE..)
        .and_then(|rest| rest.first_chunk());
    header.starts_with(&BMP_MAGIC)
        && size.is_some_and(|size| HEADER_SIZES.contains(&u32::from_le_bytes(*size)))
}

fn opens_svg(header: &[u8]) -> bool {
    const ROOT: &[u8] = b"<svg";
    let text = header.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(header);
    let text = text.trim_ascii_start();
    let has_prolog = [&b"<?xml"[..], b"<!--", b"<!DOCTYPE"]
        .iter()
        .any(|opening| text.starts_with(opening));
    text.starts_with(ROOT) || (has_prolog && text.windows(ROOT.len()).any(|bytes| bytes == ROOT))
}

/// Guess a still-image codec from a file's magic bytes, or `None` if it is not
/// one we decode. A still image is a one-frame `CompressedVideo` stream here, so
/// `filesrc location=x.png ! decodebin` plugs the matching image decoder.
///
/// A JPEG types as `Mjpeg`: an auto-plugged decode chain splices `jpegparse`
/// ahead of `mjpegdec`, so a file a byte source split across reads is
/// framed back into whole images before it reaches the decoder.
fn sniff_still_image(header: &[u8]) -> Option<VideoCodec> {
    if header.starts_with(&PNG_MAGIC) {
        return Some(VideoCodec::Png);
    }
    if header.starts_with(&JPEG_MAGIC) {
        return Some(VideoCodec::Mjpeg);
    }
    if header.starts_with(&JP2_SIGNATURE) || header.starts_with(&JPEG_2000_CODESTREAM_SIGNATURE) {
        return Some(VideoCodec::Jpeg2000);
    }
    if riff_form(header) == Some(WEBP_MAGIC) {
        return Some(VideoCodec::WebP);
    }
    if header.starts_with(b"GIF87a") || header.starts_with(b"GIF89a") {
        return Some(VideoCodec::Gif);
    }
    if header.starts_with(&EXR_MAGIC) {
        return Some(VideoCodec::Exr);
    }
    if opens_bmp(header) {
        return Some(VideoCodec::Bmp);
    }
    if TIFF_MAGICS.iter().any(|magic| header.starts_with(magic)) {
        return Some(VideoCodec::Tiff);
    }
    if DPX_MAGICS.iter().any(|magic| header.starts_with(magic)) {
        return Some(VideoCodec::Dpx);
    }
    if opens_svg(header) {
        return Some(VideoCodec::Svg);
    }
    // Netpbm: `P1`..`P6` then whitespace or a comment, so `PNG` / `PS` do not match.
    if header.len() >= 3
        && header[0] == b'P'
        && (b'1'..=b'6').contains(&header[1])
        && (header[2] == b'#' || matches!(header[2], b' ' | b'\t' | b'\r' | b'\n'))
    {
        return Some(VideoCodec::Pnm);
    }
    None
}

/// Caps for a raw video elementary stream at a fixable `Range` placeholder
/// geometry: never `Dim::Any` (which cannot fixate), the parser refines it from
/// the SPS or sequence header. Shared by content sniffing and `FileSrc`'s extension typing so
/// the two never drift.
pub fn elementary_video_caps(codec: VideoCodec) -> Caps {
    placeholder_video_caps(codec, g2g_core::BitstreamAlignment::Unspecified)
}

// MP4, Matroska, FLV and AVI tracks carry one access unit per sample
pub(crate) fn container_video_caps(codec: VideoCodec) -> Caps {
    placeholder_video_caps(codec, crate::annexb::sample_alignment(codec))
}

// encoders first open at the placeholder size, and x264, libvpx and rav1e reject 1x1
pub(crate) const PLACEHOLDER_MIN_DIMENSION: u32 = 16;

// a stream's rate before its parser or demuxer reads one, fixatable unlike Rate::Any
pub(crate) const PLACEHOLDER_FRAMERATE: Rate = Rate::Range {
    min_q16: 1 << 16,
    max_q16: 240 << 16,
};

// a rate outside the placeholder range would fail the downstream re-solve
pub(crate) fn framerate_within_placeholder(framerate_q16: Option<u32>) -> Rate {
    framerate_q16
        .and_then(|q16| PLACEHOLDER_FRAMERATE.intersect(&Rate::Fixed(q16)))
        .unwrap_or(Rate::Any)
}

fn placeholder_video_caps(codec: VideoCodec, alignment: g2g_core::BitstreamAlignment) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Range {
            min: PLACEHOLDER_MIN_DIMENSION,
            max: 65535,
        },
        height: Dim::Range {
            min: PLACEHOLDER_MIN_DIMENSION,
            max: 65535,
        },
        framerate: PLACEHOLDER_FRAMERATE,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment,
    }
}

/// True when the header is an AIFF / AIFC file: `FORM` at offset 0 and `AIFF`
/// or `AIFC` at offset 8, the EA IFF 85 counterpart of RIFF/WAVE.
fn looks_like_aiff(header: &[u8]) -> bool {
    header.starts_with(b"FORM")
        && header
            .get(8..12)
            .is_some_and(|form| form == b"AIFF" || form == b"AIFC")
}

/// Guess the container encoding from a stream's leading bytes, or `None` if no
/// container signature matches. Pass at least a few hundred bytes so MPEG-TS can
/// be confirmed across packet boundaries (a lone `0x47` is too weak to trust).
pub fn sniff(header: &[u8]) -> Option<ByteStreamEncoding> {
    if header.starts_with(&EBML_MAGIC) {
        return Some(ByteStreamEncoding::Matroska);
    }
    if header.starts_with(&OGG_MAGIC) {
        return Some(ByteStreamEncoding::Ogg);
    }
    if header.starts_with(&FLV_MAGIC) {
        return Some(ByteStreamEncoding::Flv);
    }
    if header.starts_with(&IVF_MAGIC) {
        return Some(ByteStreamEncoding::Ivf);
    }
    if header.starts_with(&IV8_MAGIC) {
        return Some(ByteStreamEncoding::Iv8);
    }
    if header.starts_with(&PS_PACK_MAGIC) {
        return Some(ByteStreamEncoding::MpegPs);
    }
    if crate::mxf::opens_header_partition(header) {
        return Some(ByteStreamEncoding::Mxf);
    }
    if crate::wavparse::opens_wave_file(header) {
        return Some(ByteStreamEncoding::Wav);
    }
    if riff_form(header) == Some(AVI_MAGIC) {
        return Some(ByteStreamEncoding::Avi);
    }
    // EA IFF 85: `FORM` + size + `AIFF` / `AIFC`.
    if looks_like_aiff(header) {
        return Some(ByteStreamEncoding::Aiff);
    }
    // Sun / NeXT AU: the four-byte `.snd` magic.
    if header.starts_with(b".snd") {
        return Some(ByteStreamEncoding::Au);
    }
    if header.starts_with(&Y4M_MAGIC) {
        return Some(ByteStreamEncoding::Y4m);
    }
    // MIME multipart (M1080): a `--boundary` line and the part header behind it.
    if crate::multipart::looks_like_multipart(header) {
        return Some(ByteStreamEncoding::Multipart);
    }
    // ISO-BMFF (MP4 / QuickTime): both progressive (`moov`-based) and fragmented
    // (CMAF) map to the one `IsoBmff` encoding; the demuxer handles either.
    if looks_like_iso_bmff(header) {
        return Some(ByteStreamEncoding::IsoBmff);
    }
    if looks_like_mpegts(header) {
        return Some(ByteStreamEncoding::MpegTs);
    }
    None
}

/// True when the header is the start of an ISO Base Media File (MP4 / QuickTime):
/// a leading box whose 4-byte type at offset 4 is a known top-level box. `ftyp` is
/// the near-universal first box; the rest cover header-less QuickTime, fragment,
/// segment-index and mdat-first layouts, the top-level boxes gst's typefinder takes.
fn looks_like_iso_bmff(header: &[u8]) -> bool {
    const BOX_HEADER_LEN: usize = 8;
    const LARGE_BOX_HEADER_LEN: usize = 16;
    const SIZE_TO_END: u32 = 0;
    const LARGE_SIZE: u32 = 1;
    let Some(box_type) = header.get(4..BOX_HEADER_LEN) else {
        return false;
    };
    let known_first_box = matches!(
        box_type,
        b"ftyp"
            | b"styp"
            | b"moov"
            | b"moof"
            | b"mdat"
            | b"free"
            | b"skip"
            | b"wide"
            | b"udta"
            | b"sidx"
            | b"ssix"
            | b"prft"
            | b"emsg"
            | b"mfra"
            | b"pdin"
            | b"meta"
    );
    let size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let box_len = match size {
        SIZE_TO_END => return known_first_box,
        LARGE_SIZE => header
            .get(BOX_HEADER_LEN..LARGE_BOX_HEADER_LEN)
            .map(|large| u64::from_be_bytes(large.try_into().expect("8 bytes")))
            .filter(|&len| len >= LARGE_BOX_HEADER_LEN as u64),
        len => Some(u64::from(len)).filter(|&len| len >= BOX_HEADER_LEN as u64),
    };
    let Some(box_len) = box_len else {
        return false;
    };
    // the box after the first, when the header reaches it, has a printable type
    let next_type = usize::try_from(box_len)
        .ok()
        .and_then(|at| header.get(at.checked_add(4)?..at.checked_add(BOX_HEADER_LEN)?));
    known_first_box && next_type.is_none_or(|kind| kind.iter().all(u8::is_ascii_graphic))
}

/// Sniff a subtitle document from its text header, or `None` if it is not one we
/// parse. Content-based (not extension), the `subparse` typefind analog: WebVTT by
/// its mandatory `WEBVTT` signature, SSA/ASS by its `[Script Info]` / `[V4...]`
/// section, TTML by its `<tt>` root, and SubRip by a `-->` cue arrow with a comma
/// decimal (WebVTT uses a dot, and is already caught by its signature).
fn sniff_text(header: &[u8]) -> Option<TextFormat> {
    // A subtitle document is UTF-8 text; a lossy view is enough to match signatures
    // and never allocates beyond the borrowed slice for valid input.
    let text = core::str::from_utf8(header).ok()?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let head = text.trim_start();
    if head.starts_with("WEBVTT") {
        return Some(TextFormat::WebVtt);
    }
    if head.starts_with("[Script Info]")
        || head.starts_with("[V4+ Styles]")
        || head.starts_with("[V4 Styles]")
    {
        return Some(TextFormat::Ssa);
    }
    // TTML: an XML doc whose root (possibly namespaced) is `<tt`.
    if head.starts_with("<tt") || (head.starts_with("<?xml") && text.contains("<tt")) {
        return Some(TextFormat::Ttml);
    }
    // SubRip: a `-->` cue arrow whose preceding timestamp uses SRT's comma-
    // millisecond decimal (`00:00:20,000 --> ...`). WebVTT's arrow uses a dot
    // decimal and is caught by its signature above, so a `:` + `,` in the short
    // window before the arrow disambiguates SRT without matching prose commas.
    if let Some(pos) = text.find("-->") {
        // Walk back to a char boundary so a multibyte char before the arrow can't
        // panic the slice (timestamps are ASCII, so this is the identity in practice).
        let start = (pos.saturating_sub(14)..=pos)
            .find(|&i| text.is_char_boundary(i))
            .unwrap_or(pos);
        let window = &text[start..pos];
        if window.contains(':') && window.contains(',') {
            return Some(TextFormat::Srt);
        }
    }
    None
}

/// True when the sync byte recurs at a 188, 192 (M2TS) or 204 (DVB-ASI) byte
/// packet stride. Requires at least one recurrence so a stray leading `0x47` is
/// not a false positive, unless fewer than two 188-byte packets are present (then
/// the lead byte is all we have).
fn looks_like_mpegts(header: &[u8]) -> bool {
    let lone_short_packet = header.first() == Some(&SYNC_BYTE) && header.len() <= TS_PACKET_LEN;
    lone_short_packet || sniff_packet_stride(header).is_some()
}

/// Guess H.264 vs H.265 from a raw Annex-B elementary stream, or `None` if the
/// header is not one. Scans for start-code-prefixed NAL units and keys on the
/// parameter-set NALs, whose types are decisive between the two codecs: HEVC
/// VPS/SPS/PPS (32/33/34) read as H.264 types 0/1/2 (never parameter sets), and
/// H.264 SPS/PPS (7/8) read as HEVC types 51/4. A start-code-like byte run turns
/// up inside other formats (an ID3 tag, an MXF partition), so the stream is
/// taken for video only once two kinds of parameter set have appeared (H.264
/// SPS and PPS, two of the HEVC three) and every NAL before them is well formed:
/// a valid header, and a payload free of the byte runs emulation prevention
/// escapes. A malformed stream that leads with a bare slice is undecodeable
/// anyway and stays `None`.
fn sniff_annexb_video(header: &[u8]) -> Option<VideoCodec> {
    const MAX_NALS: usize = 16;
    const H264_SPS: u8 = 7;
    const H264_PPS: u8 = 8;
    const HEVC_PARAMETER_SETS: core::ops::RangeInclusive<u8> = 32..=34;
    const HEVC_PARAMETER_SET_KINDS_NEEDED: usize = 2;
    let mut h264_sps = false;
    let mut h264_pps = false;
    let mut hevc_parameter_sets = [false; 3];
    let (mut vvc_sps, mut vvc_pps) = (false, false);
    let mut nal = find_start_code(header, 0)?;
    for _ in 0..MAX_NALS {
        let b0 = *header.get(nal)?;
        // forbidden_zero_bit must be 0 in both codecs
        if b0 & 0x80 != 0 {
            return None;
        }
        let next = find_start_code(header, nal + 1);
        if let Some(next) = next {
            if !escaped_nal_payload(&header[nal..next - START_CODE_LEN]) {
                return None;
            }
        }
        // HEVC: 2-byte header, nal_unit_type = bits 1..6, nuh_layer_id (b0 bit 0
        // and b1 bits 3..7) is 0 in a base layer, temporal_id_plus1 (b1 low 3
        // bits) is mandatory and nonzero.
        let hevc_type = (b0 >> 1) & 0x3f;
        let hevc_base_layer = header
            .get(nal + 1)
            .is_some_and(|&b1| b0 & 0x01 == 0 && b1 >> 3 == 0 && b1 & 0x07 != 0);
        if hevc_base_layer && HEVC_PARAMETER_SETS.contains(&hevc_type) {
            hevc_parameter_sets[usize::from(hevc_type - HEVC_PARAMETER_SETS.start())] = true;
        }
        if hevc_parameter_sets.iter().filter(|&&seen| seen).count()
            >= HEVC_PARAMETER_SET_KINDS_NEEDED
        {
            return Some(VideoCodec::H265);
        }
        // H.266: 2-byte header, b0 is zero in a base layer (forbidden and reserved
        // bits, nuh_layer_id), nal_unit_type = top 5 bits of b1 and
        // temporal_id_plus1 its nonzero low 3 bits.
        let vvc_type = header
            .get(nal + 1)
            .filter(|&&b1| b0 == 0 && b1 & 0x07 != 0)
            .map(|&b1| b1 >> 3);
        vvc_sps |= vvc_type == Some(crate::h266parse::SPS_NUT);
        vvc_pps |= vvc_type == Some(crate::h266parse::PPS_NUT);
        if vvc_sps && vvc_pps {
            return Some(VideoCodec::H266);
        }
        // H.264: 1-byte header, nal_unit_type = low 5 bits; a parameter set has a
        // nonzero nal_ref_idc (bits 5..6).
        let h264_type = b0 & 0x1f;
        if b0 & 0x60 != 0 {
            h264_sps |= h264_type == H264_SPS;
            h264_pps |= h264_type == H264_PPS;
        }
        if h264_sps && h264_pps {
            return Some(VideoCodec::H264);
        }
        nal = next?;
    }
    None
}

// the header's SPS picture size in place of the placeholder range, so auto-plug can weigh it
pub(crate) fn sized_by_sps(placeholder: &Caps, header: &[u8]) -> Option<Caps> {
    let Caps::CompressedVideo { codec, .. } = placeholder else {
        return None;
    };
    let geometry = match codec {
        VideoCodec::H264 => H264Codec::extract_sps_info(header),
        VideoCodec::H265 => H265Codec::extract_sps_info(header),
        VideoCodec::H266 => H266Codec::extract_sps_info(header),
        _ => None,
    }?;
    with_picture_size(placeholder, geometry.width, geometry.height)
}

// `None` for a size outside the placeholder's range or a placeholder that is not compressed video
pub(crate) fn with_picture_size(
    placeholder: &Caps,
    picture_width: u32,
    picture_height: u32,
) -> Option<Caps> {
    let Caps::CompressedVideo {
        codec,
        width,
        height,
        framerate,
        colorimetry,
        pixel_aspect,
        alignment,
    } = placeholder
    else {
        return None;
    };
    Some(Caps::CompressedVideo {
        codec: *codec,
        width: width.intersect(&Dim::Fixed(picture_width))?,
        height: height.intersect(&Dim::Fixed(picture_height))?,
        framerate: framerate.clone(),
        colorimetry: *colorimetry,
        pixel_aspect: *pixel_aspect,
        alignment: *alignment,
    })
}

const START_CODE_LEN: usize = 3;

// a NAL never holds `00 00 00` or `00 00 02` ahead of the zeros padding it out to the next start code
fn escaped_nal_payload(nal: &[u8]) -> bool {
    let padding = nal.iter().rev().take_while(|&&byte| byte == 0).count();
    let payload = &nal[..nal.len() - padding];
    !payload
        .windows(START_CODE_LEN)
        .any(|run| run[0] == 0 && run[1] == 0 && run[2] <= 2)
}

/// A raw MPEG-4 Part 2 stream (`.m4v`, `.cmp`): it opens with a Visual Object
/// Sequence start code followed by a Visual Object one, or with a Video Object
/// start code followed by a Video Object Layer one. AVS opens with the same
/// `0xB0` sequence start code, which is why the code after it is checked too.
fn sniff_mpeg4_visual(header: &[u8]) -> bool {
    use crate::mpeg4videoparse::{
        VIDEO_OBJECT_LAYER_START_CODES, VIDEO_OBJECT_START_CODES,
        VISUAL_OBJECT_SEQUENCE_START_CODE, VISUAL_OBJECT_START_CODE,
    };
    let Some(first) = opening_start_code(header).and_then(|at| find_start_code(header, at)) else {
        return false;
    };
    let code_at = |at: usize| header.get(at).copied();
    let Some(code) = code_at(first) else {
        return false;
    };
    let Some(next_code) = find_start_code(header, first + 1).and_then(code_at) else {
        return false;
    };
    let sequence_opens =
        code == VISUAL_OBJECT_SEQUENCE_START_CODE && next_code == VISUAL_OBJECT_START_CODE;
    let object_opens = VIDEO_OBJECT_START_CODES.contains(&code)
        && VIDEO_OBJECT_LAYER_START_CODES.contains(&next_code);
    sequence_opens || object_opens
}

// an MPEG-1/2 video elementary stream opens on a sequence header and a picture follows it
fn sniff_mpeg_video(header: &[u8]) -> bool {
    use crate::mpegvideoparse::{PICTURE_START_CODE, SEQUENCE_HEADER_CODE};
    let Some(first) = opening_start_code(header).and_then(|at| find_start_code(header, at)) else {
        return false;
    };
    let sequence_header = header.get(first) == Some(&SEQUENCE_HEADER_CODE)
        && crate::mpeg2video::parse_sequence_header(&header[first - START_CODE_LEN..]).is_some();
    sequence_header
        && core::iter::successors(Some(first), |&at| find_start_code(header, at))
            .any(|at| header.get(at) == Some(&PICTURE_START_CODE))
}

// the codec of content g2g recognizes but cannot decode: JPEG-LS and MxPEG open like a JPEG
pub fn unsupported_codec(header: &[u8]) -> Option<&'static str> {
    if opens_avs_sequence(header) {
        return Some("cavs");
    }
    if !header.starts_with(&JPEG_MAGIC) {
        return None;
    }
    crate::stillframe::jpeg_header_segments(header).find_map(|segment| {
        let body = header.get(segment.body_at()..)?;
        match segment.marker {
            JPEG_LS_FRAME_HEADER => Some("jpegls"),
            JPEG_COMMENT if MXPEG_COMMENT_TAGS.iter().any(|tag| body.starts_with(tag)) => {
                Some("mxpeg")
            }
            _ => None,
        }
    })
}

const JPEG_LS_FRAME_HEADER: u8 = 0xF7;
const JPEG_COMMENT: u8 = 0xFE;
// MxPEG carries its camera metadata and audio in JPEG comments opening with these
const MXPEG_COMMENT_TAGS: [&[u8]; 2] = [b"MXF\0", b"MXM\0"];
// MPEG-4 Visual opens with the same start code, but never with this profile byte after it
const AVS_SEQUENCE_START_CODE: u8 = 0xB0;
const AVS_JIZHUN_PROFILE: u8 = 0x20;

fn opens_avs_sequence(header: &[u8]) -> bool {
    let Some(code_at) = opening_start_code(header).and_then(|at| find_start_code(header, at))
    else {
        return false;
    };
    header.get(code_at..code_at + 2) == Some(&[AVS_SEQUENCE_START_CODE, AVS_JIZHUN_PROFILE])
}

/// Offset of the stream's first start code, past the zero bytes ahead of it, or
/// `None` when the stream opens with anything else.
fn opening_start_code(header: &[u8]) -> Option<usize> {
    const START_CODE_ZEROS: usize = 2;
    let zeros = header.iter().take_while(|&&byte| byte == 0).count();
    (zeros >= START_CODE_ZEROS && header.get(zeros) == Some(&1)).then(|| zeros - START_CODE_ZEROS)
}

/// Offset of the NAL header byte after the next Annex-B start code (`00 00 01`,
/// which also matches the 4-byte `00 00 00 01` form) at or after `from`, or `None`.
fn find_start_code(data: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            return Some(i + 3);
        }
        i += 1;
    }
    None
}

/// Leading bytes held for the sniff before it is declared a failure. Every
/// signature [`sniff_caps`] matches decides well inside this, and the stream is
/// attacker-controlled, so the buffer is capped rather than growing with it.
const HEADER_BUDGET: usize = 8192;

/// Frames held back while sniffing. Every CPU-readable byte counts against the
/// budget above, so this only has to bound a stream of frames that contribute no
/// bytes at all (empty, or a device-domain handle nothing can sniff).
const MAX_HELD_FRAMES: usize = 1024;

/// Mid-graph content sniffing (`typefind`): re-declares the caps of a byte stream
/// from the bytes themselves.
///
/// A byte source that cannot know what it carries (a socket, an application push,
/// a mis-named file) still has to declare something to negotiate. This element
/// holds back the leading frames, runs [`sniff_caps`] over them, and emits a
/// `CapsChanged` with the sniffed type before releasing the held data, so the
/// downstream demuxer / parser sees the real type. The frames themselves are
/// forwarded unchanged. Caps equal to what is already declared are not re-emitted.
///
/// A stream that has not sniffed by the end of the header budget, or that ends
/// before it does, fails with [`G2gError::CapsMismatch`]: untyped bytes are never
/// forwarded as if they had been typed.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::typefind::TypeFind;
///
/// let element = TypeFind::new();
/// assert_eq!(element.sniffed_caps(), None);
/// ```
#[derive(Debug, Default)]
pub struct TypeFind {
    header: Vec<u8>,
    id3v2_checked: bool,
    id3v2_bytes_left: usize,
    held: Vec<Frame>,
    /// Caps currently declared on the output link: the negotiated ones until a
    /// sniff replaces them. Emission is suppressed while the sniff agrees.
    declared: Option<Caps>,
    sniffed: Option<Caps>,
    configured: bool,
    log_name: LogName,
}

impl TypeFind {
    pub fn new() -> Self {
        Self::default()
    }

    /// The caps the content sniffed to, or `None` before enough bytes flowed.
    pub fn sniffed_caps(&self) -> Option<&Caps> {
        self.sniffed.as_ref()
    }

    /// Append a frame's system-memory bytes to the sniff buffer, up to the budget,
    /// leaving out a leading ID3v2 tag. A device-domain frame contributes nothing (its bytes are not CPU-readable),
    /// which the held-frame bound then turns into a sniff failure.
    fn accumulate(&mut self, frame: &Frame) {
        let Some(mut bytes) = frame.domain.as_system_slice() else {
            return;
        };
        if !self.id3v2_checked {
            let take = ID3V2_HEADER_LEN
                .saturating_sub(self.header.len())
                .min(bytes.len());
            self.header.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.header.len() < ID3V2_HEADER_LEN {
                return;
            }
            self.id3v2_checked = true;
            if let Some(tag_len) = crate::id3::id3v2_len(&self.header) {
                self.header.clear();
                self.id3v2_bytes_left = tag_len - ID3V2_HEADER_LEN;
            }
        }
        let skipped = self.id3v2_bytes_left.min(bytes.len());
        self.id3v2_bytes_left -= skipped;
        let bytes = &bytes[skipped..];
        let room = HEADER_BUDGET.saturating_sub(self.header.len());
        self.header
            .extend_from_slice(&bytes[..bytes.len().min(room)]);
    }

    fn out_of_budget(&self) -> bool {
        self.header.len() >= HEADER_BUDGET || self.held.len() >= MAX_HELD_FRAMES
    }
}

impl AsyncElement for TypeFind {
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "TypeFind",
            "Generic",
            "Sniffs the media type of a byte stream and re-declares its caps",
            crate::AARON_BOXER,
        )
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Pass-through at negotiation: the type is only known once bytes flow, so the
    /// element starts on whatever the source declared and refines it at runtime.
    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.declared = Some(absolute_caps.clone());
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) if self.sniffed.is_some() => {
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::DataFrame(frame) => {
                    self.accumulate(&frame);
                    self.held.push(frame);
                    let Some(caps) = sniff_caps(&self.header) else {
                        if self.out_of_budget() {
                            g2g_error!(
                                self,
                                "no media type in the first {} bytes ({} frames): the stream is not one we sniff",
                                self.header.len(),
                                self.held.len()
                            );
                            return Err(G2gError::CapsMismatch);
                        }
                        return Ok(());
                    };
                    g2g_info!(self, "sniffed {:?} from {} bytes", caps, self.header.len());
                    self.sniffed = Some(caps.clone());
                    self.header = Vec::new();
                    if self.declared.as_ref() != Some(&caps) {
                        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                        self.declared = Some(caps);
                    }
                    for held in core::mem::take(&mut self.held) {
                        out.push(PipelinePacket::DataFrame(held)).await?;
                    }
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.declared = Some(caps.clone());
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                // A flushing seek restarts the byte stream, so the bytes held for
                // an unfinished sniff are stale; the type already found still holds.
                PipelinePacket::Flush => {
                    self.header = Vec::new();
                    self.id3v2_checked = false;
                    self.id3v2_bytes_left = 0;
                    self.held = Vec::new();
                    out.push(PipelinePacket::Flush).await?;
                }
                // The runner forwards the EOS sentinel itself; a stream that ended
                // mid-sniff never got a type, and its held frames must not vanish.
                PipelinePacket::Eos => {
                    if !self.held.is_empty() {
                        g2g_error!(
                            self,
                            "stream ended after {} bytes with no media type sniffed",
                            self.header.len()
                        );
                        return Err(G2gError::CapsMismatch);
                    }
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }
}

impl LogSource for TypeFind {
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

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn detects_matroska_by_ebml_magic() {
        let mut data = vec![0x1A, 0x45, 0xDF, 0xA3];
        data.extend_from_slice(&[0x01, 0x02, 0x03]);
        assert_eq!(sniff(&data), Some(ByteStreamEncoding::Matroska));
    }

    #[test]
    fn detects_ogg_by_capture_pattern() {
        assert_eq!(sniff(b"OggS\0\x02\0\0"), Some(ByteStreamEncoding::Ogg));
    }

    #[test]
    fn detects_aiff_by_form_magic() {
        let mut aiff = Vec::from(*b"FORM\0\0\0\0AIFF");
        aiff.extend_from_slice(&[0u8; 8]);
        assert_eq!(sniff(&aiff), Some(ByteStreamEncoding::Aiff));
        let mut aifc = Vec::from(*b"FORM\0\0\0\0AIFC");
        aifc.extend_from_slice(&[0u8; 8]);
        assert_eq!(sniff(&aifc), Some(ByteStreamEncoding::Aiff));
        // A FORM that is not audio is not AIFF.
        assert_eq!(sniff(b"FORM\0\0\0\0ILBM"), None);
    }

    #[test]
    fn detects_au_by_snd_magic() {
        let mut au = Vec::from(*b".snd");
        au.extend_from_slice(&[0u8; 20]);
        assert_eq!(sniff(&au), Some(ByteStreamEncoding::Au));
    }

    #[test]
    fn detects_y4m_by_stream_signature() {
        assert_eq!(
            sniff_caps(b"YUV4MPEG2 W64 H48 F25:1 Ip A1:1 C420jpeg\nFRAME\n"),
            Some(Caps::ByteStream {
                encoding: ByteStreamEncoding::Y4m
            })
        );
        // The word alone is not the signature: a y4m header always separates it
        // from the first parameter with a space.
        assert_eq!(sniff(b"YUV4MPEG2\n"), None);
    }

    #[test]
    fn detects_flv_by_signature() {
        assert_eq!(
            sniff(b"FLV\x01\x05\0\0\0\x09"),
            Some(ByteStreamEncoding::Flv)
        );
    }

    #[test]
    fn detects_mpegts_by_sync_stride() {
        // Two 188-byte packets: sync byte at 0 and 188.
        let mut data = vec![0u8; TS_PACKET_LEN * 2 + 1];
        data[0] = 0x47;
        data[TS_PACKET_LEN] = 0x47;
        data[TS_PACKET_LEN * 2] = 0x47;
        assert_eq!(sniff(&data), Some(ByteStreamEncoding::MpegTs));
    }

    #[test]
    fn rejects_stray_sync_byte() {
        // 0x47 at offset 0 but not at the packet stride: not TS.
        let mut data = vec![0u8; TS_PACKET_LEN * 2];
        data[0] = 0x47;
        // offset 188 is 0x00, so the stride check fails.
        assert_eq!(sniff(&data), None);
    }

    #[test]
    fn detects_still_images_by_magic() {
        assert_eq!(
            sniff_still_image(&PNG_MAGIC),
            Some(VideoCodec::Png),
            "the 8-byte PNG signature types as PNG"
        );
        assert_eq!(
            sniff_still_image(b"RIFF\x24\0\0\0WEBPVP8L"),
            Some(VideoCodec::WebP)
        );
        assert_eq!(
            sniff_still_image(b"\xff\xd8\xff\xe0\0\x10JFIF"),
            Some(VideoCodec::Mjpeg)
        );
        // `SOI` with no marker prefix behind it is not enough.
        assert_eq!(sniff_still_image(b"\xff\xd8\x00\x00"), None);
        // A RIFF file that is not WebP, a truncated RIFF header, and a PNG
        // signature with one byte wrong are all misses.
        assert_eq!(sniff_still_image(b"RIFF\0\0\0\0AVI "), None);
        assert_eq!(sniff_still_image(b"RIFF\0\0\0"), None);
        assert_eq!(
            sniff_still_image(&[0x89, 0x50, 0x4E, 0x46, 0, 0, 0, 0]),
            None
        );
        assert_eq!(sniff_still_image(&[]), None);
        assert_eq!(sniff_still_image(b"P6\n2 1\n255\n"), Some(VideoCodec::Pnm));
        assert_eq!(sniff_still_image(b"PNG"), None);
    }

    #[test]
    fn sniff_caps_types_a_still_image_as_one_frame_video() {
        // A PNG must reach the caps layer as CompressedVideo{Png} at a fixable
        // placeholder geometry, or `filesrc ! decodebin` cannot plug pngdec.
        let caps = sniff_caps(&PNG_MAGIC).expect("PNG types");
        assert_eq!(caps, elementary_video_caps(VideoCodec::Png));
        assert!(matches!(
            caps,
            Caps::CompressedVideo {
                codec: VideoCodec::Png,
                width: Dim::Range {
                    min: PLACEHOLDER_MIN_DIMENSION,
                    ..
                },
                ..
            }
        ));
        assert_eq!(
            sniff_caps(b"RIFF\x24\0\0\0WEBPVP8 "),
            Some(elementary_video_caps(VideoCodec::WebP))
        );
        // RIFF/WAVE still wins the shared RIFF header.
        assert_eq!(
            sniff_caps(b"RIFF\x24\0\0\0WAVEfmt "),
            Some(Caps::ByteStream {
                encoding: ByteStreamEncoding::Wav
            })
        );
    }

    #[test]
    fn returns_none_for_unknown() {
        assert_eq!(sniff(&[0xDE, 0xAD, 0xBE, 0xEF]), None);
        assert_eq!(sniff(&[]), None);
        // A RIFF file whose form type is neither WAVE, WebP nor AVI.
        assert_eq!(sniff(b"RIFF\0\0\0\0RMID"), None);
    }

    #[test]
    fn detects_avi_by_its_riff_form_type() {
        assert_eq!(
            sniff(b"RIFF\x24\0\0\0AVI LIST"),
            Some(ByteStreamEncoding::Avi)
        );
        assert_eq!(
            sniff_caps(b"RIFF\x24\0\0\0AVI LIST"),
            Some(Caps::ByteStream {
                encoding: ByteStreamEncoding::Avi
            })
        );
    }

    #[test]
    fn detects_iso_bmff_by_ftyp_box() {
        // `[size=0x18]ftypisom...` : the near-universal MP4 first box.
        let data = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2";
        assert_eq!(sniff(data), Some(ByteStreamEncoding::IsoBmff));
    }

    #[test]
    fn detects_iso_bmff_mdat_first_and_moov() {
        // Progressive `mdat`-first (moov at end) and moov-first both sniff as MP4.
        assert_eq!(
            sniff(b"\x00\x00\x00\x10mdat\0\0\0\0\0\0\0\0"),
            Some(ByteStreamEncoding::IsoBmff)
        );
        assert_eq!(
            sniff(b"\x00\x00\x01\x00moov\0\0\0\0"),
            Some(ByteStreamEncoding::IsoBmff)
        );
    }

    #[test]
    fn detects_a_cmaf_segment_that_opens_with_an_event_message() {
        assert_eq!(
            sniff(b"\x00\x00\x00\x10emsg\0\0\0\0\0\0\0\0\x00\x00\x00\x10moof"),
            Some(ByteStreamEncoding::IsoBmff)
        );
    }

    #[test]
    fn sniff_caps_maps_container_and_text() {
        assert_eq!(
            sniff_caps(b"\x00\x00\x00\x18ftypmp42"),
            Some(Caps::ByteStream {
                encoding: ByteStreamEncoding::IsoBmff
            })
        );
        assert_eq!(
            sniff_caps(b"WEBVTT\n\n00:00.000 --> 00:02.000\nhi"),
            Some(Caps::Text {
                format: TextFormat::WebVtt
            })
        );
    }

    #[test]
    fn detects_subtitle_documents_by_content() {
        assert_eq!(sniff_text(b"WEBVTT\n"), Some(TextFormat::WebVtt));
        assert_eq!(
            sniff_text(b"\xEF\xBB\xBFWEBVTT FILE\n"),
            Some(TextFormat::WebVtt)
        );
        assert_eq!(
            sniff_text(b"1\n00:00:20,000 --> 00:00:24,400\nHello\n"),
            Some(TextFormat::Srt)
        );
        assert_eq!(
            sniff_text(b"[Script Info]\nTitle: x\n"),
            Some(TextFormat::Ssa)
        );
        assert_eq!(
            sniff_text(b"<?xml version=\"1.0\"?>\n<tt xmlns=\"...\">"),
            Some(TextFormat::Ttml)
        );
        // Prose with a comma but no timestamp, and a dot-decimal (WebVTT-style)
        // arrow, must not be misread as SubRip.
        assert_eq!(sniff_text(b"Hello, world. No cues here."), None);
        assert_eq!(sniff_text(b"foo\n00:00.000 --> 00:02.000\nbar"), None);
    }

    #[test]
    fn detects_h264_annexb_by_sps_and_pps_nals() {
        // 4-byte start codes, then an SPS NAL (0x67: nal_ref_idc=3, type=7) and a
        // PPS NAL (0x68: type=8).
        let data = [
            0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e, 0x00, 0x00, 0x00, 0x01, 0x68, 0xce,
        ];
        assert_eq!(sniff_annexb_video(&data), Some(VideoCodec::H264));
        assert!(matches!(
            sniff_caps(&data),
            Some(Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            })
        ));
    }

    #[test]
    fn a_truncated_sps_keeps_the_placeholder_size() {
        let data = [
            0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e, 0x00, 0x00, 0x00, 0x01, 0x68, 0xce,
        ];
        assert_eq!(
            sniff_caps(&data),
            Some(elementary_video_caps(VideoCodec::H264))
        );
    }

    fn sniffed_size(stream: &[u8]) -> Option<(Dim, Dim)> {
        let header = &stream[..stream.len().min(SNIFF_LEN)];
        match sniff_caps(header)? {
            Caps::CompressedVideo { width, height, .. } => Some((width, height)),
            _ => None,
        }
    }

    #[test]
    fn an_annexb_header_with_a_whole_sps_sniffs_its_picture_size() {
        assert_eq!(
            sniffed_size(include_bytes!("../tests/fixtures/h264_64x48_bframes.h264")),
            Some((Dim::Fixed(64), Dim::Fixed(48)))
        );
        assert_eq!(
            sniffed_size(include_bytes!("../tests/fixtures/h265_320x180.hevc")),
            Some((Dim::Fixed(320), Dim::Fixed(180)))
        );
    }

    #[test]
    fn detects_h264_annexb_after_aud_and_3byte_start_code() {
        // AUD (0x09), SPS (0x67) and PPS (0x68), 3-byte codes.
        let data = [
            0x00, 0x00, 0x01, 0x09, 0x10, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x00, 0x01, 0x68,
            0xce,
        ];
        assert_eq!(sniff_annexb_video(&data), Some(VideoCodec::H264));
    }

    #[test]
    fn a_chunk_header_between_nals_is_not_annexb() {
        // an hxvs file: VPS and SPS NALs, each behind a `HXVF` chunk header
        // whose zero bytes no escaped NAL payload holds
        let mut data = b"HXVF\x1c\x00\x00\x00".to_vec();
        data.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01]);
        data.extend_from_slice(b"HXVF\x31\x00\x00\x00\x99\x22");
        data.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01]);
        assert_eq!(sniff_annexb_video(&data), None);
    }

    #[test]
    fn an_sps_alone_is_not_enough_for_h264() {
        let data = [0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e];
        assert_eq!(sniff_annexb_video(&data), None);
    }

    #[test]
    fn a_start_code_run_inside_an_id3_tag_is_not_video() {
        // what id3v2.aac carries: an SPS-looking run in the tag, then ADTS frames
        // whose `00 00 01` runs read as NAL headers with the forbidden bit set
        let mut data = id3v2_tag(16);
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0x67, 0x88]);
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0xC8, 0x07]);
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0x68, 0xce]);
        assert_eq!(sniff_annexb_video(&data), None);
    }

    #[test]
    fn detects_h265_annexb_by_vps_and_sps_nals() {
        // 4-byte start codes, then a VPS NAL (0x40 0x01: type=32, temporal_id_plus1=1)
        // and an SPS NAL (0x42 0x01: type=33).
        let data = [
            0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0x00, 0x00, 0x00, 0x01, 0x42, 0x01,
            0x01,
        ];
        assert_eq!(sniff_annexb_video(&data), Some(VideoCodec::H265));
        assert!(matches!(
            sniff_caps(&data),
            Some(Caps::CompressedVideo {
                codec: VideoCodec::H265,
                ..
            })
        ));
    }

    #[test]
    fn annexb_sniff_rejects_non_video() {
        // No start code at all.
        assert_eq!(sniff_annexb_video(b"just some plain text bytes here"), None);
        // A start code but the NAL header has the forbidden bit set and no param set.
        assert_eq!(sniff_annexb_video(&[0x00, 0x00, 0x01, 0x80, 0x00]), None);
        // HEVC VPS type but temporal_id_plus1 = 0 (invalid): not accepted.
        assert_eq!(sniff_annexb_video(&[0x00, 0x00, 0x01, 0x40, 0x00]), None);
    }

    #[test]
    fn detects_a_raw_av1_obu_stream() {
        let obu_file = include_bytes!("../tests/fixtures/av1_321x181.obu");
        assert_eq!(
            sniff_caps(obu_file),
            Some(elementary_video_caps(VideoCodec::Av1))
        );
        // a temporal delimiter is two bytes, too weak without the sequence header
        let delimiter_len = 2;
        let mut no_sequence_header = obu_file[..delimiter_len].to_vec();
        no_sequence_header.extend_from_slice(&[0x32, 0x03, 0xAA, 0xBB, 0xCC]);
        assert_eq!(sniff_caps(&no_sequence_header), None);
    }

    #[test]
    fn detects_a_raw_av2_obu_stream() {
        let obu_file = crate::testutil::AV2_STREAM;
        assert_eq!(
            sniff_caps(obu_file),
            Some(elementary_video_caps(VideoCodec::Av2))
        );
        let delimiter_len = 2;
        assert_eq!(sniff_caps(&obu_file[..delimiter_len + 3]), None);
    }

    #[test]
    fn detects_an_annexb_av1_stream() {
        let annexb_file = include_bytes!("../tests/fixtures/av1_321x181_annexb.obu");
        assert_eq!(
            sniff_caps(annexb_file),
            Some(elementary_video_caps(VideoCodec::Av1))
        );
    }

    /// An ID3v2.3 tag of `body_len` zero bytes, the head an `.mp3` opens with.
    fn id3v2_tag(body_len: usize) -> Vec<u8> {
        let mut tag = Vec::from(*b"ID3\x03\x00\x00");
        for shift in [21, 14, 7, 0] {
            tag.push(((body_len as u32 >> shift) & 0x7F) as u8);
        }
        tag.resize(tag.len() + body_len, 0);
        tag
    }

    fn mp3_stream(frames: usize) -> Vec<u8> {
        let mut stream = Vec::new();
        for fill in 0..frames {
            stream.extend(crate::audioframe::test_frames::mp3_frame(false, fill as u8));
        }
        stream
    }

    #[test]
    fn detects_a_bare_mpeg_audio_stream() {
        let mp3 = elementary_audio_caps(AudioFormat::Mp3);
        assert_eq!(sniff_caps(&mp3_stream(2)), Some(mp3.clone()));
        // One frame with nothing behind it to confirm the sync is not typed: an
        // `0xFFE` byte pair alone is too weak.
        assert_eq!(sniff_caps(&mp3_stream(1)), None);
        // A sync pattern followed by data that is not a frame header: not typed.
        let mut lying = mp3_stream(2);
        lying[crate::audioframe::test_frames::MP3_128K_44100_LEN] = 0x00;
        assert_eq!(sniff_caps(&lying), None);
    }

    #[test]
    fn detects_mpeg_audio_behind_an_id3v2_tag() {
        let mp3 = elementary_audio_caps(AudioFormat::Mp3);
        let mut tagged = id3v2_tag(64);
        tagged.extend(mp3_stream(1));
        assert_eq!(sniff_caps(&tagged), Some(mp3));
        // A tag the window does not reach past types nothing: FLAC carries ID3v2 too.
        let long_tag = id3v2_tag(SNIFF_LEN * 2);
        assert_eq!(sniff_caps(&long_tag[..SNIFF_LEN]), None);
        // A tag in front of FLAC does not become MP3.
        let mut tagged_flac = id3v2_tag(16);
        tagged_flac.extend_from_slice(b"fLaC\0\0\0\x22");
        assert_eq!(
            sniff_caps(&tagged_flac),
            Some(elementary_audio_caps(AudioFormat::Flac))
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_file_sniff_window_starts_behind_a_long_id3v2_tag() {
        let tagged_flac = [id3v2_tag(SNIFF_LEN * 2), b"fLaC\0\0\0\x22".to_vec()].concat();
        let path = std::env::temp_dir().join(alloc::format!(
            "g2g-typefind-id3-{}.flac",
            std::process::id()
        ));
        std::fs::write(&path, &tagged_flac).expect("write temp");
        let window = read_sniff_window(&mut std::fs::File::open(&path).expect("open temp"));
        std::fs::remove_file(&path).ok();
        assert_eq!(
            sniff_caps(&window.expect("read window")),
            Some(elementary_audio_caps(AudioFormat::Flac))
        );
    }

    /// Bytes an ADTS access unit carries behind its header in these tests.
    const ADTS_PAYLOAD_LEN: usize = 32;
    /// Sampling-frequency index 4 is 44100 Hz, channel configuration 2 is stereo.
    const ADTS_RATE_INDEX_44100: u8 = 4;
    const ADTS_CHANNELS_STEREO: u8 = 2;

    fn adts_stream(frames: usize) -> Vec<u8> {
        let mut stream = Vec::new();
        for fill in 0..frames {
            stream.extend(crate::aacparse::test_frames::adts_frame(
                ADTS_CHANNELS_STEREO,
                ADTS_RATE_INDEX_44100,
                ADTS_PAYLOAD_LEN,
                fill as u8,
            ));
        }
        stream
    }

    fn ac3_stream(frames: usize) -> Vec<u8> {
        let mut stream = Vec::new();
        for fill in 0..frames {
            stream.extend(crate::audioframe::test_frames::ac3_frame(fill as u8));
        }
        stream
    }

    #[test]
    fn detects_adts_aac_behind_an_id3v2_tag() {
        let mut data = id3v2_tag(32);
        data.extend_from_slice(&adts_stream(3));
        assert_eq!(
            sniff_caps(&data),
            Some(elementary_audio_caps(AudioFormat::Aac))
        );
    }

    #[test]
    fn detects_a_raw_mpeg4_visual_stream() {
        // VOS (profile byte), then the Visual Object start code
        let data = [0x00, 0x00, 0x01, 0xB0, 0x01, 0x00, 0x00, 0x01, 0xB5, 0x89];
        assert_eq!(
            sniff_caps(&data),
            Some(elementary_video_caps(VideoCodec::Mpeg4Part2))
        );
        // a Video Object then its Video Object Layer
        let data = [0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x20, 0x00];
        assert!(sniff_mpeg4_visual(&data));
    }

    #[test]
    fn an_avs_sequence_header_is_not_mpeg4_visual() {
        // AVS shares the 0xB0 sequence start code, followed by a picture header
        let data = [0x00, 0x00, 0x01, 0xB0, 0x20, 0x00, 0x00, 0x01, 0xB3, 0x00];
        assert!(!sniff_mpeg4_visual(&data));
    }

    #[test]
    fn iso_bmff_needs_a_box_size_that_covers_its_header() {
        assert!(looks_like_iso_bmff(
            b"\x00\x00\x00\x10ftypisom\x00\x00\x02\x00"
        ));
        assert!(!looks_like_iso_bmff(
            b"\x00\x00\x00\x04ftypisom\x00\x00\x02\x00"
        ));
        // the next box's type, which the header reaches, is not text
        assert!(!looks_like_iso_bmff(
            b"\x00\x00\x00\x08free\x00\x00\x00\x08\x00\x01\x02\x03"
        ));
    }

    #[test]
    fn detects_a_bare_adts_aac_stream() {
        let aac = elementary_audio_caps(AudioFormat::Aac);
        assert_eq!(sniff_caps(&adts_stream(2)), Some(aac));
        // One access unit with nothing behind it to confirm the sync is not
        // typed, nor is a stream whose second header is corrupt.
        assert_eq!(sniff_caps(&adts_stream(1)), None);
        let frame_len = adts_stream(1).len();
        let mut lying = adts_stream(2);
        lying[frame_len + 1] = 0x00;
        assert_eq!(sniff_caps(&lying), None);
    }

    #[test]
    fn adts_is_not_typed_as_mpeg_audio() {
        // An ADTS header passes MPEG audio's 11-bit sync but carries layer bits
        // 00, which no MPEG audio frame ever does.
        let stream = adts_stream(2);
        assert_eq!(sniff_mpeg_audio(&stream), None);
        assert_eq!(mpa_header(&stream), None);
    }

    #[test]
    fn detects_a_bare_ac3_stream() {
        let ac3 = elementary_audio_caps(AudioFormat::Ac3);
        assert_eq!(sniff_caps(&ac3_stream(2)), Some(ac3));
        assert_eq!(sniff_caps(&ac3_stream(1)), None);
        // A syncword whose second frame is not one: not typed.
        let mut lying = ac3_stream(2);
        lying[crate::audioframe::test_frames::AC3_192K_48000_LEN] = 0x00;
        assert_eq!(sniff_caps(&lying), None);
    }

    #[test]
    fn container_magic_wins_over_a_frame_sync() {
        // An MPEG-TS stream whose packet payload opens on a frame sync stays TS.
        let mut ts = vec![0u8; TS_PACKET_LEN * 2 + 1];
        ts[0] = SYNC_BYTE;
        ts[TS_PACKET_LEN] = SYNC_BYTE;
        ts[TS_PACKET_LEN * 2] = SYNC_BYTE;
        ts[4..4 + 2].copy_from_slice(&[0xFF, 0xFB]);
        assert_eq!(
            sniff_caps(&ts),
            Some(Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegTs
            })
        );
    }

    #[test]
    fn ebml_takes_precedence_over_a_leading_0x47() {
        // EBML magic never starts with 0x47, so no ambiguity; sanity check that
        // a Matroska stream is not misread as TS.
        let data: Vec<u8> = EBML_MAGIC
            .iter()
            .chain([0x47u8; 200].iter())
            .copied()
            .collect();
        assert_eq!(sniff(&data), Some(ByteStreamEncoding::Matroska));
    }

    // a 352x288 25 fps sequence header, a GOP header, then a picture header and its first slice
    fn mpeg_video_stream() -> Vec<u8> {
        [
            &[
                0x00, 0x00, 0x01, 0xB3, 0x16, 0x01, 0x20, 0x13, 0xFF, 0xFF, 0xE0, 0x18,
            ][..],
            &[0x00, 0x00, 0x01, 0xB8, 0x00, 0x08, 0x00, 0x00],
            &[0x00, 0x00, 0x01, 0x00, 0x00, 0x0F, 0xFF, 0xF8],
            &[0x00, 0x00, 0x01, 0x01, 0x12, 0x34],
        ]
        .concat()
    }

    #[test]
    fn detects_an_mpeg_video_elementary_stream() {
        let mpeg2 = Some(elementary_video_caps(VideoCodec::Mpeg2));
        let stream = mpeg_video_stream();
        assert_eq!(sniff_caps(&stream), mpeg2);
        let stuffed = [vec![0; 8], stream.clone()].concat();
        assert_eq!(sniff_caps(&stuffed), mpeg2);
        let sequence_header_only = &stream[..12];
        assert_eq!(sniff_caps(sequence_header_only), None);
    }

    // an MPEG-2 pack header with no stuffing
    const PS_PACK: [u8; 14] = [
        0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8,
    ];

    #[test]
    fn finds_a_stream_cut_ahead_of_its_first_frame() {
        let cut_frame = [0x81, 0x49, 0x8D, 0xDF, 0x45];
        let aac = [&cut_frame[..], &adts_stream(2)].concat();
        assert_eq!(
            sniff_caps(&aac),
            Some(elementary_audio_caps(AudioFormat::Aac))
        );
        let ac3 = [&cut_frame[..], &ac3_stream(2)].concat();
        assert_eq!(
            sniff_caps(&ac3),
            Some(elementary_audio_caps(AudioFormat::Ac3))
        );
        let ps = [&cut_frame[..], &PS_PACK, &PS_PACK].concat();
        assert_eq!(
            sniff_caps(&ps),
            Some(Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegPs
            })
        );
    }

    #[test]
    fn skips_frames_that_stop_chaining_before_the_window_ends() {
        let cut_frame = [0x81, 0x49, 0x8D, 0xDF, 0x45];
        let unrelated = vec![0x55; adts_stream(1).len()];
        let aac = [&cut_frame[..], &adts_stream(2), &unrelated].concat();
        assert_eq!(sniff_caps(&aac), None);
        let long = [
            &cut_frame[..],
            &adts_stream(RESUMED_STREAM_FRAMES),
            &unrelated,
        ]
        .concat();
        assert_eq!(
            sniff_caps(&long),
            Some(elementary_audio_caps(AudioFormat::Aac))
        );
    }

    #[test]
    fn finds_mpeg_audio_behind_padding_after_an_id3v2_tag() {
        let padded = [id3v2_tag(16), vec![0; 64], mp3_stream(2)].concat();
        assert_eq!(
            sniff_caps(&padded),
            Some(elementary_audio_caps(AudioFormat::Mp3))
        );
    }

    #[test]
    fn leading_bytes_need_a_confirmed_stream() {
        let lone_frame = [vec![0; 64], mp3_stream(1)].concat();
        assert_eq!(sniff_caps(&lone_frame), None);
        let lone_pack = [&[0x12; 8][..], &PS_PACK].concat();
        assert_eq!(sniff_caps(&lone_pack), None);
    }
}
