// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! MPEG program stream demuxer element: `Caps::ByteStream{MpegPs}` in,
//! one selected elementary stream out. The `.mpg` / `.vob` sibling of
//! [`crate::tsdemux::TsDemux`], covering VCD-era MPEG-1 program streams and DVD
//! MPEG-2 ones alike.
//!
//! A program stream is a run of packs, each a `00 00 01 BA` header followed by
//! the PES packets belonging to it. There is no PAT/PMT: a stream is identified
//! by its PES `stream_id` (0xE0..=0xEF video, 0xC0..=0xDF audio), with its codec
//! in the program stream map where the file has one, and, for the
//! `private_stream_1` (0xBD) DVD carries AC-3, LPCM and subpictures on, by the
//! substream id byte that opens its payload. Streams are therefore discovered by
//! observing packets rather than read from a table, so a probe has to see some
//! data before it knows what a file holds.
//!
//! ```text
//! filesrc location=x.vob ! mpegpsdemux ! ffmpegdec ! <sink>
//! mpegpsdemux stream=subpicture ! vobsubdec ! compositor.
//! ```
//!
//! Video geometry comes from the MPEG sequence header (`00 00 01 B3`), which the
//! demuxer parses to refine the video pad's caps via `CapsChanged` before the
//! first access unit, so the chain needs no `mpegvideoparse` ahead of the
//! decoder (the demuxer already cuts the video at picture boundaries). Scope:
//! MPEG-1/2 and H.264 video, MPEG audio, ADTS AAC, AC-3, DTS, DVD LPCM and DVD
//! subpictures. CPU, `no_std` baseline.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::Target;
use g2g_core::runtime::{ElementSeekRoute, SeekController, StreamSelectController};
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{
    g2g_error, AsyncElement, AudioFormat, BusHandle, ByteStreamEncoding, Caps, CapsConstraint,
    CapsSet, ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError, LatencyReport,
    MultiOutputElement, MultiOutputSink, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, Rate, Seek, Segment, Stream, StreamType,
    SubPictureFormat, VideoCodec,
};

use crate::access_unit::AccessUnitFramer;
use crate::audioframe::SyncFrameHeader;
use crate::avidemux::{audio_caps, pcm_alternatives};
use crate::dcaparse::DcaHeader;
use crate::demuxseek::{Admitted, DemuxSeek, SeekUnit, SharedSegment, TailRead};
use crate::demuxstreams::{confirm_selection, map_ports, post_collection, take_selection};
use crate::h264parse::H264Codec;
use crate::mpeg2video::Mpeg2TimestampSynth;
pub use crate::mpeg2video::{parse_sequence_header, SequenceHeader};
use crate::mpegts::{
    decode_timestamp, extend_timestamp, parse_pes_header, ticks_90khz_to_ns, TimestampExtender,
    STREAM_TYPE_AAC, STREAM_TYPE_AAC_LATM, STREAM_TYPE_H264, STREAM_TYPE_H265,
    STREAM_TYPE_MPEG1_AUDIO, STREAM_TYPE_MPEG1_VIDEO, STREAM_TYPE_MPEG2_AUDIO,
    STREAM_TYPE_MPEG2_VIDEO, STREAM_TYPE_MPEG4P2,
};
use crate::nalparse::NalCodec;
use crate::openingunits::{OpeningUnits, UnitPlace};
use crate::outputselector::push_to_every_port;
use crate::typefind::elementary_audio_caps;
use crate::video_pts_synth::{
    backfill_leading_pts_90khz, backfill_leading_pts_of_codec_90khz, LeadingUnits, VideoPtsSynth,
};
use crate::vobsub::MAX_SPU_BYTES;

/// Pack header start code id: `00 00 01 BA` opens every pack.
pub(crate) const PS_PACK: u8 = 0xBA;
/// Program end code.
pub(crate) const PS_END: u8 = 0xB9;
/// `private_stream_1`: AC-3, DTS, LPCM and DVD subpictures, told apart by the
/// substream id byte that opens the PES payload.
pub(crate) const PS_PRIVATE_1: u8 = 0xBD;
pub(crate) const PS_STREAM_MAP: u8 = 0xBC;
const PS_CLOCK_HZ: u32 = g2g_core::mediaclock::MediaClock::VIDEO_RATE_HZ;

/// Largest number of distinct elementary streams recorded from one file. A
/// program stream declares nothing up front, so the set grows as packets are
/// seen; the bound keeps a crafted file cycling stream / substream ids from
/// growing the list without limit. Far above the 16 video + 32 audio + 32
/// subpicture streams the formats allow in practice.
const MAX_STREAMS: usize = 64;

/// Cap on one reassembled access unit. A unit is delimited by the next
/// timestamped packet of the same stream, so a stream that stamps nothing after
/// its first packet would otherwise grow the buffer without bound. 4 MiB is far
/// above any DVD-rate intra picture while bounding what an untrusted file costs.
const MAX_UNIT_BYTES: usize = 4 * 1024 * 1024;

/// One elementary stream observed in a program stream. There is no table to read
/// it from, so this is what the parser has actually seen a packet of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsElementaryStream {
    /// The PES `stream_id`.
    pub stream_id: u8,
    /// The `private_stream_1` substream id, for a 0xBD stream only.
    pub substream_id: Option<u8>,
}

impl PsElementaryStream {
    /// Which selection forwards this stream, or `None` for one g2g does not
    /// carry (a private stream with no known substream).
    pub fn kind(&self) -> Option<PsStream> {
        match (self.stream_id, self.substream_id) {
            (0xE0..=0xEF, _) => Some(PsStream::Mpeg2),
            (0xC0..=0xDF, _) => Some(PsStream::Mp2),
            (PS_PRIVATE_1, Some(0x80..=0x87)) => Some(PsStream::Ac3),
            (PS_PRIVATE_1, Some(sub)) if DTS_SUBSTREAMS.contains(&sub) => Some(PsStream::Dts),
            (PS_PRIVATE_1, Some(sub)) if LPCM_SUBSTREAMS.contains(&sub) => Some(PsStream::Lpcm),
            (PS_PRIVATE_1, Some(0x20..=0x3F)) => Some(PsStream::SubPicture),
            _ => None,
        }
    }

    // what tells two streams of one kind apart, the `stream-id` property value
    pub fn selection_id(&self) -> u8 {
        self.substream_id.unwrap_or(self.stream_id)
    }
}

/// One reassembled access unit: a PES payload, or a whole subpicture unit for a
/// subtitle substream (those span several PES packets).
#[derive(Debug, Clone, PartialEq)]
pub struct PsUnit {
    pub stream_id: u8,
    pub substream_id: Option<u8>,
    /// Presentation timestamp in 90 kHz units, if the PES carried one.
    pub pts_90khz: Option<u64>,
    /// Decode timestamp in 90 kHz units, if the PES carried a separate one.
    pub dts_90khz: Option<u64>,
    /// The video geometry in effect for this access unit: the sequence header it
    /// opens with, or the last one seen before it. `None` for a non-video unit,
    /// and for video before any sequence header has parsed. Per unit rather than
    /// per file because a program stream can splice clips of different geometry.
    pub sequence: Option<SequenceHeader>,
    /// The PCM layout of a DVD LPCM unit, whose bytes are already little-endian.
    pub lpcm: Option<DvdLpcmFormat>,
    pub data: Vec<u8>,
}

/// Sample layout declared by a DVD LPCM substream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DvdLpcmFormat {
    bits: u8,
    channels: u8,
    sample_rate: u32,
}

impl DvdLpcmFormat {
    fn parse(flags: u8) -> Option<Self> {
        let depth = flags >> 6;
        (depth < 3).then(|| Self {
            bits: 16 + depth * 4,
            channels: 1 + (flags & 7),
            sample_rate: [48_000, 96_000, 44_100, 32_000][usize::from((flags >> 4) & 3)],
        })
    }

    /// Caps of the interleaved PCM samples, with 20-bit samples padded to 24 bits.
    pub fn caps(self) -> Caps {
        audio_caps(
            if self.bits == 16 {
                AudioFormat::PcmS16Le
            } else {
                AudioFormat::PcmS24Le
            },
            self.channels,
            self.sample_rate,
        )
    }

    // 16-bit samples are packed by channel frame. Higher depths pack four
    // samples at a time, so collect enough groups for a whole channel frame.
    fn block_bytes(self) -> usize {
        let channels = usize::from(self.channels);
        let bits = usize::from(self.bits);
        if bits == 16 {
            return channels * 2;
        }
        let group_samples = 4;
        let samples = channels * group_samples
            / g2g_core::caps::greatest_common_divisor(channels as u64, group_samples as u64)
                as usize;
        samples * bits / 8
    }

    fn unpack(self, data: &[u8]) -> Vec<u8> {
        if self.bits == 16 {
            let mut pcm = data.to_vec();
            crate::pcmendian::swap_endian(&mut pcm, 2);
            return pcm;
        }
        // Mono divides the four-sample block into two independently packed pairs.
        let group_samples = if self.channels == 1 { 2 } else { 4 };
        let group_bytes = group_samples * usize::from(self.bits) / 8;
        let mut pcm = Vec::with_capacity(data.len() / group_bytes * group_samples * 3);
        for group in data.chunks_exact(group_bytes) {
            let (high, low) = group.split_at(group_samples * 2);
            for (index, [msb, mid]) in high.as_chunks::<2>().0.iter().copied().enumerate() {
                let lsb = if self.bits == 24 {
                    low[index]
                } else if index % 2 == 0 {
                    low[index / 2] & 0xf0
                } else {
                    low[index / 2] << 4
                };
                pcm.extend_from_slice(&[lsb, mid, msb]);
            }
        }
        pcm
    }

    fn frames(self, pcm_bytes: usize) -> u64 {
        let sample_bytes = if self.bits == 16 { 2 } else { 3 };
        (pcm_bytes / (usize::from(self.channels) * sample_bytes)) as u64
    }

    fn coded_frames(self, bytes: usize) -> u64 {
        bytes as u64 * 8 / (u64::from(self.bits) * u64::from(self.channels))
    }

    fn offset_90khz(self, frames: u64) -> u64 {
        ns_to_ticks(ticks_to_ns(frames, self.sample_rate), PS_CLOCK_HZ)
    }
}

#[derive(Debug)]
struct LpcmAligner {
    initial_format: DvdLpcmFormat,
    format: DvdLpcmFormat,
    // At most one incomplete packing block is left between PES packets.
    tail: Vec<u8>,
    synced: bool,
    stamp: Option<u64>,
    frames_since_stamp: u64,
}

impl LpcmAligner {
    fn new(format: DvdLpcmFormat) -> Self {
        Self {
            initial_format: format,
            format,
            tail: Vec::new(),
            synced: false,
            stamp: None,
            frames_since_stamp: 0,
        }
    }

    fn set_format(&mut self, format: DvdLpcmFormat) {
        if self.format != format {
            let initial_format = self.initial_format;
            *self = Self::new(format);
            self.initial_format = initial_format;
        }
    }

    fn push(
        &mut self,
        substream: u8,
        pts: Option<u64>,
        first_access: Option<usize>,
        data: &[u8],
        out: &mut Vec<PsUnit>,
    ) {
        if let Some(at) = first_access {
            if at > data.len() {
                return;
            }
            let block = self.format.block_bytes();
            // Some muxers stamp the PES header at offset zero even when the
            // packing block is split there. Apply its stamp at the next block.
            let adjustment = if self.synced {
                (block - (self.tail.len() + at) % block) % block
            } else {
                0
            };
            let Some((prefix, suffix)) = data.split_at_checked(at + adjustment) else {
                self.emit(substream, data, out);
                return;
            };
            if self.synced {
                self.emit(substream, prefix, out);
            } else {
                // A file or seek may start mid-access-unit. The pointer gives
                // the phase of any whole packing blocks before the boundary.
                let prefix = &prefix[prefix.len() % block..];
                let back = self
                    .format
                    .offset_90khz(self.format.coded_frames(prefix.len()));
                self.stamp = pts.map(|pts| pts.saturating_sub(back));
                self.emit(substream, prefix, out);
            }
            self.synced = true;
            if let Some(pts) = pts {
                let ahead = self
                    .format
                    .offset_90khz(self.format.coded_frames(adjustment));
                self.stamp = Some(pts.saturating_add(ahead));
                self.frames_since_stamp = 0;
            }
            self.emit(substream, suffix, out);
        } else if self.synced {
            self.emit(substream, data, out);
        }
    }

    fn emit(&mut self, substream: u8, bytes: &[u8], out: &mut Vec<PsUnit>) {
        self.tail.extend_from_slice(bytes);
        let block = self.format.block_bytes();
        let complete = self.tail.len() / block * block;
        if complete == 0 {
            return;
        }
        let data = self.format.unpack(&self.tail[..complete]);
        self.tail.drain(..complete);
        let pts = self
            .stamp
            .map(|stamp| stamp.saturating_add(self.format.offset_90khz(self.frames_since_stamp)));
        self.frames_since_stamp = self
            .frames_since_stamp
            .saturating_add(self.format.frames(data.len()));
        out.push(PsUnit {
            stream_id: PS_PRIVATE_1,
            substream_id: Some(substream),
            pts_90khz: pts,
            dts_90khz: None,
            sequence: None,
            lpcm: Some(self.format),
            data,
        });
    }
}

fn backfill_leading_h264(leading: &mut [PsUnit], first_stamped: &PsUnit) {
    let Some(first_stamp_90khz) = first_stamped.pts_90khz else {
        return;
    };
    let leading_data: Vec<&[u8]> = leading.iter().map(|unit| unit.data.as_slice()).collect();
    let backfilled = backfill_leading_pts_of_codec_90khz(
        VideoCodec::H264,
        &leading_data,
        &first_stamped.data,
        first_stamp_90khz,
    );
    for (unit, pts) in leading.iter_mut().zip(backfilled) {
        unit.pts_90khz = pts;
    }
}

// the leading units take their pts from a fresh synthesis that also places the first stamped one
fn backfill_leading_mpeg2(leading: &mut [PsUnit], first_stamped: &PsUnit) {
    let (Some(first_stamp_90khz), Some(period_90)) = (
        first_stamped.pts_90khz,
        first_stamped.sequence.and_then(|sequence| {
            crate::video_pts_synth::frame_period_90khz(sequence.framerate_q16)
        }),
    ) else {
        return;
    };
    let mut synth = Mpeg2TimestampSynth::default();
    let leading_data: Vec<&[u8]> = leading.iter().map(|unit| unit.data.as_slice()).collect();
    let backfilled = backfill_leading_pts_90khz(
        &leading_data,
        &first_stamped.data,
        first_stamp_90khz,
        |au, pts| synth.stamp(au, pts, &mut None, period_90),
    );
    for (unit, pts) in leading.iter_mut().zip(backfilled) {
        unit.pts_90khz = pts;
    }
}

/// A subpicture unit under reassembly: its first two bytes declare the total
/// size, and the packets after the first carry no timestamp of their own.
#[derive(Debug)]
struct PendingSpu {
    substream_id: u8,
    pts_90khz: Option<u64>,
    data: Vec<u8>,
}

/// Split a PES packet into its timestamps and elementary-stream bytes, for
/// either PES flavour. MPEG-2 packets (the `10` marker bits at byte 6) go
/// through the shared [`parse_pes_header`]; an MPEG-1 program stream instead
/// writes 0xFF stuffing, an optional STD buffer bound, and the timestamps under
/// their own `0010` / `0011` prefixes, which no MPEG-2 header can collide with
/// (its byte 6 is always 0x80..=0xBF).
fn ps_pes_payload(packet: &[u8]) -> (Option<u64>, Option<u64>, &[u8]) {
    let (pts, dts, payload) = match packet.get(6) {
        Some(b) if b & 0xC0 == 0x80 => parse_pes_header(packet),
        Some(_) => mpeg1_pes_payload(packet),
        None => (None, None, &[][..]),
    };
    // gst's mpegpsdemux drops a DTS above the PTS, which no valid stream codes
    let dts = dts.filter(|&dts| pts.is_none_or(|pts| dts <= extend_timestamp(pts, dts)));
    (pts, dts, payload)
}

/// The MPEG-1 (ISO 11172-1) packet header: up to 16 stuffing bytes, an optional
/// 2-byte STD buffer bound, then a PTS (`0010`), a PTS + DTS (`0011`), or the
/// lone 0x0F that says neither is present. Every field is bounds-checked, so a
/// truncated or malformed header yields the payload with no timestamps rather
/// than panicking.
fn mpeg1_pes_payload(packet: &[u8]) -> (Option<u64>, Option<u64>, &[u8]) {
    let best_effort = || (None, None, packet.get(6..).unwrap_or(&[]));
    let mut at = 6usize;
    // ISO 11172-1 allows at most 16 stuffing bytes; more means this is not a
    // packet header at all.
    for _ in 0..16 {
        if packet.get(at) != Some(&0xFF) {
            break;
        }
        at += 1;
    }
    let Some(&b) = packet.get(at) else {
        return best_effort();
    };
    if b & 0xC0 == 0x40 {
        at += 2;
    }
    let Some(&b) = packet.get(at) else {
        return best_effort();
    };
    let (pts, dts, next) = match b & 0xF0 {
        0x20 => {
            let Some(f) = packet.get(at..at + 5) else {
                return best_effort();
            };
            (Some(decode_timestamp(f)), None, at + 5)
        }
        0x30 => {
            let (Some(p), Some(d)) = (packet.get(at..at + 5), packet.get(at + 5..at + 10)) else {
                return best_effort();
            };
            (
                Some(decode_timestamp(p)),
                Some(decode_timestamp(d)),
                at + 10,
            )
        }
        _ if b == 0x0F => (None, None, at + 1),
        // Not a header this parser understands: forward the bytes untouched.
        _ => return best_effort(),
    };
    (pts, dts, packet.get(next..).unwrap_or(&[]))
}

/// Cap on one audio stream's carry. An AC-3 syncframe is at most 3840 bytes and
/// an MPEG audio frame about 2 KiB, so a carry this large means the stream has
/// stopped parsing as frames at all: it is dropped and re-synced rather than
/// grown.
const MAX_AUDIO_CARRY: usize = 64 * 1024;

/// Which self-syncing audio bitstream an aligner is framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioKind {
    Ac3,
    Dts,
    Mpa,
    Adts,
}

impl AudioKind {
    /// Length of the frame at the front of `buf`, or `None` when `buf` does not
    /// open on a usable frame header.
    fn frame_len(self, buf: &[u8]) -> Option<usize> {
        match self {
            Self::Ac3 => crate::audioframe::ac3_frame_len(buf),
            Self::Dts => DcaHeader::parse(buf).map(|header| header.coded_bytes()),
            Self::Mpa => crate::audioframe::mpa_frame_len(buf),
            Self::Adts => crate::aacparse::adts_frame_len(buf),
        }
    }

    /// Bytes of header the length calculation needs, so "not a frame" can be
    /// told from "not enough bytes yet".
    fn header_len(self) -> usize {
        match self {
            Self::Ac3 => crate::audioframe::AC3_HEADER_LEN,
            Self::Dts => DcaHeader::HEADER_LEN,
            Self::Mpa => crate::audioframe::MPA_HEADER_LEN,
            Self::Adts => crate::aacparse::ADTS_HEADER_LEN,
        }
    }

    /// Offset of the next parseable frame header in `buf`, skipping `from`
    /// bytes. Used to acquire sync and to re-acquire it after a break.
    fn find_sync(self, buf: &[u8], from: usize) -> Option<usize> {
        (from..buf.len()).find(|&at| self.frame_len(&buf[at..]).is_some())
    }
}

/// Audio frame realignment for one elementary stream.
///
/// A program stream cuts its PES packets on 2 KiB sector boundaries with no
/// regard for audio frame boundaries, so a payload routinely begins and ends
/// mid-frame. Downstream decoding assumes the container delivers frame-aligned
/// access units (MPEG-TS aligns syncframes to PES packets, so that holds there),
/// and feeding it sector fragments drops all but the occasional frame that
/// happens to start a packet. This restores the alignment: carry the partial
/// tail across packets and emit only whole frames.
#[derive(Debug)]
struct AudioAligner {
    stream_id: u8,
    substream_id: Option<u8>,
    kind: AudioKind,
    /// Bytes of a frame that has not fully arrived, in front of the next ones.
    carry: Vec<u8>,
    /// Whether the front of `carry` is known to be a frame boundary.
    synced: bool,
    /// Timestamps for the unit being assembled: those of the packet whose first
    /// access unit opened it.
    pts_90khz: Option<u64>,
    dts_90khz: Option<u64>,
    /// Timestamps held for the unit after this one, when a packet arrived while
    /// a frame was still straddling the boundary.
    next_ts: Option<(Option<u64>, Option<u64>)>,
}

impl AudioAligner {
    fn new(stream_id: u8, substream_id: Option<u8>, kind: AudioKind) -> Self {
        Self {
            stream_id,
            substream_id,
            kind,
            carry: Vec::new(),
            synced: false,
            pts_90khz: None,
            dts_90khz: None,
            next_ts: None,
        }
    }

    /// Append one PES payload. `first_au` is the offset the container says the
    /// first frame starting in this packet lies at (the DVD substream header's
    /// pointer); it is verified against the frame header there before being
    /// trusted, and a scan takes over when it does not hold or is absent.
    fn push(
        &mut self,
        pts: Option<u64>,
        dts: Option<u64>,
        mut data: &[u8],
        first_au: Option<usize>,
        out: &mut Vec<PsUnit>,
    ) {
        if !self.synced {
            let at = first_au
                .filter(|&at| data.len() > at && self.kind.frame_len(&data[at..]).is_some())
                .or_else(|| self.kind.find_sync(data, 0));
            let Some(at) = at else {
                return; // no frame starts here: wait for one that does
            };
            self.carry.clear();
            self.synced = true;
            self.pts_90khz = pts;
            self.dts_90khz = dts;
            data = &data[at..];
        } else if pts.is_some() {
            if self.carry.is_empty() {
                // This packet opens the next unit outright.
                self.pts_90khz = pts;
                self.dts_90khz = dts;
            } else if self.next_ts.is_none() {
                // A frame is still straddling: this stamp applies once it drains.
                self.next_ts = Some((pts, dts));
            }
        }
        if self.carry.len().saturating_add(data.len()) > MAX_AUDIO_CARRY {
            self.carry.clear();
            self.synced = false;
            return;
        }
        self.carry.extend_from_slice(data);
        self.drain_frames(out);
    }

    /// Emit every whole frame at the front of the carry, re-acquiring sync if the
    /// front stops parsing as a frame header.
    fn drain_frames(&mut self, out: &mut Vec<PsUnit>) {
        loop {
            let mut end = 0;
            while let Some(len) = self.kind.frame_len(&self.carry[end..]) {
                if end + len > self.carry.len() {
                    break;
                }
                end += len;
                // the held stamp names the frame after the one that straddled into its packet
                if self.next_ts.is_some() {
                    break;
                }
            }
            if end > 0 {
                let unit: Vec<u8> = self.carry.drain(..end).collect();
                out.push(PsUnit {
                    stream_id: self.stream_id,
                    substream_id: self.substream_id,
                    pts_90khz: self.pts_90khz,
                    dts_90khz: self.dts_90khz,
                    sequence: None,
                    lpcm: None,
                    data: unit,
                });
                // a unit with no stamp of its own is left unstamped, the stamp just spent is behind it
                (self.pts_90khz, self.dts_90khz) = self.next_ts.take().unwrap_or((None, None));
                continue;
            }
            // The front is not a whole frame. Either the rest has yet to arrive,
            // or the stream broke mid-frame and sync has to be re-acquired.
            let header = self.kind.header_len();
            if self.carry.len() < header || self.kind.frame_len(&self.carry).is_some() {
                return; // waiting for more bytes of a frame we can already size
            }
            match self.kind.find_sync(&self.carry, 1) {
                Some(at) => {
                    self.carry.drain(..at);
                }
                None => {
                    // Nothing parseable left: keep only what could still open a
                    // header once more bytes land.
                    let keep = self.carry.len().saturating_sub(header - 1);
                    self.carry.drain(..keep);
                    self.synced = false;
                    return;
                }
            }
        }
    }
}

/// Cap on the timestamp marks kept for one video stream. Each mark costs at
/// least one buffered byte, so the count is already bounded, but a stream of
/// tiny timestamped fragments would still make the list large; far more than
/// the handful of PES packets a picture really spans.
const MAX_MARKS: usize = 256;

/// Video access-unit framing. A program stream splits its PES packets on sector
/// boundaries with no regard for picture boundaries, so one packet can hold the
/// tail of a picture and the head of the next: unlike MPEG-TS, a PES payload is
/// not an access unit. The demuxer therefore reframes the video on its own start
/// codes, the job an elementary-stream parser does for the other codecs.
///
/// A unit runs from one picture (with any sequence / GOP header that opens it)
/// up to the next, and takes the timestamp of the PES packet its first byte fell
/// in. Bytes ahead of the stream's first header are the tail of a picture whose
/// start was never read, so they are dropped. Everything is bounded: a stream
/// that never shows a second picture is dropped at [`MAX_UNIT_BYTES`] rather
/// than buffered forever.
#[derive(Debug, Default)]
struct VideoReframer {
    buf: Vec<u8>,
    /// `(offset into buf, pts, dts)` in increasing offset order. The first entry
    /// is always at offset 0: the timestamp of the unit being assembled.
    marks: Vec<(usize, Option<u64>, Option<u64>)>,
    /// How far the start-code scan has reached.
    scanned: usize,
    /// Whether the unit being assembled already holds a picture header.
    have_picture: bool,
    /// Offset of the first sequence / GOP header seen after that picture: it
    /// opens the next unit, not this one.
    cut: Option<usize>,
    // whether a picture, sequence or GOP header has been read since the last reset
    opened: bool,
}

impl VideoReframer {
    /// Append one PES fragment and emit every access unit it completes.
    fn push(
        &mut self,
        stream_id: u8,
        pts: Option<u64>,
        dts: Option<u64>,
        data: &[u8],
        out: &mut Vec<PsUnit>,
    ) {
        if data.is_empty() {
            return;
        }
        if self.buf.len().saturating_add(data.len()) > MAX_UNIT_BYTES {
            // Not a stream this parser can frame: drop it and start over at the
            // next picture rather than growing without bound.
            self.reset();
            return;
        }
        if self.marks.is_empty() {
            self.marks.push((0, pts, dts));
        } else if pts.is_some() && self.marks.len() < MAX_MARKS {
            let at = self.buf.len();
            match self.marks.last_mut() {
                // A real stamp may fill the placeholder a cut left at this
                // offset; a second real one cannot refine the first.
                Some(m) if m.0 == at => {
                    if m.1.is_none() {
                        (m.1, m.2) = (pts, dts);
                    }
                }
                _ => self.marks.push((at, pts, dts)),
            }
        }
        self.buf.extend_from_slice(data);
        self.scan(stream_id, out);
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.marks.clear();
        self.scanned = 0;
        self.have_picture = false;
        self.cut = None;
        self.opened = false;
    }

    // Drop the bytes ahead of `at`. The packet `at` fell in stamps the unit that opens there.
    fn drop_leading_fragment(&mut self, at: usize) {
        let stamp = self
            .marks
            .iter()
            .rev()
            .find(|&&(offset, _, _)| offset <= at)
            .map_or((0, None, None), |&(_, pts, dts)| (0, pts, dts));
        self.buf.drain(..at);
        self.marks.retain(|&(offset, _, _)| offset > at);
        for mark in self.marks.iter_mut() {
            mark.0 -= at;
        }
        self.marks.insert(0, stamp);
        self.scanned -= at;
    }

    /// Emit whatever is buffered as a final unit (end of stream).
    fn flush(&mut self, stream_id: u8, out: &mut Vec<PsUnit>) {
        if !self.buf.is_empty() {
            let (_, pts, dts) = self.marks.first().copied().unwrap_or((0, None, None));
            out.push(PsUnit {
                stream_id,
                substream_id: None,
                pts_90khz: pts,
                dts_90khz: dts,
                sequence: None,
                lpcm: None,
                data: core::mem::take(&mut self.buf),
            });
        }
        self.reset();
    }

    fn scan(&mut self, stream_id: u8, out: &mut Vec<PsUnit>) {
        // Only a start code whose id byte has arrived can be classified; back the
        // scan up three bytes so a prefix split across fragments is still seen.
        while let Some(rel) = self.buf[self.scanned..]
            .windows(4)
            .position(|w| w[0] == 0 && w[1] == 0 && w[2] == 1)
        {
            let mut at = self.scanned + rel;
            let id = self.buf[at + 3];
            self.scanned = at + 4;
            if !self.opened && matches!(id, 0x00 | 0xB3 | 0xB8) {
                self.opened = true;
                self.drop_leading_fragment(at);
                at = 0;
            }
            match id {
                // Picture header: the second one in a unit ends the first.
                0x00 => {
                    if !self.have_picture {
                        self.have_picture = true;
                        self.cut = None;
                        continue;
                    }
                    let cut_at = self.cut.take().unwrap_or(at);
                    let (_, pts, dts) = self.marks.first().copied().unwrap_or((0, None, None));
                    let rest = self.buf.split_off(cut_at);
                    let unit = core::mem::replace(&mut self.buf, rest);
                    // A PES timestamp names the first access unit commencing in
                    // its packet, so a stamp whose packet began inside the
                    // emitted unit's bytes belongs to the next unit; the one at
                    // offset 0 was the emitted unit's own and is consumed with
                    // it. Units between stamps stay unstamped (`None`), and the
                    // demuxer synthesizes their PTS from temporal_reference:
                    // carrying the old stamp forward here made a whole GOP share
                    // one PTS, which a pacing sink plays as burst-and-freeze.
                    let carried = self
                        .marks
                        .iter()
                        .rev()
                        .find(|&&(off, _, _)| off > 0 && off <= cut_at)
                        .copied()
                        .map_or((0, None, None), |(_, p, d)| (0, p, d));
                    self.marks.retain(|&(off, _, _)| off > cut_at);
                    for m in self.marks.iter_mut() {
                        m.0 -= cut_at;
                    }
                    self.marks.insert(0, carried);
                    self.scanned -= cut_at;
                    self.have_picture = true;
                    if !unit.is_empty() {
                        out.push(PsUnit {
                            stream_id,
                            substream_id: None,
                            pts_90khz: pts,
                            dts_90khz: dts,
                            sequence: None,
                            lpcm: None,
                            data: unit,
                        });
                    }
                }
                // A sequence or GOP header after a picture opens the next unit.
                0xB3 | 0xB8 if self.have_picture && self.cut.is_none() => {
                    self.cut = Some(at);
                }
                _ => {}
            }
        }
        // Everything up to the last three bytes has been examined: a start code
        // needs a 3-byte prefix, so only those can still open one once the next
        // fragment lands. Parking the scan there keeps a stream with no start
        // codes at all from re-scanning the whole buffer on every fragment.
        self.scanned = self.scanned.max(self.buf.len().saturating_sub(3));
    }
}

#[derive(Debug)]
struct H264Stream {
    stream_id: u8,
    framer: AccessUnitFramer,
    synth: VideoPtsSynth,
}

impl H264Stream {
    fn new(stream_id: u8) -> Self {
        Self {
            stream_id,
            framer: AccessUnitFramer::for_split_input(true),
            synth: VideoPtsSynth::default(),
        }
    }

    fn push(
        &mut self,
        pts_90khz: Option<u64>,
        dts_90khz: Option<u64>,
        data: &[u8],
        out: &mut Vec<PsUnit>,
    ) {
        let timing = FrameTiming {
            pts_ns: ns_from_90khz(pts_90khz).unwrap_or(FrameTiming::PTS_NONE),
            dts_ns: ns_from_90khz(dts_90khz).unwrap_or(FrameTiming::DTS_NONE),
            ..FrameTiming::default()
        };
        for access_unit in self.framer.push(data, timing, H264Codec::unit_role) {
            self.complete(access_unit, out);
        }
    }

    fn flush(&mut self, out: &mut Vec<PsUnit>) {
        if let Some(access_unit) = self.framer.finish() {
            self.complete(access_unit, out);
        }
    }

    fn complete(&mut self, (data, timing): (Vec<u8>, FrameTiming), out: &mut Vec<PsUnit>) {
        let ticks = |ns: u64| ns_to_ticks(ns, PS_CLOCK_HZ);
        let mut pts_90khz = timing.pts().map(ticks);
        let mut dts_90khz = timing.dts().map(ticks);
        self.synth
            .stamp(VideoCodec::H264, &data, &mut pts_90khz, &mut dts_90khz);
        out.push(PsUnit {
            stream_id: self.stream_id,
            substream_id: None,
            pts_90khz,
            dts_90khz,
            sequence: None,
            lpcm: None,
            data,
        });
    }
}

/// Pure MPEG program stream parser: bytes in, reassembled access units out. The
/// program stream sibling of [`TsDemuxer`](crate::mpegts::TsDemuxer).
///
/// Every count, length and offset here comes off the wire, so all of them are
/// bounds-checked and the arithmetic is checked or saturating: a malformed pack,
/// an impossible packet length or a subpicture unit claiming a size it never
/// delivers drops that packet and resynchronizes to the next start code rather
/// than panicking or allocating on the claim.
#[derive(Debug, Default)]
pub struct PsDemuxer {
    /// Bytes not yet consumed as whole packs / packets.
    buf: Vec<u8>,
    completed: Vec<PsUnit>,
    /// Streams seen so far, in discovery order.
    seen: Vec<PsElementaryStream>,
    // the program stream map's (stream_id, stream_type) for each audio and video stream
    stream_types: Vec<(u8, u8)>,
    /// The video geometry, once a sequence header has been parsed.
    sequence: Option<SequenceHeader>,
    /// Video access-unit framing, one per video stream_id.
    video: Vec<(u8, VideoReframer)>,
    h264: Vec<H264Stream>,
    // the leading bytes of each video stream's first PES payload, which `unsupported_codecs` sniffs
    video_heads: Vec<(u8, Vec<u8>)>,
    /// Audio frame realignment, one per audio stream / substream.
    audio: Vec<AudioAligner>,
    lpcm: Vec<(u8, LpcmAligner)>,
    /// How many entries of `completed` the sequence-header scan has examined, so
    /// each unit is read once however often the scan runs.
    seq_scanned: usize,
    /// Subpicture units under reassembly, one per substream.
    spu: Vec<PendingSpu>,
    /// Video timestamp synthesis state, one per video stream_id.
    video_ts: Vec<(u8, Mpeg2TimestampSynth)>,
    // each video stream_id's units still waiting for its first stamp
    video_leading: Vec<(u8, LeadingUnits<PsUnit>)>,
    // set by `flush`, so `take_units` lets go of units still waiting for a first stamp
    end_of_stream: bool,
    /// Whether a pack header has parsed. Every program stream carries them, so a
    /// stream without one is some other format.
    pack_seen: bool,
    timestamps: TimestampExtender,
}

impl PsDemuxer {
    pub fn new() -> Self {
        Self::default()
    }

    // a muxer may write the stream map once, at the start
    fn after_flush(&mut self) -> Self {
        Self {
            stream_types: core::mem::take(&mut self.stream_types),
            pack_seen: self.pack_seen,
            ..Self::default()
        }
    }

    /// Which selection forwards `es`: the codec the program stream map declares,
    /// else [`PsElementaryStream::kind`].
    pub fn stream_kind(&self, es: &PsElementaryStream) -> Option<PsStream> {
        match self.stream_type(es.stream_id) {
            Some(STREAM_TYPE_H264) => Some(PsStream::H264),
            Some(STREAM_TYPE_MPEG1_VIDEO | STREAM_TYPE_MPEG2_VIDEO) => Some(PsStream::Mpeg2),
            Some(STREAM_TYPE_AAC) => Some(PsStream::Aac),
            Some(STREAM_TYPE_MPEG1_AUDIO | STREAM_TYPE_MPEG2_AUDIO) => Some(PsStream::Mp2),
            Some(_) => None,
            None => es.kind(),
        }
    }

    fn stream_type(&self, stream_id: u8) -> Option<u8> {
        self.stream_types
            .iter()
            .find(|(id, _)| *id == stream_id)
            .map(|&(_, stream_type)| stream_type)
    }

    /// Feed a chunk of the byte stream, parsing every whole pack / packet it
    /// completes. A trailing partial packet stays buffered for the next call.
    pub fn push_data(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        self.parse();
    }

    /// Take the access units reassembled so far.
    ///
    /// Video units seen before the first sequence header are dropped. A byte
    /// range cut from the middle of a VOB joins mid-GOP, so the first pictures
    /// arrive with no geometry ahead of them and no decoder can accept them
    /// (libavcodec's MPEG-2 decoder fails the whole stream on "invalid frame
    /// dimensions"). Dropping to the first sync point is the tune-in convention
    /// the rest of the tree follows, `RtspSrc` dropping until the first IDR.
    /// A unit's geometry stamp is exactly that test: it is set from the first
    /// unit carrying a sequence header on.
    pub fn take_units(&mut self) -> Vec<PsUnit> {
        self.seq_scanned = 0;
        let mut units = core::mem::take(&mut self.completed);
        units.retain(|u| {
            self.kind_of_id(u.stream_id) != Some(PsStream::Mpeg2) || u.sequence.is_some()
        });
        let mut released = Vec::with_capacity(units.len());
        for unit in units {
            let backfill = match self.kind_of_id(unit.stream_id) {
                Some(PsStream::Mpeg2) => backfill_leading_mpeg2,
                Some(PsStream::H264) => backfill_leading_h264,
                _ => {
                    released.push(unit);
                    continue;
                }
            };
            let slot = match self
                .video_leading
                .iter()
                .position(|(id, _)| *id == unit.stream_id)
            {
                Some(slot) => slot,
                None => {
                    self.video_leading
                        .push((unit.stream_id, LeadingUnits::default()));
                    self.video_leading.len() - 1
                }
            };
            let stamped = unit.pts_90khz.is_some();
            released.extend(self.video_leading[slot].1.pass(unit, stamped, backfill));
        }
        if self.end_of_stream {
            for (_, leading) in &mut self.video_leading {
                released.extend(leading.release());
            }
        }
        released
    }

    /// The elementary streams seen so far, in discovery order.
    pub fn streams(&self) -> &[PsElementaryStream] {
        &self.seen
    }

    // the kind of a stream its stream_id identifies alone, `None` for a private one
    fn kind_of_id(&self, stream_id: u8) -> Option<PsStream> {
        self.stream_kind(&PsElementaryStream {
            stream_id,
            substream_id: None,
        })
    }

    fn video_head(&self, stream_id: u8) -> Option<&[u8]> {
        self.video_heads
            .iter()
            .find(|(id, _)| *id == stream_id)
            .map(|(_, head)| head.as_slice())
    }

    /// The video geometry the sequence header declared, if one has been parsed.
    pub fn sequence(&self) -> Option<SequenceHeader> {
        self.sequence
    }

    /// End of stream: emit whatever access units are still being assembled, and
    /// drop any half-assembled subpicture unit (its declared size never arrived,
    /// so it can never complete). An audio carry is dropped too: it is a partial
    /// frame by definition, and downstream expects whole ones.
    ///
    /// Fails with `CapsMismatch` when no pack header was ever seen: the bytes
    /// were not a program stream, and the few start codes they happened to hold
    /// must not pass for a short one.
    pub fn flush(&mut self) -> Result<(), G2gError> {
        for (stream_id, r) in self.video.iter_mut() {
            r.flush(*stream_id, &mut self.completed);
        }
        for stream in &mut self.h264 {
            stream.flush(&mut self.completed);
        }
        self.audio.clear();
        for (_, lpcm) in &mut self.lpcm {
            lpcm.tail.clear();
        }
        self.spu.clear();
        self.sequence_from_completed();
        self.end_of_stream = true;
        if !self.pack_seen {
            return Err(G2gError::CapsMismatch);
        }
        Ok(())
    }

    fn record(&mut self, stream_id: u8, substream_id: Option<u8>) {
        let es = PsElementaryStream {
            stream_id,
            substream_id,
        };
        if self.seen.contains(&es) || self.seen.len() >= MAX_STREAMS {
            return;
        }
        self.seen.push(es);
    }

    /// Consume every whole pack / packet in `buf`, resynchronizing to the next
    /// start code whenever a header does not parse.
    fn parse(&mut self) {
        // Taken out so the packet handlers can borrow `self` while reading it.
        let mut buf = core::mem::take(&mut self.buf);
        let consumed = self.parse_packets(&buf);
        buf.drain(..consumed);
        self.buf = buf;
    }

    /// Handle the whole packs and packets in `buf`, returning how many leading
    /// bytes are done with.
    fn parse_packets(&mut self, buf: &[u8]) -> usize {
        let walked = walk_packets(buf, |stream_id, packet| {
            self.handle_packet(stream_id, packet)
        });
        self.pack_seen |= walked.pack_seen;
        walked.done
    }

    fn read_stream_map(&mut self, packet: &[u8]) {
        let Some(map) = stream_map_types(packet) else {
            return;
        };
        for (stream_id, stream_type) in map {
            let previous = self.kind_of_id(stream_id);
            match self
                .stream_types
                .iter_mut()
                .find(|(id, _)| *id == stream_id)
            {
                Some(listed) => listed.1 = stream_type,
                None => self.stream_types.push((stream_id, stream_type)),
            }
            if self.kind_of_id(stream_id) != previous {
                self.drop_units_of(stream_id);
            }
        }
    }

    // units framed as another codec
    fn drop_units_of(&mut self, stream_id: u8) {
        self.completed.retain(|unit| unit.stream_id != stream_id);
        self.seq_scanned = self.completed.len();
        self.video.retain(|(id, _)| *id != stream_id);
        self.h264.retain(|stream| stream.stream_id != stream_id);
        self.audio.retain(|audio| audio.stream_id != stream_id);
        self.video_ts.retain(|(id, _)| *id != stream_id);
        self.video_leading.retain(|(id, _)| *id != stream_id);
    }

    fn handle_packet(&mut self, stream_id: u8, packet: &[u8]) {
        if stream_id == PS_STREAM_MAP {
            self.read_stream_map(packet);
            return;
        }
        let (pts, dts, es) = ps_pes_payload(packet);
        let (pts, dts) = self.timestamps.extend(u16::from(stream_id), pts, dts, None);
        if stream_id != PS_PRIVATE_1 {
            self.record(stream_id, None);
            let kind = self.kind_of_id(stream_id);
            if kind == Some(PsStream::H264) {
                let at = match self.h264.iter().position(|h| h.stream_id == stream_id) {
                    Some(at) => at,
                    None => {
                        self.h264.push(H264Stream::new(stream_id));
                        self.h264.len() - 1
                    }
                };
                self.h264[at].push(pts, dts, es, &mut self.completed);
                return;
            }
            if kind == Some(PsStream::Mpeg2) {
                // Video is reframed on picture start codes: a program stream's
                // PES packets do not align to access units.
                let at = match self.video.iter().position(|(id, _)| *id == stream_id) {
                    Some(i) => i,
                    None if self.video.len() < MAX_STREAMS => {
                        self.video.push((stream_id, VideoReframer::default()));
                        let head = &es[..es.len().min(VIDEO_HEAD_LEN)];
                        self.video_heads.push((stream_id, head.to_vec()));
                        self.video.len() - 1
                    }
                    None => return,
                };
                self.video[at]
                    .1
                    .push(stream_id, pts, dts, es, &mut self.completed);
                self.sequence_from_completed();
                return;
            }
            // MPEG audio is sector-cut the same way video is, so it is realigned
            // onto frame boundaries too. There is no first-access-unit pointer
            // outside the DVD private stream, so sync comes from a header scan.
            let audio_kind = match kind {
                Some(PsStream::Mp2) => AudioKind::Mpa,
                Some(PsStream::Aac) => AudioKind::Adts,
                _ => return,
            };
            self.push_audio(stream_id, None, audio_kind, pts, dts, es, None);
            return;
        }
        // DVD private_stream_1: a substream id byte opens the payload.
        let Some((&sub, rest)) = es.split_first() else {
            return;
        };
        match sub {
            // AC-3 and DTS: a frame-header count byte and a 2-byte pointer to the first
            // access unit follow the substream id, then the frames. The
            // pointer is 1-based from the byte after it (verified against a
            // retail NTSC VOB), and 0 says no frame starts in this packet.
            0x80..=0x8F => {
                let kind = if DTS_SUBSTREAMS.contains(&sub) {
                    AudioKind::Dts
                } else {
                    AudioKind::Ac3
                };
                let Some(head) = rest.get(..3) else {
                    return;
                };
                let first_au = u16::from_be_bytes([head[1], head[2]])
                    .checked_sub(1)
                    .map(usize::from);
                let Some(data) = rest.get(3..) else {
                    return;
                };
                self.record(stream_id, Some(sub));
                self.push_audio(stream_id, Some(sub), kind, pts, dts, data, first_au);
            }
            0x20..=0x3F => {
                self.record(stream_id, Some(sub));
                self.push_spu(sub, pts, rest);
            }
            sub if LPCM_SUBSTREAMS.contains(&sub) => self.push_lpcm(sub, pts, rest),
            // anything else is not a substream this parser knows
            _ => {}
        }
    }

    fn push_lpcm(&mut self, sub: u8, pts: Option<u64>, data: &[u8]) {
        self.record(PS_PRIVATE_1, Some(sub));
        let Some((&[_, first_hi, first_lo, _, flags, _], data)) = data.split_first_chunk::<6>()
        else {
            return;
        };
        let Some(format) = DvdLpcmFormat::parse(flags) else {
            return;
        };
        // The one-based pointer counts from the byte after the pointer itself.
        // Three LPCM header bytes are between that base and the packed samples.
        let first_access = match u16::from_be_bytes([first_hi, first_lo]) {
            0 => None,
            pointer @ 4.. => Some(usize::from(pointer - 4)),
            _ => return,
        };
        let index = self
            .lpcm
            .iter()
            .position(|(stream, _)| *stream == sub)
            .unwrap_or_else(|| {
                self.lpcm.push((sub, LpcmAligner::new(format)));
                self.lpcm.len() - 1
            });
        let lpcm = &mut self.lpcm[index].1;
        lpcm.set_format(format);
        lpcm.push(sub, pts, first_access, data, &mut self.completed);
    }

    fn lpcm_caps(&self, sub: u8) -> Option<Caps> {
        self.lpcm
            .iter()
            .find(|(id, _)| *id == sub)
            .map(|(_, pcm)| pcm.initial_format.caps())
    }

    /// Feed one PES payload to its stream's frame aligner, creating one on first
    /// sight of the stream.
    #[allow(clippy::too_many_arguments)]
    fn push_audio(
        &mut self,
        stream_id: u8,
        substream_id: Option<u8>,
        kind: AudioKind,
        pts: Option<u64>,
        dts: Option<u64>,
        data: &[u8],
        first_au: Option<usize>,
    ) {
        let at = match self
            .audio
            .iter()
            .position(|a| a.stream_id == stream_id && a.substream_id == substream_id)
        {
            Some(i) => i,
            None if self.audio.len() < MAX_STREAMS => {
                self.audio
                    .push(AudioAligner::new(stream_id, substream_id, kind));
                self.audio.len() - 1
            }
            None => return,
        };
        self.audio[at].push(pts, dts, data, first_au, &mut self.completed);
    }

    /// Read the video geometry off each newly completed video unit that carries a
    /// sequence header. A header can straddle two PES packets, so it is read from
    /// the reframed unit rather than from a fragment.
    ///
    /// The latest header wins, not the first: a program stream can splice clips
    /// of different geometry (concatenated DVD titles), and the caps have to
    /// follow. Units are examined once each, so this stays linear however many
    /// times the scan runs before `take_units` drains the list.
    fn sequence_from_completed(&mut self) {
        while self.seq_scanned < self.completed.len() {
            let at = self.seq_scanned;
            self.seq_scanned += 1;
            let stream_id = self.completed[at].stream_id;
            if self.kind_of_id(stream_id) != Some(PsStream::Mpeg2) {
                continue;
            }
            if let Some(seq) = parse_sequence_header(&self.completed[at].data) {
                self.sequence = Some(seq);
            }
            self.completed[at].sequence = self.sequence;
            // Synthesize the unstamped pictures' timestamps (M934). Needs the
            // frame period, so units before the first sequence header stay
            // untouched; `take_units` drops those anyway (mid-GOP tune-in).
            let Some(period_90) = self.completed[at]
                .sequence
                .and_then(|s| crate::video_pts_synth::frame_period_90khz(s.framerate_q16))
            else {
                continue;
            };
            let ts = match self.video_ts.iter().position(|(id, _)| *id == stream_id) {
                Some(i) => i,
                None => {
                    self.video_ts
                        .push((stream_id, Mpeg2TimestampSynth::default()));
                    self.video_ts.len() - 1
                }
            };
            let unit = &mut self.completed[at];
            self.video_ts[ts].1.stamp(
                &unit.data,
                &mut unit.pts_90khz,
                &mut unit.dts_90khz,
                period_90,
            );
        }
    }

    /// Append one subpicture fragment, emitting the unit once its declared size
    /// has arrived. The size is the unit's own first two bytes, so it is checked
    /// against the 16-bit maximum a subpicture can declare before anything is
    /// kept: a unit that overruns it is a stream whose packets do not belong to
    /// one cue, and the reassembly is dropped.
    fn push_spu(&mut self, substream_id: u8, pts_90khz: Option<u64>, data: &[u8]) {
        let idx = match self.spu.iter().position(|p| p.substream_id == substream_id) {
            Some(i) => i,
            None => {
                // A continuation with nothing to continue: wait for a packet
                // that opens a unit (only the first one carries a PTS).
                if pts_90khz.is_none() {
                    return;
                }
                if self.spu.len() >= MAX_STREAMS {
                    return;
                }
                self.spu.push(PendingSpu {
                    substream_id,
                    pts_90khz,
                    data: Vec::new(),
                });
                self.spu.len() - 1
            }
        };
        // A timestamped packet opens a new unit, so anything left over from an
        // unfinished one is stale.
        if pts_90khz.is_some() && !self.spu[idx].data.is_empty() {
            self.spu[idx].data.clear();
            self.spu[idx].pts_90khz = pts_90khz;
        }
        if self.spu[idx].data.len().saturating_add(data.len()) > MAX_SPU_BYTES {
            self.spu.swap_remove(idx);
            return;
        }
        self.spu[idx].data.extend_from_slice(data);
        let size = match self.spu[idx].data.get(..2) {
            Some(s) => u16::from_be_bytes([s[0], s[1]]) as usize,
            None => return,
        };
        // The size covers the two bytes that declare it plus the control-sequence
        // offset, so anything under 4 is not a subpicture unit.
        if size < 4 {
            self.spu.swap_remove(idx);
            return;
        }
        if self.spu[idx].data.len() < size {
            return;
        }
        let mut pending = self.spu.swap_remove(idx);
        pending.data.truncate(size);
        self.completed.push(PsUnit {
            stream_id: PS_PRIVATE_1,
            substream_id: Some(substream_id),
            pts_90khz: pending.pts_90khz,
            dts_90khz: None,
            sequence: None,
            lpcm: None,
            data: pending.data,
        });
    }
}

// The (stream_id, stream_type) entries of a program stream map, ISO/IEC 13818-1 2.5.4. `None` for a
// map not yet in force or with a length its packet does not hold.
fn stream_map_types(packet: &[u8]) -> Option<Vec<(u8, u8)>> {
    const CURRENT_NEXT_INDICATOR: u8 = 0x80;
    const CRC_LEN: usize = 4;
    // the packet start code and length, then the indicator and version bytes
    let (header, fields) = packet.split_at_checked(8)?;
    if header[6] & CURRENT_NEXT_INDICATOR == 0 {
        return None;
    }
    let (fields, _crc) = fields.split_at_checked(fields.len().checked_sub(CRC_LEN)?)?;
    let (_program_descriptors, fields) = split_length_prefixed(fields)?;
    let (mut entries, _) = split_length_prefixed(fields)?;
    let mut types = Vec::new();
    while let Some((&[stream_type, stream_id], rest)) = entries.split_first_chunk() {
        let (_descriptors, rest) = split_length_prefixed(rest)?;
        entries = rest;
        if matches!(stream_id, 0xC0..=0xEF) {
            types.push((stream_id, stream_type));
        }
    }
    Some(types)
}

fn split_length_prefixed(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let (len, rest) = data.split_first_chunk()?;
    rest.split_at_checked(usize::from(u16::from_be_bytes(*len)))
}

#[derive(Debug, Clone, Copy)]
struct PacketWalk {
    // the leading bytes the walk is done with
    done: usize,
    pack_seen: bool,
}

/// Walk the whole packs and packets in `buf`, handing each PES packet of a
/// media stream, and each program stream map, to `on_packet` with its stream id.
fn walk_packets(buf: &[u8], mut on_packet: impl FnMut(u8, &[u8])) -> PacketWalk {
    let mut at = 0usize;
    let mut pack_seen = false;
    let done = loop {
        // Resync: skip everything before the next start code prefix, keeping
        // the last two bytes in case a prefix straddles the chunk boundary.
        let Some(pos) = find_start_code(&buf[at..]) else {
            break at.max(buf.len().saturating_sub(2));
        };
        at += pos;
        let rest = &buf[at..];
        let Some(&id) = rest.get(3) else {
            break at;
        };
        match id {
            PS_PACK => match pack_header_len(rest) {
                // Not enough bytes yet to know the pack header's length.
                Some(None) => break at,
                Some(Some(len)) => {
                    pack_seen = true;
                    at += len;
                }
                // Neither an MPEG-1 nor an MPEG-2 pack: skip the start code.
                None => at += 4,
            },
            PS_END => at += 4,
            // Every other PS start code is length prefixed.
            _ => {
                let Some(len) = rest.get(4..6) else {
                    break at;
                };
                let len = u16::from_be_bytes([len[0], len[1]]) as usize;
                // A program stream always declares a packet length; a zero
                // one would leave the packet unbounded, so treat it as a bad
                // header and resync.
                if len == 0 {
                    at += 4;
                    continue;
                }
                let total = 6 + len;
                if rest.len() < total {
                    break at;
                }
                if matches!(id, PS_STREAM_MAP | PS_PRIVATE_1 | 0xC0..=0xEF) {
                    on_packet(id, &rest[..total]);
                }
                at += total;
            }
        }
    };
    PacketWalk { done, pack_seen }
}

// the latest PES pts in a stretch of program stream that may start mid-packet, read from its first pack on
pub(crate) fn latest_pts_90khz(ps: &[u8]) -> Option<u64> {
    let first_pack = (0..ps.len()).find(|&at| {
        ps[at..].starts_with(&[0x00, 0x00, 0x01, PS_PACK])
            && matches!(pack_header_len(&ps[at..]), Some(Some(_)))
    })?;
    let mut latest = None;
    walk_packets(&ps[first_pack..], |stream_id, packet| {
        if stream_id == PS_STREAM_MAP {
            return;
        }
        if let (Some(pts), _, _) = ps_pes_payload(packet) {
            latest = latest.max(Some(pts));
        }
    });
    latest
}

/// Offset of the next `00 00 01` start code prefix in `buf`.
fn find_start_code(buf: &[u8]) -> Option<usize> {
    buf.windows(3).position(|w| w == [0x00, 0x00, 0x01])
}

/// Total length of the pack header at the start of `buf` (start code included).
/// `None` when the marker bits name neither pack layout; `Some(None)` when the
/// pack is not yet fully buffered. MPEG-2 packs open with the bits `01` and
/// carry a 10-byte field plus up to 7 stuffing bytes; MPEG-1 packs open with
/// `0010` and are a flat 8 bytes.
///
/// The length is only reported once every byte it covers is present: the
/// stuffing count is read from the header itself, so a truncated pack would
/// otherwise name a length past the end of the buffer.
pub(crate) fn pack_header_len(buf: &[u8]) -> Option<Option<usize>> {
    let Some(&b) = buf.get(4) else {
        return Some(None);
    };
    let len = if b & 0xC0 == 0x40 {
        let Some(&stuffing) = buf.get(13) else {
            return Some(None);
        };
        4 + 10 + (stuffing & 0x07) as usize
    } else if b & 0xF0 == 0x20 {
        4 + 8
    } else {
        return None;
    };
    Some((buf.len() >= len).then_some(len))
}

/// Which elementary stream a [`PsDemux`] instance forwards. A program stream
/// carries several; this element has one output pad, so the selection picks one,
/// by codec as in [`TsStream`](crate::tsdemux::TsStream) and for the same reason:
/// the output caps are fixed at negotiation, before any pack is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PsStream {
    /// The first MPEG-1 / MPEG-2 video stream (stream_id 0xE0..=0xEF). The
    /// default.
    #[default]
    Mpeg2,
    /// The first MPEG audio stream (stream_id 0xC0..=0xDF), Layer II on a VCD or
    /// DVD.
    Mp2,
    /// The first AC-3 stream: a `private_stream_1` substream 0x80..=0x87, the DVD
    /// carriage of Dolby Digital.
    Ac3,
    /// DVD LPCM (private substreams 0xA0..=0xA7), unpacked to raw PCM.
    Lpcm,
    /// The first DVD subpicture stream: a `private_stream_1` substream
    /// 0x20..=0x3F. Each cue is one subpicture unit, reassembled across the PES
    /// packets that carry it.
    SubPicture,
    /// The first video stream the program stream map declares as H.264.
    H264,
    /// The first audio stream the program stream map declares as ADTS AAC.
    Aac,
    // the first DTS stream, a DVD private_stream_1 substream 0x88..=0x8F
    Dts,
}

#[derive(Debug, Default)]
struct HeldUntilFirstStamp {
    // gst's demuxers hold units until the program shows a timestamp
    held: LeadingUnits<PsUnit>,
    first_stamp_dts_ns: Option<u64>,
}

impl HeldUntilFirstStamp {
    fn pass(&mut self, units: Vec<PsUnit>, ended: bool) -> Vec<PsUnit> {
        let mut ready = Vec::with_capacity(units.len());
        for u in units {
            let stamp_ns = ns_from_90khz(u.dts_90khz.or(u.pts_90khz));
            if self.first_stamp_dts_ns.is_none() {
                self.first_stamp_dts_ns = stamp_ns;
            }
            ready.extend(self.held.pass(u, stamp_ns.is_some(), |_, _| {}));
        }
        if ended {
            ready.extend(self.held.release());
        }
        ready
    }

    fn opening_ns(&self) -> u64 {
        // a stream that never shows a stamp starts at 0, as gst's tsdemux does
        self.first_stamp_dts_ns.unwrap_or(0)
    }
}

/// Demuxes an MPEG program stream into one selected elementary stream.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::psdemux::{PsDemux, PsStream};
///
/// let demux = PsDemux::new().with_stream(PsStream::Ac3);
/// assert_eq!(demux.stream(), PsStream::Ac3);
/// ```
#[derive(Debug)]
pub struct PsDemux {
    demux: PsDemuxer,
    /// The elementary stream this instance forwards (the single output pad).
    stream: PsStream,
    // the `selection_id` among the streams carrying `stream`, `None` for the first of them
    stream_id: Option<u8>,
    configured: bool,
    emitted: u64,
    /// Pipeline bus, for announcing the file's `StreamCollection`. Inert unless
    /// `with_bus` wired it.
    bus: Option<BusHandle>,
    /// Set once the `StreamCollection` has been announced, so it posts once.
    collection_posted: bool,
    /// The output caps last announced, so the sequence header's geometry emits
    /// one `CapsChanged` and no more.
    last_caps: Option<Caps>,
    /// Subpicture only: whether the synthesized `.idx` config has gone out in
    /// band ahead of the first cue.
    config_sent: bool,
    /// Set once the stream-start `Segment` has gone out. A DVD title's PTS
    /// starts wherever the disc puts it (a mid-title slice can open at hundreds
    /// of seconds), so the first frame's PTS must be mapped to running time 0
    /// or a paced sink holds every frame until that wall-clock offset passes.
    segment_sent: bool,
    held_until_first_stamp: HeldUntilFirstStamp,
}

impl Default for PsDemux {
    fn default() -> Self {
        Self::new()
    }
}

impl PsDemux {
    pub fn new() -> Self {
        Self {
            demux: PsDemuxer::new(),
            stream: PsStream::Mpeg2,
            stream_id: None,
            configured: false,
            emitted: 0,
            bus: None,
            collection_posted: false,
            last_caps: None,
            config_sent: false,
            segment_sent: false,
            held_until_first_stamp: HeldUntilFirstStamp::default(),
        }
    }

    /// Select which elementary stream to forward (default [`PsStream::Mpeg2`]).
    pub fn with_stream(mut self, stream: PsStream) -> Self {
        self.stream = stream;
        self
    }

    /// Attach the pipeline bus so the file's `StreamCollection` is announced once
    /// the first packets of each stream have been seen, the program stream
    /// sibling of [`TsDemux::with_bus`](crate::tsdemux::TsDemux::with_bus).
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// The elementary stream this instance forwards.
    pub fn stream(&self) -> PsStream {
        self.stream
    }

    /// Count of frames forwarded.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// The input this element accepts: an MPEG program stream.
    fn input_caps() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegPs,
        }
    }

    /// The output caps for a selection, at the placeholder geometry the sequence
    /// header refines via `CapsChanged` (never `Dim::Any`, which cannot fixate).
    fn output_caps(stream: PsStream) -> Caps {
        match stream {
            PsStream::Mpeg2 => crate::typefind::elementary_video_caps(VideoCodec::Mpeg2),
            PsStream::H264 => crate::typefind::elementary_video_caps(VideoCodec::H264),
            PsStream::Mp2 => elementary_audio_caps(AudioFormat::Mp2),
            PsStream::Aac => elementary_audio_caps(AudioFormat::Aac),
            PsStream::Ac3 => elementary_audio_caps(AudioFormat::Ac3),
            PsStream::Dts => elementary_audio_caps(AudioFormat::Dts),
            PsStream::Lpcm => audio_caps(AudioFormat::PcmS16Le, 2, 48_000),
            PsStream::SubPicture => Caps::SubPicture {
                format: SubPictureFormat::VobSub,
            },
        }
    }

    /// The video caps a sequence header fixes, or `None` for a non-video
    /// selection or a unit seen before any header parsed.
    fn refined_video_caps(stream: PsStream, seq: Option<SequenceHeader>) -> Option<Caps> {
        if stream != PsStream::Mpeg2 {
            return None;
        }
        let seq = seq?;
        Some(Caps::CompressedVideo {
            codec: VideoCodec::Mpeg2,
            width: Dim::Fixed(seq.width),
            height: Dim::Fixed(seq.height),
            framerate: Rate::Fixed(seq.framerate_q16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: seq.pixel_aspect,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        })
    }

    /// Announce the observed elementary streams as a
    /// [`BusMessage::StreamCollection`], once. A program stream has no table to
    /// read, so the collection is what the parser has seen packets of by now.
    fn post_stream_collection(&mut self) {
        let streams = self.demux.streams().iter();
        post_collection(
            &mut self.collection_posted,
            self.bus.as_ref(),
            "mpegps-0",
            streams.filter_map(|es| Self::es_to_stream(&self.demux, es)),
        );
    }

    /// Map one observed elementary stream to a [`Stream`] for the collection.
    fn es_to_stream(demux: &PsDemuxer, es: &PsElementaryStream) -> Option<Stream> {
        let kind = demux.stream_kind(es)?;
        let stream_type = match kind {
            PsStream::Mpeg2 | PsStream::H264 => StreamType::Video,
            PsStream::Mp2 | PsStream::Aac | PsStream::Ac3 | PsStream::Dts | PsStream::Lpcm => {
                StreamType::Audio
            }
            PsStream::SubPicture => StreamType::Text,
        };
        Some(Stream::new(
            stream_id(es),
            stream_type,
            observed_caps(demux, es, kind)?,
        ))
    }

    fn selected_stream(&self) -> Option<PsElementaryStream> {
        let Some(id) = self.stream_id else {
            return first_stream_of_kind(&self.demux, self.stream);
        };
        self.demux
            .streams()
            .iter()
            .copied()
            .find(|es| self.demux.stream_kind(es) == Some(self.stream) && es.selection_id() == id)
    }

    /// Emit each completed access unit of the selected stream as a frame.
    async fn emit_units(
        &mut self,
        units: Vec<PsUnit>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        for u in units {
            let es = PsElementaryStream {
                stream_id: u.stream_id,
                substream_id: u.substream_id,
            };
            if self.selected_stream() != Some(es) {
                continue; // a stream other than the selected one
            }
            let pts_ns = ns_from_90khz(u.pts_90khz);
            // Reordered video carries a separate DTS; fall back to the PTS when
            // the packet had none (the convention the TS / mkv demuxers share).
            let dts_ns = ns_from_90khz(u.dts_90khz).or(pts_ns);
            // the DTS, since open-GOP B frames after the first I frame present before it
            if !self.segment_sent {
                let start_ns = dts_ns.unwrap_or(self.held_until_first_stamp.opening_ns());
                self.segment_sent = true;
                let seg = Segment::for_flush_seek(&Seek::flush_to(start_ns), None);
                out.push(PipelinePacket::Segment(seg)).await?;
            }
            let pts_ns = pts_ns.unwrap_or(FrameTiming::PTS_NONE);
            let dts_ns = dts_ns.unwrap_or(FrameTiming::DTS_NONE);
            // The sequence header is only known once a video packet has been
            // parsed, so the refinement rides ahead of the frame it describes,
            // and follows a mid-stream splice that changes it.
            if let Some(caps) = u.refined_caps(self.stream) {
                if self.last_caps.as_ref() != Some(&caps) {
                    out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                    self.last_caps = Some(caps);
                }
            }
            // The `.idx` needs the video's geometry, which is only known once a
            // video access unit has completed. A cue can arrive first (a stream
            // joined mid-title), so the send is only marked done once it really
            // went out: a later cue then still gets the geometry rather than the
            // decoder keeping its default forever.
            if self.stream == PsStream::SubPicture && !self.config_sent {
                if let Some(blob) = idx_config_blob(&self.demux) {
                    self.config_sent = true;
                    let frame = config_frame(blob, pts_ns, self.emitted);
                    self.emitted += 1;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
            }
            let duration_ns = u.duration_ns(self.stream);
            let keyframe = unit_is_keyframe(self.stream, &u.data);
            let frame = Frame::from_system_bytes(
                u.data,
                FrameTiming {
                    pts_ns,
                    dts_ns,
                    duration_ns,
                    keyframe,
                    ..FrameTiming::default()
                },
                self.emitted,
            );
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

/// The `.idx` text a subpicture pad opens with: just the display size, the
/// video's own geometry, so an NTSC disc's cues land on a 720x480 canvas rather
/// than the decoder's PAL default. A program stream carries no palette, so none
/// is written and the decoder's default one renders the cues. `None` before any
/// sequence header has parsed. Shared by both demuxers so a subtitle branch
/// renders the same whichever one built it.
fn idx_config_blob(demux: &PsDemuxer) -> Option<Vec<u8>> {
    let seq = demux.sequence()?;
    let cfg = crate::vobsub::VobSubConfig {
        size: Some((seq.width, seq.height)),
        palette: None,
    };
    Some(crate::vobsub::idx_config_text(&cfg).into_bytes())
}

/// The published stream id of an elementary stream: the id it takes in the
/// `StreamCollection`.
fn stream_id(es: &PsElementaryStream) -> alloc::string::String {
    match es.substream_id {
        Some(sub) => alloc::format!("mpegps-{:02x}-{:02x}", es.stream_id, sub),
        None => alloc::format!("mpegps-{:02x}", es.stream_id),
    }
}

/// Resolve a collection stream id back to its stream and the selection that
/// carries it.
fn resolve_ps_stream_id(demux: &PsDemuxer, id: &str) -> Option<(PsElementaryStream, PsStream)> {
    let es = demux.streams().iter().find(|es| stream_id(es) == id)?;
    Some((*es, demux.stream_kind(es)?))
}

// in discovery order, so several tracks of one codec (languages) never interleave on one output
fn first_stream_of_kind(demux: &PsDemuxer, stream: PsStream) -> Option<PsElementaryStream> {
    demux.streams().iter().copied().find(|es| {
        demux.stream_kind(es) == Some(stream) && observed_caps(demux, es, stream).is_some()
    })
}

/// Whether a unit begins an independently-decodable point. An MPEG video access
/// unit is one when it opens the sequence or a GOP, or carries an I-picture;
/// every audio frame and every subpicture cue is one by construction.
fn unit_is_keyframe(stream: PsStream, data: &[u8]) -> bool {
    match stream {
        PsStream::Mpeg2 => crate::annexb::au_is_keyframe(VideoCodec::Mpeg2, data),
        PsStream::H264 => crate::annexb::au_is_keyframe(VideoCodec::H264, data),
        PsStream::Mp2
        | PsStream::Aac
        | PsStream::Ac3
        | PsStream::Dts
        | PsStream::Lpcm
        | PsStream::SubPicture => true,
    }
}

/// A subpicture cue's own display duration: its control sequence carries the
/// hide time, so the duration is exact rather than "until the next cue". Zero
/// for any other stream, and for a unit whose control sequence sets no stop
/// date (the decoder then holds the cue until the next one).
fn cue_duration_ns(stream: PsStream, data: &[u8]) -> u64 {
    if stream != PsStream::SubPicture {
        return 0;
    }
    crate::vobsub::spu_timing(data)
        .and_then(|(start, stop)| stop.map(|stop| stop.saturating_sub(start)))
        .unwrap_or(0)
}

impl SeekUnit for PsUnit {
    fn duration_ns(&self) -> u64 {
        0
    }
}

impl PsUnit {
    fn refined_caps(&self, stream: PsStream) -> Option<Caps> {
        self.lpcm
            .map(DvdLpcmFormat::caps)
            .or_else(|| PsDemux::refined_video_caps(stream, self.sequence))
    }

    fn duration_ns(&self, stream: PsStream) -> u64 {
        match self.lpcm {
            Some(format) => ticks_to_ns(format.frames(self.data.len()), format.sample_rate),
            None => cue_duration_ns(stream, &self.data),
        }
    }
}

fn ns_from_90khz(t: Option<u64>) -> Option<u64> {
    t.map(|t| (t as u128 * 1_000_000_000 / 90_000) as u64)
}

fn config_frame(blob: Vec<u8>, pts_ns: u64, seq: u64) -> Frame {
    Frame::from_system_bytes(
        blob,
        FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            ..FrameTiming::default()
        },
        seq,
    )
}

impl AsyncElement for PsDemux {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&Self::input_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let stream = self.stream;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
            Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegPs,
            } if stream == PsStream::Lpcm => CapsSet::from_alternatives(lpcm_alternatives()),
            Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegPs,
            } => CapsSet::one(Self::output_caps(stream)),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !matches!(
            absolute_caps,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegPs
            }
        ) {
            return Err(G2gError::CapsMismatch);
        }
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
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.demux.push_data(slice);
                    if self.bus.is_some() {
                        self.post_stream_collection();
                    }
                    let units = self
                        .held_until_first_stamp
                        .pass(self.demux.take_units(), false);
                    self.emit_units(units, out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                PipelinePacket::Flush => {
                    self.demux = self.demux.after_flush();
                    self.held_until_first_stamp = HeldUntilFirstStamp::default();
                    self.config_sent = false;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Eos => {
                    self.demux.flush()?;
                    let units = self
                        .held_until_first_stamp
                        .pass(self.demux.take_units(), true);
                    self.emit_units(units, out).await?;
                    if let (Some(id), None) = (self.stream_id, self.selected_stream()) {
                        g2g_error!(
                            Target::category("mpegpsdemux"),
                            "stream-id={id} carries no {} stream",
                            ps_stream_to_str(self.stream)
                        );
                        return Err(G2gError::CapsMismatch);
                    }
                }
                // ByteStream caps don't carry geometry; nothing to forward, and
                // a Segment passes through.
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "MPEG program stream demuxer",
            "Codec/Demuxer",
            "Demuxes an MPEG-1 / MPEG-2 program stream (.mpg / .vob): MPEG and H.264 video, \
             MPEG audio, AAC, AC-3, DVD LPCM, and DVD subpictures",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        PSDEMUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "stream" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.stream = ps_stream_from_str(s).ok_or(PropError::Value)?;
                Ok(())
            }
            "stream-id" => {
                let id = value.as_uint().ok_or(PropError::Type)?;
                self.stream_id = match id {
                    0 => None,
                    _ => Some(u8::try_from(id).map_err(|_| PropError::Value)?),
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "stream" => Some(PropValue::Str(ps_stream_to_str(self.stream).into())),
            "stream-id" => Some(PropValue::Uint(self.stream_id.map_or(0, u64::from))),
            _ => None,
        }
    }
}

/// `PsDemux`'s settable properties.
static PSDEMUX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "stream",
        PropKind::Str,
        "elementary stream to emit: mpeg2 | h264 | mp2 (or mp3) | aac | ac3 | dts | lpcm | subpicture",
    ),
    PropertySpec::new(
        "stream-id",
        PropKind::Uint,
        "PES stream_id (the substream id for ac3, dts, lpcm and subpicture) of the stream to emit among those carrying `stream` (0 = the first of them)",
    ),
];

/// Parse a `stream` property string to a [`PsStream`].
fn ps_stream_from_str(s: &str) -> Option<PsStream> {
    match s {
        "mpeg2" => Some(PsStream::Mpeg2),
        // one stream id range carries every MPEG audio layer
        "mp2" | "mp3" => Some(PsStream::Mp2),
        "h264" => Some(PsStream::H264),
        "aac" => Some(PsStream::Aac),
        "ac3" => Some(PsStream::Ac3),
        "dts" => Some(PsStream::Dts),
        "lpcm" => Some(PsStream::Lpcm),
        "subpicture" => Some(PsStream::SubPicture),
        _ => None,
    }
}

/// The `stream` property string for a [`PsStream`].
pub(crate) fn ps_stream_to_str(stream: PsStream) -> &'static str {
    match stream {
        PsStream::Mpeg2 => "mpeg2",
        PsStream::H264 => "h264",
        PsStream::Mp2 => "mp2",
        PsStream::Aac => "aac",
        PsStream::Ac3 => "ac3",
        PsStream::Dts => "dts",
        PsStream::Lpcm => "lpcm",
        PsStream::SubPicture => "subpicture",
    }
}

fn lpcm_alternatives() -> Vec<Caps> {
    [AudioFormat::PcmS16Le, AudioFormat::PcmS24Le]
        .into_iter()
        .flat_map(pcm_alternatives)
        .collect()
}

impl PadTemplates for PsDemux {
    fn pad_templates() -> Vec<PadTemplate> {
        let mut source = Vec::from([
            Self::output_caps(PsStream::Mpeg2),
            Self::output_caps(PsStream::H264),
            Self::output_caps(PsStream::Mp2),
            Self::output_caps(PsStream::Aac),
            Self::output_caps(PsStream::Ac3),
            Self::output_caps(PsStream::Dts),
            Self::output_caps(PsStream::SubPicture),
        ]);
        source.extend(lpcm_alternatives());
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(CapsSet::from_alternatives(source)),
        ])
    }
}

/// One forwardable elementary stream discovered in a probed program stream:
/// which [`PsStream`] a demux port would carry, the elementary [`Caps`] a decode
/// branch plugs from, and whether it is video. The program stream analog of
/// [`TsStreamInfo`](crate::tsdemux::TsStreamInfo).
#[derive(Debug, Clone)]
pub struct PsStreamInfo {
    pub stream: PsStream,
    pub caps: Caps,
    pub video: bool,
    pub elementary: PsElementaryStream,
}

/// The forwardable elementary streams a probed program stream carries, in
/// discovery order: one entry per elementary stream seen. Subpictures stay out,
/// as DVB subtitles do on the MPEG-TS side: this feeds the `playbin` fan-out,
/// which builds A/V decode branches only (a subtitle port is selected explicitly
/// on `PsDemux` / `PsDemuxN`). Returns empty for a non-program-stream or a prefix
/// too short to have shown a packet, which the `playbin` hook reads as "decline".
pub fn forwardable_streams(demux: &PsDemuxer) -> Vec<PsStreamInfo> {
    let mut out: Vec<PsStreamInfo> = Vec::new();
    for es in demux.streams() {
        let Some(stream) = demux
            .stream_kind(es)
            .filter(|_| unsupported_codec(demux, es).is_none())
        else {
            continue;
        };
        if stream == PsStream::SubPicture {
            continue;
        }
        let Some(caps) = observed_caps(demux, es, stream) else {
            continue;
        };
        out.push(PsStreamInfo {
            stream,
            caps,
            video: matches!(stream, PsStream::Mpeg2 | PsStream::H264),
            elementary: *es,
        });
    }
    out
}

fn observed_caps(demux: &PsDemuxer, es: &PsElementaryStream, kind: PsStream) -> Option<Caps> {
    if kind == PsStream::Lpcm {
        return demux.lpcm_caps(es.substream_id?);
    }
    Some(PsDemux::output_caps(kind))
}

// the codec of each audio or video stream in a probed program stream that no `PsStream` carries
pub fn unsupported_codecs(demux: &PsDemuxer) -> Vec<&'static str> {
    demux
        .streams()
        .iter()
        .filter_map(|es| unsupported_codec(demux, es))
        .collect()
}

const LPCM_SUBSTREAMS: core::ops::RangeInclusive<u8> = 0xA0..=0xA7;
const DTS_SUBSTREAMS: core::ops::RangeInclusive<u8> = 0x88..=0x8F;
const VIDEO_STREAM_IDS: core::ops::RangeInclusive<u8> = 0xE0..=0xEF;
// covers the AVS sequence start and profile `typefind::unsupported_codec` looks for
const VIDEO_HEAD_LEN: usize = 16;

fn unsupported_codec(demux: &PsDemuxer, es: &PsElementaryStream) -> Option<&'static str> {
    match (es.stream_id, es.substream_id) {
        (PS_PRIVATE_1, Some(substream))
            if LPCM_SUBSTREAMS.contains(&substream) && demux.lpcm_caps(substream).is_none() =>
        {
            Some("pcm_dvd")
        }
        (stream_id, None) if demux.kind_of_id(stream_id).is_none() => {
            match demux.stream_type(stream_id)? {
                STREAM_TYPE_H265 => Some("hevc"),
                STREAM_TYPE_AAC_LATM => Some("aac_latm"),
                STREAM_TYPE_MPEG4P2 => Some("mpeg4"),
                _ => Some("unknown"),
            }
        }
        // a video stream id names no codec, so an AVS stream there reads as MPEG-2 by default
        (stream_id, _) if VIDEO_STREAM_IDS.contains(&stream_id) => demux
            .video_head(stream_id)
            .and_then(crate::typefind::unsupported_codec),
        _ => None,
    }
}

/// The subpicture streams a probed program stream carries, in discovery order.
/// Separate from [`forwardable_streams`] because the A/V fan-out does not plug
/// them; a caller that wants the subtitle track asks for it.
pub fn subpicture_streams(demux: &PsDemuxer) -> Vec<PsElementaryStream> {
    demux
        .streams()
        .iter()
        .filter(|es| es.kind() == Some(PsStream::SubPicture))
        .copied()
        .collect()
}

/// Multi-output MPEG program stream demuxer: one PS byte stream in, N elementary
/// streams out, one selected [`PsStream`] per output port. The program stream
/// sibling of [`TsDemuxN`](crate::tsdemux::TsDemuxN), driven by
/// `run_source_fanout`.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::psdemux::{PsDemuxN, PsStream};
///
/// let demux = PsDemuxN::new(vec![PsStream::Mpeg2, PsStream::Ac3]);
/// assert_eq!(demux.port_count(), 2);
/// ```
#[derive(Debug)]
pub struct PsDemuxN {
    demux: PsDemuxer,
    /// Port `i` emits this elementary stream.
    ports: Vec<PsStream>,
    selected_streams: Vec<Option<PsElementaryStream>>,
    /// The caps port `i` last announced, so a mid-stream change re-announces
    /// and an unchanged one does not.
    refined: Vec<Option<Caps>>,
    seed_lpcm: Vec<Option<Caps>>,
    bus: Option<BusHandle>,
    collection_posted: bool,
    /// App-driven stream selection: the app names the stream id each port should
    /// carry (port `i` <- selection id `i`). Inert unless `with_stream_select`
    /// wired it.
    stream_select: Option<StreamSelectController>,
    // the last selection, until every stream it names has been seen
    requested_ids: Vec<String>,
    confirmed_ids: Vec<String>,
    emitted: u64,
    /// Stream-start DTS (ns) from the first routed unit, lowered by any later
    /// unit presenting earlier; every port's `Segment` maps it to running time
    /// 0 so A/V stay aligned and a mid-title slice's large PTS does not stall a
    /// paced sink.
    segment: SharedSegment,
    /// Whether port `i` has forwarded the synthesized `.idx` geometry in band
    /// ahead of its first cue (subpicture ports only), the per-port form of
    /// [`PsDemux`]'s `config_sent`.
    config_sent: Vec<bool>,
    held_until_first_stamp: HeldUntilFirstStamp,
    /// Video geometry known before the run, from a probe that already read the
    /// sequence header. A video port otherwise advertises a fixatable `Range`
    /// (the size is unknown until a unit parses) and the solver fixates a range
    /// at its minimum, so the branch would negotiate 16x16 and only reach the
    /// real size later by `CapsChanged`. That is fine on its own, but a fan-in
    /// downstream configures its pads from the solved caps and cannot accept two
    /// inputs of different geometry, so a builder that knows the size states it.
    seed_geometry: Option<SequenceHeader>,
    // the video reframer holds a picture until the next one starts
    held_picture_ns: u64,
    opening: OpeningUnits<PsUnit>,
    seek: DemuxSeek<PsUnit>,
    // the last pts out, which times a unit its PES left unstamped
    last_presented_ns: u64,
    tail: TailRead,
}

impl PsDemuxN {
    /// A demuxer with one output port per entry of `ports`, in port order.
    /// Panics if `ports` is empty (a fan-out needs a port).
    pub fn new(ports: Vec<PsStream>) -> Self {
        assert!(!ports.is_empty(), "PsDemuxN needs at least one output port");
        let selected_streams = alloc::vec![None; ports.len()];
        let refined = alloc::vec![None; ports.len()];
        let seed_lpcm = alloc::vec![None; ports.len()];
        let segment = SharedSegment::new(ports.len());
        let config_sent = alloc::vec![false; ports.len()];
        let seek = DemuxSeek::for_ports(ports.len());
        Self {
            demux: PsDemuxer::new(),
            ports,
            selected_streams,
            refined,
            seed_lpcm,
            bus: None,
            collection_posted: false,
            stream_select: None,
            requested_ids: Vec::new(),
            confirmed_ids: Vec::new(),
            emitted: 0,
            segment,
            config_sent,
            held_until_first_stamp: HeldUntilFirstStamp::default(),
            seed_geometry: None,
            held_picture_ns: 0,
            opening: OpeningUnits::default(),
            seek,
            last_presented_ns: 0,
            tail: TailRead::default(),
        }
    }

    // port `i` carries `selected[i]`, a `None` port the first stream of its kind
    pub fn with_selected_streams(mut self, selected: Vec<Option<PsElementaryStream>>) -> Self {
        assert_eq!(
            selected.len(),
            self.ports.len(),
            "one selection per PsDemuxN port"
        );
        self.selected_streams = selected;
        self
    }

    /// Declare the video geometry a probe already read, so the video port
    /// negotiates at the real size instead of a `Range` placeholder's minimum.
    pub fn with_video_geometry(mut self, geometry: SequenceHeader) -> Self {
        self.seed_geometry = Some(geometry);
        self
    }

    #[cfg(feature = "std")]
    pub(crate) fn with_lpcm_caps<'a>(mut self, caps: impl IntoIterator<Item = &'a Caps>) -> Self {
        for ((port, seed), caps) in self.ports.iter().zip(&mut self.seed_lpcm).zip(caps) {
            if *port == PsStream::Lpcm {
                *seed = Some(caps.clone());
            }
        }
        self
    }

    /// Attach the pipeline bus so the file's `StreamCollection` posts once, the
    /// way [`PsDemux::with_bus`] does.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Make the per-port stream assignment app-selectable, the program stream
    /// sibling of
    /// [`TsDemuxN::with_stream_select`](crate::tsdemux::TsDemuxN::with_stream_select).
    pub fn with_stream_select(mut self, select: StreamSelectController) -> Self {
        self.stream_select = Some(select);
        self
    }

    /// Number of output ports.
    pub fn port_count(&self) -> usize {
        self.ports.len()
    }

    /// Count of frames forwarded across all ports.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn apply_stream_selection(&mut self) {
        // a stream is known only once a packet of it arrives, so the ids are taken at once and wait here
        if let Some(mut ids) = take_selection(self.stream_select.as_ref(), true) {
            ids.truncate(self.ports.len());
            self.requested_ids = ids;
            self.confirmed_ids.clear();
        }
        let active = map_ports(&self.requested_ids, self.ports.len(), |port, id| {
            let Some((es, stream)) = resolve_ps_stream_id(&self.demux, id) else {
                return false;
            };
            if self.ports[port] != stream || self.selected_streams[port] != Some(es) {
                self.ports[port] = stream;
                self.selected_streams[port] = Some(es);
                self.refined[port] = None; // re-emit caps for the new stream
            }
            true
        });
        if active.len() == self.requested_ids.len() {
            self.requested_ids.clear();
        }
        if active.len() > self.confirmed_ids.len() {
            self.confirmed_ids.clone_from(&active);
            confirm_selection(self.bus.as_ref(), active);
        }
    }

    // a port without an app-selected stream carries the first stream of its codec
    fn port_for_stream(&self, es: PsElementaryStream) -> Option<usize> {
        (0..self.ports.len()).position(|port| {
            self.selected_streams[port]
                .or_else(|| first_stream_of_kind(&self.demux, self.ports[port]))
                == Some(es)
        })
    }

    fn post_stream_collection(&mut self) {
        let streams = self.demux.streams().iter();
        post_collection(
            &mut self.collection_posted,
            self.bus.as_ref(),
            "mpegps-0",
            streams.filter_map(|es| PsDemux::es_to_stream(&self.demux, es)),
        );
    }

    // a unit's track is its port
    fn past_opening(&mut self, units: Vec<PsUnit>, ended: bool) -> Vec<PsUnit> {
        if self.opening.is_open() {
            return units;
        }
        let opens = |port: usize| self.ports[port] != PsStream::SubPicture;
        let expected: Vec<u64> = (0..self.ports.len())
            .filter(|&port| opens(port))
            .map(|port| port as u64)
            .collect();
        let place = |u: &PsUnit| {
            let es = PsElementaryStream {
                stream_id: u.stream_id,
                substream_id: u.substream_id,
            };
            let port = self.port_for_stream(es).filter(|&port| opens(port))?;
            let pts_ns = ns_from_90khz(u.pts_90khz)?;
            Some(UnitPlace {
                track: port as u64,
                pts_ns,
                dts_ns: ns_from_90khz(u.dts_90khz).unwrap_or(pts_ns),
            })
        };
        let places = units.iter().filter_map(place).collect();
        self.opening.pass(units, &expected, places, ended)
    }

    /// Route each completed access unit to the port carrying its stream,
    /// emitting that port's opening `CapsChanged` before its first frame and the
    /// sequence header's geometry once it is known.
    async fn route_units(
        &mut self,
        ended: bool,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let units = self.demux.take_units();
        let stamped = self.held_until_first_stamp.pass(units, ended);
        for u in self.past_opening(stamped, ended) {
            let es = PsElementaryStream {
                stream_id: u.stream_id,
                substream_id: u.substream_id,
            };
            let Some(port) = self.port_for_stream(es) else {
                continue; // a stream no selected port carries
            };
            if let Some(presented_ns) = ns_from_90khz(u.pts_90khz) {
                self.seek
                    .note_track_unit(u64::from(u.stream_id), presented_ns);
                self.last_presented_ns = presented_ns;
            }
            // a parser times the frames after a stamped one, and a seek that starts at any other has nothing to count from
            let is_video = matches!(self.ports[port], PsStream::Mpeg2 | PsStream::H264);
            let resync_point =
                unit_is_keyframe(self.ports[port], &u.data) && (is_video || u.pts_90khz.is_some());
            let decode_ns = ns_from_90khz(u.dts_90khz).unwrap_or(self.last_presented_ns);
            let admitted =
                self.seek
                    .admit_reordered(port, self.last_presented_ns, decode_ns, resync_point, u);
            self.send_admitted(port, admitted, out).await?;
        }
        Ok(())
    }

    async fn send_admitted(
        &mut self,
        port: usize,
        admitted: Admitted<PsUnit>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seek_segment) = admitted.segment {
            self.segment.restart_at(seek_segment);
        }
        for u in admitted {
            self.emit_unit(port, u, out).await?;
        }
        Ok(())
    }

    async fn emit_unit(
        &mut self,
        port: usize,
        u: PsUnit,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let kind = self.ports[port];
        let presented_ns = ns_from_90khz(u.pts_90khz);
        let decoded_ns = ns_from_90khz(u.dts_90khz).or(presented_ns);
        let first_unit_ns = decoded_ns.unwrap_or(self.held_until_first_stamp.opening_ns());
        let opening_start_ns = self.opening.segment_start_ns(first_unit_ns);
        let pts_ns = presented_ns.unwrap_or(FrameTiming::PTS_NONE);
        let dts_ns = decoded_ns.unwrap_or(FrameTiming::DTS_NONE);
        if self.refined[port].is_none() {
            // LPCM already has a concrete layout from this unit. Seeded
            // video ports announce the fixed geometry negotiated at startup.
            let caps = u
                .lpcm
                .map(DvdLpcmFormat::caps)
                .or_else(|| self.port_output_caps(port))
                .ok_or(G2gError::CapsMismatch)?;
            out.push_to(port, PipelinePacket::CapsChanged(caps.clone()))
                .await?;
            self.refined[port] = Some(caps);
        }
        self.segment
            .send_before_unit(port, opening_start_ns, presented_ns, 0, out)
            .await?;
        // A subpicture port opens on the same synthesized `.idx` the single
        // output demuxer sends, so a fan-out subtitle branch renders on the
        // video's geometry rather than the decoder's default.
        if kind == PsStream::SubPicture && !self.config_sent[port] {
            if let Some(blob) = idx_config_blob(&self.demux) {
                self.config_sent[port] = true;
                let frame = config_frame(blob, pts_ns, self.emitted);
                self.emitted += 1;
                out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
            }
        }
        if let Some(seq) = u.sequence {
            self.held_picture_ns = crate::compositor::frame_period_ns(seq.framerate_q16);
        }
        if let Some(caps) = u.refined_caps(kind) {
            if self.refined[port].as_ref() != Some(&caps) {
                out.push_to(port, PipelinePacket::CapsChanged(caps.clone()))
                    .await?;
                self.refined[port] = Some(caps);
            }
        }
        let duration_ns = u.duration_ns(kind);
        let keyframe = unit_is_keyframe(kind, &u.data);
        let frame = Frame::from_system_bytes(
            u.data,
            FrameTiming {
                pts_ns,
                dts_ns,
                duration_ns,
                keyframe,
                ..FrameTiming::default()
            },
            self.emitted,
        );
        self.emitted += 1;
        out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }
}

impl MultiOutputElement for PsDemuxN {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&PsDemux::input_caps())
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(PsDemux::input_caps()))
    }

    /// Declare each port's elementary-stream caps, so the solver negotiates each
    /// branch against its codec at startup. `None` for an out-of-range port.
    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        let stream = *self.ports.get(port)?;
        Some(
            self.seed_lpcm[port]
                .as_ref()
                .filter(|_| stream == PsStream::Lpcm)
                .cloned()
                .or_else(|| PsDemux::refined_video_caps(stream, self.seed_geometry))
                .unwrap_or_else(|| PsDemux::output_caps(stream)),
        )
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        absolute_caps
            .intersect(&PsDemux::input_caps())
            .map(|_| ConfigureOutcome::Accepted)
    }

    fn configure_liveness(&mut self, live: bool) {
        self.opening.configure_liveness(live);
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn query_duration(&self) -> Option<u64> {
        self.seek.duration_ns()
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            self.seek.hold_at_segment_end().await;
            if !self.tail.in_flight() {
                self.seek.poll_request();
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self.tail.takes_bytes(&self.seek, slice) {
                        return Ok(());
                    }
                    self.demux.push_data(slice);
                    if self.bus.is_some() {
                        self.post_stream_collection();
                    }
                    self.apply_stream_selection();
                    self.route_units(false, out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                PipelinePacket::Flush => {
                    if self.tail.takes_flush() {
                        return Ok(());
                    }
                    let forward = self.seek.on_flush();
                    self.opening.flush();
                    self.demux = self.demux.after_flush();
                    self.held_until_first_stamp = HeldUntilFirstStamp::default();
                    if !forward {
                        return Ok(());
                    }
                    for port in 0..self.ports.len() {
                        self.config_sent[port] = false;
                        out.push_to(port, PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Segment(seg) => {
                    for port in 0..self.ports.len() {
                        out.push_to(port, PipelinePacket::Segment(seg)).await?;
                    }
                }
                PipelinePacket::Eos => {
                    if let Some(tail) = self.tail.take_tail(&self.seek) {
                        self.seek
                            .set_stream_end_ns(latest_pts_90khz(&tail).map(ticks_90khz_to_ns));
                        return Ok(());
                    }
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input() || self.tail.in_flight())
                        .await?
                    {
                        return Ok(());
                    }
                    self.demux.flush()?;
                    self.route_units(true, out).await?;
                    for port in 0..self.ports.len() {
                        let last = self.seek.admit_end(port);
                        self.send_admitted(port, last, out).await?;
                    }
                    self.seek
                        .end_ports_and_wait_for_seek(self.ports.len(), out)
                        .await?;
                    self.seek.poll_request();
                }
                // The input's (byte-stream) CapsChanged is consumed: each port
                // defines its own caps, announced per port above.
                PipelinePacket::CapsChanged(_) => {}
                tags @ PipelinePacket::Tags { .. } => push_to_every_port(tags, out).await?,
                // future PipelinePacket variants: no-op.
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        &[]
    }

    fn set_property(&mut self, _name: &str, _value: PropValue) -> Result<(), PropError> {
        Err(PropError::Unknown)
    }

    fn get_property(&self, _name: &str) -> Option<PropValue> {
        None
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::buffered(self.held_picture_ns, Some(self.held_picture_ns))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unstamped_unit_has_no_pts() {
        use crate::audioframe::test_frames::mp3_frame;
        const MPEG_AUDIO_STREAM_ID: u8 = 0xC0;
        // an MPEG-2 pack header with a zero SCR, its marker bits set, and no stuffing
        const PACK_HEADER: [u8; 14] = [
            0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8,
        ];
        const STAMP_90KHZ: u64 = 90_000;
        let packet = |pts_90khz: Option<u64>, frame: &[u8]| {
            let mut packet = PACK_HEADER.to_vec();
            packet.extend(crate::mpegts::pes_header(
                MPEG_AUDIO_STREAM_ID,
                frame.len(),
                pts_90khz,
                None,
            ));
            packet.extend_from_slice(frame);
            packet
        };
        let frames = [
            mp3_frame(false, 1),
            mp3_frame(false, 2),
            mp3_frame(false, 3),
        ];
        let stream = [
            packet(None, &frames[0]),
            packet(Some(STAMP_90KHZ), &frames[1]),
            packet(None, &frames[2]),
        ]
        .concat();
        let sink = crate::testutil::run(
            &mut PsDemux::new().with_stream(PsStream::Mp2),
            &Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegPs,
            },
            &[&stream],
        );
        let stamp_ns = ns_from_90khz(Some(STAMP_90KHZ)).unwrap();
        let timed: Vec<(Vec<u8>, u64)> = sink
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => Some((
                    frame.domain.as_system_slice()?.to_vec(),
                    frame.timing.pts_ns,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            timed,
            [
                (frames[0].clone(), FrameTiming::PTS_NONE),
                (frames[1].clone(), stamp_ns),
                (frames[2].clone(), FrameTiming::PTS_NONE),
            ]
        );
        let opening = sink.packets.iter().find_map(|packet| match packet {
            PipelinePacket::Segment(segment) => Some(*segment),
            _ => None,
        });
        assert_eq!(
            opening.map(|segment| segment.start),
            Some(stamp_ns),
            "the unit ahead of the first timestamp opens the stream where the stamp does"
        );
    }

    #[test]
    fn a_dts_above_the_pts_is_dropped() {
        const PTS_90KHZ: u64 = 90_000;
        let es = [0, 0, 1, 0x00];
        let packet = |dts_90khz: u64| {
            let mut packet =
                crate::mpegts::pes_header(0xE0, es.len(), Some(PTS_90KHZ), Some(dts_90khz));
            packet.extend_from_slice(&es);
            packet
        };
        let below = PTS_90KHZ - 3_000;
        assert_eq!(ps_pes_payload(&packet(below)).1, Some(below));
        assert_eq!(ps_pes_payload(&packet(PTS_90KHZ + 3_000)).1, None);
    }
}
