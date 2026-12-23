// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! FLAC stream parser element (`flacparse`): a native `.flac` byte
//! stream in (`Caps::Audio{Flac}`, arbitrary chunks from `filesrc`),
//! frame-aligned FLAC out. The audio sibling of the re-framing `h264parse`:
//! FLAC frames carry no length field, so a byte stream must be split by frame
//! sync before a decoder can consume it (Matroska hands over whole frames, a
//! bare `.flac` file does not).
//!
//! An ID3v2 tag ahead of the stream is skipped. The stream opens with the
//! `fLaC` marker and metadata blocks; STREAMINFO
//! (the mandatory first block) provides the concrete sample rate / channels
//! for the refined `CapsChanged`. The whole header (marker through the last
//! metadata block) is forwarded in-band as the first `DataFrame`, the
//! `fLaC`-prefixed extradata convention `ffmpegaudiodec` and the
//! Matroska `CodecPrivate` path already share. Frames are then split on the
//! 14-bit sync code, each candidate validated by parsing the whole frame
//! header and checking its CRC-8 (audio bytes alias the sync pattern, so an
//! unvalidated sync would mis-split). A frame ends at the next validated sync
//! whose number follows the current frame's or that closes a valid CRC-16, and a
//! last frame failing its CRC-16 is dropped. PTS / duration accumulate from each
//! header's block size, so the emitted timeline is sample-accurate. A `Segment`
//! also ends the last frame, and a `fLaC` header after it (a chained Ogg link)
//! is forwarded again and re-announces the caps if they changed.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::runtime::{ElementSeekRoute, SeekController};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    AsyncElement, AudioFormat, BusHandle, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata,
    FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, Tag, TagList,
    TagScope,
};

use crate::demuxseek::DemuxSeek;
use crate::flactag::{metadata_blocks, FLAC_MARKER};
use crate::frame_clock::FrameClock;
use crate::id3::LeadingId3v2;
use crate::mpegcrc::crc16_update;
use crate::streamtags::announced;
use crate::vorbiscomment::{
    parse_comment_body, parse_flac_picture, FLAC_COMMENT_BLOCK_TYPE, FLAC_PICTURE_BLOCK_TYPE,
};

/// Sample rate / channel count out of the mandatory STREAMINFO block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamInfo {
    pub(crate) sample_rate: u32,
    pub(crate) channels: u8,
    #[cfg(feature = "std")]
    pub(crate) bits_per_sample: u8,
}

/// A validated frame header at a sync candidate: the frame's per-channel
/// sample count (its block size).
#[derive(Debug)]
pub(crate) struct FrameHeader {
    pub(crate) block_size: u32,
    // the coded frame number, or the first sample's number for variable block sizes
    number: u64,
    variable_block_size: bool,
}

impl FrameHeader {
    fn next_number(&self) -> u64 {
        if self.variable_block_size {
            self.number.saturating_add(u64::from(self.block_size))
        } else {
            self.number.saturating_add(1)
        }
    }

    // a fixed-size stream can end on a shorter frame, so the lost frames are as long as this one
    fn samples_lost_before(&self, next: &Self) -> u64 {
        let lost = next.number.saturating_sub(self.next_number());
        if self.variable_block_size {
            lost
        } else {
            lost.saturating_mul(u64::from(self.block_size))
        }
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::flacparse::FlacParse;
///
/// let parser = FlacParse::new();
/// assert_eq!(parser.frames_emitted(), 0);
/// ```
pub struct FlacParse {
    configured: bool,
    /// Unconsumed input bytes (the header until complete, then frame data from
    /// the current frame's sync).
    buf: Vec<u8>,
    id3v2: LeadingId3v2,
    info: Option<StreamInfo>,
    /// How many `fLaC` header blocks have been emitted downstream.
    headers_sent: u64,
    header_scanned_to: usize,
    buf_offset: u64,
    clock: FrameClock,
    last_frame: Option<FrameHeader>,
    // a seek re-reads the file from its start and drops the frames before the target
    seek: DemuxSeek<Frame>,
    sequence: u64,
    bus: Option<BusHandle>,
    tags: TagList,
}

impl Default for FlacParse {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for FlacParse {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FlacParse")
            .field("buffered", &self.buf.len())
            .field("headers_sent", &self.headers_sent)
            .field("sequence", &self.sequence)
            .finish()
    }
}

impl FlacParse {
    pub fn new() -> Self {
        Self {
            configured: false,
            buf: Vec::new(),
            id3v2: LeadingId3v2::default(),
            header_scanned_to: 0,
            info: None,
            headers_sent: 0,
            buf_offset: 0,
            clock: FrameClock::default(),
            last_frame: None,
            seek: DemuxSeek::default(),
            sequence: 0,
            bus: None,
            tags: TagList::new(),
        }
    }

    // the stream's comments and pictures reach the application as a `BusMessage::Tag`
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    // the comments and pictures of the latest header, empty until one is parsed
    pub fn tags(&self) -> &TagList {
        &self.tags
    }

    /// Count of frames emitted (excluding the in-band header blocks).
    pub fn frames_emitted(&self) -> u64 {
        self.sequence.saturating_sub(self.headers_sent)
    }

    fn flac_caps(&self) -> Caps {
        let (channels, sample_rate) = self
            .info
            .map(|i| (i.channels, i.sample_rate))
            .unwrap_or((0, 0));
        Caps::Audio {
            format: AudioFormat::Flac,
            channels,
            sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    async fn emit(&mut self, data: Vec<u8>, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let start_offset = self.buf_offset;
        self.buf_offset += data.len() as u64;
        let is_audio_frame = !data.starts_with(FLAC_MARKER);
        let (pts_ns, duration_ns) = match (self.info, parse_frame_header(&data)) {
            (Some(info), Some(h)) if info.sample_rate > 0 => {
                let block_size = u64::from(h.block_size);
                if let Some(last) = &self.last_frame {
                    self.clock.skip_samples(last.samples_lost_before(&h));
                }
                self.last_frame = Some(h);
                let pts = self
                    .clock
                    .frame_pts(start_offset, block_size, info.sample_rate);
                (pts, ticks_to_ns(block_size, info.sample_rate))
            }
            // The header block (no frame header) rides at time zero.
            _ => {
                self.last_frame = None;
                (0, 0)
            }
        };
        let frame = Frame::from_system_bytes(
            data,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns,
                ..FrameTiming::default()
            },
            self.sequence,
        );
        self.sequence += 1;
        if !is_audio_frame {
            out.push(PipelinePacket::DataFrame(frame)).await?;
            return Ok(());
        }
        // every FLAC frame decodes on its own
        crate::compressed_audio_passthrough::push_admitted(
            self.seek.admit(0, pts_ns, true, frame),
            out,
        )
        .await
    }

    fn drop_junk(&mut self, len: usize) {
        self.buf.drain(..len);
        self.buf_offset += len as u64;
    }

    // the last frame ends at the end of the stream, not at a next sync
    async fn flush_last_frame(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        self.drain(out).await?;
        if self.headers_sent > 0 && parse_frame_header(&self.buf).is_some() && crc16(&self.buf) == 0
        {
            let tail = core::mem::take(&mut self.buf);
            self.emit(tail, out).await?;
        }
        Ok(())
    }

    // false while the header is still arriving
    async fn take_header(&mut self, out: &mut dyn OutputSink) -> Result<bool, G2gError> {
        let Some(header_len) = complete_header_len(&self.buf, &mut self.header_scanned_to)? else {
            return Ok(false);
        };
        let caps_before = self.info.map(|_| self.flac_caps());
        self.info = Some(parse_streaminfo(&self.buf[..header_len]).ok_or(G2gError::CapsMismatch)?);
        let caps = self.flac_caps();
        if caps_before.as_ref() != Some(&caps) {
            out.push(PipelinePacket::CapsChanged(caps)).await?;
        }
        let tags = header_tags(&self.buf[..header_len])?;
        if tags != self.tags {
            self.tags = tags;
            if let Some(tags) = announced(self.tags.clone(), TagScope::Stream, self.bus.as_ref()) {
                out.push(tags).await?;
            }
        }
        let header: Vec<u8> = self.buf.drain(..header_len).collect();
        self.headers_sent += 1;
        self.emit(header, out).await?;
        Ok(true)
    }

    /// Consume as much of `buf` as is settled: the header once its last
    /// metadata block is complete, then every frame whose end (the next
    /// validated sync) has arrived.
    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let skipped = self.id3v2.skip(&mut self.buf, false);
        self.buf_offset += skipped.dropped as u64;
        if !skipped.payload_reached {
            return Ok(());
        }
        if self.headers_sent == 0 && !self.take_header(out).await? {
            return Ok(());
        }
        // Frames: buf starts at the current frame's sync; emit each frame whose
        // end (the next validated sync) is in the buffer.
        loop {
            // A chained Ogg link or a re-read after a flush re-sends the header in-band,
            // and ffmpeg's FLV muxer writes it again behind the last frame.
            if self.buf.starts_with(FLAC_MARKER) {
                if !self.take_header(out).await? {
                    return Ok(());
                }
                continue;
            }
            if parse_frame_header(&self.buf).is_none() {
                // Not at a frame start: a header still arriving waits, junk is skipped.
                if self.buf.len() < MAX_FRAME_HEADER_LEN {
                    return Ok(());
                }
                self.drop_junk(next_sync_candidate(&self.buf));
                continue;
            }
            match frame_end(&self.buf) {
                Some(FrameEnd::Next(end)) => {
                    let frame: Vec<u8> = self.buf.drain(..end).collect();
                    self.emit(frame, out).await?;
                }
                Some(FrameEnd::SuccessorLost(end)) => {
                    self.drop_junk(end);
                }
                None if self.buf.len() <= MAX_FRAME_LEN => return Ok(()),
                None => {
                    self.drop_junk(next_sync_candidate(&self.buf));
                }
            }
        }
    }
}

fn header_tags(header: &[u8]) -> Result<TagList, G2gError> {
    let blocks = metadata_blocks(header).ok_or(G2gError::CapsMismatch)?;
    Ok(blocks
        .iter()
        .flat_map(|block| -> Vec<Tag> {
            match block.kind {
                FLAC_COMMENT_BLOCK_TYPE => parse_comment_body(block.body).tags().to_vec(),
                FLAC_PICTURE_BLOCK_TYPE => parse_flac_picture(block.body).into_iter().collect(),
                _ => Vec::new(),
            }
        })
        .collect())
}

/// Byte length of the complete `fLaC` header (marker + all metadata blocks), or
/// `None` while it is still arriving. `Err` when the stream does not open with
/// the marker (not a FLAC stream: fail loud, not silent). Shared with
/// [`crate::flactag`], which rewrites one of those metadata blocks.
pub(crate) fn complete_header_len(
    buf: &[u8],
    scanned_to: &mut usize,
) -> Result<Option<usize>, G2gError> {
    if buf.len() < 4 {
        return Ok(None);
    }
    if &buf[..4] != b"fLaC" {
        return Err(G2gError::CapsMismatch);
    }
    let mut at = (*scanned_to).max(4);
    loop {
        let Some(block) = buf.get(at..at + 4) else {
            *scanned_to = at;
            return Ok(None);
        };
        let last = block[0] & 0x80 != 0;
        let len = u32::from_be_bytes([0, block[1], block[2], block[3]]) as usize;
        let block_end = at.checked_add(4 + len).ok_or(G2gError::CapsMismatch)?;
        if last && block_end <= buf.len() {
            *scanned_to = 0;
            return Ok(Some(block_end));
        }
        if last {
            *scanned_to = at;
            return Ok(None);
        }
        at = block_end;
    }
}

pub(crate) const STREAMINFO_LEN: usize = 34;
pub(crate) const STREAMINFO_BLOCK_TYPE: u8 = 0;
const LAST_METADATA_BLOCK: u8 = 0x80;

// the STREAMINFO block body of a native `fLaC` header, `None` when its first block is not a whole STREAMINFO
pub(crate) fn streaminfo_body(header: &[u8]) -> Option<&[u8]> {
    let block = header.get(4..)?;
    if block.first()? & 0x7F != STREAMINFO_BLOCK_TYPE {
        return None;
    }
    block.get(4..4 + STREAMINFO_LEN)
}

// a native `fLaC` header holding `streaminfo` as its only metadata block, `None` when `streaminfo` is not a whole block body
pub(crate) fn native_header_from_streaminfo(streaminfo: &[u8]) -> Option<Vec<u8>> {
    if streaminfo.len() != STREAMINFO_LEN {
        return None;
    }
    let mut header = Vec::from(*FLAC_MARKER);
    header.push(LAST_METADATA_BLOCK | STREAMINFO_BLOCK_TYPE);
    header.extend_from_slice(&(STREAMINFO_LEN as u32).to_be_bytes()[1..]);
    header.extend_from_slice(streaminfo);
    Some(header)
}

/// Sample rate / channels out of the header's STREAMINFO block (type 0, the
/// mandatory first metadata block). `None` if absent or malformed. Shared with
/// the Ogg-FLAC mapping in [`crate::ogg`] (its first packet embeds this header).
pub(crate) fn parse_streaminfo(header: &[u8]) -> Option<StreamInfo> {
    let body = streaminfo_body(header)?;
    // 20-bit sample rate at byte 10, then 3 bits of channels-1 and 5 of bits per sample-1.
    let sample_rate =
        (u32::from(body[10]) << 12) | (u32::from(body[11]) << 4) | (u32::from(body[12]) >> 4);
    let channels = ((body[12] >> 1) & 0x07) + 1;
    (sample_rate > 0).then_some(StreamInfo {
        sample_rate,
        channels,
        #[cfg(feature = "std")]
        bits_per_sample: (((body[12] & 0x01) << 4) | (body[13] >> 4)) + 1,
    })
}

/// CRC-8 (polynomial 0x07, init 0), the FLAC frame-header checksum.
pub(crate) fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

// the FLAC frame footer checksum starts from zero
const FLAC_CRC16_POLYNOMIAL: u16 = 0x8005;

pub(crate) fn crc16(data: &[u8]) -> u16 {
    data.iter()
        .fold(0, |crc, &b| crc16_update(FLAC_CRC16_POLYNOMIAL, crc, b))
}

/// Parse and validate a FLAC frame header at the start of `data`: the 14-bit
/// sync code, the fixed fields (rejecting reserved values), the UTF-8-coded
/// frame/sample number, the optional block-size / sample-rate bytes, and the
/// trailing CRC-8 over all of it. `None` unless everything checks out, so an
/// audio byte pair that aliases the sync pattern cannot mis-split a frame.
/// Shared with [`crate::oggdemux`], which times Ogg-FLAC packets by block size.
pub(crate) fn parse_frame_header(data: &[u8]) -> Option<FrameHeader> {
    let b1 = *data.get(1)?;
    let variable_block_size = b1 & 0x01 != 0;
    // 14 sync bits (0b11111111_111110) and the reserved bit after them.
    if data[0] != 0xFF || b1 & 0xFC != 0xF8 || b1 & 0x02 != 0 {
        return None;
    }
    let b2 = *data.get(2)?;
    let bs_code = b2 >> 4;
    let sr_code = b2 & 0x0F;
    if bs_code == 0 || sr_code == 15 {
        return None; // reserved / invalid
    }
    let b3 = *data.get(3)?;
    let channel_assignment = b3 >> 4;
    let sample_size_code = (b3 >> 1) & 0x07;
    // FLAC 1.4 defines sample size code 7 as 32 bits per sample
    if channel_assignment > 10 || sample_size_code == 3 || b3 & 1 != 0 {
        return None; // reserved
    }
    // UTF-8-style coded frame/sample number (1..=7 bytes).
    let mut at = 4usize;
    let first = *data.get(at)?;
    let extra = match first.leading_ones() {
        0 => 0,
        n @ 2..=7 => n as usize - 1,
        _ => return None, // 0b10xxxxxx or 0xFF: not a valid first byte
    };
    at += 1;
    // a multi-byte first byte spends its leading ones plus a zero on the length
    let first_value_mask = if extra == 0 {
        0x7F
    } else {
        0x7F >> (extra + 1)
    };
    let mut number = u64::from(first & first_value_mask);
    for _ in 0..extra {
        let continuation = *data.get(at)?;
        if continuation & 0xC0 != 0x80 {
            return None;
        }
        number = (number << 6) | u64::from(continuation & 0x3F);
        at += 1;
    }
    // Explicit block-size / sample-rate bytes when the codes call for them.
    let block_size = match bs_code {
        1 => 192,
        2..=5 => 576u32 << (bs_code - 2),
        6 => {
            let v = u32::from(*data.get(at)?);
            at += 1;
            v + 1
        }
        7 => {
            let v = (u32::from(*data.get(at)?) << 8) | u32::from(*data.get(at + 1)?);
            at += 2;
            v + 1
        }
        _ => 256u32 << (bs_code - 8),
    };
    match sr_code {
        12 => at += 1,
        13 | 14 => at += 2,
        _ => {}
    }
    let crc = *data.get(at)?;
    (crc8(&data[..at]) == crc).then_some(FrameHeader {
        block_size,
        number,
        variable_block_size,
    })
}

// FLAC frame headers are at most 16 bytes: 4 fixed, a 7-byte coded number, 2 + 2 optional, a CRC-8
const MAX_FRAME_HEADER_LEN: usize = 16;
// 65535 samples of 8 channels at 33 bits is about 2.2 MB
const MAX_FRAME_LEN: usize = 1 << 22;

// bytes before the next possible frame sync after the first byte, keeping a trailing 0xFF
fn next_sync_candidate(data: &[u8]) -> usize {
    (1..data.len())
        .find(|&at| data[at] == 0xFF && data.get(at + 1).is_none_or(|b| b & 0xFC == 0xF8))
        .unwrap_or(data.len())
}

enum FrameEnd {
    // the next validated sync follows in number or closes a frame whose CRC-16 passes, or a stream header follows
    Next(usize),
    // the frame after next follows, past a successor whose header is corrupt
    SuccessorLost(usize),
}

fn frame_end(data: &[u8]) -> Option<FrameEnd> {
    let header = parse_frame_header(data)?;
    let next_number = header.next_number();
    let after_next = (!header.variable_block_size).then(|| next_number.saturating_add(1));
    let mut crc_before = crc16(&data[..1]);
    let mut corrupt_successor_seen = false;
    let mut at = 1;
    while at + 1 < data.len() {
        let sync = data[at] == 0xFF && data[at + 1] & 0xFC == 0xF8;
        if crc_before == 0 && data[at..].starts_with(FLAC_MARKER) {
            return Some(FrameEnd::Next(at));
        }
        match sync.then(|| parse_frame_header(&data[at..])) {
            Some(Some(next)) if next.number == next_number || crc_before == 0 => {
                return Some(FrameEnd::Next(at));
            }
            Some(Some(next)) if corrupt_successor_seen && after_next == Some(next.number) => {
                return Some(FrameEnd::SuccessorLost(at));
            }
            Some(None) if crc_before == 0 => corrupt_successor_seen = true,
            _ => {}
        }
        crc_before = crc16_update(FLAC_CRC16_POLYNOMIAL, crc_before, data[at]);
        at += 1;
    }
    None
}

const PARSED_FORMATS: &[AudioFormat] = &[AudioFormat::Flac];

impl AsyncElement for FlacParse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    // the runner wires it only when a byte source feeds the parser directly
    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        crate::compressed_audio_passthrough::require_format(PARSED_FORMATS, upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(crate::compressed_audio_passthrough::passthrough_caps(
            PARSED_FORMATS,
        ))
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        crate::compressed_audio_passthrough::require_format(PARSED_FORMATS, absolute_caps)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "FLAC parser",
            "Codec/Parser/Audio",
            "Splits a native FLAC stream into frames and refines caps",
            crate::AARON_BOXER,
        )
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
            self.seek.hold_at_segment_end().await;
            self.seek.poll_request();
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.clock.note_chunk(
                        self.buf_offset,
                        self.buf_offset + self.buf.len() as u64,
                        &frame.timing,
                    );
                    self.buf.extend_from_slice(slice);
                    self.drain(out).await?;
                }
                PipelinePacket::Eos => {
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input())
                        .await?
                    {
                        return Ok(());
                    }
                    self.flush_last_frame(out).await?;
                    let last_frame = self.seek.admit_last_unit(0, self.clock.counted_ns());
                    crate::compressed_audio_passthrough::push_admitted(last_frame, out).await?;
                    self.seek.end_and_wait_for_seek(out).await?;
                }
                // The previous stream's last frame goes out ahead of a new segment
                // (a chained Ogg link).
                PipelinePacket::Segment(segment) => {
                    self.flush_last_frame(out).await?;
                    self.clock.note_segment(&segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                PipelinePacket::Flush => {
                    // our own seek re-reads the file from its start, the ID3v2 tag included
                    if self.seek.dropping_input() {
                        self.id3v2 = LeadingId3v2::default();
                    }
                    let forward = self.seek.on_flush();
                    self.buf.clear();
                    self.header_scanned_to = 0;
                    self.clock.reset();
                    self.last_frame = None;
                    if forward {
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::CapsChanged(_) => {}
                gap @ PipelinePacket::Gap { .. } => {
                    self.flush_last_frame(out).await?;
                    out.push(gap).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for FlacParse {
    fn pad_templates() -> Vec<PadTemplate> {
        crate::compressed_audio_passthrough::pad_templates(PARSED_FORMATS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{flac_block, flac_streaminfo, run, PADDING_TYPE, STREAMINFO_TYPE};
    use crate::vorbiscomment::{flac_picture_body, vorbis_comment};

    // two channels of 192 16-bit samples at 44.1 kHz, each channel one CONSTANT subframe of zero
    fn constant_frame(number: u8) -> Vec<u8> {
        const BLOCK_SIZE_192_AT_44_1_KHZ: u8 = 0x19;
        const STEREO_16_BIT: u8 = 0x18;
        const CONSTANT_ZERO_SUBFRAME: [u8; 3] = [0, 0, 0];
        let mut frame = alloc::vec![
            0xFF,
            0xF8,
            BLOCK_SIZE_192_AT_44_1_KHZ,
            STEREO_16_BIT,
            number
        ];
        frame.push(crc8(&frame));
        frame.extend(CONSTANT_ZERO_SUBFRAME);
        frame.extend(CONSTANT_ZERO_SUBFRAME);
        frame.extend(crc16(&frame).to_be_bytes());
        frame
    }

    fn header() -> Vec<u8> {
        let mut stream = Vec::from(*FLAC_MARKER);
        stream.extend(flac_block(STREAMINFO_TYPE, true, &flac_streaminfo()));
        stream
    }

    fn frame_numbers(stream: &[u8]) -> Vec<u8> {
        let caps = Caps::Audio {
            format: AudioFormat::Flac,
            channels: 0,
            sample_rate: 0,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let sink = run(&mut FlacParse::new(), &caps, &[stream]);
        sink.packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
                _ => None,
            })
            .filter(|bytes| parse_frame_header(bytes).is_some())
            .map(|bytes| bytes[4])
            .collect()
    }

    #[test]
    fn a_header_arriving_in_pieces_resumes_its_block_walk() {
        const EMPTY_BLOCKS: usize = 100;
        let mut stream = Vec::from(*FLAC_MARKER);
        stream.extend(flac_block(STREAMINFO_TYPE, false, &flac_streaminfo()));
        for _ in 1..EMPTY_BLOCKS {
            stream.extend(flac_block(PADDING_TYPE, false, &[]));
        }
        stream.extend(flac_block(PADDING_TYPE, true, &[]));
        let mut scanned_to = 0;
        for end in 1..stream.len() {
            assert_eq!(
                complete_header_len(&stream[..end], &mut scanned_to),
                Ok(None)
            );
        }
        let last_block_header = stream.len() - 4;
        assert_eq!(scanned_to, last_block_header);
        assert_eq!(
            complete_header_len(&stream, &mut scanned_to),
            Ok(Some(stream.len()))
        );
        assert_eq!(scanned_to, 0);
    }

    #[test]
    fn a_32_bit_frame_header_parses() {
        const BLOCK_SIZE_192_AT_44_1_KHZ: u8 = 0x19;
        const STEREO_32_BIT: u8 = 0x1E;
        let mut header = alloc::vec![0xFF, 0xF8, BLOCK_SIZE_192_AT_44_1_KHZ, STEREO_32_BIT, 0];
        header.push(crc8(&header));
        let parsed = parse_frame_header(&header).expect("sample size code 7 is 32 bits");
        assert_eq!(parsed.block_size, 192);
    }

    #[test]
    fn junk_ahead_of_the_first_frame_is_skipped() {
        let mut stream = header();
        stream.extend([0x01; MAX_FRAME_HEADER_LEN * 2]);
        for number in 0..3 {
            stream.extend(constant_frame(number));
        }
        assert_eq!(frame_numbers(&stream), [0, 1, 2]);
    }

    #[test]
    fn a_header_behind_a_frame_ends_it() {
        let frames = [0, 1, 2].map(constant_frame).concat();
        let stream = [header(), frames, header()].concat();
        assert_eq!(frame_numbers(&stream), [0, 1, 2]);
        let next_stream = [stream, constant_frame(0)].concat();
        assert_eq!(frame_numbers(&next_stream), [0, 1, 2, 0]);
    }

    #[test]
    fn a_frame_whose_successor_header_is_corrupt_is_dropped_with_it() {
        const HEADER_CRC8_AT: usize = 5;
        let mut stream = header();
        stream.extend(constant_frame(0));
        let mut corrupt = constant_frame(1);
        corrupt[HEADER_CRC8_AT] ^= 1;
        stream.extend(corrupt);
        for number in 2..5 {
            stream.extend(constant_frame(number));
        }
        assert_eq!(frame_numbers(&stream), [2, 3, 4]);
    }

    #[test]
    fn reads_the_header_comments_and_pictures() {
        let png = b"\x89PNG";
        let comments: TagList = [Tag::Title("Sine".into())].into_iter().collect();
        let mut stream = Vec::from(*FLAC_MARKER);
        stream.extend(flac_block(STREAMINFO_TYPE, false, &flac_streaminfo()));
        stream.extend(flac_block(
            FLAC_COMMENT_BLOCK_TYPE,
            false,
            &vorbis_comment(&[], b"g2g", &comments),
        ));
        stream.extend(flac_block(
            FLAC_PICTURE_BLOCK_TYPE,
            true,
            &flac_picture_body("image/png", png),
        ));
        let mut parser = FlacParse::new();
        let caps = Caps::Audio {
            format: AudioFormat::Flac,
            channels: 0,
            sample_rate: 0,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        run(&mut parser, &caps, &[&stream]);
        assert_eq!(
            parser.tags().tags(),
            &[
                Tag::Title("Sine".into()),
                Tag::Image {
                    codec: g2g_core::VideoCodec::Png,
                    data: png.to_vec()
                }
            ]
        );
    }
}
