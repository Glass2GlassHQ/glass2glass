// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::{ElementSeekRoute, SeekController};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, CapsConstraint, ChannelLayout, ConfigureOutcome,
    ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
};

use crate::audioframe::SyncFrameHeader;
use crate::compressed_audio_passthrough::{pad_templates, passthrough_caps, require_format};
use crate::riff::{read_u16, read_u32};
use crate::syncframeparser::{AudioFrameHeader, SyncFrameParser};

const BLOCK_MAGIC: &[u8; 4] = b"wvpk";
const BLOCK_HEADER_LEN: usize = 32;
// a block's size field leaves out the magic and itself
const UNCOUNTED_LEN: usize = 8;
const MAX_BLOCK_LEN: usize = 1024 * 1024;
const VERSIONS: core::ops::RangeInclusive<u16> = 0x402..=0x410;

const VERSION_OFFSET: usize = 8;
// the bits of the first sample's number above its 32-bit field
const FIRST_SAMPLE_HIGH_OFFSET: usize = 10;
const FIRST_SAMPLE_OFFSET: usize = 16;
const SAMPLES_OFFSET: usize = 20;
const FLAGS_OFFSET: usize = 24;
const CHECKSUM_OFFSET: usize = 28;

const FLAG_MONO: u32 = 1 << 2;
const FLAG_FIRST_BLOCK: u32 = 1 << 11;
const FLAG_LAST_BLOCK: u32 = 1 << 12;
const FLAG_DSD: u32 = 1 << 31;
const RATE_SHIFT: u32 = 23;
const RATE_MASK: u32 = 0x0F;

// indexed by the rate field of the flags, whose last value means the rate is in a metadata sub-block
const SAMPLE_RATES_HZ: [u32; 15] = [
    6_000, 8_000, 9_600, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000,
    88_200, 96_000, 192_000,
];

#[derive(Debug, Clone, Copy)]
struct BlockHeader {
    len: usize,
    first_sample: u64,
    samples: u32,
    flags: u32,
}

impl BlockHeader {
    fn read(buf: &[u8]) -> Option<Self> {
        if !buf.starts_with(BLOCK_MAGIC)
            || buf.len() < BLOCK_HEADER_LEN
            || !VERSIONS.contains(&read_u16(buf, VERSION_OFFSET)?)
        {
            return None;
        }
        let len = read_u32(buf, BLOCK_MAGIC.len())? as usize + UNCOUNTED_LEN;
        if !(BLOCK_HEADER_LEN..=MAX_BLOCK_LEN).contains(&len) {
            return None;
        }
        Some(Self {
            len,
            first_sample: u64::from(buf[FIRST_SAMPLE_HIGH_OFFSET]) << u32::BITS
                | u64::from(read_u32(buf, FIRST_SAMPLE_OFFSET)?),
            samples: read_u32(buf, SAMPLES_OFFSET)?,
            flags: read_u32(buf, FLAGS_OFFSET)?,
        })
    }

    fn channels(&self) -> u8 {
        if self.flags & FLAG_MONO != 0 {
            1
        } else {
            2
        }
    }
}

// the rate in a block's metadata, for a rate the flags have no code for
fn metadata_sample_rate(block: &[u8]) -> Option<u32> {
    const ID_MASK: u8 = 0x3F;
    const ID_SAMPLE_RATE: u8 = 0x27;
    const LARGE_SIZE: u8 = 0x80;
    let mut at = BLOCK_HEADER_LEN;
    loop {
        let id = *block.get(at)?;
        let (words, header_len) = if id & LARGE_SIZE != 0 {
            let size = block.get(at + 1..at + 4)?;
            (u32::from_le_bytes([size[0], size[1], size[2], 0]), 4)
        } else {
            (u32::from(*block.get(at + 1)?), 2)
        };
        let start = at + header_len;
        let end = start + words as usize * 2;
        if id & ID_MASK == ID_SAMPLE_RATE {
            // the top byte is written only for a rate that needs it, and pads an odd size otherwise
            let rate = block.get(start..end)?.get(..3)?;
            return Some(u32::from_le_bytes([rate[0], rate[1], rate[2], 0]));
        }
        at = end;
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WavpackHeader {
    // one block, or for more than two channels a block for each channel or pair
    frame_len: usize,
    channels: u8,
    first_sample: u64,
    samples: u32,
    // `None` when the block has no readable rate, or is not in the buffer whole yet
    sample_rate: Option<u32>,
    is_dsd: bool,
}

impl SyncFrameHeader for WavpackHeader {
    const HEADER_LEN: usize = BLOCK_HEADER_LEN;
    // the magic, version and size fields rule out a chance match, and an APE tag often follows the last frame
    const NEEDS_NEXT_HEADER: bool = false;

    fn parse(buf: &[u8]) -> Option<Self> {
        let first = BlockHeader::read(buf)?;
        let sample_rate = SAMPLE_RATES_HZ
            .get((first.flags >> RATE_SHIFT & RATE_MASK) as usize)
            .copied()
            .or_else(|| buf.get(..first.len).and_then(metadata_sample_rate));
        let mut header = Self {
            frame_len: first.len,
            channels: first.channels(),
            first_sample: first.first_sample,
            samples: first.samples,
            sample_rate,
            is_dsd: first.flags & FLAG_DSD != 0,
        };
        if first.samples == 0 {
            return Some(header);
        }
        if first.flags & FLAG_FIRST_BLOCK == 0 {
            return None;
        }
        let mut last_flags = first.flags;
        while last_flags & FLAG_LAST_BLOCK == 0 {
            let rest = buf.get(header.frame_len..).unwrap_or_default();
            if rest.len() < BLOCK_HEADER_LEN {
                // a length past the buffer makes FrameLocator return NeedMore
                header.frame_len += BLOCK_HEADER_LEN;
                break;
            }
            let block = BlockHeader::read(rest)?;
            if block.samples != first.samples || block.flags & FLAG_FIRST_BLOCK != 0 {
                return None;
            }
            header.frame_len += block.len;
            header.channels = header.channels.checked_add(block.channels())?;
            last_flags = block.flags;
        }
        Some(header)
    }

    fn coded_bytes(&self) -> usize {
        self.frame_len
    }

    fn confirms_sync(&self, _next: &Self) -> bool {
        true
    }
}

impl AudioFrameHeader for WavpackHeader {
    fn caps(&self, _frame: &[u8]) -> Result<Caps, &'static str> {
        if self.is_dsd {
            return Err("WavPack DSD audio is not supported");
        }
        if self.sample_rate() == 0 {
            return Err("the WavPack block has no sample rate");
        }
        Ok(Caps::Audio {
            format: AudioFormat::Wavpack,
            channels: self.channels,
            sample_rate: self.sample_rate(),
            channel_layout: ChannelLayout::UNSPECIFIED,
        })
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate.unwrap_or(0)
    }

    fn samples(&self) -> u64 {
        self.samples.into()
    }

    fn first_sample(&self) -> Option<u64> {
        Some(self.first_sample)
    }
}

#[cfg(feature = "std")]
pub(crate) fn matroska_codec_private(frame: &[u8]) -> Option<Vec<u8>> {
    // matroska stores the WavPack version there and nothing else
    BlockHeader::read(frame)?;
    Some(frame[VERSION_OFFSET..VERSION_OFFSET + 2].to_vec())
}

#[cfg(feature = "std")]
pub(crate) fn matroska_block(frame: &[u8]) -> Option<Vec<u8>> {
    let first = BlockHeader::read(frame)?;
    let is_single_block = first.len == frame.len();
    // matroska has the sample count once, then the flags, checksum and data of each block, with a size when there are several
    let mut out = first.samples.to_le_bytes().to_vec();
    let mut rest = frame;
    while !rest.is_empty() {
        let block = BlockHeader::read(rest)?;
        let data = rest.get(BLOCK_HEADER_LEN..block.len)?;
        out.extend_from_slice(&rest[FLAGS_OFFSET..BLOCK_HEADER_LEN]);
        if !is_single_block {
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        }
        out.extend_from_slice(data);
        rest = &rest[block.len..];
    }
    Some(out)
}

pub(crate) fn frame_from_matroska(codec_private: &[u8], block: &[u8]) -> Option<Vec<u8>> {
    const FLAGS_AND_CHECKSUM_LEN: usize = BLOCK_HEADER_LEN - FLAGS_OFFSET;
    let version = codec_private.get(..2)?;
    let (samples, mut rest) = block.split_at_checked(4)?;
    let whole = FLAG_FIRST_BLOCK | FLAG_LAST_BLOCK;
    let mut out = Vec::new();
    while !rest.is_empty() {
        let flags = read_u32(rest, 0)?;
        let checksum = rest.get(CHECKSUM_OFFSET - FLAGS_OFFSET..FLAGS_AND_CHECKSUM_LEN)?;
        let (data_start, data_len) = if flags & whole == whole {
            (FLAGS_AND_CHECKSUM_LEN, rest.len() - FLAGS_AND_CHECKSUM_LEN)
        } else {
            let len = read_u32(rest, FLAGS_AND_CHECKSUM_LEN)? as usize;
            (FLAGS_AND_CHECKSUM_LEN + 4, len)
        };
        let data_end = data_start.checked_add(data_len)?;
        let data = rest.get(data_start..data_end)?;
        let counted_len = u32::try_from(BLOCK_HEADER_LEN - UNCOUNTED_LEN + data_len).ok()?;
        out.extend_from_slice(BLOCK_MAGIC);
        out.extend_from_slice(&counted_len.to_le_bytes());
        out.extend_from_slice(version);
        // the total sample count and this block's position, which Matroska leaves to its own timestamps
        out.resize(
            out.len() + SAMPLES_OFFSET - VERSION_OFFSET - version.len(),
            0,
        );
        out.extend_from_slice(samples);
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(checksum);
        out.extend_from_slice(data);
        rest = &rest[data_end..];
    }
    (!out.is_empty()).then_some(out)
}

const PARSED_FORMATS: &[AudioFormat] = &[AudioFormat::Wavpack];

/// # Example
///
/// ```no_run
/// use g2g_plugins::wavpackparse::WavpackParse;
///
/// // gst-launch equivalent: filesrc location=a.wv ! wavpackparse ! matroskamux ! filesink location=a.mka
/// let parser = WavpackParse::new();
/// ```
#[derive(Debug, Default)]
pub struct WavpackParse {
    configured: bool,
    parser: SyncFrameParser<WavpackHeader>,
}

impl WavpackParse {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AsyncElement for WavpackParse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.parser.set_seek(app, upstream);
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        require_format(PARSED_FORMATS, upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(passthrough_caps(PARSED_FORMATS))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        require_format(PARSED_FORMATS, absolute_caps)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "WavPack parser",
            "Codec/Parser/Audio",
            "Splits a WavPack stream into frames and refines caps",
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
            let element = short_type_name::<Self>();
            self.parser.process(element, packet, out).await
        })
    }
}

impl PadTemplates for WavpackParse {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates(PARSED_FORMATS)
    }
}
