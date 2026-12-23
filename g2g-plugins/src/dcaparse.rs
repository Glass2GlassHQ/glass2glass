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
use crate::syncframeparser::{AudioFrameHeader, SyncFrameParser};

const CORE_SYNC: u64 = 0x7FFE_8001;
const CORE_SYNC_BITS: usize = 32;
const EXTENSION_SYNC: u64 = 0x6458_2025;
// the core header up to its LFE field takes 87 bits, which in 14-bit words are seven words
const HEADER_LEN: usize = 14;
const EXTENSION_HEADER_LEN: usize = 10;
// the header numbers a frame's extension substreams with two bits
const MAX_EXTENSION_SUBSTREAMS: usize = 4;

const MIN_BLOCKS: u64 = 6;
const SAMPLES_PER_BLOCK: u64 = 32;
const MIN_FRAME_LEN: usize = 96;

// indexed by SFREQ, 0 where the code is reserved
const SAMPLE_RATES_HZ: [u32; 16] = [
    0, 8_000, 16_000, 32_000, 0, 0, 11_025, 22_050, 44_100, 0, 0, 12_000, 24_000, 48_000, 96_000,
    192_000,
];

// indexed by AMODE, without the LFE channel
const ARRANGEMENT_CHANNELS: [u8; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];

// the four ways a DTS core is stored, told apart by how its sync word reads
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WordFormat {
    little_endian: bool,
    // with 14, the top two bits of each 16-bit word repeat the sign bit
    bits_per_word: usize,
}

const WORD_FORMATS: [WordFormat; 4] = [
    WordFormat {
        little_endian: false,
        bits_per_word: 16,
    },
    WordFormat {
        little_endian: true,
        bits_per_word: 16,
    },
    WordFormat {
        little_endian: false,
        bits_per_word: 14,
    },
    WordFormat {
        little_endian: true,
        bits_per_word: 14,
    },
];

// the leading bits of a header, first bit topmost
struct HeaderBits(u128);

impl HeaderBits {
    fn read(bytes: &[u8], format: WordFormat) -> Self {
        let mut bits = 0;
        let mut used = 0;
        for word in bytes.as_chunks::<2>().0 {
            let word = if format.little_endian {
                u16::from_le_bytes(*word)
            } else {
                u16::from_be_bytes(*word)
            };
            let payload = word << (16 - format.bits_per_word) >> (16 - format.bits_per_word);
            bits = bits << format.bits_per_word | u128::from(payload);
            used += format.bits_per_word;
        }
        Self(bits << (u128::BITS as usize - used))
    }

    fn field(&self, offset: usize, len: usize) -> u64 {
        (self.0 << offset >> (u128::BITS as usize - len)) as u64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DcaHeader {
    word_format: WordFormat,
    sample_rate: u32,
    channels: u8,
    samples: u64,
    // the core and every DTS-HD extension substream behind it
    frame_len: usize,
}

fn core_header(buf: &[u8]) -> Option<DcaHeader> {
    let head = buf.get(..HEADER_LEN)?;
    let (word_format, bits) = WORD_FORMATS.iter().find_map(|format| {
        let bits = HeaderBits::read(head, *format);
        (bits.field(0, CORE_SYNC_BITS) == CORE_SYNC).then_some((*format, bits))
    })?;
    let blocks = bits.field(39, 7) + 1;
    let coded_len = bits.field(46, 14) as usize + 1;
    let channels = *ARRANGEMENT_CHANNELS.get(bits.field(60, 6) as usize)?;
    let sample_rate = SAMPLE_RATES_HZ[bits.field(66, 4) as usize];
    let has_lfe = bits.field(85, 2) != 0;
    if blocks < MIN_BLOCKS || coded_len < MIN_FRAME_LEN || sample_rate == 0 {
        return None;
    }
    let words = (coded_len * 8).div_ceil(word_format.bits_per_word);
    Some(DcaHeader {
        word_format,
        sample_rate,
        channels: channels + u8::from(has_lfe),
        samples: blocks * SAMPLES_PER_BLOCK,
        frame_len: words * 2,
    })
}

// the length of the DTS-HD extension substream at the start of `buf`
fn extension_len(buf: &[u8]) -> Option<usize> {
    const SIZE_TYPE_BIT: usize = 42;
    let head = buf.get(..EXTENSION_HEADER_LEN)?;
    let bits = HeaderBits::read(head, WORD_FORMATS[0]);
    if bits.field(0, CORE_SYNC_BITS) != EXTENSION_SYNC {
        return None;
    }
    let (header_size_bits, size_bits) = if bits.field(SIZE_TYPE_BIT, 1) == 1 {
        (12, 20)
    } else {
        (8, 16)
    };
    let len = bits.field(SIZE_TYPE_BIT + 1 + header_size_bits, size_bits) as usize + 1;
    (len >= EXTENSION_HEADER_LEN).then_some(len)
}

impl SyncFrameHeader for DcaHeader {
    const HEADER_LEN: usize = HEADER_LEN;

    fn parse(buf: &[u8]) -> Option<Self> {
        let mut header = core_header(buf)?;
        for _ in 0..MAX_EXTENSION_SUBSTREAMS {
            let Some(len) = buf.get(header.frame_len..).and_then(extension_len) else {
                break;
            };
            header.frame_len += len;
        }
        Some(header)
    }

    fn coded_bytes(&self) -> usize {
        self.frame_len
    }

    fn confirms_sync(&self, next: &Self) -> bool {
        self.word_format == next.word_format && self.sample_rate == next.sample_rate
    }
}

impl AudioFrameHeader for DcaHeader {
    fn caps(&self, _frame: &[u8]) -> Result<Caps, &'static str> {
        Ok(Caps::Audio {
            format: AudioFormat::Dts,
            channels: self.channels,
            sample_rate: self.sample_rate,
            channel_layout: ChannelLayout::UNSPECIFIED,
        })
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn samples(&self) -> u64 {
        self.samples
    }
}

const PARSED_FORMATS: &[AudioFormat] = &[AudioFormat::Dts];

/// # Example
///
/// ```no_run
/// use g2g_plugins::dcaparse::DcaParse;
///
/// // gst-launch equivalent: filesrc location=a.dts ! dcaparse ! matroskamux ! filesink location=a.mka
/// let parser = DcaParse::new();
/// ```
#[derive(Debug, Default)]
pub struct DcaParse {
    configured: bool,
    parser: SyncFrameParser<DcaHeader>,
}

impl DcaParse {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AsyncElement for DcaParse {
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
            "DTS parser",
            "Codec/Parser/Audio",
            "Splits a DTS stream into frames and refines caps",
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

impl PadTemplates for DcaParse {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates(PARSED_FORMATS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_endless_run_of_extension_substreams_ends_the_frame() {
        const CORE_LEN: usize = 1792;
        const EXTENSION: [u8; EXTENSION_HEADER_LEN] = [0x64, 0x58, 0x20, 0x25, 0, 0, 0, 1, 0x20, 0];
        assert_eq!(extension_len(&EXTENSION), Some(EXTENSION.len()));
        let stream: &[u8] = include_bytes!("../tests/fixtures/dts_stereo_48000.dts");
        let frame = [&stream[..CORE_LEN], &EXTENSION.repeat(1000)].concat();
        assert_eq!(
            DcaHeader::parse(&frame).unwrap().frame_len,
            CORE_LEN + MAX_EXTENSION_SUBSTREAMS * EXTENSION.len()
        );
    }
}
