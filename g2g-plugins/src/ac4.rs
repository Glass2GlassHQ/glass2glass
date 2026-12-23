// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[cfg(feature = "std")]
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::{AudioFormat, Caps, ChannelLayout};

use crate::annexb::{BitReader, BitWriter};
use crate::audioframe::SyncFrameHeader;
use crate::bereader::{be_u16, be_u24};
use crate::syncframeparser::AudioFrameHeader;

// ETSI TS 103 190-1 annex G
const SYNC_WORD: u16 = 0xAC40;
const SYNC_WORD_WITH_CRC: u16 = 0xAC41;
const CRC_LEN: usize = 2;
const SHORT_HEADER_LEN: usize = 4;
const LONG_HEADER_LEN: usize = 7;
const LONG_FRAME_SIZE_ESCAPE: u16 = 0xFFFF;
// the longest sync header, then the table of contents up to b_iframe_global
const HEADER_LEN: usize = LONG_HEADER_LEN + 3;

const SUPPORTED_BITSTREAM_VERSION: u32 = 2;
const IMMERSIVE_STEREO_VERSION: u32 = 2;
const EMDF_ONLY_CONFIG: u32 = 6;
const SINGLE_GROUP_DSI_CONFIG: u32 = 0x1F;
// the widths of the counts in ac4_dsi_v1 and ac4_presentation_v1_dsi
const MAX_PRESENTATIONS: u32 = 511;
const MAX_GROUPS_PER_PRESENTATION: u32 = 9;
const MAX_GROUPS: usize = (MAX_PRESENTATIONS * MAX_GROUPS_PER_PRESENTATION) as usize;
const MAX_SUBSTREAMS_PER_GROUP: u32 = 255;
const MAX_ADDED_EMDF: u32 = 127;

// TS 103 190-2 table E.1
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameTime {
    pub(crate) timescale: u32,
    pub(crate) ticks: u32,
}

fn frame_time(is_48khz: bool, frame_rate_index: u32) -> Option<FrameTime> {
    let (timescale, ticks) = match (is_48khz, frame_rate_index) {
        (true, 0) => (48_000, 2_002),
        (true, 1) => (48_000, 2_000),
        (true, 2) => (48_000, 1_920),
        (true, 3) => (240_000, 8_008),
        (true, 4) => (48_000, 1_600),
        (true, 5) => (48_000, 1_001),
        (true, 6) => (48_000, 1_000),
        (true, 7) => (48_000, 960),
        (true, 8) => (240_000, 4_004),
        (true, 9) => (48_000, 800),
        (true, 10) => (48_000, 480),
        (true, 11) => (240_000, 2_002),
        (true, 12) => (48_000, 400),
        (true, 13) => (48_000, 2_048),
        (false, 13) => (44_100, 2_048),
        _ => return None,
    };
    Some(FrameTime { timescale, ticks })
}

fn base_sample_rate(is_48khz: bool) -> u32 {
    if is_48khz {
        48_000
    } else {
        44_100
    }
}

// a set of the speaker groups of TS 103 190-2 table A.27, bit n for channel group index n
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct SpeakerGroups(u32);

impl SpeakerGroups {
    const CENTRE: u32 = 1 << 1;
    const BACK: u32 = 1 << 3;
    const FOUR_TOP: u32 = 1 << 4 | 1 << 5;
    const TWO_TOP: u32 = 1 << 7;
    const PAIRS: u32 = 1
        | 1 << 2
        | Self::BACK
        | Self::FOUR_TOP
        | Self::TWO_TOP
        | 1 << 8
        | 1 << 13
        | 1 << 16
        | 1 << 17;

    fn channels(self) -> u8 {
        (self.0.count_ones() + (self.0 & Self::PAIRS).count_ones()) as u8
    }
}

const STEREO_MODE: usize = 1;
const IMMERSIVE_STEREO_MODES: core::ops::RangeInclusive<usize> = 5..=6;
const IMMERSIVE_STEREO_FROM_ATMOS_MODE: usize = 6;
const ADDED_PAIR_MODES: core::ops::RangeInclusive<usize> = 7..=10;
const FOUR_TOP_MODES: core::ops::RangeInclusive<usize> = 11..=14;

// indexed by ch_mode, TS 103 190-2 tables 56 and A.27
const MODE_GROUPS: [SpeakerGroups; 16] = [
    SpeakerGroups(0b000_0010),
    SpeakerGroups(0b000_0001),
    SpeakerGroups(0b000_0011),
    SpeakerGroups(0b000_0111),
    SpeakerGroups(0b100_0111),
    SpeakerGroups(0b000_1111),
    SpeakerGroups(0b100_1111),
    SpeakerGroups(0b000_0111 | 1 << 17),
    SpeakerGroups(0b100_0111 | 1 << 17),
    SpeakerGroups(0b001_0111),
    SpeakerGroups(0b101_0111),
    SpeakerGroups(0b011_1111),
    SpeakerGroups(0b111_1111),
    SpeakerGroups(0b011_1111 | 1 << 16),
    SpeakerGroups(0b111_1111 | 1 << 16),
    SpeakerGroups(0b10_1111_1110_1111_1111),
];

// superset() of TS 103 190-2 pseudocode 25: the first ch_mode with the speakers of both
fn superset_mode(a: usize, b: usize) -> Option<usize> {
    if a.min(b) == 0 {
        return Some(a.max(b));
    }
    let both = MODE_GROUPS[a].0 | MODE_GROUPS[b].0;
    MODE_GROUPS.iter().position(|mode| mode.0 & both == both)
}

#[derive(Debug, Clone, Copy)]
struct Emdf {
    version: u32,
    key_id: u32,
}

#[derive(Debug, Clone)]
struct Presentation {
    // `None` for a presentation of a single substream group
    config: Option<u32>,
    version: u32,
    // rendered for headphones, whose channel_mode codes mean stereo
    immersive_stereo: bool,
    decoder_compatibility: u32,
    id: Option<u32>,
    frame_rate_factor: u32,
    frame_rate_fraction: u32,
    emdf: Option<Emdf>,
    // b_enable_presentation, when the presentation has a filter
    filter: Option<bool>,
    multi_pid: bool,
    group_indexes: Vec<usize>,
    pre_virtualized: bool,
    alternative: bool,
    substream_index: Option<usize>,
    added_emdf: Vec<Emdf>,
}

#[derive(Debug, Clone, Copy)]
struct ChannelSubstream {
    mode: usize,
    has_four_back: bool,
    has_centre: bool,
    top_channels: u32,
    // 0 at the base rate, 1 at twice and 2 at four times it
    rate_multiplier: u32,
    bitrate_indicator: Option<u32>,
}

impl ChannelSubstream {
    fn mode_in(&self, presentation: &Presentation) -> usize {
        if presentation.immersive_stereo && IMMERSIVE_STEREO_MODES.contains(&self.mode) {
            return STEREO_MODE;
        }
        self.mode
    }

    fn groups_in(&self, presentation: &Presentation) -> SpeakerGroups {
        let mut groups = MODE_GROUPS[self.mode_in(presentation)].0;
        if FOUR_TOP_MODES.contains(&self.mode) {
            if !self.has_four_back {
                groups &= !SpeakerGroups::BACK;
            }
            if !self.has_centre {
                groups &= !SpeakerGroups::CENTRE;
            }
            if self.top_channels != 3 {
                groups &= !SpeakerGroups::FOUR_TOP;
            }
            if matches!(self.top_channels, 1 | 2) {
                groups |= SpeakerGroups::TWO_TOP;
            }
        }
        SpeakerGroups(groups)
    }
}

#[derive(Debug, Clone)]
struct ContentType {
    classifier: u32,
    // `None` too for a tag sent in pieces over several frames
    language: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct SubstreamGroup {
    substreams_present: bool,
    high_rate_extension: bool,
    substreams: Vec<ChannelSubstream>,
    content_type: Option<ContentType>,
}

// the presentations of a bitstream_version 2 frame whose substreams are all channel coded
#[derive(Debug, Clone)]
struct Program {
    short_id: Option<u32>,
    uuid: Option<[u8; 16]>,
    presentations: Vec<Presentation>,
    groups: Vec<SubstreamGroup>,
    // bytes of the raw frame each substream starts at
    substream_offsets: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TocStart {
    bitstream_version: u32,
    wait_frames: Option<u32>,
    is_48khz: bool,
    frame_rate_index: u32,
    independent: bool,
}

fn read_flag(br: &mut BitReader<'_>) -> Option<bool> {
    Some(br.read_bit()? == 1)
}

// variable_bits() of TS 103 190-1 4.2.2
fn read_variable(br: &mut BitReader<'_>, bits: u32) -> Option<u32> {
    let mut value = 0u32;
    loop {
        value = value.checked_add(br.read_bits(bits)?)?;
        if !read_flag(br)? {
            return Some(value);
        }
        value = value.checked_add(1)?.checked_mul(1 << bits)?;
    }
}

// a field whose largest value is followed by variable_bits
fn read_extended(br: &mut BitReader<'_>, bits: u32, extension_bits: u32) -> Option<u32> {
    let value = br.read_bits(bits)?;
    if value == (1 << bits) - 1 {
        return value.checked_add(read_variable(br, extension_bits)?);
    }
    Some(value)
}

fn read_substream_index(br: &mut BitReader<'_>) -> Option<usize> {
    Some(read_extended(br, 2, 2)? as usize)
}

fn read_emdf(br: &mut BitReader<'_>) -> Option<Emdf> {
    let emdf = Emdf {
        version: read_extended(br, 2, 2)?,
        key_id: read_extended(br, 3, 3)?,
    };
    if read_flag(br)? {
        read_substream_index(br)?;
    }
    let skipped_bytes = |length_code: u32| match length_code {
        0 => 0,
        code => 1usize << (2 * (code - 1)),
    };
    let skipped = skipped_bytes(br.read_bits(2)?) + skipped_bytes(br.read_bits(2)?);
    br.skip_bits(8 * skipped)?;
    Some(emdf)
}

impl TocStart {
    fn read(br: &mut BitReader<'_>) -> Option<Self> {
        let bitstream_version = br.read_bits(2)?;
        if bitstream_version > SUPPORTED_BITSTREAM_VERSION {
            return None;
        }
        br.skip_bits(10)?; // sequence_counter
        let wait_frames = if read_flag(br)? {
            let wait_frames = br.read_bits(3)?;
            if wait_frames > 0 {
                br.skip_bits(2)?; // br_code
            }
            Some(wait_frames)
        } else {
            None
        };
        Some(Self {
            bitstream_version,
            wait_frames,
            is_48khz: read_flag(br)?,
            frame_rate_index: br.read_bits(4)?,
            independent: read_flag(br)?,
        })
    }

    fn read_presentation(&self, br: &mut BitReader<'_>) -> Option<Presentation> {
        let config = if read_flag(br)? {
            None
        } else {
            Some(read_extended(br, 3, 2)?)
        };
        let mut version = 0;
        while read_flag(br)? {
            version += 1;
        }
        let mut presentation = Presentation {
            config,
            version,
            immersive_stereo: version == IMMERSIVE_STEREO_VERSION,
            decoder_compatibility: 0,
            id: None,
            frame_rate_factor: 1,
            frame_rate_fraction: 1,
            emdf: None,
            filter: None,
            multi_pid: false,
            group_indexes: Vec::new(),
            pre_virtualized: false,
            alternative: false,
            substream_index: None,
            added_emdf: Vec::new(),
        };
        let mut adds_emdf = true;
        if config != Some(EMDF_ONLY_CONFIG) {
            presentation.decoder_compatibility = br.read_bits(3)?;
            if read_flag(br)? {
                presentation.id = Some(read_variable(br, 2)?);
            }
            presentation.frame_rate_factor = self.read_frame_rate_factor(br)?;
            presentation.frame_rate_fraction =
                self.read_frame_rate_fraction(br, presentation.frame_rate_factor)?;
            presentation.emdf = Some(read_emdf(br)?);
            if read_flag(br)? {
                presentation.filter = Some(read_flag(br)?);
            }
            if config.is_some() {
                presentation.multi_pid = read_flag(br)?;
            }
            let groups = match config {
                None => 1,
                Some(0..=2) => 2,
                Some(3 | 4) => 3,
                Some(5) => match br.read_bits(2)? + 2 {
                    5 => 5u32.checked_add(read_variable(br, 2)?)?,
                    groups => groups,
                },
                Some(_) => {
                    let mut skipped = br.read_bits(5)?;
                    if read_flag(br)? {
                        skipped = read_variable(br, 2)?
                            .checked_mul(32)?
                            .checked_add(skipped)?;
                    }
                    br.skip_bits((skipped as usize).checked_mul(8)?)?;
                    0
                }
            };
            if groups > MAX_GROUPS_PER_PRESENTATION {
                return None;
            }
            for _ in 0..groups {
                let index = read_extended(br, 3, 2)? as usize;
                presentation.group_indexes.push(index);
            }
            presentation.pre_virtualized = read_flag(br)?;
            adds_emdf = read_flag(br)?;
            presentation.alternative = read_flag(br)?;
            br.skip_bits(1)?; // b_pres_ndot
            presentation.substream_index = Some(read_substream_index(br)?);
        }
        if adds_emdf {
            let count = match br.read_bits(2)? {
                0 => read_variable(br, 2)?.checked_add(4)?,
                count => count,
            };
            if count > MAX_ADDED_EMDF {
                return None;
            }
            for _ in 0..count {
                presentation.added_emdf.push(read_emdf(br)?);
            }
        }
        Some(presentation)
    }

    fn read_frame_rate_factor(&self, br: &mut BitReader<'_>) -> Option<u32> {
        let multiplied = matches!(self.frame_rate_index, 0..=4 | 7..=9) && read_flag(br)?;
        Some(match (multiplied, self.frame_rate_index) {
            (false, _) => 1,
            (true, 2..=4) if read_flag(br)? => 4,
            (true, _) => 2,
        })
    }

    fn read_frame_rate_fraction(&self, br: &mut BitReader<'_>, factor: u32) -> Option<u32> {
        let divided = match self.frame_rate_index {
            5..=9 => factor == 1 && read_flag(br)?,
            10..=12 => read_flag(br)?,
            _ => false,
        };
        Some(match (divided, self.frame_rate_index) {
            (false, _) => 1,
            (true, 10..=12) if read_flag(br)? => 4,
            (true, _) => 2,
        })
    }

    // `None` for a group of objects or one too long for a `dac4` too
    fn read_group(&self, br: &mut BitReader<'_>, frame_rate_factor: u32) -> Option<SubstreamGroup> {
        let substreams_present = read_flag(br)?;
        let high_rate_extension = read_flag(br)?;
        let count = if read_flag(br)? {
            1
        } else {
            match br.read_bits(2)? + 2 {
                5 => 5u32.checked_add(read_variable(br, 2)?)?,
                count => count,
            }
        };
        let channel_coded = read_flag(br)?;
        if !channel_coded || count > MAX_SUBSTREAMS_PER_GROUP {
            return None;
        }
        let mut substreams = Vec::new();
        for _ in 0..count {
            substreams.push(self.read_substream(br, frame_rate_factor)?);
            if substreams_present {
                read_substream_index(br)?;
                if high_rate_extension {
                    read_substream_index(br)?;
                }
            }
        }
        let content_type = if read_flag(br)? {
            Some(read_content_type(br)?)
        } else {
            None
        };
        Some(SubstreamGroup {
            substreams_present,
            high_rate_extension,
            substreams,
            content_type,
        })
    }

    fn read_substream(
        &self,
        br: &mut BitReader<'_>,
        frame_rate_factor: u32,
    ) -> Option<ChannelSubstream> {
        let mode = read_channel_mode(br)?;
        let mut substream = ChannelSubstream {
            mode,
            has_four_back: false,
            has_centre: false,
            top_channels: 0,
            rate_multiplier: 0,
            bitrate_indicator: None,
        };
        if FOUR_TOP_MODES.contains(&mode) {
            substream.has_four_back = read_flag(br)?;
            substream.has_centre = read_flag(br)?;
            substream.top_channels = br.read_bits(2)?;
        }
        if self.is_48khz && read_flag(br)? {
            substream.rate_multiplier = 1 + br.read_bit()?;
        }
        if read_flag(br)? {
            substream.bitrate_indicator = Some(read_bitrate_indicator(br)?);
        }
        if ADDED_PAIR_MODES.contains(&mode) {
            br.skip_bits(1)?; // add_ch_base
        }
        br.skip_bits(frame_rate_factor as usize)?; // b_audio_ndot
        Some(substream)
    }
}

// the prefix code of TS 103 190-2 table 56, `None` for its reserved modes
fn read_channel_mode(br: &mut BitReader<'_>) -> Option<usize> {
    if !read_flag(br)? {
        return Some(0);
    }
    if !read_flag(br)? {
        return Some(STEREO_MODE);
    }
    let after_four_bits = br.read_bits(2)? as usize;
    if after_four_bits < 3 {
        return Some(2 + after_four_bits);
    }
    let after_seven_bits = br.read_bits(3)? as usize;
    if after_seven_bits < 6 {
        return Some(5 + after_seven_bits);
    }
    let last = br.read_bit()? as usize;
    if after_seven_bits == 6 {
        return Some(11 + last);
    }
    match (last, br.read_bit()? as usize) {
        (0, last) => Some(13 + last),
        (_, 0) => Some(15),
        _ => None,
    }
}

// the brate_ind of TS 103 190-1 table 90
fn read_bitrate_indicator(br: &mut BitReader<'_>) -> Option<u32> {
    let code = br.read_bits(3)?;
    if code & 1 == 0 {
        return Some(code >> 1);
    }
    Some(4 + (code >> 1) * 4 + br.read_bits(2)?)
}

fn read_content_type(br: &mut BitReader<'_>) -> Option<ContentType> {
    let classifier = br.read_bits(3)?;
    let mut language = None;
    if read_flag(br)? {
        let split_over_frames = read_flag(br)?;
        if split_over_frames {
            br.skip_bits(1 + 16)?; // b_start_tag, language_tag_chunk
        } else {
            let len = br.read_bits(6)?;
            let tag: Option<Vec<u8>> = (0..len).map(|_| Some(br.read_bits(8)? as u8)).collect();
            language = Some(tag?);
        }
    }
    Some(ContentType {
        classifier,
        language,
    })
}

fn read_substream_offsets(br: &mut BitReader<'_>, payload_base: usize) -> Option<Vec<usize>> {
    let count = match br.read_bits(2)? {
        0 => read_variable(br, 2)?.checked_add(4)?,
        count => count,
    };
    let mut sizes = Vec::new();
    if count > 1 || read_flag(br)? {
        for _ in 0..count {
            let extended = read_flag(br)?;
            let mut size = br.read_bits(10)?;
            if extended {
                size = read_variable(br, 2)?.checked_mul(1024)?.checked_add(size)?;
            }
            sizes.push(size as usize);
        }
    }
    let mut offset = br.bit_pos().div_ceil(8).checked_add(payload_base)?;
    let mut offsets = Vec::from([offset]);
    for size in sizes {
        offset = offset.checked_add(size)?;
        offsets.push(offset);
    }
    Some(offsets)
}

impl Program {
    fn of_raw_frame(raw_frame: &[u8]) -> Option<(TocStart, Self)> {
        let mut br = BitReader::new(raw_frame);
        let toc = TocStart::read(&mut br)?;
        let program = Self::read(&toc, &mut br)?;
        Some((toc, program))
    }

    // the table of contents behind its `TocStart`
    fn read(start: &TocStart, br: &mut BitReader<'_>) -> Option<Self> {
        if start.bitstream_version != SUPPORTED_BITSTREAM_VERSION {
            return None;
        }
        let presentation_count = if read_flag(br)? {
            1
        } else if read_flag(br)? {
            read_variable(br, 2)?.checked_add(2)?
        } else {
            0
        };
        if presentation_count > MAX_PRESENTATIONS {
            return None;
        }
        let mut payload_base = 0;
        if read_flag(br)? {
            payload_base = br.read_bits(5)? + 1;
            if payload_base == 0x20 {
                payload_base = payload_base.checked_add(read_variable(br, 3)?)?;
            }
        }
        let mut short_id = None;
        let mut uuid = None;
        if read_flag(br)? {
            short_id = Some(br.read_bits(16)?);
            if read_flag(br)? {
                let mut bytes = [0; 16];
                for byte in &mut bytes {
                    *byte = br.read_bits(8)? as u8;
                }
                uuid = Some(bytes);
            }
        }
        let mut presentations = Vec::new();
        for _ in 0..presentation_count {
            presentations.push(start.read_presentation(br)?);
        }
        let group_count = presentations
            .iter()
            .flat_map(|presentation| &presentation.group_indexes)
            .max()
            .map_or(0, |last| last.saturating_add(1));
        if group_count > MAX_GROUPS {
            return None;
        }
        // the first presentation with a group sets its factor
        let mut frame_rate_factors = alloc::vec![1; group_count];
        for presentation in presentations.iter().rev() {
            for index in &presentation.group_indexes {
                frame_rate_factors[*index] = presentation.frame_rate_factor;
            }
        }
        let groups = frame_rate_factors
            .into_iter()
            .map(|factor| start.read_group(br, factor))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            short_id,
            uuid,
            presentations,
            groups,
            substream_offsets: read_substream_offsets(br, payload_base as usize)?,
        })
    }

    fn groups_of<'a>(
        &'a self,
        presentation: &'a Presentation,
    ) -> impl Iterator<Item = &'a SubstreamGroup> {
        presentation
            .group_indexes
            .iter()
            .map(|index| &self.groups[*index])
    }

    fn substreams_of<'a>(
        &'a self,
        presentation: &'a Presentation,
    ) -> impl Iterator<Item = &'a ChannelSubstream> {
        self.groups_of(presentation)
            .flat_map(|group| &group.substreams)
    }

    fn speaker_groups(&self, presentation: &Presentation) -> SpeakerGroups {
        SpeakerGroups(
            self.substreams_of(presentation)
                .fold(0, |groups, substream| {
                    groups | substream.groups_in(presentation).0
                }),
        )
    }
}

// one AC-4 frame behind its sync header
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ac4Header {
    raw_start: usize,
    raw_len: usize,
    has_crc: bool,
    toc: TocStart,
    time: FrameTime,
}

impl Ac4Header {
    pub(crate) fn raw_frame<'a>(&self, buf: &'a [u8]) -> Option<&'a [u8]> {
        buf.get(self.raw_start..self.raw_start + self.raw_len)
    }
}

impl SyncFrameHeader for Ac4Header {
    const HEADER_LEN: usize = HEADER_LEN;

    fn parse(buf: &[u8]) -> Option<Self> {
        let sync_word = be_u16(buf, 0)?;
        if !matches!(sync_word, SYNC_WORD | SYNC_WORD_WITH_CRC) {
            return None;
        }
        let (raw_start, raw_len) = match be_u16(buf, 2)? {
            LONG_FRAME_SIZE_ESCAPE => (LONG_HEADER_LEN, be_u24(buf, SHORT_HEADER_LEN)? as usize),
            len => (SHORT_HEADER_LEN, usize::from(len)),
        };
        let in_buffer = buf.get(raw_start..)?;
        let mut br = BitReader::new(&in_buffer[..raw_len.min(in_buffer.len())]);
        let toc = TocStart::read(&mut br)?;
        let time = frame_time(toc.is_48khz, toc.frame_rate_index)?;
        Some(Self {
            raw_start,
            raw_len,
            has_crc: sync_word == SYNC_WORD_WITH_CRC,
            toc,
            time,
        })
    }

    fn coded_bytes(&self) -> usize {
        self.raw_start + self.raw_len + if self.has_crc { CRC_LEN } else { 0 }
    }

    fn confirms_sync(&self, next: &Self) -> bool {
        self.time == next.time && self.toc.bitstream_version == next.toc.bitstream_version
    }
}

impl AudioFrameHeader for Ac4Header {
    const DECODES_FROM_KEYFRAME: bool = true;

    fn caps(&self, frame: &[u8]) -> Result<Caps, &'static str> {
        let first_presentation_channels = || {
            let (_, program) = Program::of_raw_frame(self.raw_frame(frame)?)?;
            let first = program.presentations.first()?;
            Some(program.speaker_groups(first).channels())
        };
        Ok(Caps::Audio {
            format: AudioFormat::Ac4,
            // 0 is a count the table of contents does not state
            channels: first_presentation_channels().unwrap_or(0),
            sample_rate: base_sample_rate(self.toc.is_48khz),
            channel_layout: ChannelLayout::UNSPECIFIED,
        })
    }

    // a 29.97 fps frame is not a whole number of 48 kHz samples, so time counts in the MP4 timescale
    fn sample_rate(&self) -> u32 {
        self.time.timescale
    }

    fn samples(&self) -> u64 {
        u64::from(self.time.ticks)
    }

    fn is_keyframe(&self) -> bool {
        self.toc.independent
    }
}

#[cfg(feature = "std")]
pub(crate) fn sync_frame(raw: &[u8]) -> Option<Vec<u8>> {
    // the long header has a 24-bit frame size
    let raw_len = u32::try_from(raw.len()).ok().filter(|len| *len < 1 << 24)?;
    let mut frame = Vec::with_capacity(LONG_HEADER_LEN + raw.len());
    frame.extend_from_slice(&SYNC_WORD.to_be_bytes());
    match u16::try_from(raw.len()) {
        Ok(len) if len != LONG_FRAME_SIZE_ESCAPE => frame.extend_from_slice(&len.to_be_bytes()),
        _ => {
            frame.extend_from_slice(&LONG_FRAME_SIZE_ESCAPE.to_be_bytes());
            frame.extend_from_slice(&raw_len.to_be_bytes()[1..]);
        }
    }
    frame.extend_from_slice(raw);
    Some(frame)
}

const DSI_VERSION: u32 = 1;
const UNKNOWN_BIT_RATE_PRECISION: u32 = u32::MAX;
const EXTENDED_PRES_BYTES: usize = 255;

fn write_flag(w: &mut BitWriter, flag: bool) {
    w.write_bit(u32::from(flag));
}

// ac4_bitrate_dsi of TS 103 190-2 E.7 with the rate unknown
fn write_unknown_bit_rate(w: &mut BitWriter, mode: u32) {
    w.write_bits(mode, 2);
    w.write_bits(0, 32);
    w.write_bits(UNKNOWN_BIT_RATE_PRECISION, 32);
}

fn write_emdf(w: &mut BitWriter, emdf: &Emdf) {
    w.write_bits(emdf.version, 5);
    w.write_bits(emdf.key_id, 10);
}

// table E.8, where a frame that states no wait count leaves the mode variable
fn bit_rate_mode(wait_frames: Option<u32>) -> u32 {
    match wait_frames {
        Some(0) => 1,
        Some(1..=6) => 2,
        _ => 3,
    }
}

impl Program {
    // TS 103 190-2 pseudocode 25
    fn presentation_mode(&self, presentation: &Presentation) -> Option<usize> {
        self.substreams_of(presentation)
            .map(|substream| substream.mode_in(presentation))
            .map(Some)
            .reduce(|a, b| superset_mode(a?, b?))?
    }

    // the first presentation substream field a reader needs, TS 103 190-2 6.2.2.3
    fn is_immersive(&self, presentation: &Presentation, raw_frame: &[u8]) -> Option<bool> {
        if presentation.immersive_stereo {
            return Some(
                self.substreams_of(presentation)
                    .any(|substream| substream.mode == IMMERSIVE_STEREO_FROM_ATMOS_MODE),
            );
        }
        let start = *self.substream_offsets.get(presentation.substream_index?)?;
        let mut br = BitReader::new(raw_frame.get(start..)?);
        let has_additional_data = read_flag(&mut br)?;
        if !has_additional_data {
            return Some(false);
        }
        if br.read_bits(4)? == 15 {
            read_variable(&mut br, 2)?;
        }
        br.skip_bits(br.bit_pos().next_multiple_of(8) - br.bit_pos())?;
        read_flag(&mut br)
    }

    fn write_group(&self, w: &mut BitWriter, presentation: &Presentation, group: &SubstreamGroup) {
        write_flag(w, group.substreams_present);
        write_flag(w, group.high_rate_extension);
        write_flag(w, true); // b_channel_coded
        w.write_bits(group.substreams.len() as u32, 8);
        for substream in &group.substreams {
            w.write_bits(substream.rate_multiplier, 2);
            write_flag(w, substream.bitrate_indicator.is_some());
            if let Some(indicator) = substream.bitrate_indicator {
                w.write_bits(indicator, 5);
            }
            w.write_bits(substream.groups_in(presentation).0, 6 + 18);
        }
        write_flag(w, group.content_type.is_some());
        if let Some(content_type) = &group.content_type {
            w.write_bits(content_type.classifier, 3);
            write_flag(w, content_type.language.is_some());
            if let Some(language) = &content_type.language {
                w.write_bits(language.len() as u32, 6);
                for byte in language {
                    w.write_bits(u32::from(*byte), 8);
                }
            }
        }
    }

    // the counts and values whose DSI fields are narrower than the ones in the frame
    fn fits_the_dsi(&self, presentation: &Presentation) -> bool {
        let emdf_fits = |emdf: &Emdf| emdf.version < 1 << 5 && emdf.key_id < 1 << 10;
        matches!(presentation.version, 1 | 2)
            && presentation
                .config
                .is_none_or(|config| config < SINGLE_GROUP_DSI_CONFIG)
            && presentation.id.is_none_or(|id| id < 1 << 9)
            && presentation
                .emdf
                .iter()
                .chain(&presentation.added_emdf)
                .all(emdf_fits)
    }

    // ac4_presentation_v1_dsi of TS 103 190-2 E.10
    fn presentation_dsi(&self, presentation: &Presentation, immersive: bool) -> Option<Vec<u8>> {
        // the name an alternative presentation adds is in its substream, which is not read here
        if presentation.alternative || !self.fits_the_dsi(presentation) {
            return None;
        }
        let mut w = BitWriter::default();
        w.write_bits(presentation.config.unwrap_or(SINGLE_GROUP_DSI_CONFIG), 5);
        let extended_id = presentation.id.filter(|id| *id > 0x1F);
        if let Some(emdf) = &presentation.emdf {
            w.write_bits(presentation.decoder_compatibility, 3);
            write_flag(&mut w, presentation.id.is_some());
            if let Some(id) = presentation.id {
                w.write_bits(id, 5);
            }
            // 1, 2 and 4 are coded 0, 1 and 2
            w.write_bits(presentation.frame_rate_factor.ilog2(), 2);
            w.write_bits(presentation.frame_rate_fraction.ilog2(), 2);
            write_emdf(&mut w, emdf);
            self.write_channels(&mut w, presentation)?;
            write_flag(&mut w, presentation.filter.is_some());
            if let Some(enabled) = presentation.filter {
                write_flag(&mut w, enabled);
                w.write_bits(0, 8); // n_filter_bytes
            }
            match presentation.config {
                None => {}
                Some(config) => {
                    write_flag(&mut w, presentation.multi_pid);
                    if config == 5 {
                        w.write_bits(presentation.group_indexes.len() as u32 - 2, 3);
                    }
                    if config > 5 {
                        w.write_bits(0, 7); // n_skip_bytes
                    }
                }
            }
            for group in self.groups_of(presentation) {
                self.write_group(&mut w, presentation, group);
            }
            write_flag(&mut w, presentation.pre_virtualized);
            write_flag(&mut w, !presentation.added_emdf.is_empty());
        }
        if !presentation.added_emdf.is_empty() {
            w.write_bits(presentation.added_emdf.len() as u32, 7);
            for emdf in &presentation.added_emdf {
                write_emdf(&mut w, emdf);
            }
        }
        let mut substreams = self.substreams_of(presentation).peekable();
        let states_bit_rate = substreams.peek().is_some()
            && substreams.all(|substream| substream.bitrate_indicator.is_some());
        write_flag(&mut w, states_bit_rate);
        if states_bit_rate {
            write_unknown_bit_rate(&mut w, 0);
        }
        write_flag(&mut w, false); // b_alternative
        w.align_to_byte();
        // de_indicator, which Dolby's MPEG-DASH specification sets on every AC-4 track
        write_flag(&mut w, true);
        write_flag(&mut w, immersive);
        w.write_bits(0, 4);
        write_flag(&mut w, extended_id.is_some());
        match extended_id {
            Some(id) => w.write_bits(id, 9),
            None => w.write_bits(0, 1),
        }
        Some(w.into_bytes())
    }

    fn write_channels(&self, w: &mut BitWriter, presentation: &Presentation) -> Option<()> {
        write_flag(w, !presentation.group_indexes.is_empty());
        if presentation.group_indexes.is_empty() {
            write_flag(w, false); // b_presentation_core_differs
            return Some(());
        }
        let mode = self.presentation_mode(presentation)?;
        w.write_bits(mode as u32, 5);
        if FOUR_TOP_MODES.contains(&mode) {
            let any =
                |test: fn(&ChannelSubstream) -> bool| self.substreams_of(presentation).any(test);
            write_flag(w, any(|substream| substream.has_four_back));
            let top_pairs = if any(|substream| substream.top_channels == 3) {
                2
            } else {
                u32::from(any(|substream| substream.top_channels > 0))
            };
            w.write_bits(top_pairs, 2);
        }
        w.write_bits(self.speaker_groups(presentation).0, 6 + 18);
        // table 71: a 7.0.4 or 9.0.4 substream has a 5.0.2 core, and one with an LFE a 5.1.2 core
        let core = self
            .substreams_of(presentation)
            .filter(|substream| FOUR_TOP_MODES.contains(&substream.mode))
            .map(|substream| 2 + u32::from(substream.mode % 2 == 0))
            .max();
        write_flag(w, core.is_some());
        if let Some(core) = core {
            write_flag(w, true); // b_presentation_core_channel_coded
            w.write_bits(core, 2);
        }
        Some(())
    }
}

// the AC4SpecificBox payload (TS 103 190-2 E.6) of the stream an independent sync frame opens
pub fn ac4_specific_box(frame: &[u8]) -> Option<Vec<u8>> {
    let header = Ac4Header::parse(frame).filter(AudioFrameHeader::is_keyframe)?;
    let raw_frame = header.raw_frame(frame)?;
    let (toc, program) = Program::of_raw_frame(raw_frame)?;
    let mut entries = Vec::new();
    for presentation in &program.presentations {
        let immersive = program.is_immersive(presentation, raw_frame)?;
        let mut presentation = presentation.clone();
        // Dolby's MPEG-DASH specification sets b_pre_virtualized here and not in the frame
        presentation.pre_virtualized |= presentation.immersive_stereo;
        entries.push((presentation, immersive));
    }
    let only_immersive_stereo = entries
        .iter()
        .all(|(presentation, _)| presentation.immersive_stereo);
    if only_immersive_stereo {
        // Dolby's MPEG-DASH specification lists immersive stereo a second time, as plain stereo
        let as_stereo: Vec<_> = entries
            .iter()
            .map(|(presentation, _)| Presentation {
                version: 1,
                pre_virtualized: false,
                ..presentation.clone()
            })
            .map(|presentation| (presentation, false))
            .collect();
        entries.extend(as_stereo);
    }
    if !(1..=MAX_PRESENTATIONS as usize).contains(&entries.len()) {
        return None;
    }

    let mut w = BitWriter::default();
    w.write_bits(DSI_VERSION, 3);
    w.write_bits(toc.bitstream_version, 7);
    write_flag(&mut w, toc.is_48khz);
    w.write_bits(toc.frame_rate_index, 4);
    w.write_bits(entries.len() as u32, 9);
    write_flag(&mut w, program.short_id.is_some());
    if let Some(short_id) = program.short_id {
        w.write_bits(short_id, 16);
        write_flag(&mut w, program.uuid.is_some());
        for byte in program.uuid.iter().flatten() {
            w.write_bits(u32::from(*byte), 8);
        }
    }
    write_unknown_bit_rate(&mut w, bit_rate_mode(toc.wait_frames));
    w.align_to_byte();
    for (presentation, immersive) in &entries {
        let dsi = program.presentation_dsi(presentation, *immersive)?;
        w.write_bits(presentation.version, 8);
        w.write_bits(dsi.len().min(EXTENDED_PRES_BYTES) as u32, 8);
        if let Some(added) = dsi.len().checked_sub(EXTENDED_PRES_BYTES) {
            w.write_bits(u32::try_from(added).ok()?, 16);
        }
        for byte in dsi {
            w.write_bits(u32::from(byte), 8);
        }
    }
    Some(w.into_bytes())
}

// what a `dac4` states about its track, from its first presentation where it has several
#[cfg(feature = "std")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ac4TrackConfig {
    pub(crate) sample_rate: u32,
    pub(crate) frame_time: FrameTime,
    // `None` for objects, whose sample entry has the only count
    pub(crate) channels: Option<u8>,
    // RFC 6381, TS 103 190-2 E.13
    pub(crate) codec: String,
}

#[cfg(feature = "std")]
impl Ac4TrackConfig {
    pub(crate) fn reads_version_of(record: &[u8]) -> bool {
        // version 0 has the layout of TS 103 190-1 E.4, and TS 103 190-2 E.6 has readers skip later ones
        record
            .first()
            .is_none_or(|first| u32::from(first >> 5) == DSI_VERSION)
    }

    pub(crate) fn from_specific_box(record: &[u8]) -> Option<Self> {
        let mut br = BitReader::new(record);
        br.skip_bits(3)?; // ac4_dsi_version
        let bitstream_version = br.read_bits(7)?;
        let is_48khz = read_flag(&mut br)?;
        let frame_rate_index = br.read_bits(4)?;
        let presentation_count = br.read_bits(9)?;
        if !Self::reads_version_of(record) || presentation_count == 0 {
            return None;
        }
        if bitstream_version > 1 && read_flag(&mut br)? {
            br.skip_bits(16)?;
            if read_flag(&mut br)? {
                br.skip_bits(16 * 8)?;
            }
        }
        br.skip_bits(2 + 32 + 32)?; // ac4_bitrate_dsi
        let presentation_at = br.bit_pos().div_ceil(8);
        let (&[version, short_len], behind_len) =
            record.get(presentation_at..)?.split_first_chunk()?;
        let (added_len, presentations) = match usize::from(short_len) {
            EXTENDED_PRES_BYTES => (usize::from(be_u16(behind_len, 0)?), behind_len.get(2..)?),
            _ => (0, behind_len),
        };
        let presentation = presentations.get(..usize::from(short_len) + added_len)?;
        let mut br = BitReader::new(presentation);
        let config = br.read_bits(5)?;
        let decoder_compatibility = br.read_bits(3)?;
        let channels = if !matches!(version, 1 | 2) || config == EMDF_ONLY_CONFIG {
            None
        } else {
            read_dsi_channels(&mut br)?
        };
        Some(Self {
            sample_rate: base_sample_rate(is_48khz),
            frame_time: frame_time(is_48khz, frame_rate_index)?,
            channels,
            codec: alloc::format!(
                "ac-4.{bitstream_version:02x}.{version:02x}.{decoder_compatibility:02x}"
            ),
        })
    }
}

// the fields of ac4_presentation_v1_dsi behind md_compat, `Some(None)` when it is not channel coded
#[cfg(feature = "std")]
fn read_dsi_channels(br: &mut BitReader<'_>) -> Option<Option<u8>> {
    if read_flag(br)? {
        br.skip_bits(5)?; // presentation_id
    }
    br.skip_bits(2 + 2 + 5 + 10)?; // frame rate multiply and fraction, EMDF version and key
    if !read_flag(br)? {
        return Some(None);
    }
    let mode = br.read_bits(5)? as usize;
    if FOUR_TOP_MODES.contains(&mode) {
        br.skip_bits(1 + 2)?;
    }
    br.skip_bits(6)?;
    Some(Some(SpeakerGroups(br.read_bits(18)?).channels()))
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicUsize, Ordering};

    use g2g_core::{G2gError, PipelinePacket};

    use super::*;
    use crate::syncframeparser::SyncFrameParser;
    use crate::testutil::{data_bytes, first_caps, frame, CollectSink};

    static TABLES_READ: AtomicUsize = AtomicUsize::new(0);

    #[derive(Debug, PartialEq)]
    struct CountedHeader(Ac4Header);

    impl SyncFrameHeader for CountedHeader {
        const HEADER_LEN: usize = Ac4Header::HEADER_LEN;

        // the parser searches the whole buffered frame again for each input buffer
        fn parse(buf: &[u8]) -> Option<Self> {
            let header = Ac4Header::parse(buf);
            assert_eq!(
                header,
                Ac4Header::parse(&buf[..buf.len().min(HEADER_LEN)]),
                "a header depends on bytes behind the first {HEADER_LEN}"
            );
            header.map(Self)
        }

        fn coded_bytes(&self) -> usize {
            self.0.coded_bytes()
        }

        fn confirms_sync(&self, next: &Self) -> bool {
            self.0.confirms_sync(&next.0)
        }
    }

    impl AudioFrameHeader for CountedHeader {
        const DECODES_FROM_KEYFRAME: bool = Ac4Header::DECODES_FROM_KEYFRAME;

        fn caps(&self, frame: &[u8]) -> Result<Caps, &'static str> {
            TABLES_READ.fetch_add(1, Ordering::Relaxed);
            self.0.caps(frame)
        }

        fn sample_rate(&self) -> u32 {
            AudioFrameHeader::sample_rate(&self.0)
        }

        fn samples(&self) -> u64 {
            self.0.samples()
        }
    }

    #[tokio::test]
    async fn a_frame_in_many_buffers_has_its_table_of_contents_read_once() -> Result<(), G2gError> {
        // an independent stereo frame of Dolby's encoder, its audio left out
        const STEREO_TABLE: [u8; 24] = [
            0xBF, 0xCE, 0xE7, 0x98, 0x40, 0x04, 0xA7, 0x01, 0x2E, 0x2C, 0x20, 0x30, 0x4D, 0x80,
            0x5C, 0x84, 0x58, 0xD0, 0xA0, 0xC0, 0x60, 0x13, 0xB5, 0x83,
        ];
        const BUFFERS: usize = 256;
        let raw_len = 0x01_0000u32;
        let mut stream = SYNC_WORD.to_be_bytes().to_vec();
        stream.extend(LONG_FRAME_SIZE_ESCAPE.to_be_bytes());
        stream.extend(&raw_len.to_be_bytes()[1..]);
        stream.extend(STEREO_TABLE);
        stream.resize(LONG_HEADER_LEN + raw_len as usize, 0);

        let mut parser = SyncFrameParser::<CountedHeader>::default();
        let mut out = CollectSink::default();
        for buffer in stream.chunks(stream.len().div_ceil(BUFFERS)) {
            let packet = PipelinePacket::DataFrame(frame(buffer.to_vec()));
            parser.process("ac4parse", packet, &mut out).await?;
        }
        parser
            .process("ac4parse", PipelinePacket::Eos, &mut out)
            .await?;
        assert_eq!(data_bytes(&out.packets), stream);
        assert!(matches!(
            first_caps(&out.packets),
            Some(Caps::Audio { channels: 2, .. })
        ));
        assert_eq!(TABLES_READ.load(Ordering::Relaxed), 1);
        Ok(())
    }
}
