// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Frame headers and lengths of the self-syncing audio bitstreams (AC-3 and
//! MPEG audio), read from a frame's own header.
//!
//! Several callers need the same arithmetic and must not drift: `FfmpegAudioDec`
//! splits a container-framed access unit into the individual frames it sends to
//! libavcodec, `PsDemux` re-aligns an MPEG program stream's sector-cut PES
//! payloads onto frame boundaries before it emits them, and `MpegAudioParse` /
//! `Ac3Parse` split a bare `.mp3` / `.mp2` / `.ac3` byte stream (the content
//! sniffer reads a header through them too, to type such a file). Kept on the
//! `no_std` baseline because the demuxer is.
//!
//! Every field here comes off the wire. A header whose fields are reserved,
//! free-format, or otherwise unusable yields `None` rather than a guessed
//! length, so a caller resynchronizes instead of mis-framing.

#[cfg(feature = "std")]
use g2g_core::AudioFormat;

#[cfg(feature = "std")]
use crate::aacparse::{adts_frame_len, adts_header, SAMPLES_PER_ACCESS_UNIT};
#[cfg(feature = "std")]
use crate::audioconvert::samples_to_ns;
use crate::bereader::{be_u24, be_u32};
use crate::id3::{id3v2_len, ID3V1_LEN, ID3V2_HEADER_LEN, ID3V2_MAGIC};

/// AC-3 syncword, the first two bytes of every syncframe.
pub(crate) const AC3_SYNC: [u8; 2] = [0x0B, 0x77];

/// Bytes of header [`ac3_header`] reads: through byte 6, which holds `acmod`
/// and, in every `acmod` layout, `lfeon`.
pub(crate) const AC3_HEADER_LEN: usize = 7;

/// Samples per channel one AC-3 syncframe decodes to (6 blocks of 256).
pub(crate) const AC3_SAMPLES_PER_FRAME: u32 = 1536;

/// Highest `bsid` the plain AC-3 syncframe layout covers. Above it the stream is
/// E-AC-3, whose header packs the frame size and rate differently, so the fields
/// below would decode to nonsense.
pub(crate) const AC3_MAX_BSID: u8 = 10;

/// Bytes of header needed to compute an MPEG audio frame length.
pub(crate) const MPA_HEADER_LEN: usize = 4;

/// AC-3 syncframe size in 16-bit words, indexed `[frmsizecod][fscod]`, where
/// `fscod` selects 48 / 44.1 / 32 kHz (ATSC A/52 Table 5.18). The 44.1 kHz column
/// carries the +1-word padding some rates need. `frmsizecod` above 37 is invalid.
const AC3_FRAME_SIZE_WORDS: [[u16; 3]; 38] = [
    [64, 69, 96],
    [64, 70, 96],
    [80, 87, 120],
    [80, 88, 120],
    [96, 104, 144],
    [96, 105, 144],
    [112, 121, 168],
    [112, 122, 168],
    [128, 139, 192],
    [128, 140, 192],
    [160, 174, 240],
    [160, 175, 240],
    [192, 208, 288],
    [192, 209, 288],
    [224, 243, 336],
    [224, 244, 336],
    [256, 278, 384],
    [256, 279, 384],
    [320, 348, 480],
    [320, 349, 480],
    [384, 417, 576],
    [384, 418, 576],
    [448, 487, 672],
    [448, 488, 672],
    [512, 557, 768],
    [512, 558, 768],
    [640, 696, 960],
    [640, 697, 960],
    [768, 835, 1152],
    [768, 836, 1152],
    [896, 975, 1344],
    [896, 976, 1344],
    [1024, 1114, 1536],
    [1024, 1115, 1536],
    [1152, 1253, 1728],
    [1152, 1254, 1728],
    [1280, 1393, 1920],
    [1280, 1394, 1920],
];

/// Bitrates (kbit/s) indexed by the header's 4-bit field, per version and layer.
/// MPEG-1 has one table per layer; MPEG-2 / 2.5 (the low-sample-rate extension)
/// has one for Layer I and one shared by Layers II and III. Index 0 ("free
/// format") and 15 are invalid here and fail the parse.
const MP1_V1_BITRATES_KBPS: [u32; 16] = [
    0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0,
];
const MP1_V2_BITRATES_KBPS: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0,
];
const MP2_V1_BITRATES_KBPS: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0,
];
const MP3_V1_BITRATES_KBPS: [u32; 16] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
];
const LSF_V2_BITRATES_KBPS: [u32; 16] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
];
/// Sample rates for MPEG-1 (index 3 is reserved). MPEG-2 halves these, MPEG-2.5
/// quarters them.
const MPA_RATES_HZ: [u32; 4] = [44_100, 48_000, 32_000, 0];

/// The largest AC-3 syncframe, in bytes: the last row of the size table, which a
/// content sniffer needs two of to confirm a stream by its second header.
pub(crate) const AC3_MAX_FRAME_LEN: usize =
    AC3_FRAME_SIZE_WORDS[AC3_FRAME_SIZE_WORDS.len() - 1][2] as usize * 2;

/// Sample rates an AC-3 `fscod` selects; code 3 is reserved and fails the parse.
const AC3_RATES_HZ: [u32; 3] = [48_000, 44_100, 32_000];

/// Full-bandwidth channels each `acmod` codes, before `lfeon` adds the LFE one
/// (ATSC A/52 Table 5.8). Code 0 is the dual-mono `1+1` pair.
pub(crate) const AC3_ACMOD_CHANNELS: [u8; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// The decoded fields of one AC-3 syncframe header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ac3Header {
    pub(crate) sample_rate: u32,
    pub(crate) frame_len: usize,
    // `frmsizecod` without its low bit, which pads a 44.1 kHz frame by one word
    bit_rate_code: u8,
    acmod: u8,
    lfeon: u8,
}

impl Ac3Header {
    /// Whether two headers describe the same stream, the test a resync uses to
    /// confirm a candidate sync against the frame behind it. Rate and bit rate
    /// are `fscod` and the upper bits of `frmsizecod`, which a constant-bitrate
    /// AC-3 stream holds fixed. The length is not: at 44.1 kHz every other frame
    /// is one word longer.
    pub(crate) fn same_stream(&self, other: &Self) -> bool {
        self.sample_rate == other.sample_rate && self.bit_rate_code == other.bit_rate_code
    }

    pub(crate) fn channels(&self) -> u8 {
        AC3_ACMOD_CHANNELS[usize::from(self.acmod)] + self.lfeon
    }
}

/// The `bsid` of the AC-3 syncframe at `buf`, or `None` when `buf` does not open
/// on a syncword or is too short. Told apart from [`ac3_header`] so a caller can
/// name E-AC-3 (`bsid` above [`AC3_MAX_BSID`]) rather than report plain garbage.
pub(crate) fn ac3_bsid(buf: &[u8]) -> Option<u8> {
    let head = buf.get(..AC3_HEADER_LEN)?;
    (head[0] == AC3_SYNC[0] && head[1] == AC3_SYNC[1]).then(|| head[5] >> 3)
}

/// Decode the AC-3 syncframe header at the start of `buf`, or `None` when `buf`
/// does not open on one: too short, no `0x0B77` syncword, a reserved `fscod` (3)
/// / `frmsizecod` (>= 38), or an E-AC-3 `bsid`. Byte 4 holds `fscod` in its top
/// 2 bits and `frmsizecod` in the low 6, whose pair gives the length in 16-bit
/// words; byte 6 opens on `acmod`, with `lfeon` behind the mix-level fields
/// `acmod` selects.
pub(crate) fn ac3_header(buf: &[u8]) -> Option<Ac3Header> {
    let head = buf.get(..AC3_HEADER_LEN)?;
    if head[0] != AC3_SYNC[0] || head[1] != AC3_SYNC[1] {
        return None;
    }
    if head[5] >> 3 > AC3_MAX_BSID {
        return None; // E-AC-3: a different header layout entirely
    }
    let fscod = (head[4] >> 6) as usize;
    let frmsizecod = (head[4] & 0x3F) as usize;
    if fscod >= AC3_RATES_HZ.len() || frmsizecod >= AC3_FRAME_SIZE_WORDS.len() {
        return None; // reserved sample rate or frame-size code
    }
    let frame_len = (AC3_FRAME_SIZE_WORDS[frmsizecod][fscod] as usize).saturating_mul(2);
    if frame_len < AC3_HEADER_LEN {
        return None;
    }
    let acmod = ((head[6] >> 5) & 0x07) as usize;
    // `lfeon` sits behind the optional mix-level fields, whose presence `acmod`
    // decides; the widest layout still leaves it inside byte 6.
    let mut bits = 3;
    if acmod & 0x01 != 0 && acmod != 1 {
        bits += 2; // cmixlev
    }
    if acmod & 0x04 != 0 {
        bits += 2; // surmixlev
    }
    if acmod == 2 {
        bits += 2; // dsurmod
    }
    let lfeon = (head[6] >> (7 - bits)) & 1;
    Some(Ac3Header {
        sample_rate: AC3_RATES_HZ[fscod],
        frame_len,
        bit_rate_code: (frmsizecod >> 1) as u8,
        acmod: acmod as u8,
        lfeon,
    })
}

/// Audio blocks an E-AC-3 access unit codes, the count MP4 samples and AC-3
/// syncframes have too.
const EAC3_BLOCKS_PER_ACCESS_UNIT: u8 = 6;
const EAC3_SAMPLES_PER_BLOCK: u32 = 256;
/// Blocks each `numblkscod` codes. A half-rate stream (`fscod` 3) always has 6.
const EAC3_BLOCKS: [u8; 4] = [1, 2, 3, EAC3_BLOCKS_PER_ACCESS_UNIT];
const EAC3_STRMTYP_DEPENDENT: u8 = 1;
const EAC3_STRMTYP_RESERVED: u8 = 3;
/// Speakers each `chan_loc` bit adds, from bit 0: Lc/Rc, Lrs/Rrs, Cs, Ts,
/// Lsd/Rsd, Lw/Rw, Lvh/Rvh, Cvh and LFE2 (ETSI TS 102 366 F.6.2.13).
const EAC3_LOCATION_CHANNELS: [u8; 9] = [2, 2, 1, 1, 2, 2, 2, 1, 1];

/// The decoded fields of one syncframe of an E-AC-3 stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Eac3Header {
    pub(crate) sample_rate: u32,
    pub(crate) frame_len: usize,
    blocks: u8,
    dependent: bool,
    substream_id: u8,
    acmod: u8,
    lfeon: u8,
}

impl Eac3Header {
    /// Whether this frame starts the next run of blocks of the main program.
    pub(crate) fn leads_access_unit(&self) -> bool {
        !self.dependent && self.substream_id == 0
    }
}

// ETSI TS 102 366 E.1.2.2, the syncframe header up to lfeon. Blu-ray streams code the main program's core as AC-3
pub(crate) fn eac3_header(buf: &[u8]) -> Option<Eac3Header> {
    const EAC3_MAX_BSID: u8 = 16;
    if ac3_bsid(buf)? <= AC3_MAX_BSID {
        let core = ac3_header(buf)?;
        return Some(Eac3Header {
            sample_rate: core.sample_rate,
            frame_len: core.frame_len,
            blocks: EAC3_BLOCKS_PER_ACCESS_UNIT,
            dependent: false,
            substream_id: 0,
            acmod: core.acmod,
            lfeon: core.lfeon,
        });
    }
    if ac3_bsid(buf)? > EAC3_MAX_BSID {
        return None;
    }
    let stream_type = buf[2] >> 6;
    let frame_len = (usize::from(buf[2] & 0x07) << 8 | usize::from(buf[3])) * 2 + 2;
    if stream_type == EAC3_STRMTYP_RESERVED || frame_len < AC3_HEADER_LEN {
        return None;
    }
    let fields = buf[4];
    let block_code = usize::from(fields >> 4 & 0x03);
    let (sample_rate, blocks) = match AC3_RATES_HZ.get(usize::from(fields >> 6)) {
        Some(rate) => (*rate, EAC3_BLOCKS[block_code]),
        // fscod 3 moves the rate to fscod2, which selects half of each
        None => (
            AC3_RATES_HZ.get(block_code)? / 2,
            EAC3_BLOCKS_PER_ACCESS_UNIT,
        ),
    };
    Some(Eac3Header {
        sample_rate,
        frame_len,
        blocks,
        dependent: stream_type == EAC3_STRMTYP_DEPENDENT,
        substream_id: buf[2] >> 3 & 0x07,
        acmod: fields >> 1 & 0x07,
        lfeon: fields & 1,
    })
}

/// The `chan_loc` bits of the speakers a dependent substream's `chanmap` names
/// beyond the ones a 5.1 program has. `None` when the frame has no `chanmap`.
fn eac3_dependent_locations(frame: &[u8]) -> Option<u16> {
    let mut bits = crate::annexb::BitReader::new(frame.get(5..)?);
    bits.skip_bits(5)?; // bsid
    let programs = if frame[4] >> 1 & 0x07 == 0 { 2 } else { 1 };
    for _ in 0..programs {
        bits.skip_bits(5)?; // dialnorm
        if bits.read_bits(1)? == 1 {
            bits.skip_bits(8)?; // compr
        }
    }
    if bits.read_bits(1)? == 0 {
        return None;
    }
    let map = bits.read_bits(16)? as u16;
    // chanmap counts its locations from the top bit, chan_loc from the bottom one
    let location = |position: u16| map >> (15 - position) & 1;
    let shared = (5..=12).fold(0, |bits, position| {
        bits | location(position) << (position - 5)
    });
    Some(shared | location(14) << 8)
}

pub(crate) fn eac3_location_channels(chan_loc: u16) -> u8 {
    EAC3_LOCATION_CHANNELS
        .iter()
        .enumerate()
        .filter(|(bit, _)| chan_loc >> bit & 1 == 1)
        .map(|(_, channels)| channels)
        .sum()
}

/// One independent substream of an access unit with its dependent substreams.
#[derive(Clone, Copy, Debug)]
struct Eac3Program {
    substream_id: u8,
    #[cfg(feature = "std")]
    sample_rate_code: u8,
    #[cfg(feature = "std")]
    bsid: u8,
    acmod: u8,
    lfeon: u8,
    #[cfg(feature = "std")]
    dependent_ids: u8,
    chan_loc: u16,
}

/// The syncframes that code the same six audio blocks: every frame of the main
/// program over those blocks, with its dependent substreams and any other program.
#[derive(Clone, Debug)]
pub(crate) struct Eac3AccessUnit {
    pub(crate) len: usize,
    pub(crate) samples: u32,
    pub(crate) sample_rate: u32,
    /// The bytes behind it show where it ends.
    pub(crate) ended: bool,
    programs: alloc::vec::Vec<Eac3Program>,
}

impl Eac3AccessUnit {
    /// Channels of the main program, the one a decoder outputs.
    pub(crate) fn channels(&self) -> u8 {
        self.programs.first().map_or(0, |program| {
            AC3_ACMOD_CHANNELS[usize::from(program.acmod)]
                + program.lfeon
                + eac3_location_channels(program.chan_loc)
        })
    }
}

/// The access unit at the start of `buf`, or `None` when no whole syncframe of a
/// main program is there.
pub(crate) fn eac3_access_unit(buf: &[u8]) -> Option<Eac3AccessUnit> {
    // eight programs of nine substreams, each block in a frame of its own
    const MAX_SYNCFRAMES: usize = 8 * 9 * EAC3_BLOCKS_PER_ACCESS_UNIT as usize;
    let first = eac3_header(buf).filter(Eac3Header::leads_access_unit)?;
    let mut unit = Eac3AccessUnit {
        len: 0,
        samples: 0,
        sample_rate: first.sample_rate,
        ended: true,
        programs: alloc::vec::Vec::new(),
    };
    let mut blocks = 0;
    for _ in 0..MAX_SYNCFRAMES {
        let rest = &buf[unit.len..];
        let Some(header) = eac3_header(rest) else {
            unit.ended = rest.len() >= AC3_HEADER_LEN;
            break;
        };
        if header.leads_access_unit() && blocks >= EAC3_BLOCKS_PER_ACCESS_UNIT {
            break;
        }
        let Some(frame) = rest.get(..header.frame_len) else {
            unit.ended = false;
            break;
        };
        if header.leads_access_unit() {
            blocks += header.blocks;
        }
        unit.note_syncframe(&header, frame);
        unit.len += header.frame_len;
    }
    unit.samples = u32::from(blocks) * EAC3_SAMPLES_PER_BLOCK;
    (unit.len > 0).then_some(unit)
}

impl Eac3AccessUnit {
    fn note_syncframe(&mut self, header: &Eac3Header, frame: &[u8]) {
        if header.dependent {
            // dependent substreams follow the independent one they extend
            if let Some(program) = self.programs.last_mut() {
                #[cfg(feature = "std")]
                {
                    program.dependent_ids |= 1 << header.substream_id;
                }
                program.chan_loc |= eac3_dependent_locations(frame).unwrap_or(0);
            }
            return;
        }
        let known = |program: &Eac3Program| program.substream_id == header.substream_id;
        if self.programs.iter().any(known) {
            return;
        }
        self.programs.push(Eac3Program {
            substream_id: header.substream_id,
            #[cfg(feature = "std")]
            sample_rate_code: frame[4] >> 6,
            #[cfg(feature = "std")]
            bsid: frame[5] >> 3,
            acmod: header.acmod,
            lfeon: header.lfeon,
            #[cfg(feature = "std")]
            dependent_ids: 0,
            chan_loc: 0,
        });
    }
}

/// The EC3SpecificBox payload (ETSI TS 102 366 F.6) an MP4 `ec-3` entry carries,
/// from the access unit at the start of `buf`.
#[cfg(feature = "std")]
pub(crate) fn eac3_specific_box(buf: &[u8]) -> Option<alloc::vec::Vec<u8>> {
    let unit = eac3_access_unit(buf)?;
    let bit_rate = unit.len as u64 * 8 * u64::from(unit.sample_rate) / u64::from(unit.samples);
    let mut w = crate::annexb::BitWriter::default();
    w.write_bits((bit_rate / 1000).min(0x1FFF) as u32, 13);
    w.write_bits(unit.programs.len() as u32 - 1, 3);
    for program in &unit.programs {
        w.write_bits(u32::from(program.sample_rate_code), 2);
        w.write_bits(u32::from(program.bsid), 5);
        w.write_bits(0, 1 + 1 + 3); // reserved, asvc, bsmod
        w.write_bits(u32::from(program.acmod), 3);
        w.write_bits(u32::from(program.lfeon), 1);
        w.write_bits(0, 3); // reserved
        w.write_bits(program.dependent_ids.count_ones(), 4);
        if program.dependent_ids == 0 {
            w.write_bits(0, 1); // reserved
        } else {
            w.write_bits(u32::from(program.chan_loc), 9);
        }
    }
    Some(w.into_bytes())
}

/// The AC3SpecificBox payload (ETSI TS 102 366 F.4) an MP4 `ac-3` entry carries,
/// from the syncframe at the start of `frame`.
#[cfg(feature = "std")]
pub(crate) fn ac3_specific_box(frame: &[u8]) -> Option<alloc::vec::Vec<u8>> {
    let header = ac3_header(frame)?;
    let mut w = crate::annexb::BitWriter::default();
    w.write_bits(u32::from(frame[4] >> 6), 2); // fscod
    w.write_bits(u32::from(frame[5] >> 3), 5); // bsid
    w.write_bits(u32::from(frame[5] & 0x07), 3); // bsmod
    w.write_bits(u32::from(header.acmod), 3);
    w.write_bits(u32::from(header.lfeon), 1);
    w.write_bits(u32::from(header.bit_rate_code), 5);
    w.write_bits(0, 5); // reserved
    Some(w.into_bytes())
}

// A/52 A.4.3: the AC-3_audio_stream_descriptor of the stream `frame` belongs to
pub(crate) fn ac3_audio_stream_descriptor(frame: &[u8]) -> Option<alloc::vec::Vec<u8>> {
    const DESC_TAG_AC3_AUDIO_STREAM: u8 = 0x81;
    let header = ac3_header(frame)?;
    let mut w = crate::annexb::BitWriter::default();
    w.write_bits(u32::from(frame[4] >> 6), 3); // sample_rate_code
    w.write_bits(u32::from(frame[5] >> 3), 5); // bsid
    w.write_bits(u32::from(header.bit_rate_code), 6);
    w.write_bits(0, 2); // surround_mode, not indicated
    w.write_bits(u32::from(frame[5] & 0x07), 3); // bsmod
    w.write_bits(u32::from(header.acmod), 4); // num_channels
    w.write_bits(1, 1); // full_svc
    w.write_bits(0xFF, 8); // langcod, deprecated
    if header.acmod == 0 {
        w.write_bits(0xFF, 8); // langcod2
    }
    let body = w.into_bytes();
    let mut descriptor = alloc::vec![DESC_TAG_AC3_AUDIO_STREAM, body.len() as u8];
    descriptor.extend(body);
    Some(descriptor)
}

// the ATSC E-AC-3 descriptor of the stream `unit` belongs to, `None` with an associated service in the stream
pub(crate) fn eac3_audio_stream_descriptor(unit: &[u8]) -> Option<alloc::vec::Vec<u8>> {
    const DESC_TAG_EAC3_AUDIO_STREAM: u8 = 0xCC;
    const DUAL_MONO: u32 = 1;
    const STEREO: u32 = 2;
    const UP_TO_FIVE_ONE: u32 = 4;
    const ABOVE_FIVE_ONE: u32 = 5;
    let access_unit = eac3_access_unit(unit)?;
    let [program] = access_unit.programs[..] else {
        return None;
    };
    let number_of_channels = match program.acmod {
        _ if program.chan_loc != 0 => ABOVE_FIVE_ONE,
        0 => DUAL_MONO,
        1 => 0,
        2 => STEREO,
        _ => UP_TO_FIVE_ONE,
    };
    let mut w = crate::annexb::BitWriter::default();
    w.write_bits(1, 1); // reserved
    w.write_bits(1, 1); // bsid_flag
    w.write_bits(0, 1 + 1 + 1 + 3); // mainid, asvc, mixinfoexists, substreams 1 to 3
    w.write_bits(1, 1); // reserved
    w.write_bits(1, 1); // full_service_flag
    w.write_bits(0, 3); // audio_service_type, complete main
    w.write_bits(number_of_channels, 3);
    w.write_bits(0, 2); // no language codes
    w.write_bits(1, 1); // reserved
    w.write_bits(u32::from(ac3_bsid(unit)?), 5);
    let body = w.into_bytes();
    let mut descriptor = alloc::vec![DESC_TAG_EAC3_AUDIO_STREAM, body.len() as u8];
    descriptor.extend(body);
    Some(descriptor)
}

/// Length in bytes of the AC-3 syncframe starting at `buf`, for the callers that
/// only split a stream into frames.
pub(crate) fn ac3_frame_len(buf: &[u8]) -> Option<usize> {
    Some(ac3_header(buf)?.frame_len)
}

/// One self-syncing bitstream's frame header, the part a byte-stream parser needs
/// to walk from frame to frame.
pub(crate) trait SyncFrameHeader: Sized {
    /// Bytes of header [`SyncFrameHeader::parse`] reads.
    const HEADER_LEN: usize;

    // false for a header long enough to be trusted without another behind its frame
    const NEEDS_NEXT_HEADER: bool = true;

    /// Decode the header at the start of `buf`, or `None` when `buf` does not
    /// open on a usable one.
    fn parse(buf: &[u8]) -> Option<Self>;

    /// Bytes this frame occupies, header included.
    fn coded_bytes(&self) -> usize;

    /// Whether `next`, the header decoded at this frame's end, confirms the
    /// candidate sync was real.
    fn confirms_sync(&self, next: &Self) -> bool;
}

impl SyncFrameHeader for Ac3Header {
    const HEADER_LEN: usize = AC3_HEADER_LEN;

    fn parse(buf: &[u8]) -> Option<Self> {
        ac3_header(buf)
    }

    fn coded_bytes(&self) -> usize {
        self.frame_len
    }

    fn confirms_sync(&self, next: &Self) -> bool {
        self.same_stream(next)
    }
}

impl SyncFrameHeader for Eac3Header {
    const HEADER_LEN: usize = AC3_HEADER_LEN;

    fn parse(buf: &[u8]) -> Option<Self> {
        eac3_header(buf)
    }

    fn coded_bytes(&self) -> usize {
        self.frame_len
    }

    fn confirms_sync(&self, next: &Self) -> bool {
        self.sample_rate == next.sample_rate
    }
}

/// Where the next frame starts and how long it is, or that the buffer does not
/// yet hold enough to say.
pub(crate) enum Located {
    Frame { start: usize, len: usize },
    // `junk` is the leading bytes no frame or ID3v2 tag can start in
    NeedMore { junk: usize },
}

/// Finds the frames of a byte stream one after another, for a caller that drops the
/// returned bytes from the front of its buffer each time.
///
/// While searching, a candidate header must be confirmed by the one at its frame
/// length: audio data aliases a frame sync often, and a mis-framed buffer feeds the
/// decoder noise. A frame that starts where the frame before it ended, in the same
/// coding, needs no header behind it: another stream or a tag can follow it. It is
/// dropped only when a confirmed frame starts inside it, which is how a cut shows.
/// An ID3v2 tag between frames confirms the frame before it and is skipped.
#[derive(Debug)]
pub(crate) struct FrameLocator<H> {
    // the header of the frame that ended at the front of the buffer
    last: Option<H>,
}

impl<H> Default for FrameLocator<H> {
    fn default() -> Self {
        Self { last: None }
    }
}

impl<H: SyncFrameHeader> FrameLocator<H> {
    pub(crate) fn reset(&mut self) {
        self.last = None;
    }

    // at `eos` a complete frame at the end of `buf` is taken as it stands and a truncated one is left behind
    pub(crate) fn locate(&mut self, buf: &[u8], eos: bool) -> Located {
        let following_len = H::parse(buf)
            .filter(|header| {
                self.last
                    .as_ref()
                    .is_some_and(|last| last.confirms_sync(header))
            })
            .map(|header| header.coded_bytes());
        let located = match following_len {
            Some(len) => match search_frame::<H>(buf, len, eos) {
                Search::Frame { start, len } => Located::Frame { start, len },
                Search::Incomplete { start } if start == 0 || !eos => Located::NeedMore { junk: 0 },
                Search::Incomplete { .. } | Search::Exhausted { .. } => {
                    Located::Frame { start: 0, len }
                }
            },
            None => match search_frame::<H>(buf, buf.len(), eos) {
                Search::Frame { start, len } => Located::Frame { start, len },
                Search::Incomplete { start } => Located::NeedMore { junk: start },
                Search::Exhausted { junk } => Located::NeedMore { junk },
            },
        };
        match located {
            Located::Frame { start, .. } => self.last = H::parse(&buf[start..]),
            Located::NeedMore { junk } if junk > 0 => self.last = None,
            Located::NeedMore { .. } => {}
        }
        located
    }
}

enum Search {
    Frame { start: usize, len: usize },
    // what starts here goes on past the buffer
    Incomplete { start: usize },
    // nothing confirmed, `junk` is the leading bytes no frame or ID3v2 tag can start in
    Exhausted { junk: usize },
}

// the first confirmed frame that starts before `start_limit`
fn search_frame<H: SyncFrameHeader>(buf: &[u8], start_limit: usize, eos: bool) -> Search {
    let mut start = 0;
    let mut last_frame_candidate = None;
    while start < start_limit && start + H::HEADER_LEN <= buf.len() {
        // HLS segments of a bare audio stream each open on an ID3v2 tag
        if let Some(tag_len) = id3v2_len(&buf[start..]) {
            if start + tag_len > buf.len() {
                return Search::Incomplete { start };
            }
            start += tag_len;
            continue;
        }
        let Some(header) = H::parse(&buf[start..]) else {
            start += 1;
            continue;
        };
        let end = start + header.coded_bytes();
        if end + H::HEADER_LEN > buf.len() {
            if eos && end <= buf.len() {
                return Search::Frame {
                    start,
                    len: header.coded_bytes(),
                };
            }
            return Search::Incomplete { start };
        }
        let after = &buf[end..];
        let confirmed = match H::parse(after) {
            _ if !H::NEEDS_NEXT_HEADER => true,
            Some(next) => header.confirms_sync(&next),
            None if after.starts_with(&ID3V2_MAGIC) && after.len() < ID3V2_HEADER_LEN => {
                if !eos {
                    return Search::Incomplete { start };
                }
                true
            }
            None => id3v2_len(after).is_some(),
        };
        if confirmed {
            return Search::Frame {
                start,
                len: header.coded_bytes(),
            };
        }
        // parsers strip an ID3v1 trailer at the end of the stream, which leaves this frame last
        if after.len() <= ID3V1_LEN {
            last_frame_candidate.get_or_insert(start);
        }
        start += 1;
    }
    // the tail may hold the first bytes of an ID3v2 header
    let junk = start
        .min(buf.len().saturating_sub(ID3V2_HEADER_LEN - 1))
        .min(last_frame_candidate.unwrap_or(usize::MAX));
    Search::Exhausted { junk }
}

/// Which layer an MPEG audio frame is coded in. Layer I is decoded so a parser
/// can name it in the error it fails with; nothing here decodes Layer I audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MpaLayer {
    One,
    Two,
    Three,
}

/// Which MPEG audio version a frame is coded in: the sample rate and, for
/// Layer III, the frame's sample count both follow from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MpaVersion {
    Mpeg1,
    Mpeg2,
    Mpeg25,
}

/// The decoded fields of one MPEG audio frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MpaHeader {
    pub(crate) version: MpaVersion,
    pub(crate) layer: MpaLayer,
    pub(crate) sample_rate: u32,
    pub(crate) channels: u8,
    /// Coded bitrate in bits per second. Constant across a CBR stream, which is
    /// how `xingmux` decides between the `Xing` and `Info` marks.
    pub(crate) bitrate: u32,
    /// Samples per channel this frame decodes to, the presentation-time step.
    pub(crate) samples_per_frame: u32,
    pub(crate) frame_len: usize,
    // a 16-bit CRC follows the header
    pub(crate) has_crc: bool,
}

impl MpaHeader {
    /// Whether two headers describe the same stream, the test a resync uses to
    /// confirm a candidate sync against the frame behind it.
    pub(crate) fn same_stream(&self, other: &Self) -> bool {
        self.version == other.version
            && self.layer == other.layer
            && self.sample_rate == other.sample_rate
    }
}

// the CBR bitrates of MP3 at `sample_rate`, lowest first, `None` at a rate MP3 does not have
#[cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "mp3-encode"
))]
pub(crate) fn mp3_bitrates_kbps(sample_rate: u32) -> Option<&'static [u32]> {
    // index 0 is free format and 15 is reserved
    const MPEG1: &[u32] = MP3_V1_BITRATES_KBPS.split_at(15).0.split_at(1).1;
    const MPEG2: &[u32] = LSF_V2_BITRATES_KBPS.split_at(15).0.split_at(1).1;
    // LAME codes MPEG-2.5 at 64 kbit/s and below
    const MPEG25: &[u32] = MPEG2.split_at(8).0;
    match sample_rate {
        32_000 | 44_100 | 48_000 => Some(MPEG1),
        16_000 | 22_050 | 24_000 => Some(MPEG2),
        8_000 | 11_025 | 12_000 => Some(MPEG25),
        _ => None,
    }
}

/// Decode the MPEG audio frame header at the start of `buf`, or `None` when
/// `buf` does not open on one. The 4-byte header carries an 11-bit sync
/// (`0xFFE`), version, layer, bitrate and sample-rate indices, a padding bit and
/// the channel mode; the length is `samples_per_frame / 8 * bitrate / rate`
/// plus the padding slot (4 bytes in Layer I, 1 otherwise). A free-format or
/// reserved header has no computable length and fails.
pub(crate) fn mpa_header(buf: &[u8]) -> Option<MpaHeader> {
    let h = buf.get(..MPA_HEADER_LEN)?;
    if h[0] != 0xFF || (h[1] & 0xE0) != 0xE0 {
        return None;
    }
    let version = match (h[1] >> 3) & 0x03 {
        3 => MpaVersion::Mpeg1,
        2 => MpaVersion::Mpeg2,
        0 => MpaVersion::Mpeg25,
        _ => return None, // reserved version
    };
    let layer = match (h[1] >> 1) & 0x03 {
        3 => MpaLayer::One,
        2 => MpaLayer::Two,
        1 => MpaLayer::Three,
        _ => return None, // reserved layer
    };
    let lsf = version != MpaVersion::Mpeg1;
    let bitrates = match (layer, lsf) {
        (MpaLayer::One, false) => &MP1_V1_BITRATES_KBPS,
        (MpaLayer::One, true) => &MP1_V2_BITRATES_KBPS,
        (MpaLayer::Two, false) => &MP2_V1_BITRATES_KBPS,
        (MpaLayer::Three, false) => &MP3_V1_BITRATES_KBPS,
        (_, true) => &LSF_V2_BITRATES_KBPS,
    };
    let bitrate = bitrates[((h[2] >> 4) & 0x0F) as usize].saturating_mul(1_000);
    let mut sample_rate = MPA_RATES_HZ[((h[2] >> 2) & 0x03) as usize];
    // The low-sample-rate extensions: MPEG-2 halves, MPEG-2.5 quarters.
    sample_rate >>= match version {
        MpaVersion::Mpeg1 => 0,
        MpaVersion::Mpeg2 => 1,
        MpaVersion::Mpeg25 => 2,
    };
    if bitrate == 0 || sample_rate == 0 {
        return None; // free-format / reserved: no computable frame length
    }
    let samples_per_frame = match (layer, lsf) {
        (MpaLayer::One, _) => 384,
        (MpaLayer::Three, true) => 576,
        _ => 1152,
    };
    let padding = ((h[2] >> 1) & 1) as usize;
    let frame_len = match layer {
        // Layer I is coded in 4-byte slots, so its padding is one slot too.
        MpaLayer::One => (12 * bitrate / sample_rate) as usize * 4 + padding * 4,
        _ => (samples_per_frame / 8 * bitrate / sample_rate) as usize + padding,
    };
    // Mode 3 is single_channel; the other three modes are two-channel codings.
    let channels = if (h[3] >> 6) & 0x03 == 3 { 1 } else { 2 };
    (frame_len >= MPA_HEADER_LEN).then_some(MpaHeader {
        version,
        layer,
        sample_rate,
        channels,
        bitrate,
        samples_per_frame,
        frame_len,
        has_crc: h[1] & 1 == 0,
    })
}

impl SyncFrameHeader for MpaHeader {
    const HEADER_LEN: usize = MPA_HEADER_LEN;

    fn parse(buf: &[u8]) -> Option<Self> {
        mpa_header(buf)
    }

    fn coded_bytes(&self) -> usize {
        self.frame_len
    }

    fn confirms_sync(&self, next: &Self) -> bool {
        self.same_stream(next)
    }
}

/// The tags a VBR header frame is marked with: `Xing` on a variable-bitrate
/// stream, `Info` on a constant-bitrate one.
pub(crate) const XING_TAG_VBR: &[u8; 4] = b"Xing";
pub(crate) const XING_TAG_CBR: &[u8; 4] = b"Info";
const VBRI_TAG: &[u8; 4] = b"VBRI";

/// Offset of the VBRI header within its frame, counted from the frame's first
/// byte (the Fraunhofer encoder writes it at a fixed offset, unlike Xing).
const VBRI_OFFSET: usize = 36;

/// Xing flag bits, in the 4-byte big-endian word behind the tag: the frame
/// count, the byte count and the 100-entry seek table are present. Bit 3 marks a
/// quality indicator, which `xingmux` does not write.
pub(crate) const XING_FLAG_FRAMES: u32 = 0x0001;
pub(crate) const XING_FLAG_BYTES: u32 = 0x0002;
pub(crate) const XING_FLAG_TOC: u32 = 0x0004;
const XING_FLAG_QUALITY: u32 = 0x0008;

/// Entries in the Xing seek table, one per percent of the stream.
pub(crate) const XING_TOC_ENTRIES: usize = 100;

// the encoders whose tag behind the Xing fields records the delay and padding, as ffmpeg reads them
const LAME_TAG_ENCODERS: [&[u8; 4]; 3] = [b"LAME", b"Lavf", b"Lavc"];
// 9 bytes of encoder version, then revision, lowpass, peak, two gains, flags and bitrate
pub(crate) const LAME_DELAY_PADDING_AT: usize = 21;
pub(crate) const LAME_PADDING_BITS: u32 = 12;

// samples an MP3 decoder outputs ahead of the first encoded one
pub(crate) const MP3_DECODER_DELAY: u64 = 529;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mp3Gapless {
    // samples the encoder put ahead of the audio
    pub(crate) encoder_delay: u32,
    // samples the encoder put after the audio, to fill the last frame
    pub(crate) padding: u32,
    // the audio frames behind the header frame
    pub(crate) frames: Option<u32>,
}

// the delay and padding a LAME tag records in a Xing / Info header frame
pub(crate) fn mp3_gapless(data: &[u8], header: &MpaHeader) -> Option<Mp3Gapless> {
    if header.layer != MpaLayer::Three {
        return None;
    }
    let tag_at = MPA_HEADER_LEN + side_info_len(header);
    let tag = data.get(tag_at..tag_at.checked_add(4)?)?;
    if tag != XING_TAG_VBR && tag != XING_TAG_CBR {
        return None;
    }
    let flags = be_u32(data, tag_at + 4)?;
    let mut at = tag_at + 8;
    let frames = match flags & XING_FLAG_FRAMES {
        0 => None,
        _ => Some(be_u32(data, at)?),
    };
    let skipped = [
        (XING_FLAG_FRAMES, 4),
        (XING_FLAG_BYTES, 4),
        (XING_FLAG_TOC, XING_TOC_ENTRIES),
        (XING_FLAG_QUALITY, 4),
    ];
    for (flag, len) in skipped {
        if flags & flag != 0 {
            at += len;
        }
    }
    let encoder = data.get(at..at.checked_add(4)?)?;
    if !LAME_TAG_ENCODERS.iter().any(|known| encoder == &known[..]) {
        return None;
    }
    let delay_padding = be_u24(data, at + LAME_DELAY_PADDING_AT)?;
    Some(Mp3Gapless {
        encoder_delay: delay_padding >> LAME_PADDING_BITS,
        padding: delay_padding & ((1 << LAME_PADDING_BITS) - 1),
        frames,
    })
}

/// Bytes of side information between the header and the Xing tag. The size
/// follows from the version and channel mode.
pub(crate) fn side_info_len(header: &MpaHeader) -> usize {
    match (header.version, header.channels) {
        (MpaVersion::Mpeg1, 1) => 17,
        (MpaVersion::Mpeg1, _) => 32,
        (_, 1) => 9,
        (_, _) => 17,
    }
}

/// Whether this frame is the Xing / Info / VBRI header rather than audio: a
/// Layer III frame whose payload opens, right after the side information, on
/// one of the VBR tags.
pub(crate) fn is_vbr_header_frame(data: &[u8], header: &MpaHeader) -> bool {
    if header.layer != MpaLayer::Three {
        return false;
    }
    let tag_at = |offset: usize| data.get(offset..offset.checked_add(4)?);
    let xing = tag_at(MPA_HEADER_LEN + side_info_len(header));
    [XING_TAG_VBR, XING_TAG_CBR]
        .iter()
        .any(|tag| xing == Some(&tag[..]))
        || tag_at(VBRI_OFFSET) == Some(&VBRI_TAG[..])
}

/// Length in bytes of the MPEG audio frame starting at `buf`, for the callers
/// that split a Layer II (`mp2`) / Layer III (`mp3`) stream. Layer I fails here
/// rather than widening what those callers accept as a sync.
pub(crate) fn mpa_frame_len(buf: &[u8]) -> Option<usize> {
    let header = mpa_header(buf)?;
    (header.layer != MpaLayer::One).then_some(header.frame_len)
}

#[cfg(any(
    all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg"
    ),
    feature = "aac-decode",
    feature = "mpeg-audio-decode",
    feature = "std"
))]
pub(crate) fn split_frames(
    buf: &[u8],
    frame_len: fn(&[u8]) -> Option<usize>,
) -> alloc::vec::Vec<&[u8]> {
    // one MPEG-TS PES carries several frames back to back
    let mut frames = alloc::vec::Vec::new();
    let mut rest = buf;
    while let Some(frame) = frame_len(rest).and_then(|len| rest.get(..len)) {
        frames.push(frame);
        rest = &rest[frame.len()..];
    }
    frames
}

#[cfg(feature = "std")]
type FrameLength = fn(&[u8]) -> Option<usize>;

// `None` for a unit whose bytes do not frame themselves
#[cfg(feature = "std")]
pub(crate) fn framed_duration_ns(format: AudioFormat, unit: &[u8]) -> Option<u64> {
    let (frame_len, samples_per_frame, sample_rate): (FrameLength, _, _) = match format {
        AudioFormat::Aac => (
            adts_frame_len,
            SAMPLES_PER_ACCESS_UNIT,
            adts_header(unit)?.sample_rate,
        ),
        AudioFormat::Ac3 => (
            ac3_frame_len,
            AC3_SAMPLES_PER_FRAME,
            ac3_header(unit)?.sample_rate,
        ),
        AudioFormat::Eac3 => {
            let first = eac3_access_unit(unit)?;
            let access_unit_len = |rest: &[u8]| Some(eac3_access_unit(rest)?.len);
            (access_unit_len, first.samples, first.sample_rate)
        }
        AudioFormat::Mp2 | AudioFormat::Mp3 => {
            let header = mpa_header(unit)?;
            (mpa_frame_len, header.samples_per_frame, header.sample_rate)
        }
        _ => return None,
    };
    let samples = split_frames(unit, frame_len).len() as u64 * u64::from(samples_per_frame);
    Some(samples_to_ns(samples, sample_rate))
}

/// Synthetic MPEG audio and AC-3 frames, shared by the tests of the parsers and
/// of the content sniffer (all need a stream that frames the way a real one does).
#[cfg(test)]
pub(crate) mod test_frames {
    use alloc::vec;
    use alloc::vec::Vec;

    /// `fscod` 0 is 48 kHz and `frmsizecod` 20 is 384 words there, which makes
    /// every frame this long.
    pub(crate) const AC3_192K_48000_LEN: usize = 768;
    const FSCOD_48000: u8 = 0;
    const FRMSIZECOD_192K: u8 = 20;
    /// `acmod` 2 is the 2/0 stereo coding.
    const ACMOD_STEREO: u8 = 2;

    /// One stereo 48 kHz AC-3 syncframe, its payload filled with `fill`. `bsid`
    /// 8 is the plain AC-3 revision; `lfeon` follows `acmod` 2's `dsurmod`, so
    /// it sits five bits into byte 6 and is left clear here.
    pub(crate) fn ac3_frame(fill: u8) -> Vec<u8> {
        const BSID_AC3: u8 = 8;
        let mut frame = vec![
            super::AC3_SYNC[0],
            super::AC3_SYNC[1],
            0, // crc1 high
            0, // crc1 low
            (FSCOD_48000 << 6) | FRMSIZECOD_192K,
            BSID_AC3 << 3,
            ACMOD_STEREO << 5,
        ];
        frame.resize(AC3_192K_48000_LEN, fill);
        frame
    }

    /// Bitrate index 9 is 128 kbit/s in the MPEG-1 Layer III table and rate
    /// index 0 is 44100 Hz, which makes every frame this long.
    pub(crate) const MP3_128K_44100_LEN: usize = 417;
    const BITRATE_INDEX_128K: u8 = 9;
    const RATE_INDEX_44100: u8 = 0;
    /// Channel mode 3 is single_channel, mode 0 (stereo) is the default.
    const MODE_MONO: u8 = 3;

    /// One MPEG-1 Layer III frame at 128 kbit/s / 44100 Hz, its payload filled
    /// with `fill`.
    pub(crate) fn mp3_frame(mono: bool, fill: u8) -> Vec<u8> {
        let mode = if mono { MODE_MONO } else { 0 };
        let mut frame = vec![
            0xFF,
            0xFB, // sync, MPEG-1, Layer III, no CRC
            (BITRATE_INDEX_128K << 4) | (RATE_INDEX_44100 << 2),
            mode << 6,
        ];
        frame.resize(MP3_128K_44100_LEN, fill);
        frame
    }

    /// One stereo 44100 Hz Layer III frame at whatever bitrate `bitrate_index`
    /// codes, for a test that needs a stream whose frames differ in length.
    pub(crate) fn mp3_frame_at(bitrate_index: u8, fill: u8) -> Vec<u8> {
        let header = [
            0xFF,
            0xFB,
            (bitrate_index << 4) | (RATE_INDEX_44100 << 2),
            0,
        ];
        let len = super::mpa_header(&header)
            .expect("a bitrate index the table codes")
            .frame_len;
        let mut frame = Vec::from(header);
        frame.resize(len, fill);
        frame
    }
}

#[cfg(all(
    test,
    any(
        all(
            any(target_os = "linux", target_os = "macos", windows),
            feature = "ffmpeg"
        ),
        feature = "aac-decode",
        feature = "mpeg-audio-decode"
    )
))]
mod split_frames_tests {
    use super::{ac3_frame_len, mpa_frame_len, split_frames};
    use alloc::vec;
    use alloc::vec::Vec;

    #[cfg(any(
        all(
            any(target_os = "linux", target_os = "macos", windows),
            feature = "ffmpeg"
        ),
        feature = "aac-decode"
    ))]
    fn adts_frames(buf: &[u8]) -> Vec<&[u8]> {
        split_frames(buf, crate::aacparse::adts_frame_len)
    }

    fn mpa_frames(buf: &[u8]) -> Vec<&[u8]> {
        split_frames(buf, mpa_frame_len)
    }

    fn ac3_frames(buf: &[u8]) -> Vec<&[u8]> {
        split_frames(buf, ac3_frame_len)
    }

    #[cfg(any(
        all(
            any(target_os = "linux", target_os = "macos", windows),
            feature = "ffmpeg"
        ),
        feature = "aac-decode"
    ))]
    /// A minimal `len`-byte ADTS frame: a 7-byte header zero-padded to `len`.
    fn adts(len: usize) -> Vec<u8> {
        const ADTS_HEADER_LEN: usize = 7;
        crate::aacparse::test_frames::adts_au(&vec![0u8; len - ADTS_HEADER_LEN])
    }

    #[cfg(any(
        all(
            any(target_os = "linux", target_os = "macos", windows),
            feature = "ffmpeg"
        ),
        feature = "aac-decode"
    ))]
    #[test]
    fn splits_concatenated_adts_frames() {
        let mut buf = adts(20);
        buf.extend_from_slice(&adts(13));
        let frames = adts_frames(&buf);
        assert_eq!(frames.len(), 2, "two back-to-back ADTS frames split apart");
        assert_eq!(frames[0].len(), 20);
        assert_eq!(frames[1].len(), 13);
    }

    #[cfg(any(
        all(
            any(target_os = "linux", target_os = "macos", windows),
            feature = "ffmpeg"
        ),
        feature = "aac-decode"
    ))]
    #[test]
    fn drops_a_truncated_tail() {
        let mut buf = adts(20);
        buf.extend_from_slice(&adts(30)[..10]); // a second frame claiming 30 bytes, only 10 present
        let frames = adts_frames(&buf);
        assert_eq!(
            frames.len(),
            1,
            "the complete frame is kept, the truncated tail dropped"
        );
        assert_eq!(frames[0].len(), 20);
    }

    #[cfg(any(
        all(
            any(target_os = "linux", target_os = "macos", windows),
            feature = "ffmpeg"
        ),
        feature = "aac-decode"
    ))]
    #[test]
    fn bails_without_a_syncword() {
        assert!(adts_frames(&[0, 1, 2, 3, 4, 5, 6, 7]).is_empty());
    }

    /// A minimal MPEG-1 Layer II frame header: 384 kbit/s at 48 kHz, no padding
    /// (frame length = 144 * 384000 / 48000 = 1152 bytes), zero-padded.
    fn mpa() -> Vec<u8> {
        let mut f = vec![0u8; 1152];
        f[0] = 0xFF;
        f[1] = 0xFD; // sync + MPEG-1 + Layer II + no CRC
        f[2] = 0xE4; // bitrate index 14 (384k) + rate index 1 (48k) + no padding
        f
    }

    #[test]
    fn splits_concatenated_mpa_frames() {
        let mut buf = mpa();
        buf.extend_from_slice(&mpa());
        let frames = mpa_frames(&buf);
        assert_eq!(frames.len(), 2, "two back-to-back mp2 frames split apart");
        assert!(frames.iter().all(|f| f.len() == 1152));
    }

    /// A minimal Layer III frame, zero-padded to its computed length.
    /// MPEG-1: 128 kbit/s at 44.1 kHz = 144 * 128000 / 44100 = 417 bytes.
    /// MPEG-2.5: 32 kbit/s at 8 kHz = 72 * 32000 / 8000 = 288 bytes.
    fn mp3(mpeg1: bool) -> Vec<u8> {
        let (len, version_layer, bitrate_rate) = if mpeg1 {
            (417, 0xFBu8, 0x90u8) // MPEG-1 Layer III, bitrate index 9, rate index 0
        } else {
            (288, 0xE3, 0x48) // MPEG-2.5 Layer III, bitrate index 4, rate index 2
        };
        let mut f = vec![0u8; len];
        f[0] = 0xFF;
        f[1] = version_layer;
        f[2] = bitrate_rate;
        f
    }

    #[test]
    fn splits_concatenated_mp3_frames() {
        // Layer III uses its own bitrate table and, on MPEG-2.5, a half-size
        // frame: getting either wrong mis-splits the stream.
        for (mpeg1, len) in [(true, 417), (false, 288)] {
            let mut buf = mp3(mpeg1);
            buf.extend_from_slice(&mp3(mpeg1));
            let frames = mpa_frames(&buf);
            assert_eq!(frames.len(), 2, "mpeg1={mpeg1}");
            assert!(frames.iter().all(|f| f.len() == len), "mpeg1={mpeg1}");
        }
    }

    #[test]
    fn mpa_drops_truncated_tail_and_bad_headers() {
        let mut buf = mpa();
        buf.extend_from_slice(&mpa()[..40]); // truncated second frame
        assert_eq!(mpa_frames(&buf).len(), 1);
        // free-format bitrate (index 0) has no computable length: bail, no panic.
        let mut free = mpa();
        free[2] = 0x04;
        assert!(mpa_frames(&free).is_empty());
        assert!(mpa_frames(&[0xFF, 0xFD]).is_empty());
    }

    /// A minimal AC-3 frame: `0x0B77` sync, `fscod`/`frmsizecod` in byte 4, padded
    /// to its computed length. `frmsizecod` 20 at 48 kHz = 384 words = 768 bytes.
    /// The length comes from the shared header parser rather than a second copy
    /// of its size table.
    fn ac3(fscod: u8, frmsizecod: u8) -> Vec<u8> {
        let mut head = [0u8; super::AC3_HEADER_LEN];
        head[0] = 0x0B;
        head[1] = 0x77;
        head[4] = (fscod << 6) | (frmsizecod & 0x3F);
        let len = ac3_frame_len(&head).expect("a valid header has a length");
        let mut f = vec![0u8; len];
        f[..head.len()].copy_from_slice(&head);
        f
    }

    #[test]
    fn splits_concatenated_ac3_frames() {
        let mut buf = ac3(0, 20); // 48 kHz, 768 bytes
        buf.extend_from_slice(&ac3(0, 20));
        let frames = ac3_frames(&buf);
        assert_eq!(frames.len(), 2, "two back-to-back AC-3 frames split apart");
        assert!(frames.iter().all(|f| f.len() == 768));
    }

    #[test]
    fn ac3_drops_truncated_tail_and_rejects_bad_headers() {
        let mut buf = ac3(0, 20);
        buf.extend_from_slice(&ac3(0, 20)[..100]); // truncated second frame
        assert_eq!(ac3_frames(&buf).len(), 1);
        // reserved fscod (3) has no frame length: bail, no panic.
        let mut bad_rate = ac3(0, 20);
        bad_rate[4] = (3 << 6) | 20;
        assert!(ac3_frames(&bad_rate).is_empty());
        // no syncword, and a too-short buffer: both empty, no panic.
        assert!(ac3_frames(&[0, 1, 2, 3, 4]).is_empty());
        assert!(ac3_frames(&[0x0B, 0x77]).is_empty());
    }
}

#[cfg(test)]
mod locate_frame_tests {
    use super::{Ac3Header, FrameLocator, Located};
    use crate::id3::{ID3V2_HEADER_LEN, ID3V2_MAGIC};
    use alloc::vec;

    #[test]
    fn junk_with_no_sync_is_reported_up_to_a_possible_id3v2_header() {
        let junk = vec![0u8; 1000];
        let Located::NeedMore { junk: dropped } =
            FrameLocator::<Ac3Header>::default().locate(&junk, false)
        else {
            panic!("no frame in junk");
        };
        assert_eq!(dropped, junk.len() - (ID3V2_HEADER_LEN - 1));
    }

    #[test]
    fn junk_stops_at_an_id3v2_tag_still_arriving() {
        const JUNK_LEN: usize = 100;
        let mut buffer = vec![0u8; JUNK_LEN];
        buffer.extend(ID3V2_MAGIC);
        // version 2.4, no flags, a 1000-byte body that has not arrived
        buffer.extend([4, 0, 0, 0, 0, 0x07, 0x68]);
        let Located::NeedMore { junk } =
            FrameLocator::<Ac3Header>::default().locate(&buffer, false)
        else {
            panic!("no frame in junk");
        };
        assert_eq!(junk, JUNK_LEN);
    }

    #[test]
    fn eac3_header_reads_rate_and_channels() {
        use super::{ac3_header, eac3_header};
        // the first bytes of ffmpeg encodes, with ffprobe's rate and the acmod and lfeon of its layout
        let surround = [0x0B, 0x77, 0x03, 0xCE, 0x7F, 0x87, 0xC0, 0x00];
        let mono = [0x0B, 0x77, 0x00, 0x7F, 0x32, 0x87, 0xC0, 0x00];
        for (frame, sample_rate, layout) in [(surround, 44_100, (7, 1)), (mono, 48_000, (1, 0))] {
            let header = eac3_header(&frame).expect("the header parses");
            assert_eq!(header.sample_rate, sample_rate);
            assert_eq!((header.acmod, header.lfeon), layout);
            assert_eq!(ac3_header(&frame), None);
        }
    }

    // the headers a 7.1 Blu-ray stream opens each access unit with, both frames 2304 bytes
    fn blu_ray_access_unit() -> alloc::vec::Vec<u8> {
        const FRAME_LEN: usize = 2304;
        let mut unit = vec![0x0B, 0x77, 0, 0, 0x22, 6 << 3, 0xE1];
        unit.resize(FRAME_LEN, 0);
        unit.extend([0x0B, 0x77, 0x44, 0x7F, 0x3A]);
        unit.extend([0x87, 0xE1, 0xF1, 0xA0, 0x02, 0x08, 0x08]);
        unit.resize(2 * FRAME_LEN, 0);
        unit
    }

    #[test]
    fn dependent_substream_joins_its_core_and_adds_two_channels() {
        let unit = blu_ray_access_unit();
        let stream = [&unit[..], &unit[..]].concat();
        let parsed = super::eac3_access_unit(&stream).expect("the access unit parses");
        assert_eq!((parsed.len, parsed.samples), (unit.len(), 1536));
        assert_eq!((parsed.channels(), parsed.ended), (8, true));
        let last = super::eac3_access_unit(&unit).expect("the last access unit parses");
        assert!(!last.ended, "another dependent substream could follow");
    }

    #[test]
    fn an_endless_run_of_dependent_substreams_ends_the_access_unit() {
        let core = [0x0B, 0x77, 0x00, 0x03, 0x34, 0x80, 0x00, 0x00];
        let dependent = [0x0B, 0x77, 0x40, 0x03, 0x34, 0x80, 0x00, 0x00];
        let stream = [&core[..], &dependent.repeat(1000)].concat();
        let unit = super::eac3_access_unit(&stream).expect("the access unit parses");
        assert!(unit.ended);
        assert!(unit.len < stream.len());
    }

    #[test]
    fn the_atsc_descriptor_counts_channels_and_refuses_a_second_service() {
        let descriptor = super::eac3_audio_stream_descriptor;
        let unit = blu_ray_access_unit();
        assert_eq!(descriptor(&unit), Some(vec![0xCC, 3, 0xC0, 0xC5, 0x26]));
        // independent substreams 0 and 1, both 3/2 with an LFE channel
        let main = [0x0B, 0x77, 0x00, 0x03, 0x3F, 0x80, 0x00, 0x00];
        let associated = [0x0B, 0x77, 0x08, 0x03, 0x3F, 0x80, 0x00, 0x00];
        assert_eq!(descriptor(&main), Some(vec![0xCC, 3, 0xC0, 0xC4, 0x30]));
        assert_eq!(descriptor(&[main, associated].concat()), None);
    }

    #[cfg(feature = "std")]
    #[test]
    fn dec3_names_the_rear_pair_of_a_dependent_substream() {
        let record = super::eac3_specific_box(&blu_ray_access_unit()).unwrap();
        let mut bits = crate::annexb::BitReader::new(&record);
        assert_eq!(bits.read_bits(13), Some(1152), "data_rate");
        bits.skip_bits(3 + 2 + 5 + 1 + 1 + 3 + 3 + 1 + 3).unwrap();
        assert_eq!(bits.read_bits(4), Some(1), "num_dep_sub");
        assert_eq!(bits.read_bits(9), Some(0b10), "chan_loc, Lrs/Rrs");
    }
}
