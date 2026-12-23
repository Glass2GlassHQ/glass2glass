// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use crate::mpeg2video::{parse_sequence_header, sequence_bit_rate, sequence_profile};
use crate::mxf::{Label, Rational, D10_CHANNELS, D10_WORD_BYTES, FILL};
use crate::mxfwrite::essence_key;

// smpte st 386 6.1
pub(crate) const D10_ALIGNMENT: usize = 512;
pub(crate) const D10_SOUND_RATE_HZ: u32 = 48_000;
pub(crate) const MAX_D10_SOUND_CHANNELS: u8 = D10_CHANNELS as u8;
pub(crate) const D10_PICTURE_ELEMENT: u32 = 0x0501_0101;
pub(crate) const D10_SOUND_ELEMENT: u32 = 0x0601_1001;

const KEY_BYTES: usize = core::mem::size_of::<Label>();
const LENGTH_BYTES: usize = 4;
const HEADER_BYTES: usize = KEY_BYTES + LENGTH_BYTES;

// one of the six operating points of smpte st 356
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct D10Format {
    // its number in the essence container and picture coding labels
    pub(crate) number: u8,
    pub(crate) picture_bytes: usize,
    lines: u32,
    blanking_lines: u32,
    bit_rate: u32,
}

const fn format(number: u8, lines: u32, bit_rate: u32) -> D10Format {
    let (blanking_lines, frames, seconds) = match lines {
        608 => (32, 25, 1),
        _ => (26, 30_000, 1001),
    };
    D10Format {
        number,
        picture_bytes: (bit_rate as u64 * seconds / (frames * 8)) as usize,
        lines,
        blanking_lines,
        bit_rate,
    }
}

const D10_FORMATS: [D10Format; 6] = [
    format(1, 608, 50_000_000),
    format(2, 512, 50_000_000),
    format(3, 608, 40_000_000),
    format(4, 512, 40_000_000),
    format(5, 608, 30_000_000),
    format(6, 512, 30_000_000),
];

impl D10Format {
    pub(crate) fn of(picture: &[u8]) -> Result<Self, &'static str> {
        const PROFILE_422_MAIN_LEVEL: u32 = 0x85;
        const D10_WIDTH: u32 = 720;
        let sequence =
            parse_sequence_header(picture).ok_or("it has no MPEG video sequence header")?;
        let is_422 = sequence_profile(picture)
            .is_some_and(|profile| profile.profile_and_level == PROFILE_422_MAIN_LEVEL);
        if !is_422 || sequence.width != D10_WIDTH || sequence.progressive {
            return Err("D-10 is interlaced 4:2:2 Profile at Main Level, 720 samples wide");
        }
        let bit_rate = sequence_bit_rate(picture);
        D10_FORMATS
            .into_iter()
            .find(|known| known.lines == sequence.height && Some(known.bit_rate) == bit_rate)
            .ok_or("D-10 has 608 or 512 lines at 50, 40 or 30 Mb/s")
    }

    pub(crate) fn edit_rate(&self) -> Rational {
        let (numerator, denominator) = match self.lines {
            608 => (25, 1),
            _ => (30_000, 1001),
        };
        Rational {
            numerator,
            denominator,
        }
    }

    // the first lines hold the vertical blanking interval
    pub(crate) fn blanking_lines(&self) -> u32 {
        self.blanking_lines
    }

    pub(crate) fn first_lines(&self) -> [u32; 2] {
        match self.lines {
            608 => [7, 320],
            _ => [7, 270],
        }
    }

    pub(crate) fn sound_channels(channels: u8) -> u8 {
        if channels > 4 {
            8
        } else {
            4
        }
    }

    fn most_samples(&self) -> usize {
        let rate = self.edit_rate();
        (D10_SOUND_RATE_HZ * rate.denominator).div_ceil(rate.numerator) as usize
    }

    // where each element of a content package starts, then the package's size
    pub(crate) fn element_offsets(&self, has_sound: bool) -> Vec<usize> {
        let mut offsets = Vec::from([0]);
        let mut elements = Vec::from([
            HEADER_BYTES + SYSTEM_PACK_BYTES + HEADER_BYTES,
            HEADER_BYTES + self.picture_bytes,
        ]);
        if has_sound {
            elements.push(HEADER_BYTES + sound_element_bytes(self.most_samples()));
        }
        let mut at = 0;
        for bytes in elements {
            at += aligned(bytes);
            offsets.push(at);
        }
        offsets
    }

    pub(crate) fn content_package(
        &self,
        container: &Label,
        unit: u64,
        picture: &[u8],
        sound: Option<Vec<u8>>,
    ) -> Vec<u8> {
        let offsets = self.element_offsets(sound.is_some());
        let mut package = Vec::with_capacity(offsets.last().copied().unwrap_or(0));
        push_klv(
            &mut package,
            &SYSTEM_PACK_KEY,
            &self.system_pack(container, unit, sound.is_some()),
        );
        // smpte st 385 5.1: a package metadata set follows, empty without metadata
        push_klv(&mut package, &PACKAGE_METADATA_KEY, &[]);
        push_fill(&mut package, offsets[1]);
        let mut stored_picture = picture.to_vec();
        // zero bytes ahead of the next start code are stuffing in an MPEG video stream
        stored_picture.resize(self.picture_bytes, 0);
        push_klv(
            &mut package,
            &essence_key(D10_PICTURE_ELEMENT),
            &stored_picture,
        );
        push_fill(&mut package, offsets[2]);
        if let Some(sound) = sound {
            push_klv(&mut package, &essence_key(D10_SOUND_ELEMENT), &sound);
            push_fill(&mut package, offsets[3]);
        }
        package
    }

    // smpte st 326 7: no date or time stamp
    fn system_pack(&self, container: &Label, unit: u64, has_sound: bool) -> Vec<u8> {
        const LABEL_PRESENT: u8 = 1 << 6;
        const PICTURE_PRESENT: u8 = 1 << 3;
        const SOUND_PRESENT: u8 = 1 << 2;
        const RATE_25: u8 = 2 << 1;
        const RATE_30_REDUCED: u8 = 3 << 1 | 1;
        let mut pack = Vec::from([
            LABEL_PRESENT | PICTURE_PRESENT | if has_sound { SOUND_PRESENT } else { 0 },
            if self.lines == 608 {
                RATE_25
            } else {
                RATE_30_REDUCED
            },
            // the package type, then the channel handle
            0,
            0,
            0,
        ]);
        pack.extend_from_slice(&(unit as u16).to_be_bytes());
        pack.extend_from_slice(container);
        pack.resize(SYSTEM_PACK_BYTES, 0);
        pack
    }
}

const SYSTEM_PACK_BYTES: usize = 57;
const SYSTEM_PACK_KEY: Label = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x04, 0x01, 0x01, 0x00,
];
const PACKAGE_METADATA_KEY: Label = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x43, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x04, 0x01, 0x02, 0x00,
];

const SOUND_HEADER_BYTES: usize = 4;

const fn sound_element_bytes(samples: usize) -> usize {
    SOUND_HEADER_BYTES + samples * D10_CHANNELS * D10_WORD_BYTES
}

// the eight-channel AES3 element of smpte st 331 7.1
pub(crate) fn d10_sound_element(
    pcm: &[u8],
    channels: u8,
    sample_bytes: usize,
    format: &D10Format,
    unit: u64,
) -> Vec<u8> {
    const SAMPLE_SHIFT: u32 = 4;
    let channels = usize::from(channels);
    let samples = pcm.len() / (channels * sample_bytes);
    let sequence_count = match format.lines {
        608 => 0,
        _ => (unit % 5) as u8 + 1,
    };
    let mut element = Vec::with_capacity(sound_element_bytes(samples));
    element.push(sequence_count);
    element.extend_from_slice(&(samples as u16).to_le_bytes());
    element.push(((1u16 << channels) - 1) as u8);
    for row in pcm.chunks_exact(channels * sample_bytes) {
        for channel in 0..D10_CHANNELS {
            // the 24 bits of an AES3 sample end at its most significant bit
            let mut sample = [0; 4];
            if let Some(bytes) = row.chunks_exact(sample_bytes).nth(channel) {
                sample[3 - sample_bytes..3].copy_from_slice(bytes);
            }
            let word = u32::from_le_bytes(sample) << SAMPLE_SHIFT | channel as u32;
            element.extend_from_slice(&word.to_le_bytes());
        }
    }
    element
}

// smpte st 386 states every length in four bytes
fn push_klv(out: &mut Vec<u8>, key: &Label, value: &[u8]) {
    out.extend_from_slice(key);
    out.extend_from_slice(&(0x8300_0000 | value.len() as u32).to_be_bytes());
    out.extend_from_slice(value);
}

// the grid position behind `bytes`, with room for a fill item in any gap
fn aligned(bytes: usize) -> usize {
    let end = bytes.next_multiple_of(D10_ALIGNMENT);
    match end - bytes {
        1..HEADER_BYTES => end + D10_ALIGNMENT,
        _ => end,
    }
}

fn push_fill(out: &mut Vec<u8>, end: usize) {
    if let Some(value_bytes) = (end - out.len()).checked_sub(HEADER_BYTES) {
        push_klv(out, &FILL, &alloc::vec![0; value_bytes]);
    }
}

pub(crate) fn push_alignment(out: &mut Vec<u8>) {
    let end = aligned(out.len());
    push_fill(out, end);
}
