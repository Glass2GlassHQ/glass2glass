// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// A native FLAC decoder written from RFC 9639, which panics on anything outside it.

use md5::{Digest, Md5};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StreamInfo {
    pub(crate) block_size: u32,
    pub(crate) sample_rate: u32,
    pub(crate) channels: usize,
    pub(crate) bits_per_sample: u32,
    pub(crate) sample_count: u64,
    pub(crate) pcm_digest: [u8; 16],
}

pub(crate) struct DecodedFlac {
    pub(crate) info: StreamInfo,
    // `(block type, body)` of each metadata block
    pub(crate) blocks: Vec<(u8, Vec<u8>)>,
    // interleaved, packed little-endian
    pub(crate) pcm: Vec<u8>,
}

struct Bits<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Bits<'_> {
    fn unsigned(&mut self, count: u32) -> u64 {
        (0..count).fold(0, |value, _| {
            let bit = self.bytes[self.position / 8] >> (7 - self.position % 8) & 1;
            self.position += 1;
            value << 1 | u64::from(bit)
        })
    }

    fn signed(&mut self, count: u32) -> i64 {
        let raw = self.unsigned(count) as i64;
        raw << (64 - count) >> (64 - count)
    }

    fn zeros_before_one(&mut self) -> u32 {
        let mut zeros = 0;
        while self.unsigned(1) == 0 {
            zeros += 1;
        }
        zeros
    }
}

fn crc(bits: u32, polynomial: u32, bytes: &[u8]) -> u32 {
    let top = 1 << (bits - 1);
    let mask = (1u32 << bits) - 1;
    bytes.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte) << (bits - 8), |crc, _| {
            let shifted = crc << 1 & mask;
            if crc & top != 0 {
                shifted ^ polynomial
            } else {
                shifted
            }
        })
    })
}

fn residual(bits: &mut Bits<'_>, block_size: usize, order: usize) -> Vec<i64> {
    let (parameter_bits, escape) = match bits.unsigned(2) {
        0 => (4, 15),
        1 => (5, 31),
        method => panic!("reserved residual coding {method}"),
    };
    let partition_order = bits.unsigned(4);
    assert_eq!(block_size % (1 << partition_order), 0);
    let partition_len = block_size >> partition_order;
    assert!(partition_len > order || partition_order == 0);
    let mut values = Vec::new();
    for partition in 0..1 << partition_order {
        let parameter = bits.unsigned(parameter_bits) as u32;
        assert_ne!(parameter, escape, "the encoder has no escaped partitions");
        let count = partition_len - if partition == 0 { order } else { 0 };
        for _ in 0..count {
            let folded = u64::from(bits.zeros_before_one()) << parameter | bits.unsigned(parameter);
            values.push((folded >> 1) as i64 ^ -((folded & 1) as i64));
        }
    }
    values
}

fn subframe(bits: &mut Bits<'_>, block_size: usize, bits_per_sample: u32) -> Vec<i64> {
    assert_eq!(bits.unsigned(1), 0, "subframe padding bit");
    let kind = bits.unsigned(6) as usize;
    let wasted_bits = match bits.unsigned(1) {
        0 => 0,
        _ => bits.zeros_before_one() + 1,
    };
    let width = bits_per_sample - wasted_bits;
    let mut samples: Vec<i64> = Vec::with_capacity(block_size);
    let (order, coefficients, shift) = match kind {
        0 => {
            let value = bits.signed(width);
            return vec![value << wasted_bits; block_size];
        }
        1 => (block_size, Vec::new(), 0),
        8..=12 => {
            let coefficients: &[i64] =
                [&[][..], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]][kind - 8];
            (kind - 8, coefficients.to_vec(), 0)
        }
        32..=63 => (kind - 31, Vec::new(), 0),
        _ => panic!("reserved subframe type {kind}"),
    };
    for _ in 0..order {
        samples.push(bits.signed(width));
    }
    let (coefficients, shift) = if kind >= 32 {
        let precision = bits.unsigned(4) as u32 + 1;
        assert!(precision < 16, "forbidden precision");
        let shift = bits.signed(5);
        assert!(shift >= 0, "negative shift");
        let coefficients = (0..order).map(|_| bits.signed(precision)).collect();
        (coefficients, shift)
    } else {
        (coefficients, shift)
    };
    if order < block_size {
        for error in residual(bits, block_size, order) {
            let predicted: i64 = coefficients
                .iter()
                .zip(samples.iter().rev())
                .map(|(coefficient, sample)| coefficient * sample)
                .sum();
            samples.push((predicted >> shift) + error);
        }
    }
    samples
        .iter()
        .map(|sample| {
            assert!(*sample >= -(1 << (width - 1)) && *sample < 1 << (width - 1));
            sample << wasted_bits
        })
        .collect()
}

fn coded_number(bits: &mut Bits<'_>) -> u64 {
    let first = bits.unsigned(8) as u8;
    let len = first.leading_ones();
    if len == 0 {
        return u64::from(first);
    }
    let lead = u64::from(first) & ((1 << (7 - len)) - 1);
    (1..len).fold(lead, |number, _| {
        let next = bits.unsigned(8);
        assert_eq!(next >> 6, 0b10, "continuation byte");
        number << 6 | next & 0x3F
    })
}

fn streaminfo(body: &[u8]) -> StreamInfo {
    let mut bits = Bits {
        bytes: body,
        position: 0,
    };
    let block_size = bits.unsigned(16) as u32;
    assert_eq!(bits.unsigned(16) as u32, block_size, "fixed block size");
    bits.unsigned(24 + 24);
    StreamInfo {
        block_size,
        sample_rate: bits.unsigned(20) as u32,
        channels: bits.unsigned(3) as usize + 1,
        bits_per_sample: bits.unsigned(5) as u32 + 1,
        sample_count: bits.unsigned(36),
        pcm_digest: body[18..34].try_into().unwrap(),
    }
}

pub(crate) fn decode_flac(file: &[u8]) -> DecodedFlac {
    assert_eq!(&file[..4], b"fLaC");
    let mut at = 4;
    let mut blocks = Vec::new();
    loop {
        let len = u32::from_be_bytes([0, file[at + 1], file[at + 2], file[at + 3]]) as usize;
        let kind = file[at];
        blocks.push((kind & 0x7F, file[at + 4..at + 4 + len].to_vec()));
        at += 4 + len;
        if kind & 0x80 != 0 {
            break;
        }
    }
    assert_eq!(blocks[0].0, 0, "STREAMINFO is the first block");
    let info = streaminfo(&blocks[0].1);
    let mut pcm = Vec::new();
    let mut frame_number = 0;
    while at < file.len() {
        at += decode_frame(&file[at..], &info, frame_number, &mut pcm);
        frame_number += 1;
    }
    DecodedFlac { info, blocks, pcm }
}

fn decode_frame(data: &[u8], info: &StreamInfo, frame_number: u64, pcm: &mut Vec<u8>) -> usize {
    let mut bits = Bits {
        bytes: data,
        position: 0,
    };
    assert_eq!(
        bits.unsigned(16),
        0xFFF8,
        "sync of a fixed block size frame"
    );
    let block_code = bits.unsigned(4) as u32;
    let rate_code = bits.unsigned(4) as usize;
    let assignment = bits.unsigned(4) as usize;
    let size_code = bits.unsigned(3) as usize;
    assert_eq!(bits.unsigned(1), 0);
    assert_eq!(
        [0, 8, 12, 0, 16, 20, 24, 32][size_code],
        info.bits_per_sample
    );
    assert_eq!(coded_number(&mut bits), frame_number);
    let block_size = match block_code {
        1 => 192,
        2..=5 => 144 << block_code,
        6 => bits.unsigned(8) as usize + 1,
        7 => bits.unsigned(16) as usize + 1,
        8..=15 => 1 << block_code,
        _ => panic!("reserved block size"),
    };
    let rate = match rate_code {
        0 => info.sample_rate,
        12 => bits.unsigned(8) as u32 * 1000,
        13 => bits.unsigned(16) as u32,
        14 => bits.unsigned(16) as u32 * 10,
        15 => panic!("forbidden rate code"),
        _ => [
            88_200, 176_400, 192_000, 8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
        ][rate_code - 1],
    };
    assert_eq!(rate, info.sample_rate);
    assert!(block_size <= info.block_size as usize);
    let header_len = bits.position / 8;
    let header_crc = bits.unsigned(8) as u32;
    assert_eq!(header_crc, crc(8, 0x07, &data[..header_len]));

    let channels = if assignment < 8 { assignment + 1 } else { 2 };
    assert_eq!(channels, info.channels);
    let decoded: Vec<Vec<i64>> = (0..channels)
        .map(|channel| {
            let is_side = matches!((assignment, channel), (8, 1) | (9, 0) | (10, 1));
            let width = info.bits_per_sample + u32::from(is_side);
            subframe(&mut bits, block_size, width)
        })
        .collect();
    let end = bits.position.div_ceil(8);
    let footer = u32::from(u16::from_be_bytes([data[end], data[end + 1]]));
    assert_eq!(footer, crc(16, 0x8005, &data[..end]));

    let sample_bytes = info.bits_per_sample as usize / 8;
    for index in 0..block_size {
        let mut frame: Vec<i64> = decoded.iter().map(|samples| samples[index]).collect();
        match assignment {
            8 => frame[1] = frame[0] - frame[1],
            9 => frame[0] += frame[1],
            10 => {
                let (mid, side) = (frame[0] << 1 | frame[1] & 1, frame[1]);
                frame = vec![(mid + side) >> 1, (mid - side) >> 1];
            }
            _ => {}
        }
        for sample in frame {
            pcm.extend_from_slice(&sample.to_le_bytes()[..sample_bytes]);
        }
    }
    end + 2
}

pub(crate) fn pcm_digest(pcm: &[u8]) -> [u8; 16] {
    Md5::digest(pcm).into()
}
