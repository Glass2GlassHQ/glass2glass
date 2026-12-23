// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec;
use alloc::vec::Vec;

use g2g_core::{FrameTiming, G2gError, VideoCodec};

use crate::stillframe::ImageAssembler;
use crate::typefind::{opens_bmp, BMP_MAGIC, DPX_MAGICS, TIFF_MAGICS};

// an uncompressed 8K picture of four 16-bit samples is 265 MB
const MAX_FILE_BYTES: usize = 512 * 1024 * 1024;

/// Joins the buffers of a BMP, TIFF or DPX byte stream into whole files.
#[derive(Debug)]
pub(crate) struct PictureFiles {
    format: PictureFile,
    assembler: ImageAssembler,
    // a file is not looked at again before this many of its bytes are there
    bytes_needed: usize,
    timing: FrameTiming,
}

#[derive(Debug, Clone, Copy)]
struct PictureFile {
    signatures: &'static [&'static [u8]],
    opens_file: fn(&[u8]) -> bool,
    // where the file ends, or how many bytes have to be there to read on
    end: fn(&[u8]) -> Result<usize, usize>,
}

impl PictureFiles {
    pub(crate) fn of_codec(codec: VideoCodec) -> Option<Self> {
        let format = match codec {
            VideoCodec::Bmp => PictureFile {
                signatures: &[&BMP_MAGIC],
                opens_file: opens_bmp,
                end: bmp_end,
            },
            VideoCodec::Tiff => PictureFile {
                signatures: &TIFF_MAGICS,
                opens_file: |data| TIFF_MAGICS.iter().any(|magic| data.starts_with(magic)),
                end: tiff_end,
            },
            VideoCodec::Dpx => PictureFile {
                signatures: &DPX_MAGICS,
                opens_file: |data| DPX_MAGICS.iter().any(|magic| data.starts_with(magic)),
                end: dpx_end,
            },
            _ => return None,
        };
        Some(Self {
            format,
            assembler: ImageAssembler::with_max_bytes(MAX_FILE_BYTES),
            bytes_needed: 0,
            timing: FrameTiming::default(),
        })
    }

    pub(crate) fn push(
        &mut self,
        bytes: &[u8],
        timing: FrameTiming,
    ) -> Result<Vec<(Vec<u8>, FrameTiming)>, G2gError> {
        let PictureFile {
            signatures,
            opens_file,
            end,
        } = self.format;
        let mut files = Vec::new();
        // a file cut short, or with a length past its end, stops where the next buffer opens one
        if opens_file(bytes) {
            files.extend(self.finish());
        }
        self.timing = timing;
        let bytes_needed = &mut self.bytes_needed;
        let file_length = |data: &[u8]| {
            if data.len() < *bytes_needed {
                return Ok(None);
            }
            let opening = &data[..data.len().min(signatures[0].len())];
            if !signatures.iter().any(|magic| magic.starts_with(opening)) {
                return Err(G2gError::CapsMismatch);
            }
            let needed = end(data).unwrap_or_else(|needed| needed);
            let is_whole = needed <= data.len();
            *bytes_needed = if is_whole { 0 } else { needed };
            Ok(is_whole.then_some(needed))
        };
        let whole = self.assembler.push(bytes, file_length, signatures)?;
        files.extend(whole.into_iter().map(|file| (file, timing)));
        Ok(files)
    }

    /// What is left of a file whose length was not known or not reached.
    pub(crate) fn finish(&mut self) -> Option<(Vec<u8>, FrameTiming)> {
        self.bytes_needed = 0;
        let file = self.assembler.take_unfinished(self.format.signatures)?;
        Some((file, self.timing))
    }

    pub(crate) fn reset(&mut self) {
        self.bytes_needed = 0;
        self.assembler.reset();
    }
}

struct Fields<'a> {
    data: &'a [u8],
    is_big_endian: bool,
}

impl Fields<'_> {
    fn bytes<const N: usize>(&self, at: usize) -> Result<[u8; N], usize> {
        let field = self.data.get(at..).and_then(|rest| rest.first_chunk());
        field.copied().ok_or(at.saturating_add(N))
    }

    fn u16(&self, at: usize) -> Result<usize, usize> {
        let bytes = self.bytes(at)?;
        Ok(usize::from(if self.is_big_endian {
            u16::from_be_bytes(bytes)
        } else {
            u16::from_le_bytes(bytes)
        }))
    }

    fn u32(&self, at: usize) -> Result<usize, usize> {
        let bytes = self.bytes(at)?;
        Ok(if self.is_big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        } as usize)
    }
}

// the bytes of `rows` rows of `row_bits` bits, each filled up to 32 bits
fn padded_rows(row_bits: usize, rows: usize) -> usize {
    row_bits.div_ceil(32).saturating_mul(4).saturating_mul(rows)
}

fn bmp_end(data: &[u8]) -> Result<usize, usize> {
    const FILE_SIZE: usize = 2;
    const PIXELS_OFFSET: usize = 10;
    const HEADER_SIZE: usize = 14;
    const FIRST_FIELD: usize = 18;
    // OS/2 1.x, with 16-bit sides
    const CORE_HEADER_SIZE: usize = 12;
    const COMPRESSION: usize = 30;
    const PIXELS_SIZE: usize = 34;
    const RLE_COMPRESSIONS: [usize; 2] = [1, 2];

    let fields = Fields {
        data,
        is_big_endian: false,
    };
    let is_core = fields.u32(HEADER_SIZE)? == CORE_HEADER_SIZE;
    let pixels_size = if is_core {
        let width = fields.u16(FIRST_FIELD)?;
        let height = fields.u16(FIRST_FIELD + 2)?;
        padded_rows(width * fields.u16(FIRST_FIELD + 6)?, height)
    } else if RLE_COMPRESSIONS.contains(&fields.u32(COMPRESSION)?) {
        fields.u32(PIXELS_SIZE)?
    } else {
        let width = fields.u32(FIRST_FIELD)?;
        // the rows are stored from the top when it is negative
        let height = (fields.u32(FIRST_FIELD + 4)? as u32 as i32).unsigned_abs();
        let bits_per_pixel = fields.u16(FIRST_FIELD + 10)?;
        padded_rows(width.saturating_mul(bits_per_pixel), height as usize)
    };
    // OS/2 2.x files have a file size without the pixels
    let pixels_end = fields.u32(PIXELS_OFFSET)?.saturating_add(pixels_size);
    Ok(fields.u32(FILE_SIZE)?.max(pixels_end))
}

fn dpx_end(data: &[u8]) -> Result<usize, usize> {
    const PIXELS_OFFSET: usize = 4;
    const FILE_SIZE: usize = 16;
    const UNDEFINED: usize = u32::MAX as usize;
    const WIDTH: usize = 772;
    const HEIGHT: usize = 776;
    const DESCRIPTOR: usize = 800;
    const BIT_DEPTH: usize = 803;
    const PACKING: usize = 804;

    let fields = Fields {
        data,
        is_big_endian: data.starts_with(DPX_MAGICS[0]),
    };
    let [descriptor] = fields.bytes(DESCRIPTOR)?;
    let samples_per_pixel = match descriptor {
        50 | 102 => 3,
        51 | 52 | 101 | 103 => 4,
        100 => 2,
        _ => 1,
    };
    let row_samples = fields.u32(WIDTH)?.saturating_mul(samples_per_pixel);
    let [bit_depth] = fields.bytes(BIT_DEPTH)?;
    let row_bits = match (bit_depth, fields.u16(PACKING)?) {
        // filled words: three samples of 10 bits in 32, one of 12 in 16
        (10, 1..) => row_samples.div_ceil(3).saturating_mul(32),
        (12, 1..) => row_samples.saturating_mul(16),
        _ => row_samples.saturating_mul(bit_depth.into()),
    };
    let pixels_size = padded_rows(row_bits, fields.u32(HEIGHT)?);
    let pixels_end = fields.u32(PIXELS_OFFSET)?.saturating_add(pixels_size);
    let file_size = Some(fields.u32(FILE_SIZE)?).filter(|size| *size != UNDEFINED);
    Ok(file_size.unwrap_or(0).max(pixels_end))
}

// the end of the last part of the file that a directory points to
fn tiff_end(data: &[u8]) -> Result<usize, usize> {
    const FIRST_DIRECTORY: usize = 4;
    const ENTRY_LEN: usize = 12;
    // more directory entries and strips than this are not counted up again for each buffer
    const MOST_VALUES: usize = 1 << 20;
    const STRIP_OFFSETS: usize = 273;
    const STRIP_SIZES: usize = 279;
    const TILE_OFFSETS: usize = 324;
    const TILE_SIZES: usize = 325;
    const JPEG_OFFSET: usize = 513;
    const JPEG_SIZE: usize = 514;
    const CHILD_DIRECTORIES: [usize; 3] = [330, 34665, 34853];
    const UNKNOWN: usize = usize::MAX;

    let fields = Fields {
        data,
        is_big_endian: data.starts_with(b"MM"),
    };
    let mut directories = vec![fields.u32(FIRST_DIRECTORY)?];
    let mut values_left = MOST_VALUES;
    let mut end = 0;
    while let Some(directory) = directories.pop() {
        if directory == 0 {
            continue;
        }
        let entry_count = fields.u16(directory)?;
        let entries = directory.saturating_add(2);
        let next_directory = entries.saturating_add(entry_count * ENTRY_LEN);
        directories.push(fields.u32(next_directory)?);
        end = end.max(next_directory.saturating_add(4));
        values_left = values_left.checked_sub(entry_count + 1).ok_or(UNKNOWN)?;

        // offsets and sizes of the strips, the tiles and a JPEG stream
        let mut parts = [const { (Vec::new(), Vec::new()) }; 3];
        for entry in 0..entry_count {
            let at = entries + entry * ENTRY_LEN;
            let tag = fields.u16(at)?;
            let value_len = match fields.u16(at + 2)? {
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 => 8,
                _ => 1,
            };
            let count = fields.u32(at + 4)?;
            let values_size = count.saturating_mul(value_len);
            let values_at = if values_size > 4 {
                fields.u32(at + 8)?
            } else {
                at + 8
            };
            end = end.max(values_at.saturating_add(values_size));
            let destination = match tag {
                STRIP_OFFSETS => &mut parts[0].0,
                STRIP_SIZES => &mut parts[0].1,
                TILE_OFFSETS => &mut parts[1].0,
                TILE_SIZES => &mut parts[1].1,
                JPEG_OFFSET => &mut parts[2].0,
                JPEG_SIZE => &mut parts[2].1,
                tag if CHILD_DIRECTORIES.contains(&tag) => &mut directories,
                _ => continue,
            };
            values_left = values_left.checked_sub(count).ok_or(UNKNOWN)?;
            for value in 0..count {
                let value_at = values_at.saturating_add(value * value_len);
                destination.push(match value_len {
                    2 => fields.u16(value_at)?,
                    _ => fields.u32(value_at)?,
                });
            }
        }
        for (offsets, sizes) in parts {
            if offsets.len() != sizes.len() {
                return Err(UNKNOWN);
            }
            let ends = offsets.into_iter().zip(sizes);
            let ends = ends.map(|(offset, size)| offset.saturating_add(size));
            end = end.max(ends.max().unwrap_or(0));
        }
    }
    Ok(end)
}
