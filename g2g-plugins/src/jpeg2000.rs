// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{ColorPrimaries, ColorRange, Colorimetry, G2gError, MatrixCoefficients};
use g2g_core::{PropValue, TransferCharacteristics};

use crate::bereader::{be_u16, be_u32};
use crate::mp4box::{
    boxes, find_box, next_box_len, BOX_HEADER_LEN, LARGE_BOX_HEADER_LEN, LARGE_SIZE_MARKER,
};
use crate::stillframe::{JP2_SIGNATURE, JPEG_2000_CODESTREAM_SIGNATURE, MAX_ENCODED_BYTES};

const START_OF_CODESTREAM: u16 = 0xFF4F;
const START_OF_TILE_PART: u16 = 0xFF90;
const START_OF_DATA: u16 = 0xFF93;
// JPEG 2000 reserves these, ITU-T T.800 A.1
const MARKERS_WITHOUT_SEGMENT: core::ops::RangeInclusive<u16> = 0xFF30..=0xFF3F;
const END_OF_CODESTREAM: [u8; 2] = [0xFF, 0xD9];
const IMAGE_SIZE: u16 = 0xFF51;
const MARKER_BYTES: usize = 2;

const FIXED_IMAGE_SIZE_BYTES: usize = 38;
const COMPONENT_BYTES: usize = 3;
// the most planes a raw video format here has
const MAX_COMPONENTS: usize = 4;
const MAX_PRECISION: u8 = 38;
const MAX_TILES: u64 = 65535;
#[cfg(feature = "jpeg2000")]
const PART_2_CAPABILITY: u16 = 0x8000;
// ISO/IEC 15444-1 table A.10: 2K, 4K, scalable 2K, scalable 4K and long-term storage cinema
const CINEMA_CAPABILITIES: core::ops::RangeInclusive<u16> = 3..=7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ComponentLayout {
    pub(crate) precision: u8,
    #[cfg(feature = "jpeg2000")]
    pub(crate) signed: bool,
    pub(crate) horizontal_step: u8,
    pub(crate) vertical_step: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImageSize {
    pub(crate) capabilities: u16,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) components: Vec<ComponentLayout>,
}

impl ImageSize {
    pub(crate) fn of_codestream(codestream: &[u8]) -> Option<Self> {
        if !codestream.starts_with(&JPEG_2000_CODESTREAM_SIGNATURE) {
            return None;
        }
        let segment = codestream.get(2 * MARKER_BYTES..)?;
        let length = usize::from(be_u16(segment, 0)?);
        let segment = segment.get(..length)?;
        let field = |index: usize| be_u32(segment, 4 + 4 * index);
        let (right, bottom) = (field(0)?, field(1)?);
        let (left, top) = (field(2)?, field(3)?);
        let (tile_width, tile_height) = (field(4)?, field(5)?);
        let (tile_left, tile_top) = (field(6)?, field(7)?);
        if tile_width == 0 || tile_height == 0 || tile_left > left || tile_top > top {
            return None;
        }
        let width = right.checked_sub(left).filter(|width| *width > 0)?;
        let height = bottom.checked_sub(top).filter(|height| *height > 0)?;
        let tiles_across = u64::from((right - tile_left).div_ceil(tile_width));
        let tiles_down = u64::from((bottom - tile_top).div_ceil(tile_height));
        if tiles_across.checked_mul(tiles_down)? > MAX_TILES {
            return None;
        }
        let count = usize::from(be_u16(segment, 36)?);
        if count == 0 || count > MAX_COMPONENTS {
            return None;
        }
        let entries = segment.get(FIXED_IMAGE_SIZE_BYTES..)?;
        let components = entries
            .get(..count * COMPONENT_BYTES)?
            .as_chunks::<COMPONENT_BYTES>()
            .0
            .iter()
            .map(|&[depth, horizontal_step, vertical_step]| {
                let component = ComponentLayout {
                    precision: (depth & 0x7F) + 1,
                    #[cfg(feature = "jpeg2000")]
                    signed: depth & 0x80 != 0,
                    horizontal_step,
                    vertical_step,
                };
                let valid = component.precision <= MAX_PRECISION
                    && horizontal_step != 0
                    && vertical_step != 0;
                valid.then_some(component)
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            capabilities: be_u16(segment, 2)?,
            width,
            height,
            components,
        })
    }

    #[cfg(feature = "jpeg2000")]
    pub(crate) fn has_part_2_extensions(&self) -> bool {
        self.capabilities & PART_2_CAPABILITY != 0
    }

    // digital cinema pictures are CIE XYZ, and the codestream names only the cinema profile
    pub(crate) fn is_cinema(&self) -> bool {
        CINEMA_CAPABILITIES.contains(&self.capabilities)
    }

    // the (horizontal, vertical) shift of the second and third component against the first,
    // `None` without two of one size or for a step that is no power of two
    pub(crate) fn chroma_shift(&self) -> Option<(u32, u32)> {
        let [first, second, third, ..] = self.components.as_slice() else {
            return None;
        };
        let steps =
            |component: &ComponentLayout| (component.horizontal_step, component.vertical_step);
        if steps(second) != steps(third) {
            return None;
        }
        let shift = |chroma: u8, luma: u8| {
            let ratio = chroma / luma;
            (chroma.is_multiple_of(luma) && ratio.is_power_of_two()).then(|| ratio.trailing_zeros())
        };
        Some((
            shift(second.horizontal_step, first.horizontal_step)?,
            shift(second.vertical_step, first.vertical_step)?,
        ))
    }

    // the names of gst's `sampling` caps field
    pub(crate) fn sampling(&self, colorimetry: Colorimetry) -> &'static str {
        let is_yuv = !matches!(
            colorimetry.matrix,
            MatrixCoefficients::Unknown | MatrixCoefficients::Identity
        );
        match (self.components.len(), self.chroma_shift()) {
            (3, Some((0, 0))) if self.is_cinema() => "XYZ",
            (1, _) => "GRAYSCALE",
            (3, Some((0, 0))) if !is_yuv => "RGB",
            (4, Some((0, 0))) if !is_yuv => "RGBA",
            (3, Some((0, 0))) => "YCbCr-4:4:4",
            (3, Some((1, 0))) => "YCbCr-4:2:2",
            (3, Some((1, 1))) => "YCbCr-4:2:0",
            (3, Some((2, 0))) => "YCbCr-4:1:1",
            (3, Some((2, 2))) => "YCbCr-4:1:0",
            (4, Some((0, 0))) => "YCbCrA-4:4:4:4",
            _ => "",
        }
    }

    pub(crate) fn describe(&self, colorimetry: Colorimetry) -> Vec<(&'static str, PropValue)> {
        let precision = self.components.iter().map(|c| c.precision).max();
        Vec::from([
            (
                "sampling",
                PropValue::Str(self.sampling(colorimetry).into()),
            ),
            (
                "num-components",
                PropValue::Uint(self.components.len() as u64),
            ),
            (
                "bit-depth",
                PropValue::Uint(u64::from(precision.unwrap_or(0))),
            ),
            ("profile", PropValue::Uint(u64::from(self.capabilities))),
        ])
    }
}

// the size marker segment's fields from Rsiz on, for a codestream `ImageSize` reads
pub(crate) fn image_size_fields(codestream: &[u8]) -> Option<&[u8]> {
    let segment = codestream.get(2 * MARKER_BYTES..)?;
    let length = usize::from(be_u16(segment, 0)?);
    segment.get(..length)?.get(2..)
}

// walks the marker segments to the tile-parts, whose headers carry their length
fn codestream_length(data: &[u8]) -> Result<Option<usize>, G2gError> {
    if data.len() < JPEG_2000_CODESTREAM_SIGNATURE.len() {
        return match JPEG_2000_CODESTREAM_SIGNATURE.starts_with(data) {
            true => Ok(None),
            false => Err(G2gError::CapsMismatch),
        };
    }
    if !data.starts_with(&JPEG_2000_CODESTREAM_SIGNATURE) {
        return Err(G2gError::CapsMismatch);
    }
    let mut at = MARKER_BYTES;
    loop {
        let Some(marker) = be_u16(data, at) else {
            return Ok(None);
        };
        if marker.to_be_bytes() == END_OF_CODESTREAM {
            return Ok(Some(at + MARKER_BYTES));
        }
        if matches!(marker, START_OF_CODESTREAM | START_OF_DATA) || marker < 0xFF01 {
            return Err(G2gError::CapsMismatch);
        }
        if MARKERS_WITHOUT_SEGMENT.contains(&marker) {
            at += MARKER_BYTES;
            continue;
        }
        let Some(segment_length) = be_u16(data, at + MARKER_BYTES) else {
            return Ok(None);
        };
        let segment_end = at + MARKER_BYTES + usize::from(segment_length);
        if usize::from(segment_length) < MARKER_BYTES {
            return Err(G2gError::CapsMismatch);
        }
        if marker == IMAGE_SIZE && data.len() >= segment_end {
            ImageSize::of_codestream(data).ok_or(G2gError::CapsMismatch)?;
        }
        if marker != START_OF_TILE_PART {
            at = segment_end;
            continue;
        }
        const TILE_PART_LENGTH_AT: usize = 6;
        const MIN_TILE_PART_BYTES: usize = 14;
        let Some(tile_part_length) = be_u32(data, at + TILE_PART_LENGTH_AT) else {
            return Ok(None);
        };
        // a zero length runs the tile-part to the end of the codestream
        if tile_part_length == 0 {
            // coded data never holds a byte pair above FF8F
            let end = data
                .get(segment_end..)
                .and_then(|rest| rest.windows(2).position(|pair| pair == END_OF_CODESTREAM));
            return Ok(end.map(|end| segment_end + end + MARKER_BYTES));
        }
        let tile_part_length =
            usize::try_from(tile_part_length).map_err(|_| G2gError::CapsMismatch)?;
        if !(MIN_TILE_PART_BYTES..=MAX_ENCODED_BYTES).contains(&tile_part_length) {
            return Err(G2gError::CapsMismatch);
        }
        at += tile_part_length;
        if at > MAX_ENCODED_BYTES {
            return Err(G2gError::CapsMismatch);
        }
    }
}

const CODESTREAM_BOX: [u8; 4] = *b"jp2c";

// `None` when the box's header has not arrived yet
fn codestream_box_payload(data: &[u8]) -> Result<Option<usize>, G2gError> {
    let mut at: usize = 0;
    while let Some(kind) = data.get(at..).and_then(|rest| rest.get(4..BOX_HEADER_LEN)) {
        if kind == CODESTREAM_BOX {
            let large = be_u32(data, at) == Some(LARGE_SIZE_MARKER);
            let header = if large {
                LARGE_BOX_HEADER_LEN
            } else {
                BOX_HEADER_LEN
            };
            return Ok(Some(at + header));
        }
        let Some(length) = next_box_len(&data[at..])? else {
            return Ok(None);
        };
        at = at
            .checked_add(length)
            .filter(|end| *end <= MAX_ENCODED_BYTES)
            .ok_or(G2gError::CapsMismatch)?;
    }
    Ok(None)
}

// a bare codestream, or a JP2 file up to the end of its first codestream
pub(crate) fn jpeg2000_frame_length(data: &[u8]) -> Result<Option<usize>, G2gError> {
    if !data.starts_with(&JP2_SIGNATURE) {
        return match JP2_SIGNATURE.starts_with(data) {
            true => Ok(None),
            false => codestream_length(data),
        };
    }
    let Some(codestream_at) = codestream_box_payload(data)? else {
        return Ok(None);
    };
    let codestream = data.get(codestream_at..).unwrap_or_default();
    Ok(codestream_length(codestream)?.map(|length| codestream_at + length))
}

pub(crate) fn codestream_of(image: &[u8]) -> Option<&[u8]> {
    if !image.starts_with(&JP2_SIGNATURE) {
        return Some(image);
    }
    image.get(codestream_box_payload(image).ok()??..)
}

const GREYSCALE: Colorimetry = Colorimetry {
    range: ColorRange::Full,
    matrix: MatrixCoefficients::Unknown,
    transfer: TransferCharacteristics::Srgb,
    primaries: ColorPrimaries::Bt709,
};

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct Jp2Header {
    pub(crate) colorimetry: Colorimetry,
    // the codestream's samples are then indexes into a table kept in the JP2 file
    pub(crate) palette: bool,
}

impl Jp2Header {
    // the default for a bare codestream
    pub(crate) fn of(image: &[u8]) -> Self {
        if !image.starts_with(&JP2_SIGNATURE) {
            return Self::default();
        }
        let Some(header) = find_box(image, b"jp2h") else {
            return Self::default();
        };
        Self {
            colorimetry: boxes(header)
                .filter(|(kind, _)| *kind == b"colr")
                .map(|(_, payload)| enumerated_colorimetry(payload))
                .find(|colorimetry| *colorimetry != Colorimetry::UNKNOWN)
                .unwrap_or_default(),
            palette: find_box(header, b"pclr").is_some(),
        }
    }
}

fn enumerated_colorimetry(colour_specification: &[u8]) -> Colorimetry {
    const ENUMERATED_METHOD: u8 = 1;
    const SRGB: u32 = 16;
    const SRGB_GREYSCALE: u32 = 17;
    const SYCC: u32 = 18;
    if colour_specification.first() != Some(&ENUMERATED_METHOD) {
        return Colorimetry::UNKNOWN;
    }
    match be_u32(colour_specification, 3) {
        Some(SRGB) => Colorimetry::SRGB,
        Some(SRGB_GREYSCALE) => GREYSCALE,
        // sYCC is the JFIF colour space
        Some(SYCC) => Colorimetry::JPEG,
        _ => Colorimetry::UNKNOWN,
    }
}
