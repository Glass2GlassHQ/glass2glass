// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Byte-stream framing and header geometry for the still-image formats, shared
//! by the still-image parsers (`jpegparse`, `pngparse`) and decoders (`PngDec`,
//! `WebPDec`).
//!
//! This exists because a byte source hands over whatever a read returned, not
//! whole files: `filesrc` emits 64 KiB chunks, so an image larger than that
//! arrives in pieces, while `multifilesrc` hands over one complete image per
//! buffer. [`ImageAssembler`] covers both, walking with the format's own length
//! function.
//!
//! Every length and dimension read here is the file's own, so each step is
//! folded with checked arithmetic and held under a fixed budget: a malformed
//! header fails the parse rather than sizing an allocation.

use alloc::vec::Vec;

use g2g_core::G2gError;

/// Ceiling on the encoded bytes held while waiting for the rest of an image.
/// Bounds a byte stream that opens with a plausible signature and then never
/// completes, which would otherwise grow the buffer for as long as it flows.
pub(crate) const MAX_ENCODED_BYTES: usize = 64 * 1024 * 1024;

/// Length of the complete image at the start of `data`, or `None` when more
/// bytes are needed. `Err` when the bytes cannot be an image of this format at
/// all, or when the length it claims is past [`MAX_ENCODED_BYTES`].
pub(crate) type FrameLength = fn(&[u8]) -> Result<Option<usize>, G2gError>;

/// Reassembles whole encoded images from a byte stream.
///
/// A buffer that already holds exactly one image passes through with a single
/// copy; anything else accumulates until the format's own length says the image
/// is complete, so a source's read size never decides whether a file decodes.
#[derive(Debug)]
pub(crate) struct ImageAssembler {
    pending: Vec<u8>,
    skips_padding: bool,
    max_bytes: usize,
}

impl Default for ImageAssembler {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            skips_padding: false,
            max_bytes: MAX_ENCODED_BYTES,
        }
    }
}

// `tail` can be the first bytes of a signature that is still arriving
fn opens_image(tail: &[u8], signatures: &[&[u8]]) -> bool {
    signatures
        .iter()
        .any(|signature| tail.starts_with(signature) || signature.starts_with(tail))
}

fn image_length(
    data: &[u8],
    frame_length: &mut impl FnMut(&[u8]) -> Result<Option<usize>, G2gError>,
) -> Result<Option<usize>, G2gError> {
    match frame_length(data)? {
        Some(0) => Err(G2gError::CapsMismatch),
        length => Ok(length),
    }
}

impl ImageAssembler {
    #[cfg(any(feature = "openexr", feature = "ffmpeg"))]
    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            ..Self::default()
        }
    }

    /// Take one buffer of the stream and hand back every image it completed.
    /// Bytes between or behind images are dropped up to the next of `signatures`.
    pub(crate) fn push(
        &mut self,
        bytes: &[u8],
        mut frame_length: impl FnMut(&[u8]) -> Result<Option<usize>, G2gError>,
        signatures: &[&[u8]],
    ) -> Result<Vec<Vec<u8>>, G2gError> {
        if self.pending.len().saturating_add(bytes.len()) > self.max_bytes {
            return Err(G2gError::CapsMismatch);
        }
        self.pending.extend_from_slice(bytes);

        let mut images = Vec::new();
        loop {
            match image_length(&self.pending, &mut frame_length) {
                Ok(None) => break,
                Ok(Some(length)) => {
                    let rest = self.pending.split_off(length);
                    images.push(core::mem::replace(&mut self.pending, rest));
                    self.skips_padding = true;
                }
                Err(_) if self.skips_padding && !opens_image(&self.pending, signatures) => {
                    self.drop_padding(signatures);
                }
                Err(error) if images.is_empty() => return Err(error),
                // the broken image stays pending, so the next push or `finish` fails
                Err(_) => break,
            }
        }
        Ok(images)
    }

    /// [`Self::push`] for a format whose streams carry padding between images:
    /// bytes before the next signature are dropped instead of failing the
    /// parse, and so is an image that turns out broken.
    pub(crate) fn push_skipping_padding(
        &mut self,
        bytes: &[u8],
        mut frame_length: FrameLength,
        signatures: &[&[u8]],
    ) -> Result<Vec<Vec<u8>>, G2gError> {
        if self.pending.len().saturating_add(bytes.len()) > self.max_bytes {
            return Err(G2gError::CapsMismatch);
        }
        self.pending.extend_from_slice(bytes);
        self.skips_padding = true;

        let mut images = Vec::new();
        loop {
            self.drop_padding(signatures);
            match image_length(&self.pending, &mut frame_length) {
                Ok(None) => break,
                Ok(Some(length)) => {
                    let rest = self.pending.split_off(length);
                    images.push(core::mem::replace(&mut self.pending, rest));
                }
                // gst's jpegparse resyncs at the next signature
                Err(G2gError::CapsMismatch) => {
                    self.pending.drain(..1);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(images)
    }

    /// Drop everything before the first of `signatures`, keeping a tail that
    /// could be the start of one split across buffers.
    fn drop_padding(&mut self, signatures: &[&[u8]]) {
        let start = (0..self.pending.len())
            .find(|start| opens_image(&self.pending[*start..], signatures))
            .unwrap_or(self.pending.len());
        self.pending.drain(..start);
    }

    /// End of stream: bytes still held are an image that never completed, or
    /// padding when none of `signatures` opens them.
    pub(crate) fn finish(&mut self, signatures: &[&[u8]]) -> Result<(), G2gError> {
        let tail = core::mem::take(&mut self.pending);
        let is_padding = self.skips_padding && !signatures.iter().any(|s| tail.starts_with(s));
        if tail.is_empty() || is_padding {
            Ok(())
        } else {
            Err(G2gError::CapsMismatch)
        }
    }

    /// The image that never completed, or `None` when none of `signatures`
    /// opens the bytes still held.
    #[cfg(feature = "ffmpeg")]
    pub(crate) fn take_unfinished(&mut self, signatures: &[&[u8]]) -> Option<Vec<u8>> {
        let tail = core::mem::take(&mut self.pending);
        signatures
            .iter()
            .any(|s| tail.starts_with(s))
            .then_some(tail)
    }

    /// Drop what a flushing seek made stale.
    pub(crate) fn reset(&mut self) {
        self.pending = Vec::new();
        self.skips_padding = false;
    }
}

// the SOC marker and the SIZ marker that always follows it
pub(crate) const JPEG_2000_CODESTREAM_SIGNATURE: [u8; 4] = [0xFF, 0x4F, 0xFF, 0x51];
// the whole signature box
pub(crate) const JP2_SIGNATURE: [u8; 12] =
    [0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A];

/// The 8 bytes every PNG opens with.
pub(crate) const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

/// Each chunk opens with a 4-byte payload length and a 4-byte type, and closes
/// with a 4-byte CRC.
const PNG_CHUNK_HEADER: usize = 8;
pub(crate) const PNG_CHUNK_CRC: usize = 4;
const PNG_CHUNK_OVERHEAD: usize = PNG_CHUNK_HEADER + PNG_CHUNK_CRC;
/// The last chunk of every PNG.
pub(crate) const PNG_END_CHUNK: [u8; 4] = *b"IEND";
/// The first chunk of every PNG, and the one carrying the geometry.
const PNG_HEADER_CHUNK: [u8; 4] = *b"IHDR";

/// Walk a PNG's chunk list to the end of its `IEND` chunk, so a byte stream that
/// splits or joins files is framed back into whole images.
pub(crate) fn png_frame_length(data: &[u8]) -> Result<Option<usize>, G2gError> {
    if data.len() < PNG_SIGNATURE.len() {
        // Not yet enough to tell a PNG from anything else.
        if PNG_SIGNATURE.starts_with(data) {
            return Ok(None);
        }
        return Err(G2gError::CapsMismatch);
    }
    if !data.starts_with(&PNG_SIGNATURE) {
        return Err(G2gError::CapsMismatch);
    }

    let mut offset = PNG_SIGNATURE.len();
    loop {
        let Some(header) = data.get(offset..offset + PNG_CHUNK_HEADER) else {
            return Ok(None);
        };
        let payload = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let chunk_type: [u8; 4] = [header[4], header[5], header[6], header[7]];
        let end = offset
            .checked_add(PNG_CHUNK_OVERHEAD)
            .and_then(|used| used.checked_add(payload))
            .filter(|end| *end <= MAX_ENCODED_BYTES)
            .ok_or(G2gError::CapsMismatch)?;
        if chunk_type == PNG_END_CHUNK {
            return Ok((data.len() >= end).then_some(end));
        }
        offset = end;
    }
}

/// `(width, height)` from a PNG's `IHDR`, the first chunk of the file. `None`
/// when the image does not open with one, or declares a zero side.
pub(crate) fn png_geometry(image: &[u8]) -> Option<(u32, u32)> {
    // IHDR's width, height, bit depth, colour type, compression, filter and interlace fields
    const IHDR_LEN: [u8; 4] = 13u32.to_be_bytes();
    let chunk = image.get(PNG_SIGNATURE.len()..)?;
    if chunk.get(..4)? != IHDR_LEN || chunk.get(4..8)? != PNG_HEADER_CHUNK {
        return None;
    }
    let body = chunk.get(PNG_CHUNK_HEADER..PNG_CHUNK_HEADER + 8)?;
    let dimension =
        |at: usize| u32::from_be_bytes([body[at], body[at + 1], body[at + 2], body[at + 3]]);
    let (width, height) = (dimension(0), dimension(4));
    (width > 0 && height > 0).then_some((width, height))
}

/// Marker prefix byte. A run of them is padding before the next marker.
pub(crate) const JPEG_MARKER_PREFIX: u8 = 0xFF;
/// Start and end of image, the markers that frame a file.
const JPEG_START_OF_IMAGE: u8 = 0xD8;
pub(crate) const JPEG_END_OF_IMAGE: u8 = 0xD9;
/// Start of scan: its segment header is followed by entropy-coded data, which is
/// not length-declared and has to be scanned for the next marker.
pub(crate) const JPEG_START_OF_SCAN: u8 = 0xDA;
/// Restart markers, which appear inside the entropy-coded data.
const JPEG_RESTART_FIRST: u8 = 0xD0;
const JPEG_RESTART_LAST: u8 = 0xD7;
/// Standalone markers with no length field: `TEM` plus the two above.
const JPEG_TEMPORARY: u8 = 0x01;
/// The frame headers carrying the geometry: `SOF0`..`SOF15`, less the three
/// codes in that range that mean something else.
const JPEG_FRAME_HEADER_FIRST: u8 = 0xC0;
const JPEG_FRAME_HEADER_LAST: u8 = 0xCF;
pub(crate) const JPEG_HUFFMAN_TABLE: u8 = 0xC4;
const JPEG_EXTENSIONS: u8 = 0xC8;
const JPEG_ARITHMETIC_CONDITIONING: u8 = 0xCC;
/// Length field, itself included in the count.
pub(crate) const JPEG_SEGMENT_LENGTH: usize = 2;

pub(crate) fn append_jpeg_segment_header(out: &mut Vec<u8>, marker: u8, body_len: u16) {
    out.extend_from_slice(&[JPEG_MARKER_PREFIX, marker]);
    out.extend_from_slice(&(body_len + JPEG_SEGMENT_LENGTH as u16).to_be_bytes());
}

#[derive(Debug)]
struct HuffmanTable {
    class_and_id: u8,
    code_counts: [u8; 16],
    symbols: &'static [u8],
}

// ITU-T T.81 Annex K.3 tables K.3 to K.6, shared by RTP/JPEG and AVI motion JPEG
const DEFAULT_HUFFMAN_TABLES: [HuffmanTable; 4] = [
    HuffmanTable {
        class_and_id: 0x00,
        code_counts: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        symbols: &[
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        ],
    },
    HuffmanTable {
        class_and_id: 0x01,
        code_counts: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        symbols: &[
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        ],
    },
    HuffmanTable {
        class_and_id: 0x10,
        code_counts: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D],
        symbols: &[
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
            0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1,
            0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18,
            0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
            0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57,
            0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
            0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92,
            0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
            0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
            0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8,
            0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2,
            0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    },
    HuffmanTable {
        class_and_id: 0x11,
        code_counts: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
        symbols: &[
            0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07,
            0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09,
            0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25,
            0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
            0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
            0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74,
            0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
            0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
            0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA,
            0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6,
            0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2,
            0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    },
];

pub(crate) fn append_default_jpeg_huffman_tables(out: &mut Vec<u8>) {
    let tables_len: usize = DEFAULT_HUFFMAN_TABLES
        .iter()
        .map(|table| 1 + table.code_counts.len() + table.symbols.len())
        .sum();
    append_jpeg_segment_header(out, JPEG_HUFFMAN_TABLE, tables_len as u16);
    for table in &DEFAULT_HUFFMAN_TABLES {
        out.push(table.class_and_id);
        out.extend_from_slice(&table.code_counts);
        out.extend_from_slice(table.symbols);
    }
}

fn jpeg_is_standalone(marker: u8) -> bool {
    matches!(
        marker,
        JPEG_START_OF_IMAGE | JPEG_END_OF_IMAGE | JPEG_TEMPORARY | JPEG_RESTART_FIRST
            ..=JPEG_RESTART_LAST
    )
}

fn jpeg_is_frame_header(marker: u8) -> bool {
    matches!(marker, JPEG_FRAME_HEADER_FIRST..=JPEG_FRAME_HEADER_LAST)
        && !matches!(
            marker,
            JPEG_HUFFMAN_TABLE | JPEG_EXTENSIONS | JPEG_ARITHMETIC_CONDITIONING
        )
}

/// The offset of the next marker's code at or after `at`, skipping entropy-coded
/// data: a `FF 00` pair is a stuffed data byte and a restart marker belongs to
/// the scan, so neither ends it. `None` while the data runs to the end of what
/// has arrived.
fn jpeg_next_marker(data: &[u8], at: usize) -> Option<usize> {
    let mut offset = at;
    loop {
        let prefix = data[offset..]
            .iter()
            .position(|b| *b == JPEG_MARKER_PREFIX)?;
        let code = offset + prefix + 1;
        let marker = *data.get(code)?;
        let stuffing_or_restart = marker == 0x00
            || marker == JPEG_MARKER_PREFIX
            || matches!(marker, JPEG_RESTART_FIRST..=JPEG_RESTART_LAST);
        if !stuffing_or_restart {
            return Some(code);
        }
        offset = code;
    }
}

/// The `SOI` marker every JPEG opens with.
pub(crate) const JPEG_SIGNATURE: [u8; 2] = [JPEG_MARKER_PREFIX, JPEG_START_OF_IMAGE];

/// Walk a JPEG's markers to the end of its `EOI`, so a byte stream that splits
/// or joins files (an MJPEG dump, a `filesrc` chunking) is framed back into
/// whole images.
pub(crate) fn jpeg_frame_length(data: &[u8]) -> Result<Option<usize>, G2gError> {
    if data.len() < JPEG_SIGNATURE.len() {
        if JPEG_SIGNATURE.starts_with(data) {
            return Ok(None);
        }
        return Err(G2gError::CapsMismatch);
    }
    if data[..JPEG_SIGNATURE.len()] != JPEG_SIGNATURE {
        return Err(G2gError::CapsMismatch);
    }

    // where the images an MPF index lists after the first one end
    let mut multi_picture_end = None;
    let mut offset = JPEG_SIGNATURE.len();
    loop {
        if offset > MAX_ENCODED_BYTES {
            return Err(G2gError::CapsMismatch);
        }
        // Padding: any number of FF bytes may precede a marker code.
        let Some(rest) = data.get(offset..) else {
            return Ok(None);
        };
        let Some(skip) = rest.iter().position(|b| *b != JPEG_MARKER_PREFIX) else {
            return Ok(None);
        };
        if skip == 0 {
            // A marker prefix must follow the previous segment.
            return Err(G2gError::CapsMismatch);
        }
        let code = offset + skip;
        let marker = data[code];
        if marker == JPEG_END_OF_IMAGE {
            let end = code + 1;
            // an MPO or Ultra HDR file stores its other images after the first one's EOI
            let Some(images_end) = multi_picture_end.filter(|images_end| *images_end > end) else {
                return Ok(Some(end));
            };
            if images_end > MAX_ENCODED_BYTES {
                return Err(G2gError::CapsMismatch);
            }
            return Ok((data.len() >= images_end).then_some(images_end));
        }
        // a start of image before this one's end means its EOI was lost
        if marker == JPEG_START_OF_IMAGE {
            return Err(G2gError::CapsMismatch);
        }
        if jpeg_is_standalone(marker) {
            offset = code + 1;
            continue;
        }
        let Some(header) = data.get(code + 1..code + 1 + JPEG_SEGMENT_LENGTH) else {
            return Ok(None);
        };
        let length = usize::from(u16::from_be_bytes([header[0], header[1]]));
        if length < JPEG_SEGMENT_LENGTH {
            return Err(G2gError::CapsMismatch);
        }
        let body_end = code
            .checked_add(1)
            .and_then(|after| after.checked_add(length))
            .filter(|end| *end <= MAX_ENCODED_BYTES)
            .ok_or(G2gError::CapsMismatch)?;
        if marker == JPEG_APPLICATION_2 && multi_picture_end.is_none() {
            let body_at = code + 1 + JPEG_SEGMENT_LENGTH;
            let index_at = body_at + MULTI_PICTURE_SIGNATURE.len();
            let index = data
                .get(body_at..body_end)
                .and_then(|body| body.strip_prefix(MULTI_PICTURE_SIGNATURE.as_slice()));
            multi_picture_end = index
                .and_then(multi_picture_images_end)
                .and_then(|end| index_at.checked_add(end));
        }
        if marker != JPEG_START_OF_SCAN {
            offset = body_end;
            continue;
        }
        // The scan's entropy-coded data follows its header; the next marker that
        // is neither stuffing nor a restart ends it.
        if body_end > data.len() {
            return Ok(None);
        }
        match jpeg_next_marker(data, body_end) {
            Some(next) => offset = next - 1,
            None => return Ok(None),
        }
    }
}

// CIPA DC-007 multi-picture format: an APP2 segment holding a TIFF-structured index of the file's images
const JPEG_APPLICATION_2: u8 = 0xE2;
const MULTI_PICTURE_SIGNATURE: [u8; 4] = *b"MPF\0";

// The end of the furthest image an MPF index lists, counted from the index's TIFF header like its offsets.
fn multi_picture_images_end(index: &[u8]) -> Option<usize> {
    const MP_ENTRY_TAG: u16 = 0xB002;
    const IFD_COUNT_LEN: usize = 2;
    const IFD_ENTRY_LEN: usize = 12;
    const MP_ENTRY_LEN: usize = 16;
    let big_endian = match index.get(..4)? {
        b"MM\0*" => true,
        b"II*\0" => false,
        _ => return None,
    };
    let read_u32 = |bytes: &[u8]| {
        let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        }
    };
    let u16_at = |at: usize| {
        let bytes = index.get(at..at.checked_add(2)?)?;
        let bytes = [bytes[0], bytes[1]];
        Some(if big_endian {
            u16::from_be_bytes(bytes)
        } else {
            u16::from_le_bytes(bytes)
        })
    };
    let u32_at = |at: usize| Some(read_u32(index.get(at..at.checked_add(4)?)?));
    let ifd_at = usize::try_from(u32_at(4)?).ok()?;
    let entry_count = usize::from(u16_at(ifd_at)?);
    let first_entry_at = ifd_at.checked_add(IFD_COUNT_LEN)?;
    let mp_entry_tag_at = (0..entry_count)
        .map(|entry| first_entry_at.checked_add(entry * IFD_ENTRY_LEN))
        .find(|at| at.and_then(u16_at) == Some(MP_ENTRY_TAG))??;
    let entries_len = usize::try_from(u32_at(mp_entry_tag_at + 4)?).ok()?;
    let entries_at = usize::try_from(u32_at(mp_entry_tag_at + 8)?).ok()?;
    let entries = index.get(entries_at..entries_at.checked_add(entries_len)?)?;
    entries
        .as_chunks::<MP_ENTRY_LEN>()
        .0
        .iter()
        .filter_map(|entry| {
            let size = usize::try_from(read_u32(&entry[4..8])).ok()?;
            // the first image's entry has offset 0, it starts the file
            let offset = usize::try_from(read_u32(&entry[8..12])).ok()?;
            (offset != 0).then(|| offset.checked_add(size)).flatten()
        })
        .max()
}

// a length-declared JPEG marker segment, `code_at` is the offset of the code byte after the FF prefix
#[derive(Debug, Clone, Copy)]
pub(crate) struct JpegSegment {
    pub(crate) marker: u8,
    pub(crate) code_at: usize,
}

impl JpegSegment {
    pub(crate) fn body_at(&self) -> usize {
        self.code_at + 1 + JPEG_SEGMENT_LENGTH
    }
}

// the header's marker segments up to and including the first SOS, stopping early at EOI or a cut header
pub(crate) fn jpeg_header_segments(image: &[u8]) -> impl Iterator<Item = JpegSegment> + '_ {
    let mut next = Some(JPEG_SIGNATURE.len());
    core::iter::from_fn(move || loop {
        let offset = next.take()?;
        let skip = image
            .get(offset..)?
            .iter()
            .position(|b| *b != JPEG_MARKER_PREFIX)?;
        if skip == 0 {
            return None;
        }
        let code = offset + skip;
        let marker = image[code];
        if marker == JPEG_END_OF_IMAGE {
            return None;
        }
        if jpeg_is_standalone(marker) {
            next = Some(code + 1);
            continue;
        }
        let header = image.get(code + 1..code + 1 + JPEG_SEGMENT_LENGTH)?;
        let length = usize::from(u16::from_be_bytes([header[0], header[1]]));
        if marker != JPEG_START_OF_SCAN {
            next = code
                .checked_add(1)
                .and_then(|after| after.checked_add(length));
        }
        return Some(JpegSegment {
            marker,
            code_at: code,
        });
    })
}

/// `(width, height)` from a JPEG's frame header (`SOF`). `None` when the image
/// carries no frame header, or declares a zero side.
pub(crate) fn jpeg_geometry(image: &[u8]) -> Option<(u32, u32)> {
    /// Sample precision, then the two 16-bit sides.
    const PRECISION: usize = 1;
    // Past a scan there is no frame header left to find in a baseline file,
    // and a progressive one repeats its SOF before the first scan.
    let frame_header = jpeg_header_segments(image)
        .take_while(|segment| segment.marker != JPEG_START_OF_SCAN)
        .find(|segment| jpeg_is_frame_header(segment.marker))?;
    let body = frame_header.body_at();
    let length = image.get(frame_header.code_at + 1..body)?;
    let segment_end =
        frame_header.code_at + 1 + usize::from(u16::from_be_bytes([length[0], length[1]]));
    if body + PRECISION + 4 > segment_end {
        return None;
    }
    let sides = image.get(body + PRECISION..body + PRECISION + 4)?;
    let height = u32::from(u16::from_be_bytes([sides[0], sides[1]]));
    let width = u32::from(u16::from_be_bytes([sides[2], sides[3]]));
    (width > 0 && height > 0).then_some((width, height))
}

/// Split a field pair at the next image signature, allowing container padding.
#[cfg(any(
    test,
    feature = "mjpeg",
    feature = "udp-ingress",
    feature = "rtsp-server"
))]
pub(crate) fn jpeg_field_pair(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let end = jpeg_frame_length(data).ok()??;
    let (first, rest) = data.split_at(end);
    let second = rest
        .windows(JPEG_SIGNATURE.len())
        .position(|window| window == JPEG_SIGNATURE);
    second.map(|at| (first, &rest[at..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// A stand-in image format for the assembler's own behaviour, which does not
    /// depend on PNG or JPEG: a 4-byte big-endian length, then that many bytes.
    const LENGTH_PREFIX: usize = 4;

    fn prefixed_frame_length(data: &[u8]) -> Result<Option<usize>, G2gError> {
        let Some(header) = data.get(..LENGTH_PREFIX) else {
            return Ok(None);
        };
        let payload = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let total = payload
            .checked_add(LENGTH_PREFIX)
            .filter(|total| *total <= MAX_ENCODED_BYTES)
            .ok_or(G2gError::CapsMismatch)?;
        Ok((data.len() >= total).then_some(total))
    }

    fn prefixed_bytes(payload: usize) -> Vec<u8> {
        let mut file = Vec::from((payload as u32).to_be_bytes());
        file.extend_from_slice(&vec![0u8; payload]);
        file
    }

    /// A PNG shaped file: signature, one `IHDR` chunk of `payload` bytes, then an
    /// empty `IEND`. The CRCs are zeroed, since framing never checks them.
    fn png_bytes(payload: usize) -> Vec<u8> {
        let zero_crc = [0u8; PNG_CHUNK_CRC];
        let mut file = Vec::from(PNG_SIGNATURE);
        file.extend_from_slice(&(payload as u32).to_be_bytes());
        file.extend_from_slice(b"IHDR");
        file.extend_from_slice(&vec![0u8; payload]);
        file.extend_from_slice(&zero_crc);
        file.extend_from_slice(&0u32.to_be_bytes());
        file.extend_from_slice(&PNG_END_CHUNK);
        file.extend_from_slice(&zero_crc);
        file
    }

    /// A PNG shaped file whose `IHDR` declares `width` x `height`.
    fn png_bytes_sized(width: u32, height: u32) -> Vec<u8> {
        /// `IHDR`: two 32-bit sides then depth, colour type, compression, filter,
        /// interlace.
        const IHDR_PAYLOAD: usize = 13;
        let mut file = png_bytes(IHDR_PAYLOAD);
        let at = PNG_SIGNATURE.len() + PNG_CHUNK_HEADER;
        file[at..at + 4].copy_from_slice(&width.to_be_bytes());
        file[at + 4..at + 8].copy_from_slice(&height.to_be_bytes());
        file
    }

    /// A baseline-JPEG shaped file: `SOI`, an `APP0` segment, a `SOF0` declaring
    /// `width` x `height`, a `SOS` with `scan` bytes of entropy-coded data, `EOI`.
    fn jpeg_bytes(width: u16, height: u16, scan: &[u8]) -> Vec<u8> {
        let mut file = vec![JPEG_MARKER_PREFIX, JPEG_START_OF_IMAGE];
        // APP0, a length and one payload byte.
        file.extend_from_slice(&[JPEG_MARKER_PREFIX, 0xE0, 0x00, 0x03, 0x00]);
        file.extend_from_slice(&[
            JPEG_MARKER_PREFIX,
            JPEG_FRAME_HEADER_FIRST,
            0x00,
            0x0B,
            0x08,
        ]);
        file.extend_from_slice(&height.to_be_bytes());
        file.extend_from_slice(&width.to_be_bytes());
        // One component, its sampling factors and table selector.
        file.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
        file.extend_from_slice(&[JPEG_MARKER_PREFIX, JPEG_START_OF_SCAN, 0x00, 0x08]);
        file.extend_from_slice(&[0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        file.extend_from_slice(scan);
        file.extend_from_slice(&[JPEG_MARKER_PREFIX, JPEG_END_OF_IMAGE]);
        file
    }

    #[test]
    fn assembler_rejoins_a_split_image_and_splits_a_joined_one() {
        let file = prefixed_bytes(40);
        // Split across three buffers, the `filesrc` case: nothing comes out
        // until the last piece lands, and then it is the whole file.
        let mut assembler = ImageAssembler::default();
        let (a, rest) = file.split_at(2);
        let (b, c) = rest.split_at(20);
        assert_eq!(
            assembler.push(a, prefixed_frame_length, &[]),
            Ok(Vec::new())
        );
        assert_eq!(
            assembler.push(b, prefixed_frame_length, &[]),
            Ok(Vec::new())
        );
        assert_eq!(
            assembler.push(c, prefixed_frame_length, &[]),
            Ok(vec![file.clone()])
        );
        assert_eq!(assembler.finish(&[]), Ok(()));

        // Two whole images in one buffer come out as two.
        let mut joined = file.clone();
        joined.extend_from_slice(&file);
        let mut assembler = ImageAssembler::default();
        assert_eq!(
            assembler.push(&joined, prefixed_frame_length, &[]),
            Ok(vec![file.clone(), file.clone()])
        );
    }

    #[test]
    fn assembler_refuses_an_image_of_no_bytes() {
        let mut assembler = ImageAssembler::default();
        assert_eq!(
            assembler.push(b"any", |_| Ok(Some(0)), &[]),
            Err(G2gError::CapsMismatch)
        );
    }

    #[test]
    fn assembler_reports_a_stream_that_ends_mid_image() {
        let file = prefixed_bytes(40);
        let mut assembler = ImageAssembler::default();
        assert_eq!(
            assembler.push(&file[..12], prefixed_frame_length, &[]),
            Ok(Vec::new())
        );
        assert_eq!(
            assembler.finish(&[]),
            Err(G2gError::CapsMismatch),
            "a half-received image is not silently dropped"
        );
        // The failed image is cleared, so the next one starts clean.
        assert_eq!(
            assembler.push(&file, prefixed_frame_length, &[]),
            Ok(vec![file])
        );
    }

    #[test]
    fn assembler_bounds_a_stream_that_never_completes() {
        // A length claiming almost the whole ceiling, so the length itself is
        // allowed and only the held bytes can stop the stream. Feeding it
        // forever must hit the ceiling rather than growing with the stream.
        const CHUNK_BYTES: usize = 8 * 1024 * 1024;
        let header = (MAX_ENCODED_BYTES as u32 - 32).to_be_bytes();

        let mut assembler = ImageAssembler::default();
        assert_eq!(
            assembler.push(&header, prefixed_frame_length, &[]),
            Ok(Vec::new())
        );
        let chunk = vec![0u8; CHUNK_BYTES];
        let mut pushes = 0;
        loop {
            match assembler.push(&chunk, prefixed_frame_length, &[]) {
                Ok(images) => {
                    assert!(images.is_empty());
                    pushes += 1;
                    assert!(pushes <= MAX_ENCODED_BYTES / CHUNK_BYTES, "must stop");
                }
                Err(e) => {
                    assert_eq!(e, G2gError::CapsMismatch);
                    break;
                }
            }
        }
    }

    #[test]
    fn png_frame_length_walks_the_chunk_list() {
        let file = png_bytes(13);
        assert_eq!(png_frame_length(&file), Ok(Some(file.len())));
        // Every prefix is "need more", never a wrong length.
        for cut in 0..file.len() {
            assert_eq!(png_frame_length(&file[..cut]), Ok(None), "prefix of {cut}");
        }
        // Trailing bytes do not extend the image.
        let mut two = file.clone();
        two.extend_from_slice(&file);
        assert_eq!(png_frame_length(&two), Ok(Some(file.len())));
    }

    #[test]
    fn png_frame_length_refuses_a_non_png_and_an_absurd_chunk() {
        assert_eq!(
            png_frame_length(b"not a png at all"),
            Err(G2gError::CapsMismatch)
        );
        assert_eq!(
            png_frame_length(&[0x89, b'P', b'X']),
            Err(G2gError::CapsMismatch)
        );
        // A chunk claiming 4 GB, past the encoded-byte ceiling.
        let mut huge = Vec::from(PNG_SIGNATURE);
        huge.extend_from_slice(&u32::MAX.to_be_bytes());
        huge.extend_from_slice(b"IDAT");
        assert_eq!(png_frame_length(&huge), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn png_geometry_reads_the_ihdr() {
        assert_eq!(png_geometry(&png_bytes_sized(640, 480)), Some((640, 480)));
        assert_eq!(png_geometry(&png_bytes_sized(0, 480)), None);
        // No IHDR first, and a file too short to hold one.
        let mut mangled = png_bytes_sized(640, 480);
        mangled[PNG_SIGNATURE.len() + 4..PNG_SIGNATURE.len() + 8].copy_from_slice(b"IDAT");
        assert_eq!(png_geometry(&mangled), None);
        assert_eq!(png_geometry(&PNG_SIGNATURE), None);
    }

    #[test]
    fn jpeg_frame_length_walks_the_markers() {
        let file = jpeg_bytes(64, 48, &[0x11; 100]);
        assert_eq!(jpeg_frame_length(&file), Ok(Some(file.len())));
        for cut in 0..file.len() {
            assert_eq!(jpeg_frame_length(&file[..cut]), Ok(None), "prefix of {cut}");
        }
        // Two concatenated images (an MJPEG dump) frame one at a time.
        let mut two = file.clone();
        two.extend_from_slice(&file);
        assert_eq!(jpeg_frame_length(&two), Ok(Some(file.len())));
    }

    #[test]
    fn jpeg_frame_length_skips_stuffing_and_restarts_in_the_scan() {
        // A stuffed FF, a restart marker, and an FF pair: none of them ends the
        // scan, so the length is still the whole file.
        let scan = [
            0x00,
            JPEG_MARKER_PREFIX,
            0x00,
            JPEG_MARKER_PREFIX,
            JPEG_RESTART_LAST,
            0x42,
        ];
        let file = jpeg_bytes(64, 48, &scan);
        assert_eq!(jpeg_frame_length(&file), Ok(Some(file.len())));
    }

    #[test]
    fn jpeg_frame_length_refuses_a_non_jpeg_and_a_bogus_segment() {
        assert_eq!(
            jpeg_frame_length(b"not a jpeg"),
            Err(G2gError::CapsMismatch)
        );
        assert_eq!(
            jpeg_frame_length(&[0xFF, 0xD7]),
            Err(G2gError::CapsMismatch)
        );
        // A segment length under the length field's own two bytes.
        let bogus = [
            JPEG_MARKER_PREFIX,
            JPEG_START_OF_IMAGE,
            JPEG_MARKER_PREFIX,
            0xE0,
            0x00,
            0x01,
        ];
        assert_eq!(jpeg_frame_length(&bogus), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn a_jpeg_stream_resyncs_past_a_broken_image() {
        let good = jpeg_bytes(64, 48, &[0x11; 100]);
        let lost_end = &good[..good.len() - 2];
        let mut stray_byte = good.clone();
        // a non-marker byte between the APP0 segment and the frame header
        stray_byte.insert(7, 0x00);
        for broken in [lost_end, stray_byte.as_slice()] {
            let mut stream = broken.to_vec();
            stream.extend_from_slice(&good);
            let images = ImageAssembler::default()
                .push_skipping_padding(&stream, jpeg_frame_length, &[&JPEG_SIGNATURE])
                .expect("a broken image is dropped, not fatal");
            assert_eq!(images, vec![good.clone()]);
        }
    }

    #[test]
    fn jpeg_geometry_reads_the_frame_header() {
        assert_eq!(
            jpeg_geometry(&jpeg_bytes(64, 48, &[0x11; 8])),
            Some((64, 48))
        );
        assert_eq!(jpeg_geometry(&jpeg_bytes(0, 48, &[0x11; 8])), None);
        // No frame header at all: a file that is only SOI + EOI.
        assert_eq!(
            jpeg_geometry(&[
                JPEG_MARKER_PREFIX,
                JPEG_START_OF_IMAGE,
                JPEG_MARKER_PREFIX,
                JPEG_END_OF_IMAGE
            ]),
            None
        );
    }
}
