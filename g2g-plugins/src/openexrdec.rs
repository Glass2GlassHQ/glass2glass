// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;
use std::io::{Cursor, Read};

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use exr::block::chunk::CompressedBlock;
use exr::compression::Compression;
use exr::math::Vec2;
use exr::meta::header::Header;
use exr::meta::{BlockDescription, MetaData};
use exr::prelude::{read, ReadChannels, ReadLayers, ReadSpecificChannel};
use g2g_core::log::{short_type_name, LogLevel, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AspectRatio, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim,
    ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PixelAspect,
    Rate, RawVideoFormat, VideoCodec,
};

use crate::capsmismatch::caps_mismatch;
use crate::stillframe::ImageAssembler;
use crate::stillimage::{packed_byte_size, StillImageOutput, MAX_IMAGE_BYTES};
use crate::typefind::EXR_MAGIC;
use crate::videofx::any_geometry;

const OUTPUT_FORMATS: [RawVideoFormat; 2] = [RawVideoFormat::Rgba64Le, RawVideoFormat::Rgba8];

// an uncompressed 8K picture of four half floats is 265 MB
const MAX_FILE_BYTES: usize = 512 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
const MAX_SAMPLE_BYTES: usize = 2 * 1024 * 1024 * 1024;

const RGBA64_BYTES: usize = 8;
const OFFSET_BYTES: usize = 8;
const PART_NUMBER_BYTES: usize = 4;
const SCAN_LINE_POSITION_BYTES: usize = 4;
const TILE_POSITION_BYTES: usize = 16;
const CHUNK_SIZE_BYTES: usize = 4;

const DWA_COUNTERS: usize = 11;
// a DWA block of one pixel still has the 64 coefficients of a DCT block for each color
const DWA_SLACK: usize = 64 * 1024;
const DWA_COUNTS_PER_BYTE: usize = 4;

/// # Example
///
/// ```no_run
/// use g2g_plugins::openexrdec::OpenExrDec;
///
/// let decoder = OpenExrDec::new();
/// ```
#[derive(Debug)]
pub struct OpenExrDec {
    framerate: Option<Rate>,
    format: RawVideoFormat,
    assembler: ImageAssembler,
    output: StillImageOutput,
}

struct Picture {
    width: u32,
    height: u32,
    pixel_aspect: PixelAspect,
    samples: Vec<[u16; 4]>,
}

fn unreadable(reason: impl core::fmt::Display) -> G2gError {
    let category = short_type_name::<OpenExrDec>();
    caps_mismatch(&Target::category(category), LogLevel::Warn, reason)
}

struct Received<'a> {
    bytes: Cursor<&'a [u8]>,
    is_used_up: bool,
}

impl Read for Received<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.bytes.read(buffer)?;
        self.is_used_up |= count == 0 && !buffer.is_empty();
        Ok(count)
    }
}

fn check_dwa_counters(file: &[u8], header: &Header) -> Result<(), G2gError> {
    if !matches!(
        header.compression,
        Compression::DWAA(_) | Compression::DWAB(_)
    ) {
        return Ok(());
    }
    let chunks = exr::block::read(Cursor::new(file), false)
        .and_then(|reader| reader.filter_chunks(false, |_, _, block| block.layer == 0))
        .map_err(unreadable)?;
    for chunk in chunks {
        let block = chunk.map_err(unreadable)?.compressed_block;
        let bounds = header
            .get_block_data_indices(&block)
            .and_then(|indices| header.get_absolute_block_pixel_coordinates(indices))
            .map_err(unreadable)?;
        let data = match block {
            CompressedBlock::ScanLine(block) => block.compressed_pixels_le,
            CompressedBlock::Tile(block) => block.compressed_pixels_le,
            _ => return Err(unreadable("deep data is not supported")),
        };
        let block_bytes = bounds.size.area() * header.channels.bytes_per_pixel;
        if data.len() == block_bytes {
            // a block that DWA does not make smaller is stored as it is
            continue;
        }
        // exr allocates what the counters of a block say
        let most = (block_bytes * DWA_COUNTS_PER_BYTE + DWA_SLACK) as u64;
        let (counters, _) = data.as_chunks();
        let mut counters = counters.iter().take(DWA_COUNTERS);
        if counters.any(|counter| u64::from_le_bytes(*counter) > most) {
            return Err(unreadable("a DWA block is larger than its pixels"));
        }
    }
    Ok(())
}

fn exr_length(data: &[u8]) -> Result<Option<usize>, G2gError> {
    let opening = &data[..data.len().min(EXR_MAGIC.len())];
    if !EXR_MAGIC.starts_with(opening) {
        return Err(G2gError::CapsMismatch);
    }
    let mut received = Received {
        bytes: Cursor::new(data),
        is_used_up: false,
    };
    let meta = match MetaData::read_from_buffered(&mut received, false) {
        Ok(meta) => meta,
        Err(_) if received.is_used_up && data.len() < MAX_HEADER_BYTES => return Ok(None),
        Err(error) => return Err(unreadable(error)),
    };
    if meta.headers.is_empty() {
        return Err(unreadable("the file has no picture"));
    }
    let is_multipart = meta.requirements.is_multilayer();
    let offsets = &data[received.bytes.position() as usize..];
    let mut end = 0;
    let mut table_start = 0usize;
    for header in &meta.headers {
        if header.deep {
            return Err(unreadable("deep data is not supported"));
        }
        let position_bytes = match header.blocks {
            BlockDescription::ScanLines => SCAN_LINE_POSITION_BYTES,
            BlockDescription::Tiles(_) => TILE_POSITION_BYTES,
        };
        let part_bytes = if is_multipart { PART_NUMBER_BYTES } else { 0 };
        let table_end = header
            .chunk_count
            .checked_mul(OFFSET_BYTES)
            .and_then(|table_bytes| table_bytes.checked_add(table_start))
            .ok_or(G2gError::CapsMismatch)?;
        let Some(table) = offsets.get(table_start..table_end) else {
            return Ok(None);
        };
        for offset in table.as_chunks::<OFFSET_BYTES>().0 {
            let size_at = usize::try_from(u64::from_le_bytes(*offset))
                .ok()
                .and_then(|offset| offset.checked_add(part_bytes + position_bytes))
                .ok_or(G2gError::CapsMismatch)?;
            let Some(size) = data.get(size_at..).and_then(|chunk| chunk.first_chunk()) else {
                return Ok(None);
            };
            let size =
                usize::try_from(i32::from_le_bytes(*size)).map_err(|_| G2gError::CapsMismatch)?;
            end = end.max(size_at + CHUNK_SIZE_BYTES + size);
        }
        table_start = table_end;
    }
    Ok((end <= data.len()).then_some(end))
}

fn check_size(header: &Header) -> Result<(u32, u32), G2gError> {
    let mut channels = header.channels.list.iter();
    if channels.any(|channel| channel.sampling != Vec2(1, 1)) {
        return Err(unreadable("subsampled channels are not supported"));
    }
    let side = |side: usize| u32::try_from(side).map_err(|_| G2gError::CapsMismatch);
    let (width, height) = (
        side(header.layer_size.width())?,
        side(header.layer_size.height())?,
    );
    packed_byte_size(width, height, RGBA64_BYTES)?;
    let tile_bytes = match header.blocks {
        BlockDescription::ScanLines => 0,
        BlockDescription::Tiles(tiles) => tiles
            .tile_size
            .width()
            .checked_mul(tiles.tile_size.height())
            .and_then(|pixels| pixels.checked_mul(header.channels.bytes_per_pixel))
            .ok_or(G2gError::CapsMismatch)?,
    };
    if tile_bytes > MAX_IMAGE_BYTES || header.total_pixel_bytes() > MAX_SAMPLE_BYTES {
        return Err(unreadable("the picture has too many samples"));
    }
    Ok((width, height))
}

// gst's scale: 1.0 and all above it is the largest value
fn to_16_bits(sample: f32) -> u16 {
    (sample * 65536.0) as u16
}

fn pixel_aspect(aspect: f32) -> PixelAspect {
    const DENOMINATOR: u32 = 10_000;
    let numerator = (aspect * DENOMINATOR as f32 + 0.5) as u32;
    AspectRatio::new(numerator, DENOMINATOR).map_or(PixelAspect::Any, PixelAspect::Exact)
}

fn decode(file: &[u8]) -> Result<Picture, G2gError> {
    let meta = MetaData::read_from_buffered(Cursor::new(file), false).map_err(unreadable)?;
    let header = meta.headers.first().ok_or(G2gError::CapsMismatch)?;
    let (width, height) = check_size(header)?;
    check_dwa_counters(file, header)?;
    let has_color = ["R", "G", "B"].iter().any(|name| {
        let mut channels = header.channels.list.iter();
        channels.any(|channel| channel.name.eq(name))
    });
    let row_len = header.layer_size.width();
    let image = read()
        .no_deep_data()
        .largest_resolution_level()
        .specific_channels()
        .optional("R", 0.0f32)
        .optional("G", 0.0f32)
        .optional("B", 0.0f32)
        // the brightness of a picture without colors
        .optional("Y", 0.0f32)
        .optional("A", 1.0f32)
        .collect_pixels(
            |size, _| vec![[0u16; 4]; size.area()],
            move |samples: &mut Vec<[u16; 4]>,
                  position,
                  (r, g, b, y, a): (f32, f32, f32, f32, f32)| {
                let [r, g, b] = if has_color { [r, g, b] } else { [y; 3] };
                samples[position.y() * row_len + position.x()] = [r, g, b, a].map(to_16_bits);
            },
        )
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(file))
        .map_err(unreadable)?;
    Ok(Picture {
        width,
        height,
        pixel_aspect: pixel_aspect(header.shared_attributes.pixel_aspect),
        samples: image.layer_data.channel_data.pixels,
    })
}

impl Default for OpenExrDec {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenExrDec {
    pub fn new() -> Self {
        Self {
            framerate: None,
            format: OUTPUT_FORMATS[0],
            assembler: ImageAssembler::with_max_bytes(MAX_FILE_BYTES),
            output: StillImageOutput::default(),
        }
    }

    fn input_template() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Exr,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    async fn push_picture(
        &mut self,
        file: &[u8],
        timing: g2g_core::FrameTiming,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let picture = decode(file)?;
        let caps = Caps::RawVideo {
            format: self.format,
            width: Dim::Fixed(picture.width),
            height: Dim::Fixed(picture.height),
            framerate: self.framerate.clone().ok_or(G2gError::NotConfigured)?,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: picture.pixel_aspect,
        };
        let samples = picture.samples.iter().flatten();
        let bytes = match self.format {
            RawVideoFormat::Rgba8 => samples.map(|sample| (sample >> 8) as u8).collect(),
            _ => samples.flat_map(|sample| sample.to_le_bytes()).collect(),
        };
        self.output.push_with_caps(out, bytes, caps, timing).await
    }
}

impl AsyncElement for OpenExrDec {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "OpenEXR decoder",
            "Codec/Decoder/Image",
            "Decodes OpenEXR pictures to 16-bit or 8-bit RGBA",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&Self::input_template())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::CompressedVideo {
                codec: VideoCodec::Exr,
                width,
                height,
                framerate,
                ..
            } => {
                let output = |format| Caps::RawVideo {
                    format,
                    width: width.clone(),
                    height: height.clone(),
                    framerate: framerate.clone(),
                    interlace: g2g_core::Interlace::Any,
                    colorimetry: g2g_core::Colorimetry::UNKNOWN,
                    pixel_aspect: PixelAspect::Any,
                };
                CapsSet::from_alternatives(OUTPUT_FORMATS.map(output).to_vec())
            }
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::CompressedVideo {
            codec: VideoCodec::Exr,
            framerate,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        self.framerate = Some(framerate.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn configure_output(&mut self, output_caps: &Caps) -> Result<(), G2gError> {
        match output_caps {
            Caps::RawVideo { format, .. } if OUTPUT_FORMATS.contains(format) => {
                self.format = *format;
                Ok(())
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    for file in self.assembler.push(bytes, exr_length, &[&EXR_MAGIC])? {
                        self.push_picture(&file, frame.timing, out).await?;
                    }
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    self.assembler.reset();
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Eos => self.assembler.finish(&[&EXR_MAGIC])?,
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for OpenExrDec {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_template())),
            PadTemplate::source(CapsSet::from_alternatives(
                OUTPUT_FORMATS.map(any_geometry).to_vec(),
            )),
        ])
    }
}
