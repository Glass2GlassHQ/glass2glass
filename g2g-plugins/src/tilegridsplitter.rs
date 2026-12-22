// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::SystemSlice;
use g2g_core::{
    g2g_error, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata,
    G2gError, MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, RawVideoFormat,
};

use crate::pixel::{even_dims_required, frame_byte_size};
use crate::tilegridassembler::{any_raw_geometry, raw_tile_caps, GridTile, TileGrid, TilePlane};
use crate::videocrop::FORMATS;
use crate::videofx::push_control;

// iPhone photos use this tile size
const DEFAULT_TILE_SIZE: u32 = 512;
// MIAF (ISO/IEC 23000-22 7.3.11.4) allows no smaller grid tile
const MIN_TILE_SIZE: u64 = 64;
const MAX_TILE_SIZE: u64 = 16384;

#[derive(Debug)]
pub struct TileGridSplitter {
    tile_width: u32,
    tile_height: u32,
    input: Option<Caps>,
    last_caps: Option<Caps>,
    emitted: u64,
}

impl Default for TileGridSplitter {
    fn default() -> Self {
        Self {
            tile_width: DEFAULT_TILE_SIZE,
            tile_height: DEFAULT_TILE_SIZE,
            input: None,
            last_caps: None,
            emitted: 0,
        }
    }
}

impl TileGridSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    fn tile_caps(&self, input: &Caps) -> Option<Caps> {
        let Caps::RawVideo {
            format,
            framerate,
            interlace,
            colorimetry,
            pixel_aspect,
            ..
        } = input
        else {
            return None;
        };
        let (even_width, even_height) = even_dims_required(*format);
        let keeps_chroma_whole = (!even_width || self.tile_width.is_multiple_of(2))
            && (!even_height || self.tile_height.is_multiple_of(2));
        (FORMATS.contains(format) && keeps_chroma_whole).then(|| Caps::RawVideo {
            format: *format,
            width: Dim::Fixed(self.tile_width),
            height: Dim::Fixed(self.tile_height),
            framerate: framerate.clone(),
            interlace: *interlace,
            colorimetry: *colorimetry,
            pixel_aspect: *pixel_aspect,
        })
    }

    fn layout(&self, input: &Caps) -> Result<(RawVideoFormat, TileGrid), G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            ..
        } = input
        else {
            return Err(G2gError::CapsMismatch);
        };
        let grid = TileGrid::covering((*width, *height), (self.tile_width, self.tile_height))
            .ok_or_else(|| {
                g2g_error!(
                    Target::category(short_type_name::<Self>()),
                    "{}",
                    format!(
                        "a {width}x{height} picture needs more than {} rows or columns of {}x{} tiles",
                        TileGrid::MAX_ROWS_OR_COLUMNS,
                        self.tile_width,
                        self.tile_height
                    )
                );
                G2gError::CapsMismatch
            })?;
        Ok((*format, grid))
    }

    async fn split(&mut self, frame: Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let input = self.input.clone().ok_or(G2gError::NotConfigured)?;
        let (format, grid) = self.layout(&input)?;
        let picture = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?;
        if picture.len() < frame_byte_size(format, grid.output_width, grid.output_height) {
            return Err(G2gError::CapsMismatch);
        }
        let caps = self.tile_caps(&input).ok_or(G2gError::CapsMismatch)?;
        if self.last_caps.as_ref() != Some(&caps) {
            push_control(out, || PipelinePacket::CapsChanged(caps.clone())).await?;
            self.last_caps = Some(caps);
        }
        for index in 0..grid.tile_count() {
            let tile = cut_tile(picture, format, grid, index).ok_or(G2gError::CapsMismatch)?;
            let mut meta = frame.meta.clone();
            meta.attach(GridTile { index, grid });
            let tile_frame = Frame {
                domain: MemoryDomain::System(SystemSlice::from_boxed(tile)),
                timing: frame.timing,
                sequence: self.emitted,
                meta,
            };
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(tile_frame)).await?;
        }
        Ok(())
    }
}

// a tile past the picture's edge repeats the last column and row, which codes in fewer bits than black
fn cut_tile(
    picture: &[u8],
    format: RawVideoFormat,
    grid: TileGrid,
    index: u32,
) -> Option<Box<[u8]>> {
    let tile_bytes = format.unpadded_frame_bytes(grid.tile_width, grid.tile_height)?;
    let mut tile = vec![0u8; usize::try_from(tile_bytes).ok()?];
    let (even_width, _) = even_dims_required(format);
    let smallest_width = if even_width { 2 } else { 1 };
    for plane in 0..format.plane_count() {
        let place = TilePlane::of(format, plane, grid, index)?;
        let edge_bytes = usize::try_from(format.plane_stride(plane, smallest_width)?).ok()?;
        for row in 0..place.shared_rows {
            let from = place.picture_offset + row * place.picture_row_bytes;
            let to = place.tile_offset + row * place.tile_row_bytes;
            let source = picture.get(from..from + place.shared_row_bytes)?;
            let target = &mut tile[to..to + place.tile_row_bytes];
            let (shared, past_edge) = target.split_at_mut(place.shared_row_bytes);
            shared.copy_from_slice(source);
            let edge = &source[source.len().checked_sub(edge_bytes)?..];
            for column in past_edge.chunks_mut(edge_bytes) {
                column.copy_from_slice(&edge[..column.len()]);
            }
        }
        let last_row = place.tile_offset + place.shared_rows.checked_sub(1)? * place.tile_row_bytes;
        for row in place.shared_rows..place.tile_rows {
            let to = place.tile_offset + row * place.tile_row_bytes;
            tile.copy_within(last_row..last_row + place.tile_row_bytes, to);
        }
    }
    Some(tile.into_boxed_slice())
}

static TILE_GRID_SPLITTER_PROPS: &[PropertySpec] = &[
    PropertySpec::new("tile-width", PropKind::Uint, "width of each tile in pixels")
        .with_range("64", "16384")
        .with_default("512"),
    PropertySpec::new(
        "tile-height",
        PropKind::Uint,
        "height of each tile in pixels",
    )
    .with_range("64", "16384")
    .with_default("512"),
];

impl AsyncElement for TileGridSplitter {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_raw_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| {
            CapsSet::from_alternatives(self.tile_caps(input).into_iter().collect())
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.tile_caps(absolute_caps)
            .ok_or(G2gError::CapsMismatch)?;
        self.layout(absolute_caps)?;
        self.input = Some(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TILE_GRID_SPLITTER_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let size = match name {
            "tile-width" => &mut self.tile_width,
            "tile-height" => &mut self.tile_height,
            _ => return Err(PropError::Unknown),
        };
        let pixels = value.as_uint().ok_or(PropError::Type)?;
        if !(MIN_TILE_SIZE..=MAX_TILE_SIZE).contains(&pixels) {
            return Err(PropError::Value);
        }
        *size = pixels as u32;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "tile-width" => Some(PropValue::Uint(u64::from(self.tile_width))),
            "tile-height" => Some(PropValue::Uint(u64::from(self.tile_height))),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.split(frame, out).await?,
                // the runner's own solved output caps, recorded so the tile caps go out once
                PipelinePacket::CapsChanged(caps) => {
                    push_control(out, || PipelinePacket::CapsChanged(caps.clone())).await?;
                    self.last_caps = Some(caps);
                }
                PipelinePacket::Flush => {
                    self.last_caps = None;
                    push_control(out, || PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    push_control(out, || PipelinePacket::Segment(segment)).await?;
                }
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    // a turn downstream would turn each tile in place
    fn handles_orientation(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Tile grid splitter",
            "Filter/Video",
            "Cuts each picture into the tiles of an image grid, one frame per tile",
            crate::AARON_BOXER,
        )
    }
}

impl PadTemplates for TileGridSplitter {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(raw_tile_caps()),
            PadTemplate::source(raw_tile_caps()),
        ])
    }
}
