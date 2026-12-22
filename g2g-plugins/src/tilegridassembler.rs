// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGrid {
    pub rows: u16,
    pub columns: u16,
    pub tile_width: u32,
    pub tile_height: u32,
    pub output_width: u32,
    pub output_height: u32,
}

impl TileGrid {
    pub fn tile_count(&self) -> u32 {
        u32::from(self.rows) * u32::from(self.columns)
    }

    // ISO/IEC 23008-12 6.6.2.3: the output crops into the last column and row only
    pub fn covers_output(&self) -> bool {
        let spans = |count: u16, tile: u32, output: u32| {
            let count = u32::from(count);
            count > 0
                && output > 0
                && count.checked_mul(tile).is_some_and(|span| span >= output)
                && (count - 1)
                    .checked_mul(tile)
                    .is_some_and(|before_last| before_last < output)
        };
        spans(self.columns, self.tile_width, self.output_width)
            && spans(self.rows, self.tile_height, self.output_height)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridTile {
    // raster order: left to right, then top to bottom
    pub index: u32,
    pub grid: TileGrid,
}

#[cfg(feature = "metadata")]
pub use assembler::TileGridAssembler;

#[cfg(feature = "metadata")]
mod assembler {
    use core::future::Future;
    use core::pin::Pin;

    use alloc::boxed::Box;
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use g2g_core::frame::Frame;
    use g2g_core::log::{short_type_name, Target};
    use g2g_core::memory::SystemSlice;
    use g2g_core::meta::{FrameMeta, Propagation, Transform};
    use g2g_core::{
        g2g_error, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim,
        ElementMetadata, G2gError, MemoryDomain, OutputSink, PadTemplate, PadTemplates,
        PipelinePacket, Rate, RawVideoFormat,
    };

    use super::{GridTile, TileGrid};
    use crate::pixel::{even_dims_required, frame_byte_size, tight_plane};
    use crate::videocrop::FORMATS;
    use crate::videofx::push_control;

    impl FrameMeta for GridTile {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }

        fn clone_box(&self) -> Box<dyn FrameMeta> {
            Box::new(*self)
        }

        fn propagate(&self, transform: Transform) -> Propagation {
            match transform {
                Transform::Copy => Propagation::Keep,
                _ => Propagation::Drop,
            }
        }
    }

    #[derive(Debug, Default)]
    pub struct TileGridAssembler {
        input: Option<Caps>,
        // the tiles of the picture being assembled, in raster order
        tiles: Vec<Frame>,
        last_caps: Option<Caps>,
        emitted: u64,
    }

    impl TileGridAssembler {
        pub fn new() -> Self {
            Self::default()
        }

        fn malformed(&self, reason: &str) -> G2gError {
            g2g_error!(Target::category(short_type_name::<Self>()), "{reason}");
            G2gError::CapsMismatch
        }

        // the frame's tile, checked against the configured tile caps and the tiles before it
        fn admit(&self, frame: &Frame) -> Result<(RawVideoFormat, GridTile), G2gError> {
            let Some(Caps::RawVideo {
                format,
                width: Dim::Fixed(width),
                height: Dim::Fixed(height),
                ..
            }) = &self.input
            else {
                return Err(G2gError::NotConfigured);
            };
            let (format, width, height) = (*format, *width, *height);
            let tile = *frame
                .meta
                .get::<GridTile>()
                .ok_or_else(|| self.malformed("a picture carries no grid tile"))?;
            let grid = tile.grid;
            if !grid.covers_output() {
                return Err(self.malformed(&format!(
                    "{} rows and {} columns of {}x{} tiles do not cover the {}x{} output",
                    grid.rows,
                    grid.columns,
                    grid.tile_width,
                    grid.tile_height,
                    grid.output_width,
                    grid.output_height
                )));
            }
            if (width, height) != (grid.tile_width, grid.tile_height) {
                return Err(self.malformed(&format!(
                    "a {width}x{height} tile in a grid of {}x{} tiles",
                    grid.tile_width, grid.tile_height
                )));
            }
            let (even_width, even_height) = even_dims_required(format);
            if (even_width && !width.is_multiple_of(2))
                || (even_height && !height.is_multiple_of(2))
            {
                return Err(self.malformed(&format!(
                    "{width}x{height} tiles split the chroma samples of {format:?}"
                )));
            }
            let expected = self.tiles.len();
            if tile.index as usize != expected {
                return Err(self.malformed(&format!(
                    "tile {expected} of {} is missing",
                    grid.tile_count()
                )));
            }
            let first_grid = self
                .tiles
                .first()
                .and_then(|first| first.meta.get::<GridTile>())
                .map(|first| first.grid);
            if first_grid.is_some_and(|first_grid| first_grid != grid) {
                return Err(self.malformed("a tile of another grid arrived mid-picture"));
            }
            let bytes = frame
                .domain
                .require_system_slice(short_type_name::<Self>())?;
            if bytes.len() < frame_byte_size(format, width, height) {
                return Err(self.malformed("a tile holds fewer bytes than its caps"));
            }
            Ok((format, tile))
        }

        async fn take_tile(
            &mut self,
            frame: Frame,
            out: &mut dyn OutputSink,
        ) -> Result<(), G2gError> {
            let (format, tile) = self.admit(&frame)?;
            self.tiles.push(frame);
            if self.tiles.len() < tile.grid.tile_count() as usize {
                return Ok(());
            }
            let tiles = core::mem::take(&mut self.tiles);
            let picture = assemble(&tiles, format, tile.grid)
                .ok_or_else(|| self.malformed("the output picture is too large"))?;
            let Some(Caps::RawVideo {
                format,
                framerate,
                interlace,
                colorimetry,
                pixel_aspect,
                ..
            }) = self.input.clone()
            else {
                return Err(G2gError::NotConfigured);
            };
            let caps = Caps::RawVideo {
                format,
                width: Dim::Fixed(tile.grid.output_width),
                height: Dim::Fixed(tile.grid.output_height),
                framerate,
                interlace,
                colorimetry,
                pixel_aspect,
            };
            if self.last_caps.as_ref() != Some(&caps) {
                push_control(out, || PipelinePacket::CapsChanged(caps.clone())).await?;
                self.last_caps = Some(caps);
            }
            let first = tiles
                .into_iter()
                .next()
                .expect("a grid has at least one tile");
            let mut meta = first.meta;
            meta.remove::<GridTile>();
            let assembled = Frame {
                domain: MemoryDomain::System(SystemSlice::from_boxed(picture)),
                timing: first.timing,
                sequence: self.emitted,
                meta,
            };
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(assembled)).await?;
            Ok(())
        }
    }

    // `None` when the output frame size overflows
    fn assemble(tiles: &[Frame], format: RawVideoFormat, grid: TileGrid) -> Option<Box<[u8]>> {
        let output_bytes =
            usize::try_from(format.unpadded_frame_bytes(grid.output_width, grid.output_height)?)
                .ok()?;
        let mut picture = vec![0u8; output_bytes];
        let (tile_width, tile_height) = (grid.tile_width as usize, grid.tile_height as usize);
        let (output_width, output_height) =
            (grid.output_width as usize, grid.output_height as usize);
        let columns = usize::from(grid.columns);
        for plane in 0..format.plane_count() {
            let (output_offset, output_row_bytes, output_rows) =
                tight_plane(format, plane, output_width, output_height)?;
            let (tile_offset, tile_row_bytes, tile_rows) =
                tight_plane(format, plane, tile_width, tile_height)?;
            for (index, tile) in tiles.iter().enumerate() {
                let (row, column) = (index / columns, index % columns);
                let left_bytes =
                    format.plane_stride(plane, u32::try_from(column * tile_width).ok()?)? as usize;
                let top_rows =
                    format.plane_rows(plane, u32::try_from(row * tile_height).ok()?)? as usize;
                let copy_bytes = tile_row_bytes.min(output_row_bytes.checked_sub(left_bytes)?);
                let copy_rows = tile_rows.min(output_rows.checked_sub(top_rows)?);
                let source = tile.domain.as_system_slice()?;
                for tile_row in 0..copy_rows {
                    let from = tile_offset + tile_row * tile_row_bytes;
                    let to = output_offset + (top_rows + tile_row) * output_row_bytes + left_bytes;
                    picture[to..to + copy_bytes]
                        .copy_from_slice(source.get(from..from + copy_bytes)?);
                }
            }
        }
        Some(picture.into_boxed_slice())
    }

    fn any_geometry(format: RawVideoFormat) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    fn tile_caps() -> CapsSet {
        CapsSet::from_alternatives(FORMATS.map(any_geometry).to_vec())
    }

    impl AsyncElement for TileGridAssembler {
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
                .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
                .ok_or(G2gError::CapsMismatch)
        }

        // the output size arrives with the first tile, so negotiation sees the tile caps through
        fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
            CapsConstraint::Identity(tile_caps())
        }

        fn configure_pipeline(
            &mut self,
            absolute_caps: &Caps,
        ) -> Result<ConfigureOutcome, G2gError> {
            let Caps::RawVideo {
                format,
                width: Dim::Fixed(_),
                height: Dim::Fixed(_),
                ..
            } = absolute_caps
            else {
                return Err(G2gError::CapsMismatch);
            };
            if !FORMATS.contains(format) {
                return Err(G2gError::CapsMismatch);
            }
            self.input = Some(absolute_caps.clone());
            Ok(ConfigureOutcome::Accepted)
        }

        fn process<'a>(
            &'a mut self,
            packet: PipelinePacket,
            out: &'a mut dyn OutputSink,
        ) -> Self::ProcessFuture<'a> {
            Box::pin(async move {
                if self.input.is_none() {
                    return Err(G2gError::NotConfigured);
                }
                match packet {
                    PipelinePacket::DataFrame(frame) => self.take_tile(frame, out).await?,
                    // the runner's own solved output caps, recorded so the assembled picture's caps go out once
                    PipelinePacket::CapsChanged(caps) => {
                        push_control(out, || PipelinePacket::CapsChanged(caps.clone())).await?;
                        self.last_caps = Some(caps);
                    }
                    PipelinePacket::Flush => {
                        self.tiles.clear();
                        self.last_caps = None;
                        push_control(out, || PipelinePacket::Flush).await?;
                    }
                    PipelinePacket::Segment(segment) => {
                        push_control(out, || PipelinePacket::Segment(segment)).await?;
                    }
                    PipelinePacket::Eos => {
                        if let Some(first) = self.tiles.first() {
                            let count = first
                                .meta
                                .get::<GridTile>()
                                .map_or(0, |tile| tile.grid.tile_count());
                            return Err(self.malformed(&format!(
                                "the stream ended after {} of {count} tiles",
                                self.tiles.len()
                            )));
                        }
                    }
                    other => {
                        out.push(other).await?;
                    }
                }
                Ok(())
            })
        }

        // tiles sit at positions in the stored picture, which a turn upstream would move
        fn handles_orientation(&self) -> bool {
            true
        }

        fn metadata(&self) -> ElementMetadata {
            ElementMetadata::new(
                "Tile grid assembler",
                "Filter/Video",
                "Joins the decoded tiles of an image grid into the output picture",
                crate::AARON_BOXER,
            )
        }
    }

    impl PadTemplates for TileGridAssembler {
        fn pad_templates() -> Vec<PadTemplate> {
            Vec::from([
                PadTemplate::sink(tile_caps()),
                PadTemplate::source(tile_caps()),
            ])
        }
    }
}
