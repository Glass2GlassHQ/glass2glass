// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::fanout::{MultiOutputElement, MultiOutputSink};
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogLevel, Target};
use g2g_core::memory::SystemSlice;
use g2g_core::{
    BitstreamAlignment, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata,
    G2gError, MemoryDomain, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Rate,
    VideoCodec,
};

use crate::annexb::{
    h265_nal_type, nal_units_contain_keyframe, split_annexb, BitReader, ANNEX_B_START_CODE,
};
use crate::capsmismatch::caps_mismatch;
use crate::h265parse::{read_h265_slice_segment_start, H265SliceParameterSets, H265TileGrid};
use crate::outputselector::push_to_every_port;
use crate::typefind::container_video_caps;

const BASE_PORT: usize = 0;
// H.265 Table 7-1: types 0 to 31 are VCL, and only 0 to 9 and 16 to 21 carry a slice
const RESERVED_VCL_TYPES: [core::ops::RangeInclusive<u8>; 2] = [10..=15, 22..=31];
pub(crate) const LAST_VCL_TYPE: u8 = 31;

pub(crate) fn is_reserved_vcl_type(nal_unit_type: u8) -> bool {
    RESERVED_VCL_TYPES
        .iter()
        .any(|reserved| reserved.contains(&nal_unit_type))
}

// raster indexes of the tiles left out, GPAC's tiledrop
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DroppedTiles(pub Vec<usize>);

impl DroppedTiles {
    pub(crate) const PROPERTY: PropertySpec = PropertySpec::new(
        "tile-drop",
        PropKind::Str,
        "comma-separated indexes of the tiles to drop, from 0 in raster order, applied at the next keyframe",
    )
    .with_default("");

    pub(crate) fn from_property(value: &PropValue) -> Result<Self, PropError> {
        let list = value.as_str().ok_or(PropError::Type)?;
        if list.trim().is_empty() {
            return Ok(Self::default());
        }
        list.split(',')
            .map(|index| index.trim().parse().map_err(|_| PropError::Value))
            .collect::<Result<_, _>>()
            .map(Self)
    }

    pub(crate) fn to_property(&self) -> PropValue {
        let indexes: Vec<String> = self.0.iter().map(ToString::to_string).collect();
        PropValue::Str(indexes.join(","))
    }
}

fn input_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H265,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        // h265parse's identity constraint carries AccessUnit to its own input, which turns its re-framing off
        alignment: BitstreamAlignment::Unspecified,
    }
}

// one access unit cut into the tile base's NAL units and each tile's slice segments
#[derive(Debug)]
struct SplitAccessUnit {
    base: Vec<u8>,
    tiles: Vec<Vec<u8>>,
    grid: H265TileGrid,
}

// slices go to the tile holding their first coding tree block, everything else to the base
fn split_access_unit(
    access_unit: &[u8],
    parameter_sets: &mut H265SliceParameterSets,
) -> Option<SplitAccessUnit> {
    let mut base = Vec::new();
    let mut tiles: Vec<Vec<u8>> = Vec::new();
    let mut grid: Option<H265TileGrid> = None;
    let mut tile_starts = Vec::new();
    for nal in split_annexb(access_unit) {
        let nal_unit_type = h265_nal_type(nal)?;
        parameter_sets.remember(nal)?;
        if nal_unit_type > LAST_VCL_TYPE {
            base.extend_from_slice(&ANNEX_B_START_CODE);
            base.extend_from_slice(nal);
            continue;
        }
        if is_reserved_vcl_type(nal_unit_type) {
            return None;
        }
        let mut reader = BitReader::skipping_emulation_prevention(nal.get(2..)?);
        let start = read_h265_slice_segment_start(&mut reader, nal_unit_type, parameter_sets)?;
        let slice_grid = H265TileGrid::new(start.sps, start.pps)?;
        // every slice of a picture names a PPS with the same tile layout
        let grid = grid.get_or_insert_with(|| slice_grid.clone());
        if *grid != slice_grid {
            return None;
        }
        tiles.resize(grid.tile_count(), Vec::new());
        let tile = grid.tile_of(start.slice_segment_address);
        if start.slice_segment_address == grid.first_ctb(tile) {
            tile_starts.push(tile);
        }
        tiles[tile].extend_from_slice(&ANNEX_B_START_CODE);
        tiles[tile].extend_from_slice(nal);
    }
    let grid = grid?;
    // slices follow tile scan order, so one crossing a tile edge leaves the next tile no slice at its first block
    tile_starts.sort_unstable();
    tile_starts.dedup();
    if tile_starts.len() != grid.tile_count() {
        return None;
    }
    Some(SplitAccessUnit { base, tiles, grid })
}

#[derive(Debug)]
pub struct H265TileSplit {
    outputs: usize,
    parameter_sets: H265SliceParameterSets,
    input_caps: Option<Caps>,
    // the caps each port last announced, cleared by a flush
    announced: Vec<Option<Caps>>,
    requested_drop: DroppedTiles,
    // the drop list in force since the last keyframe
    dropped_tiles: DroppedTiles,
    emitted: u64,
}

impl H265TileSplit {
    pub fn new(outputs: usize) -> Self {
        assert!(
            outputs >= 2,
            "H265TileSplit takes the tile base port and one port per tile"
        );
        Self {
            outputs,
            parameter_sets: H265SliceParameterSets::default(),
            input_caps: None,
            announced: vec![None; outputs],
            requested_drop: DroppedTiles::default(),
            dropped_tiles: DroppedTiles::default(),
            emitted: 0,
        }
    }

    // each remaining tile takes the next port, in raster order
    pub fn with_tile_drop(mut self, tiles: &[usize]) -> Self {
        self.requested_drop = DroppedTiles(tiles.to_vec());
        self
    }

    fn base_caps(&self) -> Result<Caps, G2gError> {
        self.input_caps.clone().ok_or(G2gError::NotConfigured)
    }

    fn tile_caps(&self, tile: usize, grid: &H265TileGrid) -> Result<Caps, G2gError> {
        let Caps::CompressedVideo {
            framerate,
            colorimetry,
            pixel_aspect,
            ..
        } = self.base_caps()?
        else {
            return Err(G2gError::CapsMismatch);
        };
        let region = grid.region(tile);
        Ok(Caps::CompressedVideo {
            codec: VideoCodec::H265Tile,
            width: Dim::Fixed(region.width),
            height: Dim::Fixed(region.height),
            framerate,
            colorimetry,
            pixel_aspect,
            alignment: BitstreamAlignment::AccessUnit,
        })
    }

    fn malformed(&self, reason: &str) -> G2gError {
        let category = short_type_name::<Self>();
        caps_mismatch(&Target::category(category), LogLevel::Error, reason)
    }

    async fn split(&mut self, frame: Frame, out: &mut dyn MultiOutputSink) -> Result<(), G2gError> {
        let access_unit = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?;
        let split = split_access_unit(access_unit, &mut self.parameter_sets).ok_or_else(|| {
            self.malformed("access unit has no slice, a malformed one, or a slice crossing tiles")
        })?;
        let mut timing = frame.timing;
        timing.keyframe =
            nal_units_contain_keyframe(VideoCodec::H265, split_annexb(access_unit).into_iter());
        // a tile added back between keyframes refers to pictures its stream does not hold
        if timing.keyframe {
            self.dropped_tiles = self.requested_drop.clone();
        }
        let mut payloads = vec![(self.base_caps()?, split.base)];
        for (tile, payload) in split.tiles.into_iter().enumerate() {
            if !self.dropped_tiles.0.contains(&tile) {
                payloads.push((self.tile_caps(tile, &split.grid)?, payload));
            }
        }
        if payloads.len() != self.outputs {
            return Err(G2gError::PortCountMismatch {
                ports: self.outputs - 1,
                streams: payloads.len() - 1,
            });
        }
        for (port, (caps, payload)) in payloads.into_iter().enumerate() {
            if self.announced[port].as_ref() != Some(&caps) {
                self.announced[port] = Some(caps.clone());
                out.push_to(port, PipelinePacket::CapsChanged(caps)).await?;
            }
            let frame = Frame::new(
                MemoryDomain::System(SystemSlice::from_boxed(payload.into_boxed_slice())),
                timing,
                self.emitted,
            );
            self.emitted += 1;
            out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl MultiOutputElement for H265TileSplit {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&input_caps())
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(input_caps()))
    }

    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        let codec = if port == BASE_PORT {
            VideoCodec::H265
        } else {
            VideoCodec::H265Tile
        };
        (port < self.outputs).then(|| container_video_caps(codec))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.input_caps = Some(absolute_caps.intersect(&input_caps())?);
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        &[DroppedTiles::PROPERTY]
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "tile-drop" => self.requested_drop = DroppedTiles::from_property(&value)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (name == "tile-drop").then(|| self.requested_drop.to_property())
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "H.265 tile splitter",
            "Codec/Demuxer/Video",
            "Splits a tiled H.265 stream into its tile base and one stream per tile",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.split(frame, out).await?,
                PipelinePacket::CapsChanged(caps) => {
                    self.configure_pipeline(&caps)?;
                }
                PipelinePacket::Flush => {
                    self.announced.iter_mut().for_each(|caps| *caps = None);
                    for port in 0..self.outputs {
                        out.push_to(port, PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Segment(segment) => {
                    for port in 0..self.outputs {
                        out.push_to(port, PipelinePacket::Segment(segment)).await?;
                    }
                }
                // the runner sends the end of stream to every port after this returns
                other => push_to_every_port(other, out).await?,
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // tools/h265-tiles-fixture.sh: VPS, SPS, PPS, prefix SEI, four IDR slices and a suffix SEI
    const FIRST_ACCESS_UNIT_NALS: usize = 9;

    fn first_access_unit(nals: usize) -> Vec<u8> {
        let stream = include_bytes!("../tests/fixtures/h265_320x192_tiles_2x2.hevc");
        let mut access_unit = Vec::new();
        for nal in &split_annexb(stream)[..nals] {
            access_unit.extend_from_slice(&ANNEX_B_START_CODE);
            access_unit.extend_from_slice(nal);
        }
        access_unit
    }

    fn nal_types(annexb: &[u8]) -> Vec<u8> {
        split_annexb(annexb)
            .iter()
            .map(|nal| h265_nal_type(nal).unwrap())
            .collect()
    }

    #[test]
    fn each_slice_goes_to_its_tile_and_the_rest_to_the_base() {
        let access_unit = first_access_unit(FIRST_ACCESS_UNIT_NALS);
        let split =
            split_access_unit(&access_unit, &mut H265SliceParameterSets::default()).unwrap();
        assert_eq!(nal_types(&split.base), [32, 33, 34, 39, 40]);
        let slices = &split_annexb(&access_unit)[4..8];
        for (tile, slice) in split.tiles.iter().zip(slices) {
            assert_eq!(split_annexb(tile), [*slice]);
        }
    }

    #[test]
    fn a_missing_tile_fails_the_split() {
        let access_unit = first_access_unit(FIRST_ACCESS_UNIT_NALS - 2);
        assert!(split_access_unit(&access_unit, &mut H265SliceParameterSets::default()).is_none());
    }

    #[test]
    fn tile_ports_announce_the_tile_size() {
        let mut element = H265TileSplit::new(5);
        element.configure_pipeline(&input_caps()).unwrap();
        let access_unit = first_access_unit(FIRST_ACCESS_UNIT_NALS);
        let split =
            split_access_unit(&access_unit, &mut H265SliceParameterSets::default()).unwrap();
        let sizes: Vec<(Dim, Dim)> = (0..4)
            .map(|tile| match element.tile_caps(tile, &split.grid).unwrap() {
                Caps::CompressedVideo {
                    codec: VideoCodec::H265Tile,
                    width,
                    height,
                    ..
                } => (width, height),
                caps => panic!("tile port caps {caps:?}"),
            })
            .collect();
        let fixed = |width, height| (Dim::Fixed(width), Dim::Fixed(height));
        assert_eq!(
            sizes,
            [
                fixed(192, 128),
                fixed(128, 128),
                fixed(192, 64),
                fixed(128, 64)
            ]
        );
    }
}
