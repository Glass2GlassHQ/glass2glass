// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ops::Range;

use alloc::vec;
use alloc::vec::Vec;

use g2g_core::log::{LogLevel, Target};
use g2g_core::G2gError;

use crate::annexb::{h265_nal_type, read_ff_extended, split_annexb, ANNEX_B_START_CODE};
use crate::capsmismatch::caps_mismatch;
use crate::h265greytile::{grey_tile_slice, SliceOfPicture};
use crate::h265parse::{
    read_h265_slice_segment_header, H265SliceParameterSets, H265SliceSegmentHeader, H265TileGrid,
};
use crate::h265tilesplit::{is_reserved_vcl_type, LAST_VCL_TYPE};

const LOG_CATEGORY: &str = "h265tilejoin";

// ISO/IEC 14496-15 Annex A, NAL units of the file format that no decoder reads
const AGGREGATOR_NUT: u8 = 48;
const EXTRACTOR_NUT: u8 = 49;
const SUFFIX_SEI_NUT: u8 = 40;
const PAYLOAD_DECODED_PICTURE_HASH: usize = 132;

// H.265 Table 7-1: end of sequence, end of bitstream, filler data, suffix SEI, and the reserved and unspecified types that follow the slices
fn follows_slices(nal_unit_type: u8) -> bool {
    matches!(nal_unit_type, 36..=38 | SUFFIX_SEI_NUT | 45..=47 | 56..=63)
}

#[derive(Debug)]
struct PlacedSlice<'a> {
    nal: &'a [u8],
    address: u32,
    tiles: Range<usize>,
    // None for a dependent slice segment
    picture_wide_bits: Option<Range<usize>>,
}

// rebuilds an H.265 picture from its tile base and tile samples, GPAC's tileagg
#[derive(Debug, Default)]
pub(crate) struct H265TileJoiner {
    parameter_sets: H265SliceParameterSets,
}

impl H265TileJoiner {
    pub(crate) fn new(parameter_sets: &[Vec<u8>]) -> Result<Self, G2gError> {
        let mut joiner = Self::default();
        for nal in parameter_sets {
            joiner
                .parameter_sets
                .remember(nal)
                .ok_or_else(|| malformed("the tile base has a malformed parameter set"))?;
        }
        Ok(joiner)
    }

    // Annex-B in and out, None for a picture with no slice left. A tile of the grid without a slice comes out grey.
    pub(crate) fn join<'a>(
        &mut self,
        base: &'a [u8],
        tiles: impl Iterator<Item = &'a [u8]>,
        dropped_tiles: &[usize],
    ) -> Result<Option<Vec<u8>>, G2gError> {
        let base_nals = split_annexb(base);
        for nal in &base_nals {
            self.parameter_sets
                .remember(nal)
                .ok_or_else(|| malformed("the tile base has a malformed parameter set"))?;
        }
        let mut slice_nals = Vec::new();
        let mut before_slices = Vec::new();
        let mut after_slices = Vec::new();
        for nal in base_nals
            .into_iter()
            .chain(tiles.flat_map(|tile| split_annexb(tile)))
        {
            match h265_nal_type(nal) {
                Some(AGGREGATOR_NUT | EXTRACTOR_NUT) => {
                    return Err(malformed("tile samples with extractors are not supported"));
                }
                Some(nal_type) if is_reserved_vcl_type(nal_type) => {
                    return Err(malformed("a tile sample has a reserved slice type"));
                }
                Some(nal_type) if nal_type <= LAST_VCL_TYPE => slice_nals.push(nal),
                Some(nal_type) if follows_slices(nal_type) => after_slices.push(nal),
                Some(_) => before_slices.push(nal),
                None => return Err(malformed("a tile sample has an empty NAL unit")),
            }
        }
        let mut layout: Option<(H265TileGrid, H265SliceSegmentHeader<'_>)> = None;
        let mut slices = Vec::with_capacity(slice_nals.len());
        for nal in slice_nals {
            let header = read_h265_slice_segment_header(nal, &self.parameter_sets)
                .ok_or_else(|| malformed("a tile sample has a malformed slice header"))?;
            let grid = H265TileGrid::new(header.start.sps, header.start.pps)
                .ok_or_else(|| malformed("the tile base has a malformed tile grid"))?;
            let slice = place_slice(nal, &header, &grid)
                .ok_or_else(|| malformed("a slice reaches past the last tile"))?;
            slices.push(slice);
            match &layout {
                None => layout = Some((grid, header)),
                Some((first_grid, _)) if *first_grid != grid => {
                    return Err(malformed("slices of one picture have different tile grids"));
                }
                Some(_) => {}
            }
        }
        let Some((grid, header)) = layout else {
            return Ok(None);
        };
        let (sps, pps) = (header.start.sps, header.start.pps);
        slices.retain(|slice| {
            !slice
                .tiles
                .clone()
                .all(|tile| dropped_tiles.contains(&tile))
        });
        // a tile's blocks have raster addresses in scan order, so tile then address is decoding order
        slices.sort_by_key(|slice| (slice.tiles.start, slice.address));
        let missing_tiles = missing_tiles(&slices, &grid)?;
        let mut grey_slices = Vec::new();
        if !missing_tiles.is_empty() {
            let Some((nal, picture_wide_bits)) = slices
                .iter()
                .find_map(|slice| Some((slice.nal, slice.picture_wide_bits.as_ref()?)))
            else {
                return Ok(None);
            };
            let starts_dependent = |slice: &&PlacedSlice<'_>| {
                slice.picture_wide_bits.is_none()
                    && slice.address == grid.first_ctb(slice.tiles.start)
            };
            if slices.iter().any(|slice| starts_dependent(&slice)) {
                return Err(malformed(
                    "a tile kept depends on the slice of a missing tile",
                ));
            }
            let neighbour = SliceOfPicture {
                nal,
                sps,
                pps,
                picture_wide_bits,
            };
            for &tile in &missing_tiles {
                let grey = grey_tile_slice(neighbour, &grid, tile).ok_or_else(|| {
                    malformed("a missing tile of a stream with wavefronts, separate colour planes or an oversized picture is not supported")
                })?;
                grey_slices.push((tile, grey));
            }
            // the hash covers the source's samples in the tiles that come out grey
            after_slices.retain(|nal| !is_picture_hash(nal));
        }
        let mut coded: Vec<(usize, &[u8])> = slices
            .iter()
            .map(|slice| (slice.tiles.start, slice.nal))
            .chain(
                grey_slices
                    .iter()
                    .map(|(tile, nal)| (*tile, nal.as_slice())),
            )
            .collect();
        coded.sort_by_key(|(tile, _)| *tile);
        let nals = before_slices
            .into_iter()
            .chain(coded.into_iter().map(|(_, nal)| nal))
            .chain(after_slices);
        let mut picture = Vec::new();
        for nal in nals {
            picture.extend_from_slice(&ANNEX_B_START_CODE);
            picture.extend_from_slice(nal);
        }
        Ok(Some(picture))
    }
}

fn place_slice<'a>(
    nal: &'a [u8],
    header: &H265SliceSegmentHeader<'_>,
    grid: &H265TileGrid,
) -> Option<PlacedSlice<'a>> {
    let address = header.start.slice_segment_address;
    let first_tile = grid.tile_of(address);
    // with wavefronts the entry points count block rows, and a slice of a tile track stays in its tile
    let further_tiles = if header.start.pps.head.entropy_coding_sync_enabled_flag == 1 {
        0
    } else {
        usize::try_from(header.num_entry_point_offsets).ok()?
    };
    let end = first_tile.checked_add(further_tiles)?.checked_add(1)?;
    (end <= grid.tile_count()).then(|| PlacedSlice {
        nal,
        address,
        tiles: first_tile..end,
        picture_wide_bits: header.picture_wide_bits.clone(),
    })
}

fn missing_tiles(slices: &[PlacedSlice<'_>], grid: &H265TileGrid) -> Result<Vec<usize>, G2gError> {
    let mut covered = vec![false; grid.tile_count()];
    let mut previous_address = None;
    for slice in slices {
        if previous_address.replace(slice.address) == Some(slice.address) {
            return Err(malformed("two slices of a picture have one address"));
        }
        let starts_tile = slice.address == grid.first_ctb(slice.tiles.start);
        let tiles = &mut covered[slice.tiles.clone()];
        if starts_tile == tiles[0] {
            return Err(malformed(
                "the slices of a tile do not start at its first block",
            ));
        }
        tiles.fill(true);
    }
    Ok(covered
        .iter()
        .enumerate()
        .filter_map(|(tile, covered)| (!covered).then_some(tile))
        .collect())
}

fn is_picture_hash(nal: &[u8]) -> bool {
    h265_nal_type(nal) == Some(SUFFIX_SEI_NUT)
        && read_ff_extended(nal, 2)
            .is_some_and(|(payload_type, _)| payload_type == PAYLOAD_DECODED_PICTURE_HASH)
}

fn malformed(reason: &str) -> G2gError {
    caps_mismatch(&Target::category(LOG_CATEGORY), LogLevel::Error, reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    // tools/h265-tiles-fixture.sh: VPS, SPS, PPS, prefix SEI, four IDR slices and a suffix SEI
    const FIRST_ACCESS_UNIT_NALS: usize = 9;
    const SLICES: Range<usize> = 4..8;

    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        nals.iter()
            .flat_map(|nal| [&ANNEX_B_START_CODE[..], nal].concat())
            .collect()
    }

    fn join(tiles: &[Vec<u8>]) -> Result<Option<Vec<u8>>, G2gError> {
        let stream = include_bytes!("../tests/fixtures/h265_320x192_tiles_2x2.hevc");
        let nals = split_annexb(stream);
        let base = annexb(
            &[
                &nals[..SLICES.start],
                &nals[SLICES.end..FIRST_ACCESS_UNIT_NALS],
            ]
            .concat(),
        );
        H265TileJoiner::default().join(&base, tiles.iter().map(Vec::as_slice), &[])
    }

    fn tiles() -> Vec<Vec<u8>> {
        let stream = include_bytes!("../tests/fixtures/h265_320x192_tiles_2x2.hevc");
        split_annexb(stream)[SLICES]
            .iter()
            .map(|slice| annexb(&[slice]))
            .collect()
    }

    #[test]
    fn tiles_join_in_raster_order_whatever_order_they_come_in() {
        let mut shuffled = tiles();
        shuffled.reverse();
        assert_eq!(join(&shuffled).unwrap(), join(&tiles()).unwrap());
    }

    #[test]
    fn a_picture_without_slices_is_left_out() {
        assert_eq!(join(&[]).unwrap(), None);
    }

    #[test]
    fn malformed_tile_samples_fail_the_join() {
        const EXTRACTOR: [u8; 4] = [EXTRACTOR_NUT << 1, 1, 0, 0];
        let with_last = |nal: &[u8]| {
            let mut samples = tiles();
            samples[3] = annexb(&[nal]);
            join(&samples)
        };
        assert!(with_last(&EXTRACTOR).is_err(), "extractor");
        let last_slice = tiles()[3][ANNEX_B_START_CODE.len()..].to_vec();
        assert!(with_last(&last_slice[..3]).is_err(), "cut slice header");
        let mut twice = tiles();
        twice.push(annexb(&[&last_slice]));
        assert!(join(&twice).is_err(), "one tile twice");
    }
}
