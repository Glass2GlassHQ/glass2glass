// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{LogLevel, Target};
use g2g_core::meta::Orientation;
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet,
    Colorimetry, ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError, OutputSink,
    PadTemplate, PadTemplates, PipelinePacket, PixelAspect, Rate, VideoCodec,
};

use crate::annexb::{
    au_is_keyframe, avcc_sample, h265_nal_type, hvcc_sps_fields, length_prefixed_to_annexb,
    parse_hvcc, prepend_param_sets, split_annexb,
};
use crate::bereader::{be_u16, be_u24, be_u32, take_be_u16, take_be_u32};
use crate::capsmismatch::caps_mismatch;
use crate::fmp4::{
    clap_rectangle, colr_colorimetry, pasp_pixel_aspect, Sample, TrackHeader, TrackKind,
};
use crate::fmp4mux::{av1c_record, h26x_sample_config, nclx_colr, pasp, video_sample};
use crate::mp4box::{boxes, brand_box, find_box, full_box, mp4_box, BOX_HEADER_LEN};
use crate::mux::keyframe_codec_config;
use crate::tilegridassembler::{GridTile, TileGrid};

const FULL_BOX_HEADER_LEN: usize = 4;
// hdlr payload: version and flags, pre_defined, then handler_type
const HDLR_HANDLER_TYPE_AT: usize = 8;

#[derive(Debug)]
pub(crate) struct PrimaryImage<'a> {
    // a grid's caps describe one tile, and its clean aperture the output picture
    pub(crate) track: TrackHeader,
    // HEVC items store length-prefixed NAL units, AV1 items plain OBUs
    nal_length_size: Option<usize>,
    item: PrimaryItem,
    idat: Option<&'a [u8]>,
}

#[derive(Debug)]
enum PrimaryItem {
    Coded(ItemLocation),
    Grid(GridItem),
}

#[derive(Debug)]
struct GridItem {
    // the ImageGrid structure of ISO/IEC 23008-12 6.6.2.3.2
    layout: ItemLocation,
    tile_width: u32,
    tile_height: u32,
    output_width: u32,
    output_height: u32,
    // in raster order
    tiles: Vec<ItemLocation>,
}

// iPhone photos use 512x512 tiles, so this covers a 32768x32768 picture
const MAX_GRID_TILES: usize = 4096;

#[derive(Debug)]
struct ItemLocation {
    stored_in_idat: bool,
    base_offset: u64,
    extents: Vec<Extent>,
}

#[derive(Debug)]
struct Extent {
    offset: u64,
    // zero runs to the end of the data the offset points into
    length: u64,
}

// `top_level` is the file's run of top-level boxes, or a prefix holding its `meta`
pub(crate) fn primary_image(top_level: &[u8]) -> Result<PrimaryImage<'_>, G2gError> {
    let meta = find_box(top_level, b"meta")
        .and_then(|meta| meta.get(FULL_BOX_HEADER_LEN..))
        .ok_or(G2gError::CapsMismatch)?;
    let handler = find_box(meta, b"hdlr")
        .and_then(|hdlr| hdlr.get(HDLR_HANDLER_TYPE_AT..HDLR_HANDLER_TYPE_AT + 4));
    if handler != Some(b"pict") {
        return Err(G2gError::CapsMismatch);
    }
    let item_id = find_box(meta, b"pitm")
        .and_then(primary_item_id)
        .ok_or(G2gError::CapsMismatch)?;
    let primary = MetaItem::read(meta, item_id)?;
    let image = ImageProperties::read(&primary.properties)?;
    let (output_width, output_height) = image.size.ok_or(G2gError::CapsMismatch)?;
    let (coded, item) = match &primary.item_type {
        b"grid" => {
            let tile_ids = find_box(meta, b"iref")
                .and_then(|iref| derived_image_inputs(iref, item_id))
                .filter(|tile_ids| (1..=MAX_GRID_TILES).contains(&tile_ids.len()))
                .ok_or(G2gError::CapsMismatch)?;
            let mut tiles = Vec::new();
            let mut first_tile = None;
            for tile_id in tile_ids {
                let tile = MetaItem::read(meta, tile_id)?;
                let coded = CodedItem::read(&tile)?;
                match &first_tile {
                    None => first_tile = Some(coded),
                    Some(first) if *first == coded => {}
                    Some(_) => {
                        g2g_warn!(
                            Target::category("qtdemux"),
                            "the tiles of grid item {item_id} differ in type, size or decoder configuration"
                        );
                        return Err(G2gError::CapsMismatch);
                    }
                }
                tiles.push(tile.location);
            }
            let coded = first_tile.expect("a grid has at least one tile");
            let (tile_width, tile_height) = coded.size;
            let item = PrimaryItem::Grid(GridItem {
                layout: primary.location,
                tile_width,
                tile_height,
                output_width,
                output_height,
                tiles,
            });
            (coded, item)
        }
        _ => (
            CodedItem::read(&primary)?,
            PrimaryItem::Coded(primary.location),
        ),
    };
    let colorimetry = if image.colorimetry == Colorimetry::UNKNOWN {
        coded.colorimetry
    } else {
        image.colorimetry
    };
    let (codec, (width, height)) = (coded.codec, coded.size);
    let (param_sets, nal_length_size) = match coded.config {
        CodecConfig::Hevc {
            parameter_sets,
            nal_length_size,
        } => (parameter_sets, Some(nal_length_size)),
        CodecConfig::Av1(config_obus) => (config_obus, None),
    };
    let clean_aperture = match image.clap {
        Some(clap) => clap_rectangle(clap, output_width, output_height)?,
        None => None,
    };
    let kind = TrackKind::Video {
        codec,
        width,
        height,
        pixel_aspect: image.pixel_aspect,
        colorimetry,
        param_sets,
        stored_as_annexb: false,
    };
    Ok(PrimaryImage {
        track: TrackHeader::image_item(item_id, kind, image.orientation, clean_aperture),
        nal_length_size,
        item,
        idat: find_box(meta, b"idat"),
    })
}

#[derive(Debug)]
struct MetaItem<'a> {
    item_type: [u8; 4],
    properties: Vec<Property<'a>>,
    location: ItemLocation,
}

impl<'a> MetaItem<'a> {
    fn read(meta: &'a [u8], item_id: u32) -> Result<Self, G2gError> {
        let item_type = find_box(meta, b"iinf")
            .and_then(|iinf| item_type(iinf, item_id))
            .ok_or(G2gError::CapsMismatch)?;
        let properties = find_box(meta, b"iprp")
            .and_then(|iprp| associated_properties(iprp, item_id))
            .ok_or(G2gError::CapsMismatch)?;
        let location = find_box(meta, b"iloc")
            .and_then(|iloc| item_location(iloc, item_id))
            .ok_or(G2gError::CapsMismatch)?;
        Ok(Self {
            item_type,
            properties,
            location,
        })
    }
}

// what a decoder needs from an hvc1 or av01 item
#[derive(Debug, PartialEq)]
struct CodedItem {
    codec: VideoCodec,
    config: CodecConfig,
    size: (u32, u32),
    colorimetry: Colorimetry,
}

impl CodedItem {
    fn read(item: &MetaItem<'_>) -> Result<Self, G2gError> {
        let image = ImageProperties::read(&item.properties)?;
        let size = image.size.ok_or(G2gError::CapsMismatch)?;
        let (codec, config) = match (&item.item_type, image.config) {
            (b"hvc1", Some(config @ CodecConfig::Hevc { .. })) => (VideoCodec::H265, config),
            (b"av01", Some(config @ CodecConfig::Av1(_))) => (VideoCodec::Av1, config),
            _ => {
                warn_unsupported("item type", &item.item_type);
                return Err(G2gError::CapsMismatch);
            }
        };
        Ok(Self {
            codec,
            config,
            size,
            colorimetry: image.colorimetry,
        })
    }
}

// the items a derived image item names in its `dimg` reference, in order
fn derived_image_inputs(iref: &[u8], item_id: u32) -> Option<Vec<u32>> {
    // version 0 uses 16-bit item IDs, version 1 32-bit ones
    let wide_ids = match full_box_version(iref)? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let take_id = |data: &[u8], at: &mut usize| match wide_ids {
        true => take_be_u32(data, at),
        false => take_be_u16(data, at).map(u32::from),
    };
    boxes(iref.get(FULL_BOX_HEADER_LEN..)?)
        .filter(|(kind, _)| *kind == b"dimg")
        .find_map(|(_, reference)| {
            let mut at = 0;
            if take_id(reference, &mut at)? != item_id {
                return None;
            }
            let count = take_be_u16(reference, &mut at)?;
            (0..count).map(|_| take_id(reference, &mut at)).collect()
        })
}

fn image_grid(payload: &[u8], tile_width: u32, tile_height: u32) -> Option<TileGrid> {
    const WIDE_FIELDS_FLAG: u8 = 1;
    let [0, flags, rows_minus_one, columns_minus_one, ..] = *payload else {
        return None;
    };
    let mut at = 4;
    let (output_width, output_height) = match flags & WIDE_FIELDS_FLAG {
        0 => (
            u32::from(take_be_u16(payload, &mut at)?),
            u32::from(take_be_u16(payload, &mut at)?),
        ),
        _ => (
            take_be_u32(payload, &mut at)?,
            take_be_u32(payload, &mut at)?,
        ),
    };
    Some(TileGrid {
        rows: u16::from(rows_minus_one) + 1,
        columns: u16::from(columns_minus_one) + 1,
        tile_width,
        tile_height,
        output_width,
        output_height,
    })
}

impl PrimaryImage<'_> {
    pub(crate) fn is_grid(&self) -> bool {
        matches!(self.item, PrimaryItem::Grid(_))
    }

    // `file` starts at the file's first byte, which construction method 0 offsets count from
    pub(crate) fn samples(&self, file: &[u8]) -> Result<Vec<(TrackHeader, Sample)>, G2gError> {
        match &self.item {
            PrimaryItem::Coded(location) => {
                let sample = self.coded_sample(&self.item_data(location, file)?)?;
                Ok(Vec::from([(self.track.clone(), sample)]))
            }
            PrimaryItem::Grid(grid) => self.tile_samples(grid, file),
        }
    }

    // each tile's track carries its place in the grid
    fn tile_samples(
        &self,
        item: &GridItem,
        file: &[u8],
    ) -> Result<Vec<(TrackHeader, Sample)>, G2gError> {
        let tiles = &item.tiles;
        let output_size = (item.output_width, item.output_height);
        let grid = image_grid(
            &self.item_data(&item.layout, file)?,
            item.tile_width,
            item.tile_height,
        )
        .filter(|grid| {
            (grid.output_width, grid.output_height) == output_size
                && grid.tile_count() as usize == tiles.len()
                && grid.covers_output()
        })
        .ok_or_else(|| {
            g2g_warn!(
                Target::category("qtdemux"),
                "the grid's layout does not fit its {} tiles of {}x{} and its {}x{} size",
                tiles.len(),
                item.tile_width,
                item.tile_height,
                item.output_width,
                item.output_height
            );
            G2gError::CapsMismatch
        })?;
        let mut stored_bytes = 0usize;
        let mut samples = Vec::with_capacity(tiles.len());
        for (index, location) in (0u32..).zip(tiles) {
            let stored = self.item_data(location, file)?;
            // tiles that share their bytes would otherwise multiply a small file
            stored_bytes = stored_bytes.saturating_add(stored.len());
            if stored_bytes > file.len() {
                return Err(G2gError::CapsMismatch);
            }
            let mut track = self.track.clone();
            track.grid_tile = Some(GridTile { index, grid });
            samples.push((track, self.coded_sample(&stored)?));
        }
        Ok(samples)
    }

    fn item_data(&self, location: &ItemLocation, file: &[u8]) -> Result<Vec<u8>, G2gError> {
        let source = match (location.stored_in_idat, self.idat) {
            (false, _) => file,
            (true, Some(idat)) => idat,
            (true, None) => return Err(G2gError::CapsMismatch),
        };
        let mut stored = Vec::new();
        for extent in &location.extents {
            let start = location
                .base_offset
                .checked_add(extent.offset)
                .and_then(|start| usize::try_from(start).ok())
                .ok_or(G2gError::CapsMismatch)?;
            let rest = source.get(start..).ok_or(G2gError::CapsMismatch)?;
            let bytes = match extent.length {
                0 => rest,
                length => usize::try_from(length)
                    .ok()
                    .and_then(|length| rest.get(..length))
                    .ok_or(G2gError::CapsMismatch)?,
            };
            // repeated extents over one span would otherwise multiply a small file
            if stored.len().saturating_add(bytes.len()) > source.len() {
                return Err(G2gError::CapsMismatch);
            }
            stored.extend_from_slice(bytes);
        }
        Ok(stored)
    }

    fn coded_sample(&self, stored: &[u8]) -> Result<Sample, G2gError> {
        let annexb = match self.nal_length_size {
            Some(length_size) => {
                length_prefixed_to_annexb(stored, length_size).ok_or(G2gError::CapsMismatch)?
            }
            None => stored.to_vec(),
        };
        Ok(Sample {
            annexb,
            pts_ns: 0,
            dts_ns: 0,
            duration_ns: 0,
            keyframe: true,
            start_discard_ns: 0,
            end_discard_ns: 0,
        })
    }
}

fn warn_unsupported(what: &str, fourcc: &[u8; 4]) {
    g2g_warn!(
        Target::category("qtdemux"),
        "the primary image item has an unsupported {what} {}",
        fourcc.escape_ascii()
    );
}

fn full_box_version(payload: &[u8]) -> Option<u8> {
    payload.first().copied()
}

fn primary_item_id(pitm: &[u8]) -> Option<u32> {
    match full_box_version(pitm)? {
        0 => be_u16(pitm, FULL_BOX_HEADER_LEN).map(u32::from),
        _ => be_u32(pitm, FULL_BOX_HEADER_LEN),
    }
}

fn item_type(iinf: &[u8], item_id: u32) -> Option<[u8; 4]> {
    let entries_at = match full_box_version(iinf)? {
        0 => FULL_BOX_HEADER_LEN + 2,
        _ => FULL_BOX_HEADER_LEN + 4,
    };
    let (item_type, protection_index) = boxes(iinf.get(entries_at..)?)
        .filter(|(kind, _)| *kind == b"infe")
        .find_map(|(_, infe)| {
            let mut at = FULL_BOX_HEADER_LEN;
            let id = match full_box_version(infe)? {
                2 => u32::from(take_be_u16(infe, &mut at)?),
                3 => take_be_u32(infe, &mut at)?,
                // versions 0 and 1 describe files, never images
                _ => return None,
            };
            if id != item_id {
                return None;
            }
            let protection_index = take_be_u16(infe, &mut at)?;
            let item_type: [u8; 4] = infe.get(at..at + 4)?.try_into().ok()?;
            Some((item_type, protection_index))
        })?;
    if protection_index != 0 {
        warn_unsupported("protection scheme on item type", &item_type);
        return None;
    }
    Some(item_type)
}

#[derive(Debug)]
struct Property<'a> {
    kind: &'a [u8; 4],
    payload: &'a [u8],
    essential: bool,
}

fn associated_properties(iprp: &[u8], item_id: u32) -> Option<Vec<Property<'_>>> {
    let container: Vec<(&[u8; 4], &[u8])> = boxes(find_box(iprp, b"ipco")?).collect();
    let mut associated = Vec::new();
    for (_, ipma) in boxes(iprp).filter(|(kind, _)| *kind == b"ipma") {
        const LARGE_INDEX_FLAG: u32 = 1;
        let version = full_box_version(ipma)?;
        let large_index = be_u24(ipma, 1)? & LARGE_INDEX_FLAG != 0;
        let mut at = FULL_BOX_HEADER_LEN;
        let entry_count = take_be_u32(ipma, &mut at)?;
        for _ in 0..entry_count {
            let id = match version {
                0 => u32::from(take_be_u16(ipma, &mut at)?),
                _ => take_be_u32(ipma, &mut at)?,
            };
            let association_count = *ipma.get(at)?;
            at += 1;
            for _ in 0..association_count {
                let (essential, index) = if large_index {
                    let field = take_be_u16(ipma, &mut at)?;
                    (field & 0x8000 != 0, usize::from(field & 0x7FFF))
                } else {
                    let field = *ipma.get(at)?;
                    at += 1;
                    (field & 0x80 != 0, usize::from(field & 0x7F))
                };
                // index 0 names no property
                if id != item_id || index == 0 {
                    continue;
                }
                let (kind, payload) = *container.get(index - 1)?;
                associated.push(Property {
                    kind,
                    payload,
                    essential,
                });
            }
        }
    }
    Some(associated)
}

#[derive(Debug, PartialEq)]
enum CodecConfig {
    Hevc {
        parameter_sets: Vec<Vec<u8>>,
        nal_length_size: usize,
    },
    Av1(Vec<Vec<u8>>),
}

#[derive(Debug)]
struct ImageProperties<'a> {
    config: Option<CodecConfig>,
    size: Option<(u32, u32)>,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
    orientation: Orientation,
    clap: Option<&'a [u8]>,
}

impl<'a> ImageProperties<'a> {
    fn read(properties: &[Property<'a>]) -> Result<Self, G2gError> {
        let mut image = Self {
            config: None,
            size: None,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            orientation: Orientation::Identity,
            clap: None,
        };
        for property in properties {
            let payload = property.payload;
            match property.kind {
                b"hvcC" => {
                    let record = parse_hvcc(payload)?;
                    image.config = Some(CodecConfig::Hevc {
                        parameter_sets: record.parameter_sets,
                        nal_length_size: record.nal_length_size,
                    });
                }
                b"av1C" => {
                    // marker and version, profile and level, tier and depth flags, delay byte, then configOBUs
                    let config_obus = payload.get(4..).ok_or(G2gError::CapsMismatch)?;
                    let config_obus = match config_obus {
                        [] => Vec::new(),
                        obus => Vec::from([obus.to_vec()]),
                    };
                    image.config = Some(CodecConfig::Av1(config_obus));
                }
                b"ispe" => {
                    let width = be_u32(payload, FULL_BOX_HEADER_LEN);
                    let height = be_u32(payload, FULL_BOX_HEADER_LEN + 4);
                    let size = width.zip(height).filter(|&(width, height)| {
                        (1..=u32::from(u16::MAX)).contains(&width)
                            && (1..=u32::from(u16::MAX)).contains(&height)
                    });
                    image.size = Some(size.ok_or(G2gError::CapsMismatch)?);
                }
                b"colr" => {
                    if let Some(colorimetry) = colr_colorimetry(payload) {
                        image.colorimetry = colorimetry;
                    }
                }
                b"pasp" => image.pixel_aspect = pasp_pixel_aspect(payload),
                // the transforms apply in association order
                b"irot" => {
                    const ANTICLOCKWISE_QUARTER_TURNS: [Orientation; 4] = [
                        Orientation::Identity,
                        Orientation::Rotate90Ccw,
                        Orientation::Rotate180,
                        Orientation::Rotate90Cw,
                    ];
                    let turns = payload.first().ok_or(G2gError::CapsMismatch)? & 0x03;
                    image.orientation = image
                        .orientation
                        .compose(ANTICLOCKWISE_QUARTER_TURNS[usize::from(turns)]);
                }
                b"imir" => {
                    const HORIZONTAL_AXIS: u8 = 1;
                    let axis = payload.first().ok_or(G2gError::CapsMismatch)? & 0x01;
                    let mirror = match axis {
                        HORIZONTAL_AXIS => Orientation::VerticalMirror,
                        _ => Orientation::HorizontalMirror,
                    };
                    image.orientation = image.orientation.compose(mirror);
                }
                b"clap" => image.clap = Some(payload),
                // pixi repeats the bit depths the bitstream carries, and MP4Box marks it essential
                b"pixi" => {}
                kind if property.essential => {
                    warn_unsupported("essential property", kind);
                    return Err(G2gError::CapsMismatch);
                }
                _ => {}
            }
        }
        Ok(image)
    }
}

fn item_location(iloc: &[u8], item_id: u32) -> Option<ItemLocation> {
    let version = full_box_version(iloc)?;
    if version > 2 {
        return None;
    }
    let mut at = FULL_BOX_HEADER_LEN;
    let sizes = take_be_u16(iloc, &mut at)?;
    let field_size = |shift: u16| usize::from((sizes >> shift) & 0x0F);
    let offset_size = field_size(12);
    let length_size = field_size(8);
    let base_offset_size = field_size(4);
    // versions 1 and 2 put index_size where version 0 has reserved bits
    let index_size = if version == 0 { 0 } else { field_size(0) };
    let item_count = match version {
        2 => take_be_u32(iloc, &mut at)?,
        _ => u32::from(take_be_u16(iloc, &mut at)?),
    };
    for _ in 0..item_count {
        let id = match version {
            2 => take_be_u32(iloc, &mut at)?,
            _ => u32::from(take_be_u16(iloc, &mut at)?),
        };
        let construction_method = match version {
            0 => 0,
            _ => take_be_u16(iloc, &mut at)? & 0x0F,
        };
        let data_reference_index = take_be_u16(iloc, &mut at)?;
        let base_offset = take_sized(iloc, &mut at, base_offset_size)?;
        let extent_count = take_be_u16(iloc, &mut at)?;
        // extents of zero-width fields read no bytes, so their count is not bounded by the box size
        if index_size + offset_size + length_size == 0 && extent_count > 1 {
            return None;
        }
        let mut extents = Vec::new();
        for _ in 0..extent_count {
            take_sized(iloc, &mut at, index_size)?;
            let offset = take_sized(iloc, &mut at, offset_size)?;
            let length = take_sized(iloc, &mut at, length_size)?;
            if id == item_id {
                extents.push(Extent { offset, length });
            }
        }
        if id != item_id {
            continue;
        }
        // method 2 builds the item from other items, and a nonzero reference points at another file
        if construction_method > 1 || data_reference_index != 0 || extents.is_empty() {
            return None;
        }
        return Some(ItemLocation {
            stored_in_idat: construction_method == 1,
            base_offset,
            extents,
        });
    }
    None
}

// iloc fields are 0, 4 or 8 bytes wide
fn take_sized(data: &[u8], at: &mut usize, size: usize) -> Option<u64> {
    let value = match size {
        0 => 0,
        4 => u64::from(be_u32(data, *at)?),
        8 => crate::bereader::be_u64(data, *at)?,
        _ => return None,
    };
    *at += size;
    Some(value)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ImageInput {
    pub(crate) codec: VideoCodec,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) colorimetry: Colorimetry,
    pub(crate) pixel_aspect: PixelAspect,
}

// the major brand, then the compatible brands
type Brands = (&'static [u8; 4], &'static [&'static [u8; 4]]);

#[derive(Debug)]
struct CodedImage {
    item_type: &'static [u8; 4],
    still_brands: Brands,
    sequence_brands: Brands,
    config: Vec<u8>,
    // bits per channel, one entry per channel
    bit_depths: Vec<u8>,
    data: Vec<u8>,
}

fn coded_hevc(picture: &[u8]) -> Option<CodedImage> {
    const MAIN_PROFILE: u8 = 1;
    const MAIN_STILL_PICTURE_PROFILE: u8 = 3;
    const MONOCHROME_CHROMA_FORMAT: u8 = 0;
    let param_sets = keyframe_codec_config(VideoCodec::H265, picture)?;
    let sets: Vec<&[u8]> = param_sets.iter().map(Vec::as_slice).collect();
    let sps = hvcc_sps_fields(sets.get(1)?)?;
    let (_, config) = h26x_sample_config(VideoCodec::H265, &sets);
    // heic covers Main and Main Still Picture, heix the range extensions and Main 10
    let brand: &'static [u8; 4] = match sps.profile_tier_level[0] & 0x1F {
        MAIN_PROFILE | MAIN_STILL_PICTURE_PROFILE => b"heic",
        _ => b"heix",
    };
    let luma = sps.bit_depth_luma_minus8 + 8;
    let chroma = sps.bit_depth_chroma_minus8 + 8;
    let bit_depths = match sps.chroma_format_idc {
        MONOCHROME_CHROMA_FORMAT => Vec::from([luma]),
        _ => Vec::from([luma, chroma, chroma]),
    };
    // VPS, SPS, PPS and access unit delimiters stay out of the item, the hvcC carries the sets
    let slices: Vec<&[u8]> = split_annexb(picture)
        .into_iter()
        .filter(|nal| !matches!(h265_nal_type(nal), Some(32..=35)))
        .collect();
    Some(CodedImage {
        item_type: b"hvc1",
        still_brands: match brand {
            b"heic" => (b"heic", &[b"mif1", b"heic"]),
            _ => (b"heix", &[b"mif1", b"heix"]),
        },
        // hevc and hevx are the sequence brands matching heic and heix
        sequence_brands: match brand {
            b"heic" => (b"hevc", &[b"hevc", b"heic", b"msf1", b"iso8", b"mif1"]),
            _ => (b"hevx", &[b"hevx", b"heix", b"msf1", b"iso8", b"mif1"]),
        },
        config,
        bit_depths,
        data: avcc_sample(&slices),
    })
}

fn coded_av1(picture: &[u8]) -> Option<CodedImage> {
    let (sequence_header, obu) = crate::av1parse::seq_header_obu(picture)?;
    let config = mp4_box(b"av1C", &av1c_record(obu)?);
    let depth = match (sequence_header.twelve_bit, sequence_header.high_bitdepth) {
        (true, _) => 12,
        (false, true) => 10,
        (false, false) => 8,
    };
    let channels = if sequence_header.monochrome { 1 } else { 3 };
    Some(CodedImage {
        item_type: b"av01",
        still_brands: (b"avif", &[b"avif", b"mif1", b"miaf"]),
        // ffmpeg's avif muxer writes these for an animated AVIF
        sequence_brands: (
            b"avis",
            &[b"avis", b"avif", b"msf1", b"iso8", b"mif1", b"miaf"],
        ),
        config,
        bit_depths: alloc::vec![depth; channels],
        // the item is the content of a sync sample
        data: video_sample(VideoCodec::Av1, picture).0,
    })
}

const PRIMARY_ITEM_ID: u16 = 1;

fn coded_image(input: &ImageInput, picture: &[u8]) -> Result<CodedImage, G2gError> {
    let keyframe = match input.codec {
        VideoCodec::Av1 => crate::av1parse::av1_keyframe(picture),
        codec => au_is_keyframe(codec, picture),
    };
    let coded = match input.codec {
        VideoCodec::H265 => coded_hevc(picture),
        _ => coded_av1(picture),
    }
    .filter(|_| keyframe);
    let Some(coded) = coded else {
        g2g_error!(
            Target::category("heifmux"),
            "the picture is not a keyframe carrying its {:?} decoder config",
            input.codec
        );
        return Err(G2gError::CapsMismatch);
    };
    Ok(coded)
}

fn heif_file(input: &ImageInput, picture: &[u8]) -> Result<Vec<u8>, G2gError> {
    let coded = coded_image(input, picture)?;
    let brands = coded.still_brands;
    image_item_file(input, coded, brands)
}

pub(crate) fn image_sequence_head(input: &ImageInput, picture: &[u8]) -> Result<Vec<u8>, G2gError> {
    let coded = coded_image(input, picture)?;
    let brands = coded.sequence_brands;
    image_item_file(input, coded, brands)
}

fn image_item_file(
    input: &ImageInput,
    coded: CodedImage,
    brands: Brands,
) -> Result<Vec<u8>, G2gError> {
    // the decoder config is essential, so a reader that cannot apply it skips the item
    let mut properties = Vec::from([
        (coded.config, true),
        (ispe(input.width, input.height), false),
        (pixi(&coded.bit_depths), false),
        (nclx_colr(input.colorimetry), false),
    ]);
    if let PixelAspect::Exact(ratio) = input.pixel_aspect {
        properties.push((pasp(ratio), false));
    }
    let (boxes, essential): (Vec<_>, Vec<_>) = properties.into_iter().unzip();
    let item = ImageItem {
        id: PRIMARY_ITEM_ID,
        item_type: coded.item_type,
        hidden: false,
        properties: (1u8..).zip(essential).collect(),
        data: &coded.data,
    };
    write_items(brands, &boxes, &[item], None)
}

// item 1 is the grid, and the hidden items after it are its tiles in raster order
fn grid_file(input: &ImageInput, grid: TileGrid, tiles: &[Vec<u8>]) -> Result<Vec<u8>, G2gError> {
    let refused =
        |reason: &str| caps_mismatch(&Target::category("heifmux"), LogLevel::Error, reason);
    if tiles.len() != grid.tile_count() as usize {
        return Err(refused(&alloc::format!(
            "the stream ended after {} of {} tiles",
            tiles.len(),
            grid.tile_count()
        )));
    }
    if (input.width, input.height) != (grid.tile_width, grid.tile_height) {
        return Err(refused(&alloc::format!(
            "{}x{} pictures in a grid of {}x{} tiles",
            input.width,
            input.height,
            grid.tile_width,
            grid.tile_height
        )));
    }
    // a demuxer puts the parameter sets on the first tile only
    let first_config = keyframe_codec_config(input.codec, &tiles[0]).unwrap_or_default();
    let coded: Vec<CodedImage> = tiles
        .iter()
        .map(|tile| match keyframe_codec_config(input.codec, tile) {
            None if input.codec == VideoCodec::H265 => {
                coded_image(input, &prepend_param_sets(tile, &first_config, input.codec))
            }
            _ => coded_image(input, tile),
        })
        .collect::<Result<_, _>>()?;
    let first = coded.first().ok_or(G2gError::NotConfigured)?;
    if coded.iter().any(|tile| tile.config != first.config) {
        return Err(refused("the tiles differ in their decoder config"));
    }
    let layout = image_grid_payload(&grid).ok_or(G2gError::CapsMismatch)?;

    const CONFIG: u8 = 1;
    const TILE_SIZE: u8 = 2;
    const OUTPUT_SIZE: u8 = 3;
    const BIT_DEPTHS: u8 = 4;
    const COLOUR: u8 = 5;
    const PIXEL_ASPECT: u8 = 6;
    let mut properties = Vec::from([
        first.config.clone(),
        ispe(grid.tile_width, grid.tile_height),
        ispe(grid.output_width, grid.output_height),
        pixi(&first.bit_depths),
        nclx_colr(input.colorimetry),
    ]);
    let mut grid_properties =
        Vec::from([(OUTPUT_SIZE, false), (BIT_DEPTHS, false), (COLOUR, false)]);
    if let PixelAspect::Exact(ratio) = input.pixel_aspect {
        properties.push(pasp(ratio));
        grid_properties.push((PIXEL_ASPECT, false));
    }
    let mut items = Vec::from([ImageItem {
        id: PRIMARY_ITEM_ID,
        item_type: b"grid",
        hidden: false,
        properties: grid_properties,
        data: &layout,
    }]);
    items.extend(
        (PRIMARY_ITEM_ID + 1..)
            .zip(&coded)
            .map(|(id, tile)| ImageItem {
                id,
                item_type: tile.item_type,
                hidden: true,
                properties: Vec::from([
                    (CONFIG, true),
                    (TILE_SIZE, false),
                    (BIT_DEPTHS, false),
                    (COLOUR, false),
                ]),
                data: &tile.data,
            }),
    );
    let tile_count = u16::try_from(coded.len()).map_err(|_| G2gError::CapsMismatch)?;
    let mut dimg = Vec::from(PRIMARY_ITEM_ID.to_be_bytes());
    dimg.extend(tile_count.to_be_bytes());
    dimg.extend(items[1..].iter().flat_map(|tile| tile.id.to_be_bytes()));
    let iref = full_box(b"iref", 0, 0, &mp4_box(b"dimg", &dimg));
    write_items(first.still_brands, &properties, &items, Some(iref))
}

// ISO/IEC 23008-12 6.6.2.3.2, the inverse of `image_grid`
fn image_grid_payload(grid: &TileGrid) -> Option<Vec<u8>> {
    let less_one = |count: u16| u8::try_from(count.checked_sub(1)?).ok();
    let mut payload = Vec::from([0, 0, less_one(grid.rows)?, less_one(grid.columns)?]);
    // `primary_image` reads an ispe of 16 bits a side
    payload.extend(u16::try_from(grid.output_width).ok()?.to_be_bytes());
    payload.extend(u16::try_from(grid.output_height).ok()?.to_be_bytes());
    Some(payload)
}

fn ispe(width: u32, height: u32) -> Vec<u8> {
    let size = [width.to_be_bytes(), height.to_be_bytes()].concat();
    full_box(b"ispe", 0, 0, &size)
}

fn pixi(bit_depths: &[u8]) -> Vec<u8> {
    let channel_count = u8::try_from(bit_depths.len()).expect("one or three channels");
    full_box(b"pixi", 0, 0, &[&[channel_count], bit_depths].concat())
}

#[derive(Debug)]
struct ImageItem<'a> {
    id: u16,
    item_type: &'static [u8; 4],
    hidden: bool,
    // the 1-based index of each property box, and whether it is essential
    properties: Vec<(u8, bool)>,
    data: &'a [u8],
}

// the first item is the primary one
fn write_items(
    (major, compatible): Brands,
    property_boxes: &[Vec<u8>],
    items: &[ImageItem<'_>],
    iref: Option<Vec<u8>>,
) -> Result<Vec<u8>, G2gError> {
    const ESSENTIAL: u8 = 0x80;
    const HIDDEN_ITEM_FLAG: u32 = 1;
    let item_count = u16::try_from(items.len()).map_err(|_| G2gError::CapsMismatch)?;
    let mut ipma = Vec::from(u32::from(item_count).to_be_bytes());
    let mut infes = Vec::new();
    for item in items {
        ipma.extend(item.id.to_be_bytes());
        ipma.push(item.properties.len() as u8);
        for &(index, essential) in &item.properties {
            ipma.push(if essential { ESSENTIAL | index } else { index });
        }
        let mut infe = Vec::from(item.id.to_be_bytes());
        infe.extend(0u16.to_be_bytes());
        infe.extend(item.item_type);
        infe.push(0);
        let flags = if item.hidden { HIDDEN_ITEM_FLAG } else { 0 };
        infes.extend(full_box(b"infe", 2, flags, &infe));
    }
    let ipco = mp4_box(b"ipco", &property_boxes.concat());
    let iprp = mp4_box(b"iprp", &[ipco, full_box(b"ipma", 0, 0, &ipma)].concat());

    let mut hdlr = Vec::from(0u32.to_be_bytes());
    hdlr.extend(b"pict");
    hdlr.extend([0; 12]);
    // an empty handler name, null terminated
    hdlr.push(0);
    let pitm = full_box(b"pitm", 0, 0, &items[0].id.to_be_bytes());
    let iinf = full_box(
        b"iinf",
        0,
        0,
        &[&item_count.to_be_bytes()[..], &infes].concat(),
    );
    let lengths: Vec<u32> = items
        .iter()
        .map(|item| u32::try_from(item.data.len()).map_err(|_| G2gError::CapsMismatch))
        .collect::<Result<_, _>>()?;
    let total: u64 = lengths.iter().copied().map(u64::from).sum();
    let meta = |data_offset: u32| {
        // version 0, 4-byte extent offsets and lengths, no base offset, one extent an item
        let mut iloc = Vec::from([0x44, 0x00]);
        iloc.extend(item_count.to_be_bytes());
        let mut offset = data_offset;
        for (item, &length) in items.iter().zip(&lengths) {
            iloc.extend(item.id.to_be_bytes());
            iloc.extend(0u16.to_be_bytes());
            iloc.extend(1u16.to_be_bytes());
            iloc.extend(offset.to_be_bytes());
            iloc.extend(length.to_be_bytes());
            offset += length;
        }
        let children = [
            full_box(b"hdlr", 0, 0, &hdlr),
            pitm.clone(),
            full_box(b"iloc", 0, 0, &iloc),
            iinf.clone(),
            iref.clone().unwrap_or_default(),
            iprp.clone(),
        ];
        full_box(b"meta", 0, 0, &children.concat())
    };
    let ftyp = brand_box(b"ftyp", major, 0, compatible);
    if u32::try_from(total).is_err() {
        return Err(G2gError::CapsMismatch);
    }
    let data_offset = ftyp.len() + meta(0).len() + BOX_HEADER_LEN;
    let data_offset = u32::try_from(data_offset as u64 + total)
        .map(|end| end - total as u32)
        .map_err(|_| G2gError::CapsMismatch)?;
    let data: Vec<&[u8]> = items.iter().map(|item| item.data).collect();
    Ok([ftyp, meta(data_offset), mp4_box(b"mdat", &data.concat())].concat())
}

fn heif_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::Mp4,
    }
}

fn image_codec(caps: &Caps) -> Option<VideoCodec> {
    match caps {
        Caps::CompressedVideo {
            codec: codec @ (VideoCodec::H265 | VideoCodec::Av1),
            ..
        } => Some(*codec),
        _ => None,
    }
}

#[derive(Debug, Default)]
pub struct HeifMux {
    input: Option<ImageInput>,
    // one picture, or the tiles of `grid` in raster order
    pictures: Vec<Vec<u8>>,
    grid: Option<TileGrid>,
}

impl HeifMux {
    pub fn new() -> Self {
        Self::default()
    }

    fn take_picture(&mut self, frame: &Frame) -> Result<(), G2gError> {
        // encoders with lookahead give a tile the meta of a later one, so tiles go by arrival
        #[cfg(feature = "metadata")]
        if self.pictures.is_empty() {
            self.grid = frame.meta.get::<GridTile>().map(|tile| tile.grid);
        }
        let expected = self.grid.map_or(1, |grid| grid.tile_count() as usize);
        if self.pictures.len() == expected || expected > MAX_GRID_TILES {
            g2g_error!(
                Target::category("heifmux"),
                "a HEIF file holds one picture here, of at most {MAX_GRID_TILES} tiles, and frame {} arrived for one of {expected}",
                self.pictures.len() + 1
            );
            return Err(G2gError::CapsMismatch);
        }
        let picture = frame.domain.require_system_slice("heifmux")?;
        self.pictures.push(picture.to_vec());
        Ok(())
    }

    fn write_file(&mut self) -> Result<Vec<u8>, G2gError> {
        let input = self.input.ok_or(G2gError::NotConfigured)?;
        let pictures = core::mem::take(&mut self.pictures);
        match (self.grid, pictures.as_slice()) {
            (Some(grid), tiles) => grid_file(&input, grid, tiles),
            (None, [picture]) => heif_file(&input, picture),
            (None, _) => Err(G2gError::NotConfigured),
        }
    }
}

impl AsyncElement for HeifMux {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn is_format_boundary(&self) -> bool {
        true
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        image_codec(upstream_caps)
            .map(|_| upstream_caps.clone())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match image_codec(input) {
            Some(_) => CapsSet::one(heif_caps()),
            None => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::CompressedVideo {
            codec,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            colorimetry,
            pixel_aspect,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        image_codec(absolute_caps).ok_or(G2gError::CapsMismatch)?;
        self.input = Some(ImageInput {
            codec: *codec,
            width: *width,
            height: *height,
            colorimetry: *colorimetry,
            pixel_aspect: *pixel_aspect,
        });
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "HEIF muxer",
            "Codec/Muxer/Image",
            "Writes one HEVC or AV1 picture, or the tiles of one, as the primary item of a HEIF or AVIF file",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.take_picture(&frame)?,
                PipelinePacket::Eos => {
                    let file = self.write_file()?;
                    out.push(PipelinePacket::CapsChanged(heif_caps())).await?;
                    let frame = Frame::from_system_bytes(file, FrameTiming::default(), 0);
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                // the file is written from the caps at Eos
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for HeifMux {
    fn pad_templates() -> Vec<PadTemplate> {
        let input = |codec| Caps::CompressedVideo {
            codec,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: crate::annexb::sample_alignment(codec),
        };
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(Vec::from([
                input(VideoCodec::H265),
                input(VideoCodec::Av1),
            ]))),
            PadTemplate::source(CapsSet::one(heif_caps())),
        ])
    }
}
