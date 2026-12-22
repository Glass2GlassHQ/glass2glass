// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::log::Target;
use g2g_core::meta::Orientation;
use g2g_core::{g2g_warn, Colorimetry, G2gError, PixelAspect, VideoCodec};

use crate::annexb::{length_prefixed_to_annexb, parse_hvcc};
use crate::bereader::{be_u16, be_u24, be_u32, take_be_u16, take_be_u32};
use crate::fmp4::{
    clap_rectangle, nclx_colorimetry, pasp_pixel_aspect, Sample, TrackHeader, TrackKind,
};
use crate::mp4box::{boxes, find_box};

const FULL_BOX_HEADER_LEN: usize = 4;
// hdlr payload: version and flags, pre_defined, then handler_type
const HDLR_HANDLER_TYPE_AT: usize = 8;

#[derive(Debug)]
pub(crate) struct PrimaryImage<'a> {
    pub(crate) track: TrackHeader,
    // HEVC items store length-prefixed NAL units, AV1 items plain OBUs
    nal_length_size: Option<usize>,
    location: ItemLocation,
    idat: Option<&'a [u8]>,
}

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
    let item_type = find_box(meta, b"iinf")
        .and_then(|iinf| item_type(iinf, item_id))
        .ok_or(G2gError::CapsMismatch)?;
    let properties = find_box(meta, b"iprp")
        .and_then(|iprp| associated_properties(iprp, item_id))
        .ok_or(G2gError::CapsMismatch)?;
    let location = find_box(meta, b"iloc")
        .and_then(|iloc| item_location(iloc, item_id))
        .ok_or(G2gError::CapsMismatch)?;
    let image = ImageProperties::read(&properties)?;
    let (width, height) = image.size.ok_or(G2gError::CapsMismatch)?;
    let (codec, config) = match (&item_type, image.config) {
        (b"hvc1", Some(config @ CodecConfig::Hevc { .. })) => (VideoCodec::H265, config),
        (b"av01", Some(config @ CodecConfig::Av1(_))) => (VideoCodec::Av1, config),
        _ => {
            warn_unsupported("item type", &item_type);
            return Err(G2gError::CapsMismatch);
        }
    };
    let (param_sets, nal_length_size) = match config {
        CodecConfig::Hevc {
            parameter_sets,
            nal_length_size,
        } => (parameter_sets, Some(nal_length_size)),
        CodecConfig::Av1(config_obus) => (config_obus, None),
    };
    let clean_aperture = match image.clap {
        Some(clap) => clap_rectangle(clap, width, height)?,
        None => None,
    };
    let kind = TrackKind::Video {
        codec,
        width,
        height,
        pixel_aspect: image.pixel_aspect,
        colorimetry: image.colorimetry,
        param_sets,
    };
    Ok(PrimaryImage {
        track: TrackHeader::image_item(item_id, kind, image.orientation, clean_aperture),
        nal_length_size,
        location,
        idat: find_box(meta, b"idat"),
    })
}

impl PrimaryImage<'_> {
    // `file` starts at the file's first byte, which construction method 0 offsets count from
    pub(crate) fn sample(&self, file: &[u8]) -> Result<Sample, G2gError> {
        let source = match (self.location.stored_in_idat, self.idat) {
            (false, _) => file,
            (true, Some(idat)) => idat,
            (true, None) => return Err(G2gError::CapsMismatch),
        };
        let mut stored = Vec::new();
        for extent in &self.location.extents {
            let start = self
                .location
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
        let annexb = match self.nal_length_size {
            Some(length_size) => {
                length_prefixed_to_annexb(&stored, length_size).ok_or(G2gError::CapsMismatch)?
            }
            None => stored,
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

#[derive(Debug)]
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
                    if let Some(colorimetry) = nclx_colorimetry(payload) {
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
