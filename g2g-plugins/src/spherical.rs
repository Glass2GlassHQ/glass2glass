// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{SphericalMapping, SphericalProjection, StereoMode, Tag, TagList};

use crate::bereader::be_u32;
use crate::mp4box::{boxes, find_box, full_box, mp4_box, FULL_BOX_HEADER_LEN};

const ST3D_STEREO_MODES: [(StereoMode, u8); 5] = [
    (StereoMode::Mono, 0),
    (StereoMode::TopBottom, 1),
    (StereoMode::LeftRight, 2),
    (StereoMode::Custom, 3),
    (StereoMode::RightLeft, 4),
];

pub(crate) fn stereo_mode(tags: &TagList) -> Option<StereoMode> {
    tags.tags().iter().find_map(|tag| match tag {
        Tag::StereoMode(mode) => Some(*mode),
        _ => None,
    })
}

pub(crate) fn tagged_mapping(tags: &TagList) -> Option<SphericalMapping> {
    tags.tags().iter().find_map(|tag| match tag {
        Tag::SphericalMapping(mapping) => Some(*mapping),
        _ => None,
    })
}

pub(crate) fn spherical_video_boxes(tags: &TagList) -> Vec<u8> {
    let stereo_mode_code = stereo_mode(tags).and_then(|mode| {
        ST3D_STEREO_MODES
            .iter()
            .find_map(|(known, code)| (*known == mode).then_some(*code))
    });
    let mapping = tagged_mapping(tags);
    let mut out = Vec::new();
    // spherical video v2 puts st3d ahead of sv3d
    if let Some(code) = stereo_mode_code {
        out.extend_from_slice(&full_box(b"st3d", 0, 0, &[code]));
    }
    if let Some(sv3d) = mapping.as_ref().and_then(sv3d) {
        out.extend_from_slice(&sv3d);
    }
    out
}

pub(crate) fn warn_no_form(muxer: &'static str, element: &str, projection: &SphericalProjection) {
    g2g_core::g2g_warn!(
        g2g_core::log::Target::category(muxer),
        "{element} has no form for the {projection:?} projection, so it is not written"
    );
}

// an equi or cbmp box after its size and kind, which Matroska's ProjectionPrivate also holds
pub(crate) fn projection_box_payload(projection: &SphericalProjection) -> Option<Vec<u8>> {
    let fields = match *projection {
        SphericalProjection::Equirectangular {
            bound_top,
            bound_bottom,
            bound_left,
            bound_right,
        } => Vec::from([bound_top, bound_bottom, bound_left, bound_right]),
        SphericalProjection::Cubemap { layout, padding } => Vec::from([layout, padding]),
        _ => return None,
    };
    let version_and_flags = [0u32];
    Some(
        version_and_flags
            .iter()
            .chain(&fields)
            .flat_map(|field| field.to_be_bytes())
            .collect(),
    )
}

fn sv3d(mapping: &SphericalMapping) -> Option<Vec<u8>> {
    // the svhd string is the name of the tool that wrote the metadata, empty in GPAC output
    let svhd = full_box(b"svhd", 0, 0, &[0]);
    let pose = [mapping.yaw, mapping.pitch, mapping.roll].map(i32::to_be_bytes);
    let prhd = full_box(b"prhd", 0, 0, &pose.concat());
    let kind = match mapping.projection {
        SphericalProjection::Equirectangular { .. } => b"equi",
        SphericalProjection::Cubemap { .. } => b"cbmp",
        _ => {
            warn_no_form("mp4mux", "sv3d", &mapping.projection);
            return None;
        }
    };
    let projection_data = mp4_box(kind, &projection_box_payload(&mapping.projection)?);
    let proj = mp4_box(b"proj", &[prhd, projection_data].concat());
    Some(mp4_box(b"sv3d", &[svhd, proj].concat()))
}

pub(crate) fn spherical_video_tags(children: &[u8]) -> Vec<Tag> {
    let mut tags = Vec::new();
    let stereo_mode = boxes(children)
        .find(|(kind, _)| *kind == b"st3d")
        .and_then(|(_, st3d)| version_zero_fields(st3d))
        .and_then(|fields| fields.first())
        .and_then(|code| {
            ST3D_STEREO_MODES
                .iter()
                .find_map(|(mode, known)| (known == code).then_some(*mode))
        });
    if let Some(mode) = stereo_mode {
        tags.push(Tag::StereoMode(mode));
    }
    if let Some(mapping) = boxes(children)
        .find(|(kind, _)| *kind == b"sv3d")
        .and_then(|(_, sv3d)| spherical_mapping(sv3d))
    {
        tags.push(Tag::SphericalMapping(mapping));
    }
    tags
}

fn spherical_mapping(sv3d: &[u8]) -> Option<SphericalMapping> {
    let proj = find_box(sv3d, b"proj")?;
    let prhd = version_zero_fields(find_box(proj, b"prhd")?)?;
    let angle = |at: usize| be_u32(prhd, at).map(|value| value as i32);
    let projection = boxes(proj).find_map(|(kind, payload)| match kind {
        b"equi" => equirectangular(payload),
        b"cbmp" => cubemap(payload),
        _ => None,
    })?;
    Some(SphericalMapping {
        projection,
        yaw: angle(0)?,
        pitch: angle(4)?,
        roll: angle(8)?,
    })
}

pub(crate) fn cubemap(box_payload: &[u8]) -> Option<SphericalProjection> {
    let fields = version_zero_fields(box_payload)?;
    Some(SphericalProjection::Cubemap {
        layout: be_u32(fields, 0)?,
        padding: be_u32(fields, 4)?,
    })
}

pub(crate) fn equirectangular(box_payload: &[u8]) -> Option<SphericalProjection> {
    let fields = version_zero_fields(box_payload)?;
    let bound_top = be_u32(fields, 0)?;
    let bound_bottom = be_u32(fields, 4)?;
    let bound_left = be_u32(fields, 8)?;
    let bound_right = be_u32(fields, 12)?;
    // spherical video v2 requires the bounds of opposite edges to leave part of the picture
    let leaves_picture = bound_bottom < u32::MAX - bound_top && bound_right < u32::MAX - bound_left;
    leaves_picture.then_some(SphericalProjection::Equirectangular {
        bound_top,
        bound_bottom,
        bound_left,
        bound_right,
    })
}

fn version_zero_fields(full_box_payload: &[u8]) -> Option<&[u8]> {
    match full_box_payload {
        [0, ..] => full_box_payload.get(FULL_BOX_HEADER_LEN..),
        _ => None,
    }
}
