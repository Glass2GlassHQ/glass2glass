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

pub(crate) fn spherical_video_boxes(tags: &TagList) -> Vec<u8> {
    let stereo_mode_code = tags.tags().iter().find_map(|tag| match tag {
        Tag::StereoMode(mode) => ST3D_STEREO_MODES
            .iter()
            .find_map(|(known, code)| (known == mode).then_some(*code)),
        _ => None,
    });
    let mapping = tags.tags().iter().find_map(|tag| match tag {
        Tag::SphericalMapping(mapping) => Some(mapping),
        _ => None,
    });
    let mut out = Vec::new();
    // spherical video v2 puts st3d ahead of sv3d
    if let Some(code) = stereo_mode_code {
        out.extend_from_slice(&full_box(b"st3d", 0, 0, &[code]));
    }
    if let Some(sv3d) = mapping.and_then(sv3d) {
        out.extend_from_slice(&sv3d);
    }
    out
}

fn sv3d(mapping: &SphericalMapping) -> Option<Vec<u8>> {
    // the svhd string is the name of the tool that wrote the metadata, empty in GPAC output
    let svhd = full_box(b"svhd", 0, 0, &[0]);
    let pose = [mapping.yaw, mapping.pitch, mapping.roll].map(i32::to_be_bytes);
    let prhd = full_box(b"prhd", 0, 0, &pose.concat());
    let projection_data = match mapping.projection {
        SphericalProjection::Equirectangular {
            bound_top,
            bound_bottom,
            bound_left,
            bound_right,
        } => {
            let bounds = [bound_top, bound_bottom, bound_left, bound_right].map(u32::to_be_bytes);
            full_box(b"equi", 0, 0, &bounds.concat())
        }
        SphericalProjection::Cubemap { layout, padding } => {
            let fields = [layout, padding].map(u32::to_be_bytes);
            full_box(b"cbmp", 0, 0, &fields.concat())
        }
        other => {
            g2g_core::g2g_warn!(
                g2g_core::log::Target::category("mp4mux"),
                "sv3d has no form for the {other:?} projection, so it is not written"
            );
            return None;
        }
    };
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
    let projection = boxes(proj).find_map(|(kind, data)| match kind {
        b"equi" => equirectangular(version_zero_fields(data)?),
        b"cbmp" => {
            let fields = version_zero_fields(data)?;
            Some(SphericalProjection::Cubemap {
                layout: be_u32(fields, 0)?,
                padding: be_u32(fields, 4)?,
            })
        }
        _ => None,
    })?;
    Some(SphericalMapping {
        projection,
        yaw: angle(0)?,
        pitch: angle(4)?,
        roll: angle(8)?,
    })
}

fn equirectangular(fields: &[u8]) -> Option<SphericalProjection> {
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
