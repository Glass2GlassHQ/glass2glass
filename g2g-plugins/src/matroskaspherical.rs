// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{SphericalMapping, SphericalProjection, StereoMode, Tag, TagList};

use crate::matroska::{children, elem_vec, read_float, read_uint, uint_bytes};
use crate::spherical::{
    cubemap, equirectangular, projection_box_payload, stereo_mode, tagged_mapping, warn_no_form,
};

const ID_STEREO_MODE: u32 = 0x53B8;
const ID_PROJECTION: u32 = 0x7670;
const ID_PROJECTION_TYPE: u32 = 0x7671;
const ID_PROJECTION_PRIVATE: u32 = 0x7672;
const ID_PROJECTION_POSE_YAW: u32 = 0x7673;
const ID_PROJECTION_POSE_PITCH: u32 = 0x7674;
const ID_PROJECTION_POSE_ROLL: u32 = 0x7675;

const PROJECTION_TYPE_EQUIRECTANGULAR: u64 = 1;
const PROJECTION_TYPE_CUBEMAP: u64 = 2;

const POSE_UNITS_PER_DEGREE: f64 = 65536.0;

// the other values name interlaced and anaglyph pictures, or the right eye ahead in top-bottom
const MATROSKA_STEREO_MODES: [(StereoMode, u64); 4] = [
    (StereoMode::Mono, 0),
    (StereoMode::LeftRight, 1),
    (StereoMode::TopBottom, 3),
    (StereoMode::RightLeft, 11),
];

pub(crate) fn video_elements(tags: &TagList) -> Vec<u8> {
    let mut elements = Vec::new();
    let stereo_mode_value = stereo_mode(tags).and_then(|mode| {
        MATROSKA_STEREO_MODES
            .iter()
            .find_map(|(known, value)| (*known == mode).then_some(*value))
    });
    if let Some(value) = stereo_mode_value {
        elements.extend_from_slice(&elem_vec(ID_STEREO_MODE, &uint_bytes(value)));
    }
    if let Some(projection) = tagged_mapping(tags).as_ref().and_then(projection_element) {
        elements.extend_from_slice(&projection);
    }
    elements
}

fn projection_element(mapping: &SphericalMapping) -> Option<Vec<u8>> {
    let projection_type = match mapping.projection {
        SphericalProjection::Equirectangular { .. } => PROJECTION_TYPE_EQUIRECTANGULAR,
        SphericalProjection::Cubemap { .. } => PROJECTION_TYPE_CUBEMAP,
        _ => {
            warn_no_form("matroskamux", "Projection", &mapping.projection);
            return None;
        }
    };
    let private = projection_box_payload(&mapping.projection)?;
    let mut body = elem_vec(ID_PROJECTION_TYPE, &uint_bytes(projection_type));
    body.extend_from_slice(&elem_vec(ID_PROJECTION_PRIVATE, &private));
    for (id, angle) in [
        (ID_PROJECTION_POSE_YAW, mapping.yaw),
        (ID_PROJECTION_POSE_PITCH, mapping.pitch),
        (ID_PROJECTION_POSE_ROLL, mapping.roll),
    ] {
        let degrees = f64::from(angle) / POSE_UNITS_PER_DEGREE;
        if angle != 0 {
            body.extend_from_slice(&elem_vec(id, &degrees.to_be_bytes()));
        }
    }
    Some(elem_vec(ID_PROJECTION, &body))
}

pub(crate) fn video_tags(video: &[u8]) -> Vec<Tag> {
    children(video)
        .filter_map(|(id, data)| match id {
            ID_STEREO_MODE => {
                let value = read_uint(data);
                MATROSKA_STEREO_MODES
                    .iter()
                    .find_map(|(mode, known)| (*known == value).then_some(Tag::StereoMode(*mode)))
            }
            ID_PROJECTION => spherical_mapping(data).map(Tag::SphericalMapping),
            _ => None,
        })
        .collect()
}

fn spherical_mapping(projection: &[u8]) -> Option<SphericalMapping> {
    let mut projection_type = 0;
    let mut private: &[u8] = &[];
    let (mut yaw, mut pitch, mut roll) = (0, 0, 0);
    // an angle past the i32 range saturates and a NaN reads as 0
    let angle = |data: &[u8]| (read_float(data) * POSE_UNITS_PER_DEGREE).round() as i32;
    for (id, data) in children(projection) {
        match id {
            ID_PROJECTION_TYPE => projection_type = read_uint(data),
            ID_PROJECTION_PRIVATE => private = data,
            ID_PROJECTION_POSE_YAW => yaw = angle(data),
            ID_PROJECTION_POSE_PITCH => pitch = angle(data),
            ID_PROJECTION_POSE_ROLL => roll = angle(data),
            _ => {}
        }
    }
    let projection = match projection_type {
        PROJECTION_TYPE_EQUIRECTANGULAR if private.is_empty() => {
            SphericalProjection::WHOLE_EQUIRECTANGULAR
        }
        PROJECTION_TYPE_EQUIRECTANGULAR => equirectangular(private)?,
        PROJECTION_TYPE_CUBEMAP => cubemap(private)?,
        _ => return None,
    };
    Some(SphericalMapping {
        projection,
        yaw,
        pitch,
        roll,
    })
}
