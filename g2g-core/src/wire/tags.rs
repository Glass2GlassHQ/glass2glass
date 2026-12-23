// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use super::{get_video_codec, put_video_codec, Reader, WireError, Writer};
use crate::meta::Orientation;
use crate::tag::{SphericalMapping, SphericalProjection, StereoMode, Tag, TagList, TagScope};

const SCOPE_GLOBAL: u8 = 0;
const SCOPE_STREAM: u8 = 1;

pub(super) fn put_tag_scope(w: &mut Writer, scope: TagScope) {
    w.u8(match scope {
        TagScope::Global => SCOPE_GLOBAL,
        TagScope::Stream => SCOPE_STREAM,
    });
}

pub(super) fn get_tag_scope(r: &mut Reader) -> Result<TagScope, WireError> {
    match r.u8()? {
        SCOPE_GLOBAL => Ok(TagScope::Global),
        SCOPE_STREAM => Ok(TagScope::Stream),
        _ => Err(WireError::BadTag),
    }
}

const TAG_TITLE: u8 = 0;
const TAG_ARTIST: u8 = 1;
const TAG_ALBUM: u8 = 2;
const TAG_ENCODER: u8 = 3;
const TAG_LANGUAGE: u8 = 4;
const TAG_COMMENT: u8 = 5;
const TAG_NUMBER: u8 = 6;
const TAG_FREEFORM: u8 = 7;
const TAG_OTHER: u8 = 8;
const TAG_IMAGE: u8 = 9;
const TAG_IMAGE_ORIENTATION: u8 = 10;
const TAG_SPHERICAL_MAPPING: u8 = 11;
const TAG_STEREO_MODE: u8 = 12;

const PROJECTION_EQUIRECTANGULAR: u8 = 0;
const PROJECTION_CUBEMAP: u8 = 1;
const PROJECTION_OMAF_CUBEMAP: u8 = 2;

pub(super) fn put_tags(w: &mut Writer, tags: &TagList) {
    w.u32(tags.len() as u32);
    for tag in tags.tags() {
        put_tag(w, tag);
    }
}

fn put_tag(w: &mut Writer, tag: &Tag) {
    match tag {
        Tag::Title(text) => {
            w.u8(TAG_TITLE);
            w.str(text);
        }
        Tag::Artist(text) => {
            w.u8(TAG_ARTIST);
            w.str(text);
        }
        Tag::Album(text) => {
            w.u8(TAG_ALBUM);
            w.str(text);
        }
        Tag::Encoder(text) => {
            w.u8(TAG_ENCODER);
            w.str(text);
        }
        Tag::Language(text) => {
            w.u8(TAG_LANGUAGE);
            w.str(text);
        }
        Tag::Comment(text) => {
            w.u8(TAG_COMMENT);
            w.str(text);
        }
        Tag::Number { key, value } => {
            w.u8(TAG_NUMBER);
            w.str(key);
            w.u64(*value);
        }
        Tag::Freeform {
            namespace,
            key,
            value,
        } => {
            w.u8(TAG_FREEFORM);
            w.str(namespace);
            w.str(key);
            w.str(value);
        }
        Tag::Other { key, value } => {
            w.u8(TAG_OTHER);
            w.str(key);
            w.str(value);
        }
        Tag::Image { codec, data } => {
            w.u8(TAG_IMAGE);
            put_video_codec(w, *codec);
            w.bytes(data);
        }
        Tag::ImageOrientation(orientation) => {
            w.u8(TAG_IMAGE_ORIENTATION);
            w.str(orientation.image_orientation_name());
        }
        Tag::SphericalMapping(mapping) => {
            w.u8(TAG_SPHERICAL_MAPPING);
            put_spherical_mapping(w, mapping);
        }
        Tag::StereoMode(mode) => {
            w.u8(TAG_STEREO_MODE);
            w.str(mode.name());
        }
    }
}

fn put_spherical_mapping(w: &mut Writer, mapping: &SphericalMapping) {
    for angle in [mapping.yaw, mapping.pitch, mapping.roll] {
        w.u32(angle as u32);
    }
    match mapping.projection {
        SphericalProjection::Equirectangular {
            bound_top,
            bound_bottom,
            bound_left,
            bound_right,
        } => {
            w.u8(PROJECTION_EQUIRECTANGULAR);
            for bound in [bound_top, bound_bottom, bound_left, bound_right] {
                w.u32(bound);
            }
        }
        SphericalProjection::Cubemap { layout, padding } => {
            w.u8(PROJECTION_CUBEMAP);
            w.u32(layout);
            w.u32(padding);
        }
        SphericalProjection::OmafCubemap => w.u8(PROJECTION_OMAF_CUBEMAP),
    }
}

fn get_spherical_mapping(r: &mut Reader) -> Result<SphericalMapping, WireError> {
    let yaw = r.u32()? as i32;
    let pitch = r.u32()? as i32;
    let roll = r.u32()? as i32;
    let projection = match r.u8()? {
        PROJECTION_EQUIRECTANGULAR => SphericalProjection::Equirectangular {
            bound_top: r.u32()?,
            bound_bottom: r.u32()?,
            bound_left: r.u32()?,
            bound_right: r.u32()?,
        },
        PROJECTION_CUBEMAP => SphericalProjection::Cubemap {
            layout: r.u32()?,
            padding: r.u32()?,
        },
        PROJECTION_OMAF_CUBEMAP => SphericalProjection::OmafCubemap,
        _ => return Err(WireError::BadTag),
    };
    Ok(SphericalMapping {
        projection,
        yaw,
        pitch,
        roll,
    })
}

pub(super) fn get_tags(r: &mut Reader) -> Result<TagList, WireError> {
    let count = r.u32()?;
    let mut tags = TagList::new();
    for _ in 0..count {
        tags.push(get_tag(r)?);
    }
    Ok(tags)
}

fn get_tag(r: &mut Reader) -> Result<Tag, WireError> {
    Ok(match r.u8()? {
        TAG_TITLE => Tag::Title(r.str()?),
        TAG_ARTIST => Tag::Artist(r.str()?),
        TAG_ALBUM => Tag::Album(r.str()?),
        TAG_ENCODER => Tag::Encoder(r.str()?),
        TAG_LANGUAGE => Tag::Language(r.str()?),
        TAG_COMMENT => Tag::Comment(r.str()?),
        TAG_NUMBER => Tag::Number {
            key: r.str()?,
            value: r.u64()?,
        },
        TAG_FREEFORM => Tag::Freeform {
            namespace: r.str()?,
            key: r.str()?,
            value: r.str()?,
        },
        TAG_OTHER => Tag::Other {
            key: r.str()?,
            value: r.str()?,
        },
        TAG_IMAGE => Tag::Image {
            codec: get_video_codec(r)?,
            data: r.bytes()?,
        },
        TAG_IMAGE_ORIENTATION => Tag::ImageOrientation(
            Orientation::from_image_orientation_name(&r.str()?).ok_or(WireError::BadTag)?,
        ),
        TAG_SPHERICAL_MAPPING => Tag::SphericalMapping(get_spherical_mapping(r)?),
        TAG_STEREO_MODE => {
            Tag::StereoMode(StereoMode::from_name(&r.str()?).ok_or(WireError::BadTag)?)
        }
        _ => return Err(WireError::BadTag),
    })
}
