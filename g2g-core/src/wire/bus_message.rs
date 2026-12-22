// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use super::{
    get_opt_u16, get_video_codec, put_opt_u16, put_video_codec, Reader, WireError, Writer,
};
use crate::bus::{BusMessage, SourceRestartReason, SourceRestartStatus};
use crate::error::{G2gError, HardwareError, HttpTransportFailure, NetworkFailure};
use crate::meta::Orientation;
use crate::runtime::FallbackSourceRole;
use crate::tag::{SphericalMapping, SphericalProjection, StereoMode, Tag, TagList};

const BUS_INFO: u8 = 0;
const BUS_WARNING: u8 = 1;
const BUS_ELEMENT_ERROR: u8 = 2;
const BUS_TAG: u8 = 3;
const BUS_STREAM_TAG: u8 = 4;
const BUS_BUFFERING: u8 = 5;
const BUS_QOS: u8 = 6;
const BUS_SEGMENT_DONE: u8 = 7;
const BUS_LEVEL: u8 = 8;
const BUS_CHECKSUM: u8 = 9;
const BUS_RECEIVE_TIMEOUT: u8 = 10;
const BUS_SOURCE_RESTART: u8 = 11;
const BUS_METADATA_RECORD: u8 = 12;
const BUS_CUSTOM: u8 = 13;
const BUS_VIDEO_COMPARE: u8 = 14;
const BUS_COLOR_DETECT: u8 = 15;

pub fn encode_bus_message(message: &BusMessage) -> Result<Vec<u8>, WireError> {
    let mut w = Writer::with_capacity(32);
    match message {
        BusMessage::Info(text) => {
            w.u8(BUS_INFO);
            w.str(text);
        }
        BusMessage::Warning(error) => {
            w.u8(BUS_WARNING);
            put_error(&mut w, error)?;
        }
        BusMessage::ElementError { element, error } => {
            w.u8(BUS_ELEMENT_ERROR);
            w.str(element);
            put_error(&mut w, error)?;
        }
        BusMessage::Tag { tags, program } => {
            w.u8(BUS_TAG);
            put_tags(&mut w, tags);
            put_opt_u16(&mut w, *program);
        }
        BusMessage::StreamTag { stream_id, tags } => {
            w.u8(BUS_STREAM_TAG);
            w.str(stream_id);
            put_tags(&mut w, tags);
        }
        BusMessage::Buffering { percent, element } => {
            w.u8(BUS_BUFFERING);
            w.u8(*percent);
            put_opt_str(&mut w, element.as_deref());
        }
        BusMessage::Qos {
            running_time_ns,
            jitter_ns,
            processed,
            dropped,
        } => {
            w.u8(BUS_QOS);
            w.u64(*running_time_ns);
            w.i64(*jitter_ns);
            w.u64(*processed);
            w.u64(*dropped);
        }
        BusMessage::SegmentDone { position_ns } => {
            w.u8(BUS_SEGMENT_DONE);
            w.u64(*position_ns);
        }
        BusMessage::Level {
            element,
            pts_ns,
            peak_db,
            rms_db,
        } => {
            w.u8(BUS_LEVEL);
            w.str(element);
            w.u64(*pts_ns);
            put_f64s(&mut w, peak_db);
            put_f64s(&mut w, rms_db);
        }
        BusMessage::Checksum {
            element,
            pts_ns,
            digest,
        } => {
            w.u8(BUS_CHECKSUM);
            w.str(element);
            w.u64(*pts_ns);
            w.str(digest);
        }
        BusMessage::ReceiveTimeout {
            element,
            timeout_ns,
        } => {
            w.u8(BUS_RECEIVE_TIMEOUT);
            w.str(element);
            w.u64(*timeout_ns);
        }
        BusMessage::SourceRestart {
            element,
            role,
            status,
            retries,
            reason,
        } => {
            w.u8(BUS_SOURCE_RESTART);
            w.str(element);
            w.u8(match role {
                None => 0,
                Some(FallbackSourceRole::Main) => 1,
                Some(FallbackSourceRole::Fallback) => 2,
            });
            w.u8(match status {
                SourceRestartStatus::Running => 0,
                SourceRestartStatus::Retrying => 1,
                SourceRestartStatus::Stopped => 2,
            });
            w.u64(*retries);
            w.u8(match reason {
                None => 0,
                Some(SourceRestartReason::Error) => 1,
                Some(SourceRestartReason::Eos) => 2,
                Some(SourceRestartReason::Timeout) => 3,
                Some(SourceRestartReason::Rebuild) => 4,
                Some(SourceRestartReason::Negotiate) => 5,
            });
        }
        BusMessage::MetadataRecord { element, record } => {
            w.u8(BUS_METADATA_RECORD);
            w.str(element);
            w.str(record);
        }
        BusMessage::Custom(code) => {
            w.u8(BUS_CUSTOM);
            w.u64(*code);
        }
        BusMessage::VideoCompare {
            element,
            pts_ns,
            distances,
        } => {
            w.u8(BUS_VIDEO_COMPARE);
            w.str(element);
            w.u64(*pts_ns);
            put_f64s(&mut w, distances);
        }
        BusMessage::ColorDetect {
            element,
            pts_ns,
            dominant_color,
            palette,
        } => {
            w.u8(BUS_COLOR_DETECT);
            w.str(element);
            w.u64(*pts_ns);
            w.str(dominant_color);
            w.u32(palette.len() as u32);
            for channel in palette.iter().flatten() {
                w.u8(*channel);
            }
        }
        _ => return Err(WireError::BadTag),
    }
    Ok(w.buf)
}

pub fn decode_bus_message(bytes: &[u8]) -> Result<BusMessage, WireError> {
    let mut r = Reader::new(bytes);
    let message = match r.u8()? {
        BUS_INFO => BusMessage::Info(r.str()?),
        BUS_WARNING => BusMessage::Warning(get_error(&mut r)?),
        BUS_ELEMENT_ERROR => BusMessage::ElementError {
            element: r.str()?,
            error: get_error(&mut r)?,
        },
        BUS_TAG => BusMessage::Tag {
            tags: get_tags(&mut r)?,
            program: get_opt_u16(&mut r)?,
        },
        BUS_STREAM_TAG => BusMessage::StreamTag {
            stream_id: r.str()?,
            tags: get_tags(&mut r)?,
        },
        BUS_BUFFERING => BusMessage::Buffering {
            percent: match r.u8()? {
                percent @ 0..=100 => percent,
                _ => return Err(WireError::BadTag),
            },
            element: get_opt_str(&mut r)?,
        },
        BUS_QOS => BusMessage::Qos {
            running_time_ns: r.u64()?,
            jitter_ns: r.i64()?,
            processed: r.u64()?,
            dropped: r.u64()?,
        },
        BUS_SEGMENT_DONE => BusMessage::SegmentDone {
            position_ns: r.u64()?,
        },
        BUS_LEVEL => BusMessage::Level {
            element: r.str()?,
            pts_ns: r.u64()?,
            peak_db: get_f64s(&mut r)?,
            rms_db: get_f64s(&mut r)?,
        },
        BUS_CHECKSUM => BusMessage::Checksum {
            element: r.str()?,
            pts_ns: r.u64()?,
            digest: r.str()?,
        },
        BUS_RECEIVE_TIMEOUT => BusMessage::ReceiveTimeout {
            element: r.str()?,
            timeout_ns: r.u64()?,
        },
        BUS_SOURCE_RESTART => get_source_restart(&mut r)?,
        BUS_METADATA_RECORD => BusMessage::MetadataRecord {
            element: r.str()?,
            record: r.str()?,
        },
        BUS_CUSTOM => BusMessage::Custom(r.u64()?),
        BUS_VIDEO_COMPARE => BusMessage::VideoCompare {
            element: r.str()?,
            pts_ns: r.u64()?,
            distances: get_f64s(&mut r)?,
        },
        BUS_COLOR_DETECT => BusMessage::ColorDetect {
            element: r.str()?,
            pts_ns: r.u64()?,
            dominant_color: r.str()?,
            palette: (0..r.u32()?)
                .map(|_| Ok([r.u8()?, r.u8()?, r.u8()?]))
                .collect::<Result<_, WireError>>()?,
        },
        _ => return Err(WireError::BadTag),
    };
    if r.pos != bytes.len() {
        return Err(WireError::BadTag);
    }
    Ok(message)
}

fn get_source_restart(r: &mut Reader) -> Result<BusMessage, WireError> {
    let element = r.str()?;
    let role = match r.u8()? {
        0 => None,
        1 => Some(FallbackSourceRole::Main),
        2 => Some(FallbackSourceRole::Fallback),
        _ => return Err(WireError::BadTag),
    };
    let status = match r.u8()? {
        0 => SourceRestartStatus::Running,
        1 => SourceRestartStatus::Retrying,
        2 => SourceRestartStatus::Stopped,
        _ => return Err(WireError::BadTag),
    };
    let retries = r.u64()?;
    let reason = match r.u8()? {
        0 => None,
        1 => Some(SourceRestartReason::Error),
        2 => Some(SourceRestartReason::Eos),
        3 => Some(SourceRestartReason::Timeout),
        4 => Some(SourceRestartReason::Rebuild),
        5 => Some(SourceRestartReason::Negotiate),
        _ => return Err(WireError::BadTag),
    };
    Ok(BusMessage::SourceRestart {
        element,
        role,
        status,
        retries,
        reason,
    })
}

fn put_opt_str(w: &mut Writer, text: Option<&str>) {
    w.bool(text.is_some());
    w.str(text.unwrap_or_default());
}

fn get_opt_str(r: &mut Reader) -> Result<Option<String>, WireError> {
    let present = r.bool()?;
    let text = r.str()?;
    Ok(present.then_some(text))
}

fn put_f64s(w: &mut Writer, values: &[f64]) {
    w.u32(values.len() as u32);
    for value in values {
        w.f64(*value);
    }
}

fn get_f64s(r: &mut Reader) -> Result<Vec<f64>, WireError> {
    let count = r.u32()?;
    let mut values = Vec::new();
    for _ in 0..count {
        values.push(r.f64()?);
    }
    Ok(values)
}

fn put_error(w: &mut Writer, error: &G2gError) -> Result<(), WireError> {
    let code = match error {
        G2gError::CapsMismatch => 0,
        G2gError::NotConfigured => 1,
        G2gError::FixationFailed => 2,
        G2gError::PoolExhausted => 3,
        G2gError::UnsupportedDomain => 4,
        G2gError::AllocationConflict => 5,
        G2gError::Hardware(hardware) => {
            w.u8(6);
            return put_hardware_error(w, hardware);
        }
        G2gError::Shutdown => 7,
        G2gError::CopyBudget => 8,
        G2gError::InputRefused => 9,
        G2gError::ControlBinding => 10,
        G2gError::Timeout => 11,
        G2gError::PortCountMismatch { ports, streams } => {
            w.u8(12);
            w.u64(*ports as u64);
            w.u64(*streams as u64);
            return Ok(());
        }
        G2gError::BatchFrameTaken { index } => {
            w.u8(13);
            w.u64(*index as u64);
            return Ok(());
        }
        G2gError::SeekRefused => 14,
        G2gError::VisitRecorderConflict => 15,
        G2gError::Network(NetworkFailure::Connect) => 16,
        G2gError::Network(NetworkFailure::Stream) => 17,
        G2gError::RtspStream => 18,
        G2gError::FileNotFound => 19,
        G2gError::WindowClosed => 20,
        G2gError::DeviceNotFound => 21,
    };
    w.u8(code);
    Ok(())
}

fn get_usize(r: &mut Reader) -> Result<usize, WireError> {
    usize::try_from(r.u64()?).map_err(|_| WireError::BadTag)
}

fn get_error(r: &mut Reader) -> Result<G2gError, WireError> {
    Ok(match r.u8()? {
        0 => G2gError::CapsMismatch,
        1 => G2gError::NotConfigured,
        2 => G2gError::FixationFailed,
        3 => G2gError::PoolExhausted,
        4 => G2gError::UnsupportedDomain,
        5 => G2gError::AllocationConflict,
        6 => G2gError::Hardware(get_hardware_error(r)?),
        7 => G2gError::Shutdown,
        8 => G2gError::CopyBudget,
        9 => G2gError::InputRefused,
        10 => G2gError::ControlBinding,
        11 => G2gError::Timeout,
        12 => G2gError::PortCountMismatch {
            ports: get_usize(r)?,
            streams: get_usize(r)?,
        },
        13 => G2gError::BatchFrameTaken {
            index: get_usize(r)?,
        },
        14 => G2gError::SeekRefused,
        15 => G2gError::VisitRecorderConflict,
        16 => G2gError::Network(NetworkFailure::Connect),
        17 => G2gError::Network(NetworkFailure::Stream),
        18 => G2gError::RtspStream,
        19 => G2gError::FileNotFound,
        20 => G2gError::WindowClosed,
        21 => G2gError::DeviceNotFound,
        _ => return Err(WireError::BadTag),
    })
}

const HTTP_TRANSPORT_FAILURES: [HttpTransportFailure; 6] = [
    HttpTransportFailure::Timeout,
    HttpTransportFailure::Connect,
    HttpTransportFailure::Request,
    HttpTransportFailure::Body,
    HttpTransportFailure::Decode,
    HttpTransportFailure::Redirect,
];

fn put_hardware_error(w: &mut Writer, error: &HardwareError) -> Result<(), WireError> {
    let (code, status) = match error {
        HardwareError::Vulkan(status) => (0, *status),
        HardwareError::V4l2(status) => (1, *status),
        HardwareError::Wgpu => (2, 0),
        HardwareError::MediaFoundation(status) => (3, *status),
        HardwareError::Cuda(status) => (4, *status),
        HardwareError::Io(status) => (5, *status),
        HardwareError::Alsa(status) => (6, *status),
        HardwareError::PulseAudio(status) => (7, *status),
        HardwareError::PipeWire(status) => (8, *status),
        HardwareError::Peripheral => (9, 0),
        HardwareError::Other => (10, 0),
        HardwareError::DeckLink(status) => (11, *status),
        HardwareError::Http(status) => (12, i32::from(*status)),
        HardwareError::HttpTransport(failure) => {
            let index = HTTP_TRANSPORT_FAILURES
                .iter()
                .position(|known| known == failure)
                .ok_or(WireError::BadTag)?;
            (13, index as i32)
        }
        HardwareError::Hip(status) => (14, *status),
        HardwareError::KernelCompilation(status) => (15, *status),
        HardwareError::OpenVx(status) => (16, *status),
        // a `&'static str` name cannot be rebuilt from received bytes
        HardwareError::LibraryNotFound(_) | HardwareError::MissingCodec(_) => {
            return Err(WireError::BadTag)
        }
    };
    w.u8(code);
    w.u32(status as u32);
    Ok(())
}

fn get_hardware_error(r: &mut Reader) -> Result<HardwareError, WireError> {
    let code = r.u8()?;
    let status = r.u32()? as i32;
    let without_status = |error| match status {
        0 => Ok(error),
        _ => Err(WireError::BadTag),
    };
    match code {
        0 => Ok(HardwareError::Vulkan(status)),
        1 => Ok(HardwareError::V4l2(status)),
        2 => without_status(HardwareError::Wgpu),
        3 => Ok(HardwareError::MediaFoundation(status)),
        4 => Ok(HardwareError::Cuda(status)),
        5 => Ok(HardwareError::Io(status)),
        6 => Ok(HardwareError::Alsa(status)),
        7 => Ok(HardwareError::PulseAudio(status)),
        8 => Ok(HardwareError::PipeWire(status)),
        9 => without_status(HardwareError::Peripheral),
        10 => without_status(HardwareError::Other),
        11 => Ok(HardwareError::DeckLink(status)),
        12 => u16::try_from(status)
            .map(HardwareError::Http)
            .map_err(|_| WireError::BadTag),
        13 => usize::try_from(status)
            .ok()
            .and_then(|index| HTTP_TRANSPORT_FAILURES.get(index))
            .map(|failure| HardwareError::HttpTransport(*failure))
            .ok_or(WireError::BadTag),
        14 => Ok(HardwareError::Hip(status)),
        15 => Ok(HardwareError::KernelCompilation(status)),
        16 => Ok(HardwareError::OpenVx(status)),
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

fn put_tags(w: &mut Writer, tags: &TagList) {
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

fn get_tags(r: &mut Reader) -> Result<TagList, WireError> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(message: BusMessage) {
        let encoded = encode_bus_message(&message).expect("the message encodes");
        assert_eq!(decode_bus_message(&encoded), Ok(message));
    }

    #[test]
    fn forwarded_messages_survive_the_wire() {
        let tags: TagList = [
            Tag::Title("t".into()),
            Tag::Number {
                key: Tag::TRACK_NUMBER.into(),
                value: 3,
            },
            Tag::Image {
                codec: crate::caps::VideoCodec::Png,
                data: Vec::from([1, 2, 3]),
            },
            Tag::ImageOrientation(Orientation::Rotate90Cw),
            Tag::SphericalMapping(SphericalMapping {
                projection: SphericalProjection::Equirectangular {
                    bound_top: 1,
                    bound_bottom: 2,
                    bound_left: 3,
                    bound_right: u32::MAX,
                },
                yaw: -90 << 16,
                pitch: 1,
                roll: 2,
            }),
            Tag::SphericalMapping(SphericalMapping::unrotated(SphericalProjection::Cubemap {
                layout: 0,
                padding: 4,
            })),
            Tag::SphericalMapping(SphericalMapping::unrotated(
                SphericalProjection::OmafCubemap,
            )),
            Tag::StereoMode(StereoMode::RightLeft),
        ]
        .into_iter()
        .collect();
        roundtrip(BusMessage::Tag {
            tags: tags.clone(),
            program: Some(7),
        });
        roundtrip(BusMessage::StreamTag {
            stream_id: "audio".into(),
            tags,
        });
        roundtrip(BusMessage::Warning(G2gError::Hardware(
            HardwareError::HttpTransport(HttpTransportFailure::Redirect),
        )));
        roundtrip(BusMessage::ElementError {
            element: "decoder0".into(),
            error: G2gError::PortCountMismatch {
                ports: 2,
                streams: 3,
            },
        });
        roundtrip(BusMessage::Level {
            element: "level0".into(),
            pts_ns: 5,
            peak_db: Vec::from([-1.5, f64::NEG_INFINITY]),
            rms_db: Vec::from([-3.0, f64::NEG_INFINITY]),
        });
        roundtrip(BusMessage::VideoCompare {
            element: "compare".into(),
            pts_ns: 6,
            distances: Vec::from([0.0, 12.0]),
        });
        roundtrip(BusMessage::ColorDetect {
            element: "detect".into(),
            pts_ns: 7,
            dominant_color: "tomato".into(),
            palette: Vec::from([[255, 99, 71], [1, 2, 3]]),
        });
        roundtrip(BusMessage::SourceRestart {
            element: "src".into(),
            role: Some(FallbackSourceRole::Fallback),
            status: SourceRestartStatus::Retrying,
            retries: 2,
            reason: Some(SourceRestartReason::Timeout),
        });
        roundtrip(BusMessage::Buffering {
            percent: 50,
            element: None,
        });
    }

    #[test]
    fn run_local_messages_do_not_encode() {
        assert_eq!(encode_bus_message(&BusMessage::Eos), Err(WireError::BadTag));
        let missing = BusMessage::Warning(G2gError::Hardware(HardwareError::MissingCodec("x")));
        assert_eq!(encode_bus_message(&missing), Err(WireError::BadTag));
    }

    #[test]
    fn a_huge_count_fails_without_reserving_memory() {
        let mut level = Vec::from([BUS_LEVEL]);
        level.extend_from_slice(&0u32.to_le_bytes());
        level.extend_from_slice(&0u64.to_le_bytes());
        level.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_bus_message(&level), Err(WireError::Truncated));
        assert_eq!(
            decode_bus_message(&[BUS_BUFFERING, 101, 0, 0, 0, 0, 0]),
            Err(WireError::BadTag)
        );
    }
}
