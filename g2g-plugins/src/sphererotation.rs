// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::ToString;
use alloc::vec::Vec;

use g2g_core::{
    PropError, PropKind, PropValue, PropertySpec, SphericalMapping, SphericalProjection, Tag,
    VideoCodec,
};

use crate::bereader::be_u32;
use crate::sei::{
    build_sei_nal, PAYLOAD_CUBEMAP_PROJECTION, PAYLOAD_EQUIRECTANGULAR_PROJECTION,
    PAYLOAD_SPHERE_ROTATION,
};

const UNITS_PER_DEGREE: f64 = 65536.0;
const HALF_TURN: i32 = 180 << 16;
const QUARTER_TURN: i32 = 90 << 16;
const CANCEL_FLAG: u8 = 0x80;
const PERSISTENCE_FLAG: u8 = 0x40;

// degrees in 16.16 fixed point, as a `SphericalMapping` stores its pose
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SphericalPose {
    pub yaw: i32,
    pub pitch: i32,
    pub roll: i32,
}

impl SphericalPose {
    pub(crate) fn of(mapping: &SphericalMapping) -> Self {
        Self {
            yaw: mapping.yaw,
            pitch: mapping.pitch,
            roll: mapping.roll,
        }
    }

    pub(crate) fn applied_to(self, mapping: SphericalMapping) -> SphericalMapping {
        SphericalMapping {
            projection: mapping.projection,
            yaw: self.yaw,
            pitch: self.pitch,
            roll: self.roll,
        }
    }

    // H.265 D.3.41.3 turns about fixed axes with pitch positive downwards, prhd turns about the turned axes with pitch positive upwards
    fn from_fixed_axis_angles(angles: Angles) -> Self {
        let turned = reverse_rotation_order(Angles {
            about_up: -angles.about_up,
            about_side: -angles.about_side,
            about_forward: -angles.about_forward,
        });
        Self {
            yaw: fixed_point(-turned.about_up),
            pitch: fixed_point(turned.about_side),
            roll: fixed_point(-turned.about_forward),
        }
    }

    fn fixed_axis_angles(self) -> Angles {
        reverse_rotation_order(Angles {
            about_up: radians(self.yaw),
            about_side: -radians(self.pitch),
            about_forward: radians(self.roll),
        })
    }
}

// radians about the z (up), y (left) and x (forward) axes of H.265 D.3.41.3
#[derive(Debug, Clone, Copy)]
struct Angles {
    about_up: f64,
    about_side: f64,
    about_forward: f64,
}

fn radians(fixed_point: i32) -> f64 {
    (f64::from(fixed_point) / UNITS_PER_DEGREE).to_radians()
}

fn fixed_point(radians: f64) -> i32 {
    (radians.to_degrees() * UNITS_PER_DEGREE).round() as i32
}

// the angles of Rx * Ry * Rz that give the same rotation as `angles` do in Rz * Ry * Rx
fn reverse_rotation_order(angles: Angles) -> Angles {
    const POLE_COSINE: f64 = 1e-9;
    let (sin_z, cos_z) = angles.about_up.sin_cos();
    let (sin_y, cos_y) = angles.about_side.sin_cos();
    let (sin_x, cos_x) = angles.about_forward.sin_cos();
    let forward_x = cos_z * cos_y;
    let forward_y = sin_z * cos_y;
    let left_x = cos_z * sin_y * sin_x - sin_z * cos_x;
    let left_y = sin_z * sin_y * sin_x + cos_z * cos_x;
    let up_x = cos_z * sin_y * cos_x + sin_z * sin_x;
    let up_y = sin_z * sin_y * cos_x - cos_z * sin_x;
    let up_z = cos_y * cos_x;
    let about_side = up_x.clamp(-1.0, 1.0).asin();
    // at a pole the other two turns share an axis, so one takes both
    if up_y.hypot(up_z) < POLE_COSINE {
        return Angles {
            about_up: forward_y.atan2(left_y),
            about_side,
            about_forward: 0.0,
        };
    }
    Angles {
        about_up: (-left_x).atan2(forward_x),
        about_side,
        about_forward: (-up_y).atan2(up_z),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationUpdate {
    Rotated(SphericalPose),
    Cancelled,
}

pub(crate) fn parse_sphere_rotation(payload: &[u8]) -> Option<RotationUpdate> {
    if payload.first()? & CANCEL_FLAG != 0 {
        return Some(RotationUpdate::Cancelled);
    }
    let angle = |at: usize, limit: i32| {
        be_u32(payload, at)
            .map(|bits| bits as i32)
            .filter(|angle| (-limit..=limit).contains(angle))
    };
    Some(RotationUpdate::Rotated(
        SphericalPose::from_fixed_axis_angles(Angles {
            about_up: radians(angle(1, HALF_TURN)?),
            about_side: radians(angle(5, QUARTER_TURN)?),
            about_forward: radians(angle(9, HALF_TURN)?),
        }),
    ))
}

fn sphere_rotation_payload(pose: SphericalPose) -> Vec<u8> {
    let angles = pose.fixed_axis_angles();
    // yaw_rotation and roll_rotation stop one unit short of a half turn
    let below_half_turn = |radians: f64| fixed_point(radians).min(HALF_TURN - 1);
    let fields = [
        below_half_turn(angles.about_up),
        fixed_point(angles.about_side),
        below_half_turn(angles.about_forward),
    ];
    let mut payload = Vec::from([PERSISTENCE_FLAG]);
    payload.extend(fields.iter().flat_map(|field| field.to_be_bytes()));
    payload
}

const NO_PROJECTION: &str = "none";

pub(crate) const PROJECTION_PROPERTY: PropertySpec = PropertySpec::new(
    "spherical-projection",
    PropKind::Str,
    "projection SEI to write on every IRAP picture that has none",
)
.with_enum_values("none | equirectangular | omaf-cubemap")
.with_default(NO_PROJECTION);
pub(crate) const POSE_YAW_PROPERTY: PropertySpec = PropertySpec::new(
    "pose-yaw",
    PropKind::Double,
    "degrees the sphere rotation SEI beside a written projection turns the picture to the left",
)
.with_range("-180", "180")
.with_default("0");
pub(crate) const POSE_PITCH_PROPERTY: PropertySpec = PropertySpec::new(
    "pose-pitch",
    PropKind::Double,
    "degrees the sphere rotation SEI beside a written projection turns the picture up",
)
.with_range("-90", "90")
.with_default("0");
pub(crate) const POSE_ROLL_PROPERTY: PropertySpec = PropertySpec::new(
    "pose-roll",
    PropKind::Double,
    "degrees the sphere rotation SEI beside a written projection turns the picture clockwise",
)
.with_range("-180", "180")
.with_default("0");

#[derive(Debug, Default)]
pub(crate) struct ProjectionSeiWriter {
    projection: Option<SphericalProjection>,
    pose: SphericalPose,
}

impl ProjectionSeiWriter {
    pub(crate) fn mapping(&self) -> Option<SphericalMapping> {
        self.projection.map(|projection| {
            self.pose
                .applied_to(SphericalMapping::unrotated(projection))
        })
    }

    // `None` for a name this writer has no property for
    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        if name == PROJECTION_PROPERTY.name {
            return Some(self.set_projection(value));
        }
        let limit = if name == POSE_PITCH_PROPERTY.name {
            QUARTER_TURN
        } else {
            HALF_TURN
        };
        let angle = self.pose_angle(name)?;
        let Some(degrees) = value.as_double() else {
            return Some(Err(PropError::Type));
        };
        let turned = (degrees * UNITS_PER_DEGREE).round();
        if !(-f64::from(limit)..=f64::from(limit)).contains(&turned) {
            return Some(Err(PropError::Value));
        }
        *angle = turned as i32;
        Some(Ok(()))
    }

    fn set_projection(&mut self, value: &PropValue) -> Result<(), PropError> {
        let name = value.as_str().ok_or(PropError::Type)?;
        if name == NO_PROJECTION {
            self.projection = None;
            return Ok(());
        }
        let Tag::SphericalMapping(mapping) = Tag::from_key_value(Tag::SPHERICAL_MAPPING, name)
        else {
            return Err(PropError::Value);
        };
        projection_message(mapping.projection).ok_or(PropError::Value)?;
        self.projection = Some(mapping.projection);
        Ok(())
    }

    fn pose_angle(&mut self, name: &str) -> Option<&mut i32> {
        [
            (POSE_YAW_PROPERTY.name, &mut self.pose.yaw),
            (POSE_PITCH_PROPERTY.name, &mut self.pose.pitch),
            (POSE_ROLL_PROPERTY.name, &mut self.pose.roll),
        ]
        .into_iter()
        .find_map(|(property, angle)| (property == name).then_some(angle))
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        let degrees = |angle: i32| Some(PropValue::Double(f64::from(angle) / UNITS_PER_DEGREE));
        match name {
            _ if name == PROJECTION_PROPERTY.name => {
                let projection = self.projection.map(|projection| {
                    Tag::SphericalMapping(SphericalMapping::unrotated(projection))
                        .value_string()
                        .to_string()
                });
                Some(PropValue::Str(
                    projection.unwrap_or_else(|| NO_PROJECTION.to_string()),
                ))
            }
            _ if name == POSE_YAW_PROPERTY.name => degrees(self.pose.yaw),
            _ if name == POSE_PITCH_PROPERTY.name => degrees(self.pose.pitch),
            _ if name == POSE_ROLL_PROPERTY.name => degrees(self.pose.roll),
            _ => None,
        }
    }
}

// the payload type and the persistent message, its flags followed by the padding bit
fn projection_message(projection: SphericalProjection) -> Option<(usize, u8)> {
    const EQUIRECTANGULAR_WITHOUT_GUARD_BANDS: u8 = PERSISTENCE_FLAG | 0b0000_0100;
    const CUBEMAP: u8 = PERSISTENCE_FLAG | 0b0010_0000;
    match projection {
        SphericalProjection::WHOLE_EQUIRECTANGULAR => Some((
            PAYLOAD_EQUIRECTANGULAR_PROJECTION,
            EQUIRECTANGULAR_WITHOUT_GUARD_BANDS,
        )),
        SphericalProjection::OmafCubemap => Some((PAYLOAD_CUBEMAP_PROJECTION, CUBEMAP)),
        _ => None,
    }
}

pub(crate) fn projection_sei_nals(mapping: &SphericalMapping, codec: VideoCodec) -> Vec<Vec<u8>> {
    let Some((payload_type, message)) = projection_message(mapping.projection) else {
        return Vec::new();
    };
    let mut nals = Vec::from([build_sei_nal(payload_type, &[message], codec)]);
    let pose = SphericalPose::of(mapping);
    if pose != SphericalPose::default() {
        nals.push(build_sei_nal(
            PAYLOAD_SPHERE_ROTATION,
            &sphere_rotation_payload(pose),
            codec,
        ));
    }
    nals
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEGREE: i32 = 1 << 16;

    fn payload(yaw: i32, pitch: i32, roll: i32) -> Vec<u8> {
        let mut bytes = Vec::from([PERSISTENCE_FLAG]);
        bytes.extend([yaw, pitch, roll].iter().flat_map(|v| v.to_be_bytes()));
        bytes
    }

    // H.265 (D-58) as corrected by H.274 (44), the direction a point of the picture turns to
    fn rotated_by_sei(payload: &[u8], point: [f64; 3]) -> [f64; 3] {
        let angle = |at: usize| radians(be_u32(payload, at).unwrap() as i32);
        let (sa, ca) = angle(1).sin_cos();
        let (sb, cb) = angle(5).sin_cos();
        let (sg, cg) = angle(9).sin_cos();
        let [x, y, z] = point;
        [
            cb * ca * x - cb * sa * y + sb * z,
            (cg * sa + sg * sb * ca) * x + (cg * ca - sg * sb * sa) * y - sg * cb * z,
            (sg * sa - cg * sb * ca) * x + (sg * ca + cg * sb * sa) * y + cg * cb * z,
        ]
    }

    // the roll first, then the pitch, then the yaw, each about a fixed axis, is prhd's yaw, pitch, roll about turned ones
    fn rotated_by_pose(pose: SphericalPose, point: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = point;
        let (sin, cos) = radians(pose.roll).sin_cos();
        let (y, z) = (cos * y - sin * z, sin * y + cos * z);
        let (sin, cos) = radians(pose.pitch).sin_cos();
        let (x, z) = (cos * x - sin * z, sin * x + cos * z);
        let (sin, cos) = radians(pose.yaw).sin_cos();
        [cos * x - sin * y, sin * x + cos * y, z]
    }

    fn assert_same_rotation(payload: &[u8], pose: SphericalPose) {
        for point in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let by_sei = rotated_by_sei(payload, point);
            let by_pose = rotated_by_pose(pose, point);
            for (sei, pose) in by_sei.iter().zip(by_pose) {
                assert!((sei - pose).abs() < 1e-5, "{by_sei:?} is not {by_pose:?}");
            }
        }
    }

    const POSES: [[i32; 3]; 7] = [
        [30, 0, 0],
        [0, 20, 0],
        [0, 0, -45],
        [30, 20, -45],
        [-170, 60, 100],
        [40, 90, 25],
        [40, -90, 25],
    ];

    #[test]
    fn the_pose_turns_the_picture_as_the_sei_does() {
        for [yaw, pitch, roll] in POSES {
            let payload = payload(yaw * DEGREE, pitch * DEGREE, roll * DEGREE);
            let Some(RotationUpdate::Rotated(pose)) = parse_sphere_rotation(&payload) else {
                panic!("the message rotates");
            };
            assert_same_rotation(&payload, pose);
        }
    }

    #[test]
    fn a_written_sei_turns_the_picture_as_its_pose_does() {
        for [yaw, pitch, roll] in POSES {
            let pose = SphericalPose {
                yaw: yaw * DEGREE,
                pitch: pitch * DEGREE,
                roll: roll * DEGREE,
            };
            assert_same_rotation(&sphere_rotation_payload(pose), pose);
        }
    }

    #[test]
    fn a_turn_about_one_axis_keeps_its_exact_angle() {
        let parsed = parse_sphere_rotation(&payload(12_345, 0, 0));
        let yaw_only = SphericalPose {
            yaw: 12_345,
            ..SphericalPose::default()
        };
        assert_eq!(parsed, Some(RotationUpdate::Rotated(yaw_only)));
        let parsed = parse_sphere_rotation(&payload(0, 12_345, 0));
        let pitch_only = SphericalPose {
            pitch: -12_345,
            ..SphericalPose::default()
        };
        assert_eq!(parsed, Some(RotationUpdate::Rotated(pitch_only)));
    }

    #[test]
    fn short_or_out_of_range_messages_are_refused() {
        assert_eq!(parse_sphere_rotation(&[]), None);
        assert_eq!(parse_sphere_rotation(&payload(0, 0, 0)[..12]), None);
        assert_eq!(
            parse_sphere_rotation(&payload(0, QUARTER_TURN + 1, 0)),
            None
        );
        assert_eq!(parse_sphere_rotation(&payload(i32::MIN, 0, 0)), None);
        assert_eq!(
            parse_sphere_rotation(&[CANCEL_FLAG]),
            Some(RotationUpdate::Cancelled)
        );
    }
}
