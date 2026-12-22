// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2888: the sphere rotation SEI sets the pose of the posted spherical mapping,
// and h265parse writes the projection and rotation SEI its properties ask for.

#![cfg(feature = "std")]

use g2g_core::{
    AsyncElement, Bus, PropError, PropValue, SphericalMapping, SphericalProjection, VideoCodec,
};
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::sei::{
    for_each_message, PAYLOAD_EQUIRECTANGULAR_PROJECTION, PAYLOAD_SPHERE_ROTATION,
};

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/projection_sei.rs"]
mod projection_sei;
use collect_sink::{feed_in_chunks, CollectSink};
use projection_sei::{
    frame, h265_caps, posted_projections, projection_sei, stream_with_projection_sei, Discard,
};

// the cancel flag 0, the persistence flag 1, then for the projection no guard band and its padding bit
const PROJECTION: [u8; 1] = [0b0100_0100];
const PERSISTENT_ROTATION: u8 = 0b0100_0000;
const CANCEL: u8 = 0b1000_0000;
const DEGREE: i32 = 1 << 16;
const UNROTATED: SphericalMapping =
    SphericalMapping::unrotated(SphericalProjection::WHOLE_EQUIRECTANGULAR);

fn rotation(yaw: i32, pitch: i32, roll: i32) -> Vec<u8> {
    let mut payload = vec![PERSISTENT_ROTATION];
    payload.extend([yaw, pitch, roll].iter().flat_map(|v| v.to_be_bytes()));
    projection_sei(PAYLOAD_SPHERE_ROTATION, &payload)
}

fn projection() -> Vec<u8> {
    projection_sei(PAYLOAD_EQUIRECTANGULAR_PROJECTION, &PROJECTION)
}

async fn posted(buffers: &[Vec<u8>]) -> Vec<SphericalMapping> {
    let (bus, handle) = Bus::new(16);
    let mut parse = H265Parse::new();
    parse.set_bus(handle);
    parse.configure_pipeline(&h265_caps()).unwrap();
    for buffer in buffers {
        parse
            .process(frame(buffer.clone()), &mut Discard)
            .await
            .unwrap();
    }
    posted_projections(&bus)
}

#[tokio::test]
async fn a_rotation_beside_the_projection_becomes_its_pose() {
    let access_unit = [projection(), rotation(30 * DEGREE, 0, 0)].concat();
    let turned = SphericalMapping {
        yaw: 30 * DEGREE,
        ..UNROTATED
    };
    assert_eq!(
        posted(&[access_unit.clone(), access_unit]).await,
        [turned],
        "posted once, with no unrotated mapping ahead of it"
    );
}

#[tokio::test]
async fn sei_pitch_turns_down_and_the_pose_pitch_turns_up() {
    let access_unit = [projection(), rotation(0, 10 * DEGREE, 0)].concat();
    let turned = SphericalMapping {
        pitch: -10 * DEGREE,
        ..UNROTATED
    };
    assert_eq!(posted(&[access_unit]).await, [turned]);
}

#[tokio::test]
async fn a_rotation_reaches_later_access_units_until_it_is_cancelled() {
    let turned = SphericalMapping {
        roll: 5 * DEGREE,
        ..UNROTATED
    };
    assert_eq!(
        posted(&[
            projection(),
            rotation(0, 0, 5 * DEGREE),
            projection(),
            projection_sei(PAYLOAD_SPHERE_ROTATION, &[CANCEL]),
        ])
        .await,
        [UNROTATED, turned, UNROTATED]
    );
}

#[tokio::test]
async fn a_rotation_with_no_projection_ahead_of_it_is_ignored() {
    assert_eq!(
        posted(&[rotation(30 * DEGREE, 0, 0), projection()]).await,
        [UNROTATED]
    );
}

#[tokio::test]
async fn a_new_sequence_drops_the_rotation_it_does_not_repeat() {
    let first = [projection(), rotation(30 * DEGREE, 0, 0)].concat();
    // the fixture opens with an IDR
    let sequence = stream_with_projection_sei(PAYLOAD_EQUIRECTANGULAR_PROJECTION, &PROJECTION, 1);
    let turned = SphericalMapping {
        yaw: 30 * DEGREE,
        ..UNROTATED
    };
    assert_eq!(posted(&[first, sequence]).await, [turned, UNROTATED]);
}

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h265_640x480_bframes.h265"
);

fn degrees(value: f64) -> PropValue {
    PropValue::Double(value)
}

#[tokio::test]
async fn written_messages_read_back_as_the_mapping_the_properties_set() {
    let mut writer = H265Parse::new();
    writer
        .set_property(
            "spherical-projection",
            PropValue::Str("equirectangular".into()),
        )
        .unwrap();
    writer.set_property("pose-yaw", degrees(30.0)).unwrap();
    writer.set_property("pose-pitch", degrees(-20.5)).unwrap();
    let set = SphericalMapping {
        yaw: 30 * DEGREE,
        pitch: -20 * DEGREE - DEGREE / 2,
        ..UNROTATED
    };
    let (bus, handle) = Bus::new(16);
    writer.set_bus(handle);
    writer.configure_pipeline(&h265_caps()).unwrap();
    let source = std::fs::read(FIXTURE).unwrap();
    let mut written = CollectSink::default();
    feed_in_chunks(&mut writer, &source, &mut written).await;
    assert_eq!(posted_projections(&bus), [set]);

    let access_units: Vec<Vec<u8>> = written
        .packets
        .iter()
        .filter_map(|packet| match packet {
            g2g_core::PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice().unwrap();
                let mut payloads = 0;
                for_each_message(bytes, VideoCodec::H265, |payload_type, _| {
                    payloads += usize::from(matches!(
                        payload_type,
                        PAYLOAD_EQUIRECTANGULAR_PROJECTION | PAYLOAD_SPHERE_ROTATION
                    ))
                });
                let expected = if frame.timing.keyframe { 2 } else { 0 };
                assert_eq!(payloads, expected, "both messages, on IRAP pictures only");
                Some(bytes.to_vec())
            }
            _ => None,
        })
        .collect();
    let read = posted(&access_units).await;
    assert_eq!(read.len(), 1);
    // the two angles are combined into the SEI's own order and back
    let apart = |a: i32, b: i32| a.abs_diff(b);
    assert_eq!(read[0].projection, set.projection);
    assert!(apart(read[0].yaw, set.yaw) <= 2, "{read:?}");
    assert!(apart(read[0].pitch, set.pitch) <= 2, "{read:?}");
    assert!(apart(read[0].roll, set.roll) <= 2, "{read:?}");
}

#[tokio::test]
async fn a_projection_the_stream_already_has_is_kept() {
    let mut writer = H265Parse::reframing();
    writer
        .set_property(
            "spherical-projection",
            PropValue::Str("omaf-cubemap".into()),
        )
        .unwrap();
    let (bus, handle) = Bus::new(16);
    writer.set_bus(handle);
    writer.configure_pipeline(&h265_caps()).unwrap();
    let stream = stream_with_projection_sei(PAYLOAD_EQUIRECTANGULAR_PROJECTION, &PROJECTION, 1);
    feed_in_chunks(&mut writer, &stream, &mut CollectSink::default()).await;
    assert_eq!(posted_projections(&bus), [UNROTATED]);
}

#[test]
fn a_pose_out_of_range_or_a_projection_with_no_sei_is_refused() {
    let mut writer = H265Parse::new();
    for (name, value) in [
        ("pose-pitch", degrees(90.5)),
        ("pose-yaw", degrees(f64::NAN)),
        ("spherical-projection", PropValue::Str("cubemap".into())),
    ] {
        assert_eq!(writer.set_property(name, value), Err(PropError::Value));
    }
    let mut h264 = g2g_plugins::h264parse::H264Parse::new();
    assert_eq!(
        h264.set_property("pose-yaw", degrees(1.0)),
        Err(PropError::Unknown)
    );
}
