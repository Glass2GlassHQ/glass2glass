// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2889: a Matroska track's StereoMode and Projection elements are its stereo
// and spherical mapping tags, read from ffmpeg's files and written as ffmpeg does.

#![cfg(feature = "std")]

use g2g_core::frame::PipelinePacket;
use g2g_core::{
    AsyncElement, Caps, Dim, Frame, FrameTiming, MultiInputElement, PropValue, Rate,
    SphericalMapping, SphericalProjection, StereoMode, Tag, TagList, VideoCodec,
};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::matroska::MatroskaDemuxer;
use g2g_plugins::mkvmuxn::MkvMuxN;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const EQUIRECTANGULAR_FFMPEG: &[u8] =
    include_bytes!("fixtures/equirectangular_top_bottom_ffmpeg.mkv");
const CUBEMAP_FFMPEG: &[u8] = include_bytes!("fixtures/cubemap_left_right_ffmpeg.mkv");
const H264_STREAM: &[u8] = include_bytes!("fixtures/h264_64x48_bframes.h264");

// the pose and bounds spherical-video-fixtures.sh sets
const EQUIRECTANGULAR: SphericalMapping = SphericalMapping {
    projection: SphericalProjection::Equirectangular {
        bound_top: 0x4000_0000,
        bound_bottom: 0x2000_0000,
        bound_left: 0x1000_0000,
        bound_right: 0x0800_0000,
    },
    yaw: 90 << 16,
    pitch: -20 << 16,
    roll: 1 << 16,
};
const CUBEMAP: SphericalMapping = SphericalMapping::unrotated(SphericalProjection::Cubemap {
    layout: 0,
    padding: 4,
});

const PROJECTION_ID: [u8; 2] = [0x76, 0x70];

// ffmpeg also writes the undetermined language
fn video_track_tags(file: &[u8]) -> Vec<Tag> {
    let mut demuxer = MatroskaDemuxer::new();
    demuxer.push_data(file);
    demuxer
        .track_entry_tags()
        .iter()
        .flat_map(|(_, tags)| tags.tags().iter().cloned())
        .filter(|tag| !matches!(tag, Tag::Language(_)))
        .collect()
}

// the Projection element, whose size takes one byte
fn projection_element(file: &[u8]) -> Option<&[u8]> {
    let at = file.windows(2).position(|id| id == PROJECTION_ID)?;
    let body_len = usize::from(file[at + 2] & 0x7F);
    Some(&file[at..at + 3 + body_len])
}

async fn mux(mut muxer: MkvMuxN) -> Vec<u8> {
    let caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    let mut parser = H264Parse::reframing();
    parser.configure_pipeline(&caps).unwrap();
    let mut parsed = CollectSink::default();
    let stream = Frame::from_system_bytes(H264_STREAM.to_vec(), FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(stream), PipelinePacket::Eos] {
        parser.process(packet, &mut parsed).await.unwrap();
    }
    muxer.configure_pipeline(0, &caps).unwrap();
    let mut written = CollectSink::default();
    for packet in parsed.packets.into_iter().chain([PipelinePacket::Eos]) {
        if matches!(packet, PipelinePacket::DataFrame(_) | PipelinePacket::Eos) {
            muxer.process(0, packet, &mut written).await.unwrap();
        }
    }
    written
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .flatten()
        .copied()
        .collect()
}

fn tag_list(tags: &[Tag]) -> TagList {
    tags.iter().cloned().collect()
}

#[test]
fn ffmpeg_files_read_as_stereo_and_spherical_tags() {
    assert_eq!(
        video_track_tags(EQUIRECTANGULAR_FFMPEG),
        [
            Tag::StereoMode(StereoMode::TopBottom),
            Tag::SphericalMapping(EQUIRECTANGULAR)
        ]
    );
    assert_eq!(
        video_track_tags(CUBEMAP_FFMPEG),
        [
            Tag::StereoMode(StereoMode::LeftRight),
            Tag::SphericalMapping(CUBEMAP)
        ]
    );
}

#[tokio::test]
async fn a_written_projection_is_ffmpegs_byte_for_byte() {
    for (reference, mapping, stereo) in [
        (
            EQUIRECTANGULAR_FFMPEG,
            EQUIRECTANGULAR,
            StereoMode::RightLeft,
        ),
        (CUBEMAP_FFMPEG, CUBEMAP, StereoMode::Mono),
    ] {
        let tags = [Tag::StereoMode(stereo), Tag::SphericalMapping(mapping)];
        let file = mux(MkvMuxN::new(1).with_track_tags(0, tag_list(&tags))).await;
        assert_eq!(
            projection_element(&file).expect("a Projection element"),
            projection_element(reference).unwrap()
        );
        assert_eq!(video_track_tags(&file), tags);
        assert!(
            !file
                .windows(9)
                .any(|w| w.eq_ignore_ascii_case(b"spherical")),
            "the tags are not repeated in the Tags element"
        );
    }
}

#[tokio::test]
async fn the_tags_property_reaches_the_video_track() {
    let mut muxer = MkvMuxN::new(1);
    let text = "spherical-mapping=equirectangular,stereo-mode=left-right,title=Ride";
    muxer
        .set_property("tags", PropValue::Str(text.into()))
        .unwrap();
    assert_eq!(
        muxer.get_property("tags"),
        Some(PropValue::Str(text.into()))
    );
    let file = mux(muxer).await;
    assert_eq!(
        video_track_tags(&file),
        [
            Tag::StereoMode(StereoMode::LeftRight),
            Tag::SphericalMapping(SphericalMapping::unrotated(
                SphericalProjection::WHOLE_EQUIRECTANGULAR
            ))
        ]
    );
    let mut demuxer = MatroskaDemuxer::new();
    demuxer.push_data(&file);
    assert!(demuxer.tags().tags().contains(&Tag::Title("Ride".into())));
}

#[tokio::test]
async fn a_projection_matroska_has_no_type_for_is_left_out() {
    let omaf = SphericalMapping::unrotated(SphericalProjection::OmafCubemap);
    let tags = tag_list(&[Tag::SphericalMapping(omaf)]);
    let file = mux(MkvMuxN::new(1).with_track_tags(0, tags)).await;
    assert!(projection_element(&file).is_none());
}

#[test]
fn malformed_projections_are_ignored() {
    let private_size_at = EQUIRECTANGULAR_FFMPEG
        .windows(3)
        .position(|w| w == [0x76, 0x72, 0x94])
        .unwrap();
    let mut unknown_version = EQUIRECTANGULAR_FFMPEG.to_vec();
    unknown_version[private_size_at + 3] = 1;
    // bounds that leave nothing of the picture between them
    let mut no_picture = EQUIRECTANGULAR_FFMPEG.to_vec();
    no_picture[private_size_at + 7..private_size_at + 15].fill(0xFF);
    for file in [unknown_version, no_picture] {
        assert_eq!(
            video_track_tags(&file),
            [Tag::StereoMode(StereoMode::TopBottom)]
        );
    }
}
