// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/ffprobe_tool.rs"]
mod ffprobe_tool;
#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use std::process::Command;

use ffprobe_tool::have_ffprobe;
use g2g_core::fanout::MultiOutputSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    Bus, BusMessage, ByteStreamEncoding, Caps, Dim, G2gError, MultiInputElement,
    MultiOutputElement, OutputSink, PushOutcome, Rate, SphericalMapping, SphericalProjection,
    StereoMode, Tag, TagList, VideoCodec,
};
use g2g_launch::written_bytes;
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;

// the pose and bounds spherical-video-fixtures.sh passes to GPAC
const GPAC_EQUIRECTANGULAR: SphericalMapping = SphericalMapping {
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
const GPAC_CUBEMAP: SphericalMapping = SphericalMapping::unrotated(SphericalProjection::Cubemap {
    layout: 0,
    padding: 4,
});

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize;
        let kind: [u8; 4] = data.get(at + 4..at + 8)?.try_into().ok()?;
        let payload = data.get(at + 8..at + size)?;
        at += size;
        Some((kind, payload))
    })
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
    boxes(data)
        .find(|(found, _)| found == kind)
        .unwrap_or_else(|| panic!("no {} box", kind.escape_ascii()))
        .1
}

// the first video track's st3d and sv3d payloads
fn spherical_boxes(file: &[u8]) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let stbl = [b"trak", b"mdia", b"minf", b"stbl"]
        .iter()
        .fold(child(file, b"moov"), |parent, kind| child(parent, kind));
    // stsd's version, flags and entry count, then the entries
    let (_, entry) = boxes(&child(stbl, b"stsd")[8..])
        .next()
        .expect("a sample entry");
    // a visual sample entry's fixed fields take 78 bytes ahead of its child boxes
    let payload = |kind: &[u8; 4]| {
        boxes(&entry[78..])
            .find(|(found, _)| found == kind)
            .map(|(_, payload)| payload.to_vec())
    };
    (payload(b"st3d"), payload(b"sv3d"))
}

#[derive(Default)]
struct Collect {
    bytes: Vec<u8>,
}
impl OutputSink for Collect {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.bytes
                .extend_from_slice(frame.domain.as_system_slice().expect("system memory"));
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

struct Discard {
    ports: usize,
}
impl MultiOutputSink for Discard {
    fn port_count(&self) -> usize {
        self.ports
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        packet_slot.take();
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn frame(bytes: Vec<u8>) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
}

// the tags qtdemux posts for the first track
async fn video_track_tags(file: &[u8]) -> Vec<Tag> {
    let ports: Vec<Mp4Port> = forwardable_streams(file)
        .into_iter()
        .map(|stream| Mp4Port {
            track_id: stream.track_id,
            caps: stream.caps,
        })
        .collect();
    let (bus, handle) = Bus::new(16);
    let mut sink = Discard { ports: ports.len() };
    let mut demux = Mp4DemuxN::new(ports).with_bus(handle);
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .expect("configure");
    demux
        .process(frame(file.to_vec()), &mut sink)
        .await
        .expect("demux");
    demux
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("demux eos");
    let mut tags = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::StreamTag {
            stream_id,
            tags: list,
        } = message
        {
            if stream_id == "mp4-track-1" {
                tags.extend(list.tags().iter().cloned());
            }
        }
    }
    tags
}

async fn mux_h264_with(tags: TagList) -> Vec<u8> {
    let sps = [0x67u8, 0x42, 0x00, 0x1e, 0x88];
    let pps = [0x68u8, 0xce, 0x3c, 0x80];
    let idr = [0x65u8, 0x88, 0x84, 0x00];
    let mut access_unit = Vec::new();
    for nal in [&sps[..], &pps, &idr] {
        access_unit.extend_from_slice(&[0, 0, 0, 1]);
        access_unit.extend_from_slice(nal);
    }
    let mut mux = Mp4MuxN::new(1)
        .with_fragmented(false)
        .with_track_tags(0, tags);
    let caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(64),
        height: Dim::Fixed(32),
        framerate: Rate::Fixed(10 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    mux.configure_pipeline(0, &caps).unwrap();
    let mut sink = Collect::default();
    mux.process(0, frame(access_unit), &mut sink).await.unwrap();
    mux.process(0, PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    sink.bytes
}

#[tokio::test]
async fn we_read_gpacs_boxes_and_write_the_same_bytes_back() {
    for (gpac_file, mapping, mode) in [
        (
            "equirectangular_top_bottom_gpac.mp4",
            GPAC_EQUIRECTANGULAR,
            StereoMode::TopBottom,
        ),
        (
            "cubemap_left_right_gpac.mp4",
            GPAC_CUBEMAP,
            StereoMode::LeftRight,
        ),
    ] {
        let gpac = std::fs::read(fixture(gpac_file)).unwrap();
        let tags = video_track_tags(&gpac).await;
        assert!(
            tags.contains(&Tag::SphericalMapping(mapping)),
            "{gpac_file}: {tags:?}"
        );
        assert!(
            tags.contains(&Tag::StereoMode(mode)),
            "{gpac_file}: {tags:?}"
        );
        let ours = mux_h264_with(tags.into_iter().collect()).await;
        assert_eq!(
            spherical_boxes(&ours),
            spherical_boxes(&gpac),
            "{gpac_file}"
        );
    }
}

#[tokio::test]
async fn an_equirectangular_box_that_crops_the_whole_picture_is_ignored() {
    let mut file = std::fs::read(fixture("equirectangular_top_bottom_gpac.mp4")).unwrap();
    let equi = file
        .windows(4)
        .position(|window| window == b"equi")
        .expect("an equi box");
    // the equi type, then version and flags, then the top bound
    let bound_top = equi + 8;
    file[bound_top..bound_top + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    let tags = video_track_tags(&file).await;
    assert!(
        !tags
            .iter()
            .any(|tag| matches!(tag, Tag::SphericalMapping(_))),
        "{tags:?}"
    );
    assert!(tags.contains(&Tag::StereoMode(StereoMode::TopBottom)));
}

#[tokio::test]
async fn the_tags_property_marks_a_launch_line_recording() {
    let file = written_bytes(
        &format!(
            "filesrc location={} ! h264parse ! mp4mux fragmented=false \
             tags=spherical-mapping=equirectangular,stereo-mode=top-bottom",
            fixture("h264_320x180.h264")
        ),
        "m2840_launch.mp4",
    );
    let tags = video_track_tags(&file).await;
    assert!(
        tags.contains(&Tag::SphericalMapping(SphericalMapping::unrotated(
            SphericalProjection::WHOLE_EQUIRECTANGULAR
        ))),
        "{tags:?}"
    );
    assert!(tags.contains(&Tag::StereoMode(StereoMode::TopBottom)));
    if !have_ffprobe() {
        eprintln!("skipping the ffprobe leg: needs ffprobe");
        return;
    }
    let path = format!("{}/m2840_launch.mp4", env!("CARGO_TARGET_TMPDIR"));
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams"])
        .arg(&path)
        .output()
        .expect("ffprobe starts");
    let report = String::from_utf8_lossy(&output.stdout);
    for line in ["projection=equirectangular", "type=top and bottom"] {
        assert!(report.contains(line), "{line} missing from {report}");
    }
}
