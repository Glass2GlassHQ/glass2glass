// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2803: qtdemux reads the primary image item of a HEIF or AVIF file. The fixtures
// come from GPAC (`MP4Box -add-image`) and ffmpeg's avif muxer, wrapping the
// elementary streams checked in next to them.

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::Orientation;
use g2g_core::{
    Bus, BusMessage, ByteStreamEncoding, Caps, Dim, G2gError, MultiOutputElement, MultiOutputSink,
    PushOutcome, Tag, VideoCodec,
};
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};

#[path = "common/annexb.rs"]
mod annexb;
use annexb::nal_payloads;

const MP4BOX_HEIC: &[u8] = include_bytes!("fixtures/hevc_64x48_mp4box.heic");
const MP4BOX_ROTATED_HEIC: &[u8] = include_bytes!("fixtures/hevc_64x48_rotate90_mp4box.heic");
const HEIC_STILL: &[u8] = include_bytes!("fixtures/hevc_64x48_still.h265");
const FFMPEG_AVIF: &[u8] = include_bytes!("fixtures/av1_64x48_ffmpeg.avif");
const AVIF_STILL: &[u8] = include_bytes!("fixtures/av1_64x48_still.obu");
const ITEM_ID: u32 = 1;
const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;

#[derive(Default)]
struct PortTap {
    caps: Vec<Caps>,
    frames: Vec<Vec<u8>>,
}

impl MultiOutputSink for PortTap {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
            PipelinePacket::DataFrame(frame) => self.frames.push(
                frame
                    .domain
                    .as_system_slice()
                    .expect("system memory")
                    .to_vec(),
            ),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

struct Demuxed {
    tap: PortTap,
    tags: Vec<Tag>,
}

async fn demux(file: &[u8], codec: VideoCodec) -> Result<Demuxed, G2gError> {
    let port = Mp4Port {
        track_id: ITEM_ID,
        caps: Caps::CompressedVideo {
            codec,
            width: Dim::Any,
            height: Dim::Any,
            framerate: g2g_core::Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::AccessUnit,
        },
    };
    let (bus, handle) = Bus::new(16);
    let mut demux = Mp4DemuxN::new(vec![port]).with_bus(handle);
    demux.configure_pipeline(&Caps::ByteStream {
        encoding: ByteStreamEncoding::Mp4,
    })?;
    let mut tap = PortTap::default();
    let bytes = Frame::from_system_bytes(file.to_vec(), FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(bytes), &mut tap)
        .await?;
    demux.process(PipelinePacket::Eos, &mut tap).await?;
    let mut tags = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::StreamTag { tags: stream, .. } = message {
            tags.extend(stream.tags().iter().cloned());
        }
    }
    Ok(Demuxed { tap, tags })
}

fn picture_caps(caps: &Caps) -> (VideoCodec, Dim, Dim) {
    let Caps::CompressedVideo {
        codec,
        width,
        height,
        ..
    } = caps
    else {
        panic!("compressed video caps, got {caps:?}");
    };
    (*codec, width.clone(), height.clone())
}

#[tokio::test]
async fn heic_primary_item_comes_out_as_the_encoded_picture() {
    let demuxed = demux(MP4BOX_HEIC, VideoCodec::H265).await.expect("demux");
    let tap = demuxed.tap;
    assert_eq!(
        picture_caps(&tap.caps[0]),
        (VideoCodec::H265, Dim::Fixed(WIDTH), Dim::Fixed(HEIGHT))
    );
    assert_eq!(tap.frames.len(), 1);
    // the hvcC parameter sets lead the item's slices, as the encoder wrote them
    assert!(nal_payloads(&tap.frames[0]) == nal_payloads(HEIC_STILL));
    assert!(demuxed.tags.is_empty(), "no turn: {:?}", demuxed.tags);
}

#[tokio::test]
async fn avif_primary_item_comes_out_as_the_encoded_picture() {
    // the elementary stream opens with a temporal delimiter, which the item leaves out
    const TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0x00];
    let demuxed = demux(FFMPEG_AVIF, VideoCodec::Av1).await.expect("demux");
    let tap = demuxed.tap;
    assert_eq!(
        picture_caps(&tap.caps[0]),
        (VideoCodec::Av1, Dim::Fixed(WIDTH), Dim::Fixed(HEIGHT))
    );
    let obus = AVIF_STILL
        .strip_prefix(&TEMPORAL_DELIMITER)
        .expect("fixture opens with a temporal delimiter");
    assert!(tap.frames == [obus]);
}

#[tokio::test]
async fn irot_turns_into_an_image_orientation_tag() {
    let demuxed = demux(MP4BOX_ROTATED_HEIC, VideoCodec::H265)
        .await
        .expect("demux");
    // irot counts anticlockwise quarter turns
    assert_eq!(
        demuxed.tags,
        vec![Tag::ImageOrientation(Orientation::Rotate90Ccw)]
    );
    assert_eq!(demuxed.tap.frames.len(), 1);
    assert!(nal_payloads(&demuxed.tap.frames[0]) == nal_payloads(HEIC_STILL));
}

fn find(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("box present")
}

#[tokio::test]
async fn an_extent_past_the_end_of_the_file_fails_the_parse() {
    let mut file = MP4BOX_HEIC.to_vec();
    // MP4Box writes iloc version 0 with 4-byte lengths: the one extent's length ends the box
    let iloc = find(&file, b"iloc") - 4;
    let iloc_size = u32::from_be_bytes(file[iloc..iloc + 4].try_into().unwrap()) as usize;
    let length_at = iloc + iloc_size - 4;
    file[length_at..length_at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(demux(&file, VideoCodec::H265).await.is_err());
}

#[tokio::test]
async fn a_grid_primary_item_is_refused() {
    let mut file = MP4BOX_HEIC.to_vec();
    let item_type = find(&file, b"hvc1");
    file[item_type..item_type + 4].copy_from_slice(b"grid");
    assert!(demux(&file, VideoCodec::H265).await.is_err());
}

#[cfg(feature = "rav1d")]
#[tokio::test]
async fn bare_decodebin_decodes_an_avif() {
    use g2g_core::runtime::{parse_launch, run_graph};

    struct ZeroClock;
    impl g2g_core::PipelineClock for ZeroClock {
        fn now_ns(&self) -> u64 {
            0
        }
    }

    let path = std::env::temp_dir().join(format!("g2g-m2803-{}.avif", std::process::id()));
    std::fs::write(&path, FFMPEG_AVIF).unwrap();
    let line = format!(
        "filesrc location={} ! decodebin ! videoconvert ! fakesink",
        path.display()
    );
    let registry = g2g_plugins::registry::default_registry();
    let graph = parse_launch(&registry, &line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    let stats = run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
    std::fs::remove_file(&path).ok();
    assert_eq!(stats.frames_consumed, 1);
}
