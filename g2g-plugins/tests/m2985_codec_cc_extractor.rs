// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{AsyncElement, Caps, ClosedCaptionFormat, PipelineClock, VideoCodec};
use g2g_plugins::ccextract::CcExtract;
use g2g_plugins::cea::{write_cc_data, CcTriple};
use g2g_plugins::codecccextractor::H264CcExtractor;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::registry::default_registry;
use g2g_plugins::typefind::elementary_video_caps;

// tools/caption-fixtures.py, one byte pair of the caption on each displayed picture
const H264: &[u8] = include_bytes!("fixtures/h264_64x48_25fps_bframes_cea608_gst.h264");
const H265: &[u8] = include_bytes!("fixtures/h265_64x48_25fps_bframes_cea608_gst.h265");
const H264_UNCAPTIONED: &[u8] =
    include_bytes!("fixtures/h264_64x48_25fps_bframes_cea608_gst_uncaptioned.h264");
const CC_DATA: &[u8] = include_bytes!("fixtures/bframes_cea608_gst.cc_data");
const CAPTION: &str = "B-FRAMES ARE SHOWN IN ORDER";
const FRAME_COUNT: u64 = 50;
const FRAME_PERIOD_NS: u64 = 40_000_000;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

async fn run_on_file(codec: VideoCodec, stream: &[u8], extractor: &str, sink: &str) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!(
        "g2g-m2985-{}-{codec:?}-{extractor}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, output) = (dir.join("in"), dir.join("out"));
    std::fs::write(&input, stream).unwrap();
    let parser = if codec == VideoCodec::H264 {
        "h264parse"
    } else {
        "h265parse"
    };
    let line = format!(
        "filesrc location={} ! {parser} ! {extractor} ! {sink} location={}",
        input.display(),
        output.display()
    )
    .replace('\\', "/");
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
    let written = std::fs::read(&output).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    written
}

#[tokio::test]
async fn cc_data_leaves_in_display_order() {
    for (codec, stream, extractor) in [
        (VideoCodec::H264, H264, "h264ccextractor"),
        (VideoCodec::H265, H265, "h265ccextractor"),
    ] {
        assert_eq!(
            run_on_file(codec, stream, extractor, "filesink").await,
            CC_DATA,
            "{extractor}"
        );
    }
}

#[tokio::test]
async fn ccextract_reads_a_caption_spread_over_b_frames() {
    for (codec, stream) in [(VideoCodec::H264, H264), (VideoCodec::H265, H265)] {
        let cues = run_on_file(codec, stream, "ccextract", "srtenc ! filesink").await;
        let cues = String::from_utf8(cues).unwrap();
        assert!(cues.contains(CAPTION), "{codec:?}: {cues}");
        // the pictures the end of caption and erase commands are on, 22 and 36
        assert!(
            cues.contains("00:00:00,880 --> 00:00:01,440"),
            "{codec:?}: {cues}"
        );
    }
}

#[tokio::test]
async fn pictures_without_captions_leave_as_gaps_in_display_order() {
    let caps = elementary_video_caps(VideoCodec::H264);
    let mut parser = H264Parse::reframing();
    parser.configure_pipeline(&caps).unwrap();
    let mut access_units = CollectSink::default();
    feed_in_chunks(&mut parser, H264_UNCAPTIONED, &mut access_units).await;

    let mut extractor = H264CcExtractor::new();
    extractor.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    for packet in access_units.packets {
        extractor.process(packet, &mut sink).await.unwrap();
    }
    extractor
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();

    assert!(matches!(
        sink.packets[0],
        PipelinePacket::CapsChanged(Caps::ClosedCaption {
            format: ClosedCaptionFormat::Cea708
        })
    ));
    let gaps: Vec<u64> = sink.packets[1..]
        .iter()
        .map(|packet| match packet {
            PipelinePacket::Gap { pts_ns, .. } => *pts_ns,
            other => panic!("{other:?}"),
        })
        .collect();
    let displayed: Vec<u64> = (0..FRAME_COUNT).map(|n| n * FRAME_PERIOD_NS).collect();
    assert_eq!(gaps, displayed);
}

#[tokio::test]
async fn ccextract_reads_mpeg2_captions_in_display_order() {
    // sequence header of 720x480 at 30000/1001
    const SEQUENCE_HEADER: [u8; 8] = [0x00, 0x00, 0x01, 0xB3, 0x2D, 0x01, 0xE0, 0x24];
    const CC_USER_DATA: [u8; 10] = [0x00, 0x00, 0x01, 0xB2, b'G', b'A', b'9', b'4', 0x03, 0xC1];
    const FRAME_PERIOD_NS: u64 = 33_366_667;
    // resume caption loading, HELLO!, end of caption, erase displayed memory
    let pairs = [
        (0x14, 0x20),
        (b'H', b'E'),
        (b'L', b'L'),
        (b'O', b'!'),
        (0x14, 0x2F),
        (0, 0),
        (0x14, 0x2C),
    ];
    // I0 P3 B1 B2 P6 B4 B5
    let decode_order = [0, 3, 1, 2, 6, 4, 5];

    let mut extractor = CcExtract::new();
    extractor
        .configure_pipeline(&elementary_video_caps(VideoCodec::Mpeg2))
        .unwrap();
    let mut sink = CollectSink::default();
    for shown_at in decode_order {
        let cc_data = write_cc_data(&[CcTriple {
            cc_type: 0,
            b0: pairs[shown_at].0,
            b1: pairs[shown_at].1,
        }]);
        let access_unit = [&SEQUENCE_HEADER[..], &CC_USER_DATA, &[0xFF], &cc_data].concat();
        let timing = FrameTiming {
            pts_ns: shown_at as u64 * FRAME_PERIOD_NS,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(access_unit, timing, 0);
        extractor
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
    }
    extractor
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let cues: Vec<(u64, &[u8])> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                Some((frame.timing.pts_ns, frame.domain.as_system_slice()?))
            }
            _ => None,
        })
        .collect();
    assert_eq!(cues, [(4 * FRAME_PERIOD_NS, &b"HELLO!"[..])]);
}
