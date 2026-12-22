// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::PipelinePacket;
use g2g_core::meta::CaptionMeta;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{AsyncElement, PipelineClock, PropValue, VideoCodec};
use g2g_plugins::cea::parse_cc_data;
use g2g_plugins::codecccinserter::{H264CcInserter, H265CcInserter};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::registry::default_registry;
use g2g_plugins::typefind::elementary_video_caps;

// tools/caption-fixtures.py: the same encode before and after gst's inserter, one byte pair of the caption on each displayed picture
const H264: &[u8] = include_bytes!("fixtures/h264_64x48_25fps_bframes_cea608_gst.h264");
const H264_UNCAPTIONED: &[u8] =
    include_bytes!("fixtures/h264_64x48_25fps_bframes_cea608_gst_uncaptioned.h264");
const H265: &[u8] = include_bytes!("fixtures/h265_64x48_25fps_bframes_cea608_gst.h265");
const H265_UNCAPTIONED: &[u8] =
    include_bytes!("fixtures/h265_64x48_25fps_bframes_cea608_gst_uncaptioned.h265");
const CC_DATA: &[u8] = include_bytes!("fixtures/bframes_cea608_gst.cc_data");
const CC_DATA_BYTES_PER_PICTURE: usize = 3;
const FRAME_PERIOD_NS: u64 = 40_000_000;

// gst writes 0 for the reserved bit ahead of process_cc_data_flag, which A/53 sets to 1
fn with_reserved_bit_set(gst_stream: &[u8]) -> Vec<u8> {
    const GST_HEADER: &[u8; 6] = b"GA94\x03\x41";
    let mut stream = gst_stream.to_vec();
    for start in 0..stream.len() - GST_HEADER.len() {
        if stream[start..].starts_with(GST_HEADER) {
            stream[start + GST_HEADER.len() - 1] |= 0x80;
        }
    }
    stream
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// runs `stream` through `inserter` with the caption bytes of picture `picture_of(arrival, shown_at)` on each access unit
async fn insert<P: AsyncElement, I: AsyncElement>(
    codec: VideoCodec,
    mut parser: P,
    mut inserter: I,
    stream: &[u8],
    picture_of: impl Fn(usize, usize) -> usize,
) -> Vec<u8> {
    let caps = elementary_video_caps(codec);
    parser.configure_pipeline(&caps).unwrap();
    inserter.configure_pipeline(&caps).unwrap();
    let mut access_units = CollectSink::default();
    feed_in_chunks(&mut parser, stream, &mut access_units).await;

    let mut sink = CollectSink::default();
    let mut arrival = 0;
    for mut packet in access_units.packets {
        if let PipelinePacket::DataFrame(frame) = &mut packet {
            let shown_at = (frame.timing.pts_ns / FRAME_PERIOD_NS) as usize;
            let start = picture_of(arrival, shown_at) * CC_DATA_BYTES_PER_PICTURE;
            let mut captions = CaptionMeta::new();
            for triple in parse_cc_data(&CC_DATA[start..start + CC_DATA_BYTES_PER_PICTURE]) {
                captions.push(triple.into());
            }
            frame.meta.attach(captions);
            arrival += 1;
        }
        inserter.process(packet, &mut sink).await.unwrap();
    }
    inserter
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .concat()
}

fn display_order<I: AsyncElement>(mut inserter: I) -> I {
    inserter
        .set_property("caption-meta-order", PropValue::Str("display".into()))
        .unwrap();
    inserter
}

#[tokio::test]
async fn both_meta_orders_write_the_stream_gst_writes() {
    let (h264, h265) = (with_reserved_bit_set(H264), with_reserved_bit_set(H265));
    let own = |_, shown_at| shown_at;
    let queued = |arrival, _| arrival;
    let codec = VideoCodec::H264;
    let (parser, inserter) = (H264Parse::reframing, H264CcInserter::new);
    let decode = insert(codec, parser(), inserter(), H264_UNCAPTIONED, own).await;
    assert!(decode == h264, "H.264 decode order");
    let reordering = display_order(inserter());
    let display = insert(codec, parser(), reordering, H264_UNCAPTIONED, queued).await;
    assert!(display == h264, "H.264 display order");

    let codec = VideoCodec::H265;
    let (parser, inserter) = (H265Parse::reframing, H265CcInserter::new);
    let decode = insert(codec, parser(), inserter(), H265_UNCAPTIONED, own).await;
    assert!(decode == h265, "H.265 decode order");
    let reordering = display_order(inserter());
    let display = insert(codec, parser(), reordering, H265_UNCAPTIONED, queued).await;
    assert!(display == h265, "H.265 display order");
}

async fn run(line: &str) {
    let line = line.replace('\\', "/");
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
}

#[tokio::test]
async fn captions_the_parser_read_are_replaced_not_doubled() {
    let dir = std::env::temp_dir().join(format!("g2g-m2986-replace-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (codec, stream) in [("h264", H264), ("h265", H265)] {
        let stream = with_reserved_bit_set(stream);
        let (input, output) = (dir.join(format!("in.{codec}")), dir.join("out"));
        std::fs::write(&input, &stream).unwrap();
        run(&format!(
            "filesrc location={} ! {codec}parse ! {codec}ccinserter ! filesink location={}",
            input.display(),
            output.display()
        ))
        .await;
        assert!(std::fs::read(&output).unwrap() == stream, "{codec}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn ccinsert_spreads_a_cue_over_b_frames_in_display_order() {
    let dir = std::env::temp_dir().join(format!("g2g-m2986-cue-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cue = dir.join("cue.srt");
    std::fs::write(&cue, "1\n00:00:00,200 --> 00:00:01,600\nWRITTEN IN ORDER\n").unwrap();
    for (codec, stream) in [("h264", H264_UNCAPTIONED), ("h265", H265_UNCAPTIONED)] {
        let (input, output) = (dir.join(format!("in.{codec}")), dir.join("out.srt"));
        std::fs::write(&input, stream).unwrap();
        run(&format!(
            "filesrc location={} ! {codec}parse ! c. subtitlesrc location={} ! subparse ! c. \
             ccinsert name=c ! ccextract ! srtenc ! filesink location={}",
            input.display(),
            cue.display(),
            output.display()
        ))
        .await;
        let read_back = std::fs::read_to_string(&output).unwrap();
        assert!(
            read_back.contains("WRITTEN IN ORDER"),
            "{codec}: {read_back}"
        );
        // the erase is on the first picture at or after the cue's end
        assert!(
            read_back.contains("--> 00:00:01,600"),
            "{codec}: {read_back}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
