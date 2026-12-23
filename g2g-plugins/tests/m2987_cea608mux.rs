// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/scripted_source.rs"]
mod scripted_source;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph, SourceFactory};
use g2g_core::{Caps, ClosedCaptionFormat, MultiInputElement, PipelineClock, PropError, PropValue};
use g2g_plugins::cea608mux::Cea608Mux;
use g2g_plugins::registry::default_registry;
use scripted_source::ScriptedSource;

const RAW: Caps = Caps::ClosedCaption {
    format: ClosedCaptionFormat::Cea608Raw,
};
const FIELD_1: usize = 0;
const FIELD_2: usize = 1;
const PADDING: [u8; 2] = [0x80, 0x80];

fn input_pts_ns(index: u64) -> u64 {
    index * 1_000_000_000 / 30
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn with_odd_parity(byte: u8) -> u8 {
    byte | (u8::from(byte.count_ones().is_multiple_of(2)) << 7)
}

// 30 fps input frame `index` with one byte pair that names it
fn pair_at(index: u8, first: u8, second: u8) -> (u64, Vec<u8>) {
    let pair = [
        with_odd_parity(first + index),
        with_odd_parity(second + index),
    ];
    (input_pts_ns(index.into()), pair.to_vec())
}

fn field_1(index: u8) -> (u64, Vec<u8>) {
    pair_at(index, b'A', b'a')
}

fn field_2(index: u8) -> (u64, Vec<u8>) {
    pair_at(index, b'1', b'2')
}

fn with_property(name: &str, value: PropValue) -> Cea608Mux {
    let mut mux = Cea608Mux::new(2);
    mux.set_property(name, value).unwrap();
    mux
}

// merges the inputs by pts into the mux and gives each output frame as its pts in milliseconds and its bytes in hex
async fn mux(
    mut mux: Cea608Mux,
    field_1: Vec<(u64, Vec<u8>)>,
    field_2: Vec<(u64, Vec<u8>)>,
) -> Vec<(u64, String)> {
    let mut packets: Vec<(usize, u64, Vec<u8>)> = Vec::new();
    for (input, frames) in [(FIELD_1, field_1), (FIELD_2, field_2)] {
        mux.configure_pipeline(input, &RAW).unwrap();
        packets.extend(frames.into_iter().map(|(pts, bytes)| (input, pts, bytes)));
    }
    packets.sort_by_key(|(_, pts, _)| *pts);
    let mut sink = CollectSink::default();
    for (input, pts_ns, bytes) in packets {
        let timing = FrameTiming {
            pts_ns,
            duration_ns: input_pts_ns(1),
            ..FrameTiming::default()
        };
        let frame = PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0));
        mux.process(input, frame, &mut sink).await.unwrap();
    }
    for input in [FIELD_1, FIELD_2] {
        mux.process(input, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
    }
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice()?;
                let hex = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
                Some((frame.timing.pts_ns / 1_000_000, hex))
            }
            _ => None,
        })
        .collect()
}

fn expected(frames: &[(u64, &str)]) -> Vec<(u64, String)> {
    frames
        .iter()
        .map(|(pts, hex)| (*pts, hex.to_string()))
        .collect()
}

// every expected list below is what gst 1.28's cea608mux sends for the same input

#[tokio::test]
async fn the_fields_take_turns_at_60_fps() {
    let sent = mux(
        Cea608Mux::new(2),
        (0..4).map(field_1).collect(),
        [1, 3].map(field_2).to_vec(),
    )
    .await;
    assert_eq!(
        sent,
        expected(&[
            (0, "80c161"),
            (16, "008080"),
            (33, "80c262"),
            (50, "0032b3"),
            (66, "8043e3"),
            (83, "008080"),
            (100, "80c464"),
            (116, "0034b5"),
        ])
    );
}

#[tokio::test]
async fn both_fields_share_a_frame_at_25_fps() {
    let sent = mux(
        with_property("framerate", PropValue::Fraction(25, 1)),
        (0..4).map(field_1).collect(),
        (0..4).map(field_2).collect(),
    )
    .await;
    assert_eq!(
        sent,
        expected(&[
            (0, "80c161003132"),
            (40, "80c2620032b3"),
            (80, "8043e300b334"),
            (120, "80c4640034b5"),
        ])
    );
}

#[tokio::test]
async fn a_payload_of_several_pairs_is_spread_over_the_next_frames() {
    let pairs: Vec<u8> = b"abcdef".iter().map(|b| with_odd_parity(*b)).collect();
    let sent = mux(
        Cea608Mux::new(2),
        Vec::from([(0, pairs)]),
        Vec::from([field_2(0)]),
    )
    .await;
    assert_eq!(
        sent,
        expected(&[
            (0, "806162"),
            (16, "003132"),
            (33, "80e364"),
            (50, "008080"),
            (66, "80e5e6"),
        ])
    );
}

#[tokio::test]
async fn padding_fills_the_time_up_to_the_last_input_frame() {
    let padding = || {
        (0..4)
            .map(|index| (input_pts_ns(index), PADDING.to_vec()))
            .collect()
    };
    let sent = mux(Cea608Mux::new(2), padding(), padding()).await;
    assert_eq!(
        sent,
        expected(&[
            (0, "808080"),
            (16, "008080"),
            (33, "808080"),
            (50, "008080"),
            (66, "808080"),
            (83, "008080"),
        ])
    );
}

#[tokio::test]
async fn output_can_start_at_the_first_input_frame() {
    let sent = mux(
        with_property("start-time-selection", PropValue::Str("first".into())),
        Vec::from([field_1(30)]),
        Vec::new(),
    )
    .await;
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].0, 1000);
}

#[test]
fn only_the_rates_of_line_21_carriers_are_accepted() {
    let mut mux = Cea608Mux::new(2);
    assert_eq!(
        mux.set_property("framerate", PropValue::Fraction(15, 1)),
        Err(PropError::Value)
    );
    assert_eq!(
        mux.get_property("framerate"),
        Some(PropValue::Fraction(60, 1))
    );
}

#[tokio::test]
async fn a_launch_line_names_the_pads_by_channel() {
    const STREAM: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/h264_64x48_25fps_bframes_cea608_gst.h264"
    );
    const CC_DATA: &[u8] = include_bytes!("fixtures/bframes_cea608_gst.cc_data");
    let output = std::env::temp_dir().join(format!("g2g-m2987-{}", std::process::id()));
    let line = format!(
        "filesrc location={STREAM} ! h264parse ! h264ccextractor ! tee name=t \
         t. ! ccconverter out-format=raw field=1 ! m.cc3 \
         t. ! ccconverter out-format=raw field=0 ! m.cc1 \
         cea608mux name=m framerate=25/1 ! filesink location={}",
        output.display()
    )
    .replace('\\', "/");
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
    let written = std::fs::read(&output).unwrap();
    std::fs::remove_file(&output).ok();

    let field_1_pairs: Vec<u8> = written.chunks(6).flat_map(|f| f[1..3].to_vec()).collect();
    let captions: Vec<u8> = CC_DATA.chunks(3).flat_map(|t| t[1..].to_vec()).collect();
    // the padding of the last picture ends the stream instead of filling a frame
    assert_eq!(field_1_pairs, captions[..captions.len() - PADDING.len()]);
    assert!(written
        .chunks(6)
        .all(|frame| frame[0] == 0x80 && frame[3..] == [0x00, 0x80, 0x80]));
}

// the byte pairs `12`, `23`, `34`, `45` with no timestamp, as gst's filesrc sends them
fn raw_pairs() -> ScriptedSource {
    let timing = FrameTiming {
        pts_ns: FrameTiming::PTS_NONE,
        ..FrameTiming::default()
    };
    let packets = (0..4)
        .map(|index| Frame::from_system_bytes(field_2(index).1, timing, index.into()))
        .map(PipelinePacket::DataFrame)
        .collect();
    ScriptedSource { caps: RAW, packets }
}

// the same pairs through gst-launch-1.0 1.28.10:
// `filesrc blocksize=2 ! closedcaption/x-cea-608,format=raw ! m.<pad> cea608mux name=m ! filesink`
#[tokio::test]
async fn one_linked_pad_writes_the_field_it_is_named_for() {
    let both_fields_per_frame = "framerate=25/1";
    for (pad, properties, sent_by_gst) in [
        (
            "cc3",
            "",
            "8080800031328080800032b380808000b3348080800034b5",
        ),
        (
            "cc3",
            both_fields_per_frame,
            "8080800031328080800032b380808000b3348080800034b5",
        ),
        ("cc1", "", "8031320080808032b300808080b3340080808034b5"),
        (
            "cc1",
            both_fields_per_frame,
            "8031320080808032b300808080b3340080808034b5008080",
        ),
        ("", "", "8031320080808032b300808080b3340080808034b5"),
    ] {
        let written = written_by_launch(&format!("m.{pad} cea608mux name=m {properties}")).await;
        assert_eq!(written, sent_by_gst, "{pad} {properties}");
    }
}

async fn written_by_launch(mux: &str) -> String {
    let mut registry = default_registry();
    registry.register_source(SourceFactory::new(
        "rawpairs",
        RAW,
        || Box::new(raw_pairs()),
    ));
    let output = std::env::temp_dir().join(format!("g2g-m2987-one-{}", std::process::id()));
    let line =
        format!("rawpairs ! {mux} ! filesink location={}", output.display()).replace('\\', "/");
    let graph = parse_launch(&registry, &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
    let written = std::fs::read(&output).unwrap();
    std::fs::remove_file(&output).ok();
    written.iter().map(|byte| format!("{byte:02x}")).collect()
}
