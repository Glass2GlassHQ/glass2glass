// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    BitstreamAlignment, Caps, Colorimetry, Dim, Frame, FrameTiming, G2gError, MultiInputElement,
    PipelineClock, PipelinePacket, PixelAspect, ProResVariant, Rate, VideoCodec,
};
use g2g_plugins::mxfmux::MxfMux;
use g2g_plugins::registry::default_registry;

#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;
use mxf_klvs::{header_set, item, klvs, Written};

const PRORES_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x15, 0x01, 0x17, 0x01,
];
const COMPONENT_VIDEO_DESCRIPTOR: u8 = 0x28;
const FRAME_TAG_BYTES: usize = 8;
const FRAME_FLAGS_AT: usize = FRAME_TAG_BYTES + 12;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn pictures(file: &[u8]) -> Vec<Vec<u8>> {
    klvs(file)
        .iter()
        .filter(|(_, key, _)| *key == PRORES_KEY)
        .map(|(_, _, value)| value.to_vec())
        .collect()
}

#[tokio::test]
async fn the_descriptor_matches_the_one_ffmpeg_wrote() {
    let path = std::env::temp_dir().join(format!("g2g-m3032-{}.mxf", std::process::id()));
    let source = fixture("mxf_prores.mxf");
    let line = format!(
        "filesrc location={source} ! mxfdemux name=d  d.video_0 ! mxfmux ! filesink location={}",
        path.display()
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let written = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();

    let ours = header_set(&written, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    let theirs = header_set(&std::fs::read(&source).unwrap(), COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    // the edit rate, the essence container, the picture coding, the sizes, the frame layout,
    // the component depth and the subsampling
    for tag in [
        0x3001, 0x3004, 0x3201, 0x3202, 0x3203, 0x3208, 0x3209, 0x320c, 0x3301, 0x3302, 0x3308,
    ] {
        assert_eq!(item(&ours, tag), item(&theirs, tag), "{tag:#x}");
    }
    let essence = std::fs::read(fixture("mxf_prores.mxf.v.data")).unwrap();
    assert!(pictures(&written).concat() == essence);
}

async fn muxed(frame: &[u8], variant: ProResVariant, framerate: Rate) -> Result<Vec<u8>, G2gError> {
    let mut mux = MxfMux::new(1);
    mux.configure_pipeline(
        0,
        &Caps::CompressedVideo {
            codec: VideoCodec::ProRes { variant },
            width: Dim::Fixed(64),
            height: Dim::Fixed(48),
            framerate,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        },
    )?;
    let timing = FrameTiming {
        duration_ns: 33_366_666,
        ..FrameTiming::default()
    };
    let mut written = Written::default();
    let frame = Frame::from_system_bytes(frame.to_vec(), timing, 0);
    mux.process(0, PipelinePacket::DataFrame(frame), &mut written)
        .await?;
    mux.process(0, PipelinePacket::Eos, &mut written).await?;
    Ok(written.0)
}

fn first_frame() -> Vec<u8> {
    let essence = std::fs::read(fixture("mxf_prores.mxf.v.data")).unwrap();
    let size = u32::from_be_bytes(essence[..4].try_into().unwrap()) as usize;
    essence[..size].to_vec()
}

#[tokio::test]
async fn the_frame_header_gives_the_field_order_and_the_chroma() {
    const TOP_FIELD_FIRST: u8 = 1 << 2;
    const BOTTOM_FIELD_FIRST: u8 = 2 << 2;
    const RESERVED_ORDER: u8 = 3 << 2;
    const CHROMA_444: u8 = 0xC0;
    let rate = Rate::Fixed(25 << 16);
    let frame = first_frame();
    let with_flags = |flags: u8| {
        let mut frame = frame.clone();
        frame[FRAME_FLAGS_AT] |= flags;
        frame
    };
    for (flags, first_field) in [(TOP_FIELD_FIRST, 1), (BOTTOM_FIELD_FIRST, 2)] {
        let file = muxed(&with_flags(flags), ProResVariant::Hq, rate.clone())
            .await
            .unwrap();
        let descriptor = header_set(&file, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
        assert_eq!(item(&descriptor, 0x320c), Some([1].as_slice()));
        assert_eq!(item(&descriptor, 0x3212), Some([first_field].as_slice()));
        assert_eq!(
            item(&descriptor, 0x3202),
            Some(24u32.to_be_bytes().as_slice())
        );
    }
    let reserved = with_flags(RESERVED_ORDER);
    assert!(muxed(&reserved, ProResVariant::Hq, rate.clone())
        .await
        .is_err());

    let full_chroma = with_flags(CHROMA_444);
    let file = muxed(&full_chroma, ProResVariant::FourFourFourFour, rate)
        .await
        .unwrap();
    let descriptor = header_set(&file, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    assert_eq!(item(&descriptor, 0x3212), None);
    assert_eq!(
        item(&descriptor, 0x3302),
        Some(1u32.to_be_bytes().as_slice())
    );
    const LABEL_4444: [u8; 4] = [0x03, 0x06, 0x05, 0x00];
    assert_eq!(item(&descriptor, 0x3201).unwrap()[12..], LABEL_4444);
}

#[tokio::test]
async fn a_frame_without_its_tag_and_rate_gets_them_back() {
    let frame = first_frame();
    // what qtdemux states for a file whose rate it has not measured
    let unknown_rate = Rate::Fixed(1 << 16);
    let file = muxed(
        &frame[FRAME_TAG_BYTES..],
        ProResVariant::Proxy,
        unknown_rate,
    )
    .await
    .unwrap();
    assert_eq!(pictures(&file), [frame]);
    let descriptor = header_set(&file, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    let rate = [30_000u32.to_be_bytes(), 1001u32.to_be_bytes()].concat();
    assert_eq!(item(&descriptor, 0x3001), Some(rate.as_slice()));
}
