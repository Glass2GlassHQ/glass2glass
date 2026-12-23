// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;
use std::task::{Context, Poll};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    BitstreamAlignment, Caps, Colorimetry, Dim, Frame, FrameTiming, G2gError, MultiInputElement,
    OutputSink, PipelineClock, PipelinePacket, PixelAspect, PushOutcome, Rate, VideoCodec,
};
use g2g_plugins::mxfmux::MxfMux;
use g2g_plugins::registry::default_registry;

#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;
use mxf_klvs::klvs;

// ffmpeg numbers a lone picture element 0 and mxfmux numbers it 1
const JPEG2000_KEY: [u8; 15] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x15, 0x01, 0x08,
];
const START_OF_CODESTREAM: [u8; 4] = [0xFF, 0x4F, 0xFF, 0x51];
const COMPONENT_VIDEO_DESCRIPTOR: u8 = 0x28;
const RGBA_DESCRIPTOR: u8 = 0x29;
const JPEG2000_SUB_DESCRIPTOR: u8 = 0x5a;
const INSTANCE_UID_ITEM_BYTES: usize = 4 + 16;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn header_set(file: &[u8], kind: u8) -> Option<Vec<u8>> {
    klvs(file)
        .iter()
        .find(|(_, key, _)| key[4..6] == [0x02, 0x53] && key[12] == 1 && key[14] == kind)
        .map(|(_, _, value)| value.to_vec())
}

fn item(set: &[u8], tag: u16) -> Option<&[u8]> {
    let mut at = 0;
    while at < set.len() {
        let field = |at: usize| u16::from_be_bytes([set[at], set[at + 1]]);
        let end = at + 4 + usize::from(field(at + 2));
        if field(at) == tag {
            return Some(&set[at + 4..end]);
        }
        at = end;
    }
    None
}

fn pictures(file: &[u8]) -> Vec<Vec<u8>> {
    klvs(file)
        .iter()
        .filter(|(_, key, _)| key.starts_with(&JPEG2000_KEY))
        .map(|(_, _, value)| value.to_vec())
        .collect()
}

#[tokio::test]
async fn the_descriptors_match_the_ones_ffmpeg_wrote() {
    for (name, kind, pixel_layout) in [
        ("mxf_jpeg2000.mxf", COMPONENT_VIDEO_DESCRIPTOR, None),
        (
            "mxf_jpeg2000_rgb24.mxf",
            RGBA_DESCRIPTOR,
            Some(*b"R\x08G\x08B\x08\0\0\0\0\0\0\0\0\0\0"),
        ),
        (
            "mxf_jpeg2000_rgb48.mxf",
            RGBA_DESCRIPTOR,
            Some(*b"R\x10G\x10B\x10\0\0\0\0\0\0\0\0\0\0"),
        ),
    ] {
        let path: PathBuf =
            std::env::temp_dir().join(format!("g2g-m3031-{}-{name}", std::process::id()));
        let line = format!(
            "filesrc location={} ! mxfdemux stream=jpeg2000 ! mxfmux ! filesink location={}",
            fixture(name),
            path.display()
        );
        let graph = parse_launch(&default_registry(), &line).unwrap();
        run_graph(graph, &ZeroClock, 4).await.unwrap();
        let written = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let source = std::fs::read(fixture(name)).unwrap();

        let sub_descriptor = |file: &[u8]| {
            header_set(file, JPEG2000_SUB_DESCRIPTOR).unwrap()[INSTANCE_UID_ITEM_BYTES..].to_vec()
        };
        assert_eq!(sub_descriptor(&written), sub_descriptor(&source), "{name}");

        let ours = header_set(&written, kind).unwrap();
        let theirs = header_set(&source, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
        // the essence container, the picture coding, the sizes and the edit rate
        for tag in [0x3004, 0x3201, 0x3202, 0x3203, 0x3208, 0x3209, 0x3001] {
            assert_eq!(item(&ours, tag), item(&theirs, tag), "{name} {tag:#x}");
        }
        assert_eq!(
            item(&ours, 0x3401),
            pixel_layout.as_ref().map(|layout| layout.as_slice())
        );
        let (stored, source) = (pictures(&written), pictures(&source));
        assert!(!stored.is_empty() && stored.len() == source.len());
        // ffmpeg stored whole JP2 files, which end with their codestream
        for (codestream, jp2) in stored.iter().zip(&source) {
            assert!(codestream.starts_with(&START_OF_CODESTREAM));
            assert!(jp2.ends_with(codestream));
        }
    }
}

#[derive(Default)]
struct Written(Vec<u8>);

impl OutputSink for Written {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0.extend(frame.domain.as_system_slice().unwrap());
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

// two frames of `image`, without the keyframe flag every JPEG 2000 picture deserves
async fn muxed(image: &[u8]) -> Result<Vec<u8>, G2gError> {
    let mut mux = MxfMux::new(1);
    mux.configure_pipeline(
        0,
        &Caps::CompressedVideo {
            codec: VideoCodec::Jpeg2000,
            width: Dim::Fixed(64),
            height: Dim::Fixed(48),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        },
    )?;
    let mut written = Written::default();
    for number in 0..2 {
        let timing = FrameTiming {
            pts_ns: number * 40_000_000,
            duration_ns: 40_000_000,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(image.to_vec(), timing, number);
        mux.process(0, PipelinePacket::DataFrame(frame), &mut written)
            .await?;
    }
    mux.process(0, PipelinePacket::Eos, &mut written).await?;
    Ok(written.0)
}

fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (payload.len() as u32 + 8).to_be_bytes();
    [&size, kind.as_slice(), payload].concat()
}

#[tokio::test]
async fn a_jp2_file_is_reduced_to_its_codestream() {
    let image = std::fs::read(fixture("jpeg2000_rgb.jp2")).unwrap();
    let start = image
        .windows(4)
        .position(|window| window == START_OF_CODESTREAM)
        .unwrap();
    let with_a_box_behind = [image.clone(), boxed(b"xml ", b"<a/>")].concat();
    let file = muxed(&with_a_box_behind).await.unwrap();
    assert_eq!(pictures(&file), vec![image[start..].to_vec(); 2]);

    let index = klvs(&file)
        .iter()
        .find(|(_, key, _)| key[4..6] == [0x02, 0x53] && key[13] == 0x10)
        .map(|(_, _, value)| value.to_vec())
        .unwrap();
    let entries = &item(&index, 0x3f0a).unwrap()[8..];
    const RANDOM_ACCESS: u8 = 0x80;
    for entry in entries.chunks(entries.len() / 2) {
        assert_eq!(entry[..3], [0, 0, RANDOM_ACCESS]);
    }
}

#[tokio::test]
async fn a_palette_and_other_bytes_are_refused() {
    let image = std::fs::read(fixture("jpeg2000_rgb.jp2")).unwrap();
    let at = image
        .windows(4)
        .position(|window| window == b"jp2h")
        .unwrap()
        - 4;
    let length = u32::from_be_bytes(image[at..at + 4].try_into().unwrap()) as usize;
    let header = [&image[at + 8..at + length], &boxed(b"pclr", &[0; 8])].concat();
    let indexed = [
        &image[..at],
        &boxed(b"jp2h", &header),
        &image[at + length..],
    ]
    .concat();
    assert!(muxed(&image).await.is_ok());
    assert!(muxed(&indexed).await.is_err());
    assert!(muxed(&[0; 64]).await.is_err());
}
