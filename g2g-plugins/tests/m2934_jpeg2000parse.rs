// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, FrameTiming, G2gError, OutputSink, PipelinePacket,
    PropValue, PushOutcome, VideoCodec,
};
use g2g_plugins::stillparse::Jpeg2000Parse;
use g2g_plugins::typefind::{elementary_video_caps, sniff_caps};

const RGB_JP2: &[u8] = include_bytes!("fixtures/jpeg2000_rgb.jp2");
const YUV444_JP2: &[u8] = include_bytes!("fixtures/jpeg2000_yuv444.jp2");
const YUV420: &[u8] = include_bytes!("fixtures/jpeg2000_yuv420.j2k");
const YUV422P10: &[u8] = include_bytes!("fixtures/jpeg2000_yuv422p10.j2k");
const CINEMA: &[u8] = include_bytes!("fixtures/jpeg2000_cinema.j2k");
const START_OF_CODESTREAM: &[u8] = &[0xFF, 0x4F, 0xFF, 0x51];
const END_OF_CODESTREAM: &[u8] = &[0xFF, 0xD9];

#[derive(Default)]
struct CaptureSink {
    caps: Vec<Caps>,
    images: Vec<Vec<u8>>,
}

impl OutputSink for CaptureSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
            PipelinePacket::DataFrame(frame) => self
                .images
                .push(frame.domain.as_system_slice().expect("system").to_vec()),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn upstream_caps(tag: Colorimetry) -> Caps {
    let mut caps = elementary_video_caps(VideoCodec::Jpeg2000);
    if let Caps::CompressedVideo { colorimetry, .. } = &mut caps {
        *colorimetry = tag;
    }
    caps
}

fn data(bytes: &[u8]) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes.to_vec(),
        FrameTiming::default(),
        0,
    ))
}

async fn parse(stream: &[u8], chunk: usize) -> (Jpeg2000Parse, CaptureSink) {
    let mut parser = Jpeg2000Parse::new();
    parser
        .configure_pipeline(&upstream_caps(Colorimetry::BT709))
        .expect("image/x-jpc");
    let mut sink = CaptureSink::default();
    for piece in stream.chunks(chunk) {
        parser
            .process(data(piece), &mut sink)
            .await
            .expect("the chunk parses");
    }
    parser
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("the stream ends on an image boundary");
    (parser, sink)
}

fn codestream_box_at(file: &[u8]) -> usize {
    let kind = file.windows(4).position(|kind| kind == b"jp2c");
    kind.expect("a codestream box") - 4
}

fn described(caps: &Caps) -> (u32, u32, Colorimetry) {
    let Caps::CompressedVideo {
        codec: VideoCodec::Jpeg2000,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        colorimetry,
        ..
    } = caps
    else {
        panic!("{caps:?}");
    };
    (*width, *height, *colorimetry)
}

#[tokio::test]
async fn codestreams_come_out_of_jp2_files_and_byte_streams() {
    const METADATA_BOX: &[u8] = b"\0\0\0\x0cxml <a/>";
    let stream = [RGB_JP2, METADATA_BOX, YUV444_JP2, YUV420, YUV422P10].concat();
    let (_, sink) = parse(&stream, 17).await;

    let codestream = |file: &[u8]| file[codestream_box_at(file) + 8..].to_vec();
    assert_eq!(
        sink.images,
        [
            codestream(RGB_JP2),
            codestream(YUV444_JP2),
            YUV420.to_vec(),
            YUV422P10.to_vec(),
        ]
    );
    for image in &sink.images {
        assert!(image.starts_with(START_OF_CODESTREAM) && image.ends_with(END_OF_CODESTREAM));
    }
    let caps: Vec<_> = sink.caps.iter().map(described).collect();
    assert_eq!(
        caps,
        [
            (64, 48, Colorimetry::SRGB),
            (64, 48, Colorimetry::JPEG),
            (65, 49, Colorimetry::BT709),
            (64, 48, Colorimetry::BT709),
        ]
    );
}

#[tokio::test]
async fn properties_describe_the_last_picture() {
    for (image, sampling, components, bit_depth, profile) in [
        (RGB_JP2, "RGB", 3, 8, 0),
        (YUV444_JP2, "YCbCr-4:4:4", 3, 8, 0),
        (YUV420, "YCbCr-4:2:0", 3, 8, 0),
        (YUV422P10, "YCbCr-4:2:2", 3, 10, 0),
        (CINEMA, "XYZ", 3, 12, 3),
    ] {
        let (parser, _) = parse(image, image.len()).await;
        assert_eq!(
            parser.get_property("sampling"),
            Some(PropValue::Str(sampling.into()))
        );
        for (name, value) in [
            ("num-components", components),
            ("bit-depth", bit_depth),
            ("profile", profile),
        ] {
            assert_eq!(
                parser.get_property(name),
                Some(PropValue::Uint(value)),
                "{sampling} {name}"
            );
        }
    }
}

#[tokio::test]
async fn open_ended_lengths_stop_at_the_end_of_codestream_marker() {
    let mut file = RGB_JP2.to_vec();
    let box_at = codestream_box_at(&file);
    file[box_at..box_at + 4].fill(0);
    let tile_part = file
        .windows(4)
        .position(|marker| marker == [0xFF, 0x90, 0, 10])
        .expect("a tile-part");
    file[tile_part + 6..tile_part + 10].fill(0);
    let (_, sink) = parse(&[&file, YUV420].concat(), 64).await;
    assert_eq!(sink.images.len(), 2);
    assert_eq!(sink.images[0], file[box_at + 8..]);
}

#[tokio::test]
async fn a_header_out_of_bounds_yields_no_picture() {
    const WIDTH_AT: usize = 8;
    const TILE_WIDTH_AT: usize = 24;
    const COMPONENT_COUNT_AT: usize = 40;
    const HORIZONTAL_STEP_AT: usize = 43;
    let patched = |at: usize, bytes: &[u8]| {
        let mut image = YUV420.to_vec();
        image[at..at + bytes.len()].copy_from_slice(bytes);
        image
    };
    let zero_width = patched(WIDTH_AT, &0u32.to_be_bytes());
    let mut single_sample_tiles = patched(TILE_WIDTH_AT, &[0, 0, 0, 1, 0, 0, 0, 1]);
    single_sample_tiles[WIDTH_AT..WIDTH_AT + 8].fill(0x7F);
    let many_components = patched(COMPONENT_COUNT_AT, &u16::MAX.to_be_bytes());
    let zero_step = patched(HORIZONTAL_STEP_AT, &[0]);
    for image in [zero_width, single_sample_tiles, many_components, zero_step] {
        let (_, sink) = parse(&image, image.len()).await;
        assert!(sink.images.is_empty() && sink.caps.is_empty());
    }
}

#[test]
fn both_forms_are_sniffed() {
    for file in [RGB_JP2, CINEMA] {
        assert_eq!(
            sniff_caps(file),
            Some(elementary_video_caps(VideoCodec::Jpeg2000))
        );
    }
}

#[tokio::test]
async fn a_marker_without_a_segment_is_passed_over() {
    const RESERVED_MARKER: &[u8] = &[0xFF, 0x30];
    const START_OF_TILE_PART: &[u8] = &[0xFF, 0x90];
    let tile_part = YUV420
        .windows(START_OF_TILE_PART.len())
        .position(|bytes| bytes == START_OF_TILE_PART)
        .unwrap();
    let (header, tile_parts) = YUV420.split_at(tile_part);
    let stream = [header, RESERVED_MARKER, tile_parts].concat();
    let (_, sink) = parse(&stream, stream.len()).await;
    assert_eq!(sink.images, [stream]);
}
