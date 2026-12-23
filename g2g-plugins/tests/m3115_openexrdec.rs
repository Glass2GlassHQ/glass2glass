// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "openexr")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AspectRatio, AsyncElement, Caps, Dim, G2gError, PixelAspect, RawVideoFormat, VideoCodec,
};
use g2g_plugins::openexrdec::OpenExrDec;
use g2g_plugins::typefind::{elementary_video_caps, sniff_caps};

const WIDTH: u32 = 24;
const HEIGHT: u32 = 16;

// tools/openexr-fixtures.sh: written by ffmpeg and ImageMagick, and the RGBA64_LE gst's openexrdec makes of each
const ZIP_HALF: &[u8] = include_bytes!("fixtures/openexr_zip_half.exr");
const GST_ZIP_HALF: &[u8] = include_bytes!("fixtures/openexr_zip_half.rgba64");
const PIZ: &[u8] = include_bytes!("fixtures/openexr_piz.exr");
const GST_PIZ: &[u8] = include_bytes!("fixtures/openexr_piz.rgba64");
const DWAA: &[u8] = include_bytes!("fixtures/openexr_dwaa.exr");
const GST_DWAA: &[u8] = include_bytes!("fixtures/openexr_dwaa.rgba64");
const GRAY: &[u8] = include_bytes!("fixtures/openexr_gray.exr");
const GST_GRAY: &[u8] = include_bytes!("fixtures/openexr_gray.rgba64");

// a file opens with 4 bytes of signature and 4 of version, and attributes follow
const FIRST_ATTRIBUTE: usize = 8;

struct Picture {
    format: RawVideoFormat,
    size: (Dim, Dim),
    pixel_aspect: PixelAspect,
    bytes: Vec<u8>,
}

async fn decode(format: RawVideoFormat, buffers: &[&[u8]]) -> Result<Vec<Picture>, G2gError> {
    let mut decoder = OpenExrDec::new();
    decoder.configure_pipeline(&elementary_video_caps(VideoCodec::Exr))?;
    let mut output = elementary_video_caps(VideoCodec::Exr);
    if let Caps::CompressedVideo {
        width,
        height,
        framerate,
        pixel_aspect,
        colorimetry,
        ..
    } = output
    {
        output = Caps::RawVideo {
            format,
            width,
            height,
            framerate,
            interlace: g2g_core::Interlace::Any,
            colorimetry,
            pixel_aspect,
        };
    }
    decoder.configure_output(&output)?;
    let mut sink = CollectSink::default();
    for buffer in buffers {
        let frame = Frame::from_system_bytes(buffer.to_vec(), FrameTiming::default(), 0);
        decoder
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await?;
    }
    decoder.process(PipelinePacket::Eos, &mut sink).await?;
    let mut caps = None;
    let mut pictures = Vec::new();
    for packet in sink.packets {
        match (packet, &caps) {
            (PipelinePacket::CapsChanged(changed), _) => caps = Some(changed),
            (
                PipelinePacket::DataFrame(frame),
                Some(Caps::RawVideo {
                    format,
                    width,
                    height,
                    pixel_aspect,
                    ..
                }),
            ) => pictures.push(Picture {
                format: *format,
                size: (width.clone(), height.clone()),
                pixel_aspect: *pixel_aspect,
                bytes: frame.domain.as_system_slice().unwrap().to_vec(),
            }),
            (other, _) => panic!("{other:?}"),
        }
    }
    Ok(pictures)
}

#[tokio::test]
async fn pictures_equal_the_ones_of_gst() {
    for (name, file, expected) in [
        ("zip", ZIP_HALF, GST_ZIP_HALF),
        ("piz", PIZ, GST_PIZ),
        ("dwaa", DWAA, GST_DWAA),
        ("gray", GRAY, GST_GRAY),
    ] {
        let pictures = decode(RawVideoFormat::Rgba64Le, &[file]).await.unwrap();
        let [picture] = &pictures[..] else {
            panic!("{} pictures in {name}", pictures.len())
        };
        assert_eq!(picture.format, RawVideoFormat::Rgba64Le);
        assert_eq!(picture.size, (Dim::Fixed(WIDTH), Dim::Fixed(HEIGHT)));
        assert_eq!(picture.pixel_aspect, PixelAspect::SQUARE);
        assert!(picture.bytes == expected, "{name}");
    }
}

#[tokio::test]
async fn rgba8_is_the_high_byte() {
    let pictures = decode(RawVideoFormat::Rgba8, &[ZIP_HALF]).await.unwrap();
    let high_bytes: Vec<u8> = GST_ZIP_HALF.chunks(2).map(|sample| sample[1]).collect();
    assert_eq!(pictures[0].format, RawVideoFormat::Rgba8);
    assert_eq!(pictures[0].bytes, high_bytes);
}

#[tokio::test]
async fn files_can_be_cut_anywhere_and_follow_each_other() {
    let stream = [PIZ, ZIP_HALF].concat();
    for cut in [2, 100, PIZ.len() - 1, PIZ.len(), PIZ.len() + 3] {
        let (start, end) = stream.split_at(cut);
        let pictures = decode(RawVideoFormat::Rgba64Le, &[start, end])
            .await
            .unwrap();
        assert_eq!(pictures.len(), 2, "cut at {cut}");
        assert!(pictures[0].bytes == GST_PIZ && pictures[1].bytes == GST_ZIP_HALF);
    }
}

fn attribute_value(file: &[u8], name_and_type: &[u8]) -> usize {
    let at = file[FIRST_ATTRIBUTE..]
        .windows(name_and_type.len())
        .position(|bytes| bytes == name_and_type)
        .unwrap();
    // the length of the value is between its type and the value
    FIRST_ATTRIBUTE + at + name_and_type.len() + 4
}

#[tokio::test]
async fn the_pixel_aspect_ratio_is_on_the_caps() {
    let mut file = PIZ.to_vec();
    let value = attribute_value(&file, b"pixelAspectRatio\0float\0");
    file[value..value + 4].copy_from_slice(&2.0f32.to_le_bytes());
    let pictures = decode(RawVideoFormat::Rgba64Le, &[&file]).await.unwrap();
    let two = PixelAspect::Exact(AspectRatio::new(2, 1).unwrap());
    assert_eq!(pictures[0].pixel_aspect, two);
}

#[tokio::test]
async fn broken_and_oversized_files_fail() {
    let mut huge = PIZ.to_vec();
    let value = attribute_value(&huge, b"dataWindow\0box2i\0");
    for corner in [value + 8, value + 12] {
        huge[corner..corner + 4].copy_from_slice(&1_000_000i32.to_le_bytes());
    }
    let truncated = &PIZ[..PIZ.len() - 1];
    // the first channel: its name of one letter, its type, 4 bytes, and what divides its width
    let mut no_columns = PIZ.to_vec();
    let sampling = attribute_value(&no_columns, b"channels\0chlist\0") + 10;
    no_columns[sampling..sampling + 4].fill(0);
    let mut no_signature = PIZ.to_vec();
    no_signature[0] = 0;
    for file in [&huge[..], truncated, &no_columns, &no_signature] {
        let decoded = decode(RawVideoFormat::Rgba64Le, &[file]).await;
        assert_eq!(decoded.err(), Some(G2gError::CapsMismatch));
    }
}

#[tokio::test]
async fn a_flipped_byte_does_not_panic_or_allocate_too_much() {
    for file in [ZIP_HALF, PIZ, DWAA] {
        for index in (0..file.len()).step_by(7) {
            let mut flipped = file.to_vec();
            flipped[index] ^= 0xFF;
            let _ = decode(RawVideoFormat::Rgba64Le, &[&flipped]).await;
        }
    }
}

#[test]
fn an_exr_is_known_by_its_signature() {
    assert_eq!(
        sniff_caps(PIZ),
        Some(elementary_video_caps(VideoCodec::Exr))
    );
}

#[tokio::test]
async fn a_file_with_no_header_is_refused() {
    // multipart, and the list of headers ends at once
    const NO_HEADERS: &[u8] = &[0x76, 0x2F, 0x31, 0x01, 0x02, 0x10, 0x00, 0x00, 0x00];
    let decoded = decode(RawVideoFormat::Rgba64Le, &[NO_HEADERS]).await;
    assert_eq!(decoded.err(), Some(G2gError::CapsMismatch));
}
