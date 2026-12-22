// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "jpeg2000")]

use g2g_core::frame::Frame;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, FrameTiming, G2gError, OutputSink, PipelineClock,
    PipelinePacket, PropValue, PushOutcome, RawVideoFormat, VideoCodec,
};
use g2g_plugins::jpeg2000dec::Jpeg2000Dec;
use g2g_plugins::typefind::elementary_video_caps;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}{name}")).expect("the fixture is readable")
}

#[derive(Default)]
struct CaptureSink {
    caps: Vec<Caps>,
    pictures: Vec<Vec<u8>>,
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
                .pictures
                .push(frame.domain.as_system_slice().expect("system").to_vec()),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

struct Picture {
    format: RawVideoFormat,
    width: u32,
    height: u32,
    colorimetry: Colorimetry,
    samples: Vec<u8>,
}

async fn decode_with(mut decoder: Jpeg2000Dec, image: &[u8]) -> Result<Picture, G2gError> {
    decoder
        .configure_pipeline(&elementary_video_caps(VideoCodec::Jpeg2000))
        .expect("image/x-jpc");
    let mut sink = CaptureSink::default();
    let frame = Frame::from_system_bytes(image.to_vec(), FrameTiming::default(), 0);
    decoder
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await?;
    let Some(Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        colorimetry,
        ..
    }) = sink.caps.pop()
    else {
        panic!("the decoder announces its picture");
    };
    Ok(Picture {
        format,
        width,
        height,
        colorimetry,
        samples: sink.pictures.pop().expect("one picture"),
    })
}

async fn decode(name: &str) -> Picture {
    decode_with(Jpeg2000Dec::new(), &fixture(name))
        .await
        .expect("the fixture decodes")
}

#[tokio::test]
async fn reversible_pictures_match_ffmpeg_exactly() {
    for (name, format, width, height) in [
        ("jpeg2000_yuv420.j2k", RawVideoFormat::I420, 65, 49),
        ("jpeg2000_yuv422p10.j2k", RawVideoFormat::I422p10, 64, 48),
        ("jpeg2000_rgb.jp2", RawVideoFormat::Rgb8, 64, 48),
        ("jpeg2000_yuv444.jp2", RawVideoFormat::I444, 64, 48),
    ] {
        let picture = decode(name).await;
        assert_eq!(
            (picture.format, picture.width, picture.height),
            (format, width, height),
            "{name}"
        );
        assert!(
            picture.samples == fixture(&format!("{name}.raw")),
            "{name} differs"
        );
    }
}

#[tokio::test]
async fn a_high_throughput_picture_matches_its_source() {
    let picture = decode("jpeg2000_ht_rgb.j2k").await;
    assert_eq!(picture.format, RawVideoFormat::Rgb8);
    assert!(picture.samples == fixture("jpeg2000_rgb.jp2.raw"));
}

#[tokio::test]
async fn grey_decodes_to_full_range_luma_with_neutral_chroma() {
    let picture = decode("jpeg2000_grey.jp2").await;
    let luma = fixture("jpeg2000_grey.jp2.raw");
    assert_eq!(picture.format, RawVideoFormat::I420);
    assert_eq!(picture.colorimetry.range, g2g_core::ColorRange::Full);
    let (decoded_luma, chroma) = picture.samples.split_at(luma.len());
    assert!(decoded_luma == luma);
    assert!(chroma.iter().all(|sample| *sample == 128));
}

#[tokio::test]
async fn cinema_xyz_converts_to_ten_bit_srgb() {
    // libavcodec and primejpeg differ by one in X'Y'Z', which the matrix and the sRGB slope multiply
    const LARGEST_DIFFERENCE: u16 = 4;
    let picture = decode("jpeg2000_cinema.j2k").await;
    assert_eq!(picture.format, RawVideoFormat::Gbr10Le);
    assert_eq!(picture.colorimetry, Colorimetry::SRGB);
    let words = |bytes: &[u8]| -> Vec<u16> {
        let words = bytes.as_chunks::<2>().0.iter();
        words.map(|word| u16::from_le_bytes(*word)).collect()
    };
    let expected = words(&fixture("jpeg2000_cinema.j2k.raw"));
    let decoded = words(&picture.samples);
    assert_eq!(decoded.len(), expected.len());
    let difference = decoded.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b));
    let largest = difference.max().expect("samples");
    assert!(largest <= LARGEST_DIFFERENCE, "differs by {largest}");
}

#[tokio::test]
async fn lowres_drops_wavelet_levels_as_ffmpeg_does() {
    let mut decoder = Jpeg2000Dec::new();
    decoder
        .set_property("lowres", PropValue::Str("1/2-size".into()))
        .expect("ffmpegdec's nick");
    let picture = decode_with(decoder, &fixture("jpeg2000_yuv422p10.j2k"))
        .await
        .expect("decodes");
    assert_eq!((picture.width, picture.height), (32, 24));
    assert!(picture.samples == fixture("jpeg2000_yuv422p10_half.raw"));
}

#[tokio::test]
async fn damaged_input_never_panics() {
    let image = fixture("jpeg2000_yuv422p10.j2k");
    for length in (0..image.len()).step_by(41) {
        let _ = decode_with(Jpeg2000Dec::new(), &image[..length]).await;
    }
    for at in (0..image.len()).step_by(13) {
        let mut damaged = image.clone();
        damaged[at] ^= 0xFF;
        let _ = decode_with(Jpeg2000Dec::new(), &damaged).await;
    }
    let mut enormous = image.clone();
    const IMAGE_AND_TILE_SIZE: core::ops::Range<usize> = 8..32;
    for field in enormous[IMAGE_AND_TILE_SIZE].chunks_mut(16) {
        field[..8].fill(0x7F);
    }
    assert!(decode_with(Jpeg2000Dec::new(), &enormous).await.is_err());
    assert!(decode_with(Jpeg2000Dec::new(), &image).await.is_ok());
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn decodebin_plays_a_jp2_file_and_an_mxf() {
    for (name, pictures) in [("jpeg2000_rgb.jp2", 1), ("mxf_jpeg2000_rgb48.mxf", 10)] {
        let line =
            format!("filesrc location={FIXTURES}{name} ! decodebin ! fakesink").replace('\\', "/");
        let registry = g2g_plugins::registry::default_registry();
        let graph = parse_launch(&registry, &line).expect("the line parses");
        let stats = run_graph(graph, &ZeroClock, 4)
            .await
            .expect("the file plays");
        assert_eq!(stats.frames_consumed, pictures, "{name}");
    }
}
