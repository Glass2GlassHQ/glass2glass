// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "gif")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, Dim, G2gError, RawVideoFormat, VideoCodec};
use g2g_plugins::gifdec::{GifDec, GifLoop};
use g2g_plugins::typefind::{elementary_video_caps, sniff_caps};
use md5::{Digest, Md5};

// ffmpeg -f lavfi -i testsrc2=s=32x24:r=5 -frames:v 6 -loop 2
const FFMPEG_GIF: &[u8] = include_bytes!("fixtures/gif_ffmpeg_testsrc2.gif");
// the same five pictures written by ImageMagick with interlaced rows
const DISPOSE_BACKGROUND: &[u8] = include_bytes!("fixtures/gif_interlaced_dispose_background.gif");
const DISPOSE_PREVIOUS: &[u8] = include_bytes!("fixtures/gif_interlaced_dispose_previous.gif");

// MD5 of the RGBA pictures ffmpeg decodes from the files, with transparent pixels set to zero
const FFMPEG_GIF_PIXELS: &str = "4e1355a6d82c6ab50c938d1f3f297eb4";
const INTERLACED_PIXELS: &str = "d131432f7ef3aa0d788aa995c809dfe3";

const CENTISECOND_NS: u64 = 10_000_000;
const FFMPEG_GIF_DELAY_NS: u64 = 20 * CENTISECOND_NS;

async fn feed(element: &mut GifDec, gif: &[u8], chunk: usize) -> Result<CollectSink, G2gError> {
    element
        .configure_pipeline(&elementary_video_caps(VideoCodec::Gif))
        .unwrap();
    let mut out = CollectSink::default();
    for (index, bytes) in (0..).zip(gif.chunks(chunk)) {
        let frame = Frame::from_system_bytes(bytes.to_vec(), FrameTiming::default(), index);
        element
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await?;
    }
    element.process(PipelinePacket::Eos, &mut out).await?;
    Ok(out)
}

async fn played_once(gif: &[u8], chunk: usize) -> Result<CollectSink, G2gError> {
    feed(&mut GifDec::new().with_loop(GifLoop::ForceNo), gif, chunk).await
}

fn pictures(sink: &CollectSink) -> Vec<&Frame> {
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

fn pixels_md5(sink: &CollectSink) -> String {
    let mut digest = Md5::new();
    for frame in pictures(sink) {
        digest.update(frame.domain.as_system_slice().unwrap());
    }
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[tokio::test]
async fn an_ffmpeg_gif_decodes_to_ffmpegs_pixels_at_any_read_size() {
    assert_eq!(
        sniff_caps(FFMPEG_GIF),
        Some(elementary_video_caps(VideoCodec::Gif))
    );
    for chunk in [1, 7, FFMPEG_GIF.len()] {
        let out = played_once(FFMPEG_GIF, chunk).await.unwrap();
        assert!(matches!(
            &out.packets[0],
            PipelinePacket::CapsChanged(Caps::RawVideo {
                format: RawVideoFormat::Rgba8,
                width: Dim::Fixed(32),
                height: Dim::Fixed(24),
                ..
            })
        ));
        assert_eq!(pixels_md5(&out), FFMPEG_GIF_PIXELS, "{chunk} byte reads");
        for (index, frame) in (0..).zip(pictures(&out)) {
            assert_eq!(frame.timing.pts_ns, index * FFMPEG_GIF_DELAY_NS);
            assert_eq!(frame.timing.duration_ns, FFMPEG_GIF_DELAY_NS);
        }
    }
}

#[tokio::test]
async fn interlaced_rows_and_both_disposals_match_ffmpeg() {
    for gif in [DISPOSE_BACKGROUND, DISPOSE_PREVIOUS] {
        let out = played_once(gif, gif.len()).await.unwrap();
        assert_eq!(pixels_md5(&out), INTERLACED_PIXELS);
        let durations: Vec<u64> = pictures(&out)
            .iter()
            .map(|frame| frame.timing.duration_ns / CENTISECOND_NS)
            .collect();
        // the third picture's delay is 1, which browsers show for 10
        assert_eq!(durations, [5, 12, 10, 20, 8]);
    }
}

#[tokio::test]
async fn the_files_repeat_count_is_played_by_default() {
    let out = feed(&mut GifDec::new(), FFMPEG_GIF, FFMPEG_GIF.len())
        .await
        .unwrap();
    let pictures = pictures(&out);
    assert_eq!(pictures.len(), 3 * 6);
    let last = pictures.last().unwrap();
    assert_eq!(last.timing.pts_ns, 17 * FFMPEG_GIF_DELAY_NS);
    let bytes = |index: usize| pictures[index].domain.as_system_slice().unwrap();
    assert_eq!(bytes(0), bytes(12));
}

#[tokio::test]
async fn padding_and_a_second_file_after_the_trailer_are_handled() {
    let joined = [FFMPEG_GIF, &[0, 0, 0], DISPOSE_BACKGROUND, &[0]].concat();
    let out = played_once(&joined, 64).await.unwrap();
    assert_eq!(pictures(&out).len(), 6 + 5);
}

fn with_canvas(gif: &[u8], side: u16) -> Vec<u8> {
    let mut gif = gif.to_vec();
    gif[6..8].copy_from_slice(&side.to_le_bytes());
    gif[8..10].copy_from_slice(&side.to_le_bytes());
    gif
}

#[tokio::test]
async fn a_canvas_past_the_image_budget_fails_before_it_is_allocated() {
    for side in [0, 16000, u16::MAX] {
        let gif = with_canvas(FFMPEG_GIF, side);
        assert!(played_once(&gif, gif.len()).await.is_err(), "{side}");
    }
}

#[tokio::test]
async fn too_many_pictures_fail() {
    const PICTURES: usize = 100_001;
    let header = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xFF\xFF\xFF";
    let picture = b"\x2C\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0";
    let gif = |count| [header.as_slice(), &picture.repeat(count), b"\x3B"].concat();
    assert_eq!(
        pictures(&played_once(&gif(3), 4096).await.unwrap()).len(),
        3
    );
    assert!(played_once(&gif(PICTURES), 65536).await.is_err());
}

#[tokio::test]
async fn cut_and_corrupted_files_never_panic() {
    for gif in [FFMPEG_GIF, DISPOSE_PREVIOUS] {
        for length in 0..gif.len() {
            played_once(&gif[..length], gif.len()).await.ok();
        }
        for position in 0..gif.len() {
            // the canvas size is tested above, a large one makes this loop slow
            if (6..10).contains(&position) {
                continue;
            }
            for flip in [0x01, 0x80, 0xFF] {
                let mut corrupted = gif.to_vec();
                corrupted[position] ^= flip;
                played_once(&corrupted, gif.len()).await.ok();
            }
        }
    }
    let without_trailer = &FFMPEG_GIF[..FFMPEG_GIF.len() - 1];
    let out = played_once(without_trailer, 64).await.unwrap();
    assert_eq!(pictures(&out).len(), 6);
}

#[tokio::test]
async fn a_looping_file_cut_before_its_first_picture_fails() {
    const IMAGE_DESCRIPTOR: u8 = 0x2C;
    const IMAGE_DESCRIPTOR_BYTES: usize = 10;
    let header = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xFF\xFF\xFF";
    let loop_forever = b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\0\0\0";
    let mut picture = [0; IMAGE_DESCRIPTOR_BYTES];
    picture[0] = IMAGE_DESCRIPTOR;
    picture[5] = 1;
    picture[7] = 1;
    let gif = [header.as_slice(), loop_forever, &picture, &[2]].concat();
    assert!(feed(&mut GifDec::new(), &gif, gif.len()).await.is_err());
}
