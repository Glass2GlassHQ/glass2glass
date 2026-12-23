// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "png", feature = "webp", feature = "openexr"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, G2gError, VideoCodec};
use g2g_plugins::openexrdec::OpenExrDec;
use g2g_plugins::pngdec::PngDec;
use g2g_plugins::pnm::PnmDec;
use g2g_plugins::stillparse::PngParse;
use g2g_plugins::typefind::elementary_video_caps;
use g2g_plugins::webpdec::WebPDec;

const PNG: &[u8] = include_bytes!("fixtures/still_64x48_pal8.png");
const WEBP: &[u8] = include_bytes!("fixtures/still_64x48_lossless.webp");
const EXR: &[u8] = include_bytes!("fixtures/openexr_piz.exr");
const PNM: &[u8] = b"P3\n2 1\n255\n1 2 3 4 5 6";

async fn decode(
    mut element: impl AsyncElement,
    codec: VideoCodec,
    buffers: &[&[u8]],
) -> (usize, Result<(), G2gError>) {
    let caps = elementary_video_caps(codec);
    element.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    let mut verdict = Ok(());
    for buffer in buffers {
        let frame = Frame::from_system_bytes(buffer.to_vec(), FrameTiming::default(), 0);
        let packet = PipelinePacket::DataFrame(frame);
        verdict = verdict.and(element.process(packet, &mut sink).await);
    }
    verdict = verdict.and(element.process(PipelinePacket::Eos, &mut sink).await);
    let pictures = sink.packets.iter();
    let pictures = pictures.filter(|packet| matches!(packet, PipelinePacket::DataFrame(_)));
    (pictures.count(), verdict)
}

async fn decode_in_each_format(tail: &[u8]) -> Vec<(VideoCodec, usize, Result<(), G2gError>)> {
    let mut decoded = Vec::new();
    for (codec, image) in [
        (VideoCodec::Png, PNG),
        (VideoCodec::WebP, WEBP),
        (VideoCodec::Exr, EXR),
        (VideoCodec::Pnm, PNM),
    ] {
        let file = [image, tail].concat();
        let one_buffer = [&file[..]];
        // the tail in a buffer of its own
        let two_buffers = [image, tail];
        for buffers in [&one_buffer[..], &two_buffers] {
            let (pictures, verdict) = match codec {
                VideoCodec::Png => decode(PngDec::new(), codec, buffers).await,
                VideoCodec::WebP => decode(WebPDec::new(), codec, buffers).await,
                VideoCodec::Exr => decode(OpenExrDec::new(), codec, buffers).await,
                _ => decode(PnmDec::new(), codec, buffers).await,
            };
            decoded.push((codec, pictures, verdict));
        }
        if codec == VideoCodec::Png {
            let (pictures, verdict) = decode(PngParse::new(), codec, &one_buffer).await;
            decoded.push((codec, pictures, verdict));
        }
    }
    decoded
}

#[tokio::test]
async fn bytes_behind_an_image_do_not_lose_it() {
    for tail in [&b"\n"[..], b"\0\0\0\0", b"a longer text behind the picture"] {
        for (codec, pictures, verdict) in decode_in_each_format(tail).await {
            assert_eq!((pictures, verdict), (1, Ok(())), "{codec:?} and {tail:?}");
        }
    }
}

#[tokio::test]
async fn an_image_behind_other_bytes_is_decoded_too() {
    let two = [PNG, b"\n", PNG].concat();
    let decoded = decode(PngDec::new(), VideoCodec::Png, &[&two]).await;
    assert_eq!(decoded, (2, Ok(())));
}

#[tokio::test]
async fn a_cut_image_behind_a_whole_one_is_an_error_at_the_end() {
    let cut = [PNG, &PNG[..PNG.len() / 2]].concat();
    let decoded = decode(PngDec::new(), VideoCodec::Png, &[&cut]).await;
    assert_eq!(decoded, (1, Err(G2gError::CapsMismatch)));
}
