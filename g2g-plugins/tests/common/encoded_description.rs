// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::collect_sink::CollectSink;
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Frame, FrameTiming, Interlace, PipelinePacket,
    PixelAspect, Rate, RawVideoFormat, VideoCodec,
};
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::typefind::elementary_video_caps;
use g2g_plugins::vp9parse::Vp9Parse;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Description {
    pub(crate) colorimetry: Colorimetry,
    pub(crate) pixel_aspect: PixelAspect,
}

pub(crate) struct EncodedDescriptions {
    pub(crate) in_caps: Vec<Description>,
    // what the parser reads back from the bitstream alone
    pub(crate) in_bitstream: Vec<Description>,
}

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const FRAME_DURATION_NS: u64 = 40_000_000;
const FRAMES_PER_INPUT: u64 = 5;

pub(crate) fn raw_caps(
    format: RawVideoFormat,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Any,
        colorimetry,
        pixel_aspect,
    }
}

fn raw_frame(caps: &Caps, index: u64) -> Frame {
    let pixels = (WIDTH * HEIGHT) as usize;
    let bytes = match caps {
        Caps::RawVideo {
            format: RawVideoFormat::Bgra8,
            ..
        } => pixels * 4,
        _ => pixels * 3 / 2,
    };
    Frame::from_system_bytes(
        (0..bytes).map(|i| (i as u64 + index * 8) as u8).collect(),
        FrameTiming {
            pts_ns: index * FRAME_DURATION_NS,
            duration_ns: FRAME_DURATION_NS,
            ..FrameTiming::default()
        },
        index,
    )
}

fn compressed_descriptions(packets: &[PipelinePacket]) -> Vec<Description> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::CapsChanged(Caps::CompressedVideo {
                colorimetry,
                pixel_aspect,
                ..
            }) => Some(Description {
                colorimetry: *colorimetry,
                pixel_aspect: *pixel_aspect,
            }),
            _ => None,
        })
        .collect()
}

async fn parsed_descriptions<P: AsyncElement>(
    mut parser: P,
    codec: VideoCodec,
    encoded: Vec<PipelinePacket>,
) -> Vec<Description> {
    parser
        .configure_pipeline(&elementary_video_caps(codec))
        .unwrap();
    let mut sink = CollectSink::default();
    for packet in encoded {
        if matches!(packet, PipelinePacket::DataFrame(_)) {
            parser.process(packet, &mut sink).await.unwrap();
        }
    }
    parser
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    compressed_descriptions(&sink.packets)
}

// feeds a few frames under each of `inputs` to an encoder configured for the first
pub(crate) async fn encoded_descriptions(
    encoder: &mut impl AsyncElement,
    codec: VideoCodec,
    inputs: &[Caps],
) -> EncodedDescriptions {
    let mut sink = CollectSink::default();
    let mut index = 0;
    for caps in inputs {
        let changed = PipelinePacket::CapsChanged(caps.clone());
        encoder.process(changed, &mut sink).await.unwrap();
        for _ in 0..FRAMES_PER_INPUT {
            let frame = PipelinePacket::DataFrame(raw_frame(caps, index));
            encoder.process(frame, &mut sink).await.unwrap();
            index += 1;
        }
    }
    encoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let is_frame = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
    let encoded_count = sink.packets.iter().filter(is_frame).count() as u64;
    assert_eq!(encoded_count, index);

    EncodedDescriptions {
        in_caps: compressed_descriptions(&sink.packets),
        in_bitstream: match codec {
            VideoCodec::H265 => parsed_descriptions(H265Parse::new(), codec, sink.packets).await,
            VideoCodec::Vp9 => parsed_descriptions(Vp9Parse::new(), codec, sink.packets).await,
            _ => parsed_descriptions(H264Parse::new(), codec, sink.packets).await,
        },
    }
}
