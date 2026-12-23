// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::Frame;
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, Colorimetry, Dim, FrameTiming, Interlace, MultiInputElement,
    PipelinePacket, PixelAspect, Rate, RawVideoFormat, Seek, Segment,
};
use g2g_plugins::audiomixer::AudioMixer;
use g2g_plugins::compositor::{Compositor, CompositorPad};
use g2g_plugins::interleave::Interleave;

// one sample lasts a millisecond
const RATE: u32 = 1_000;
const MS: u64 = 1_000_000;
const SEEK_NS: u64 = 60_000 * MS;
// more frames than any seek leaves in the links of a branch
const MANY_FRAMES: u64 = 40;

fn frame(pts_ns: u64, bytes: Vec<u8>) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn sample(pts_ns: u64, value: i16) -> PipelinePacket {
    frame(pts_ns, value.to_le_bytes().to_vec())
}

async fn sent<E: MultiInputElement>(
    element: &mut E,
    packets: impl IntoIterator<Item = (usize, PipelinePacket)>,
) -> Vec<PipelinePacket> {
    let mut sink = CollectSink::default();
    for (input, packet) in packets {
        element.process(input, packet, &mut sink).await.unwrap();
    }
    sink.packets
}

fn bytes_of(packets: &[PipelinePacket]) -> Vec<&[u8]> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .collect()
}

fn mixer() -> AudioMixer {
    AudioMixer::new(
        2,
        Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 1,
            sample_rate: RATE,
            channel_layout: ChannelLayout::UNSPECIFIED,
        },
    )
}

async fn assert_segment_follows_the_flush<E: MultiInputElement>(mut element: E) {
    let segment = Segment::for_flush_seek(&Seek::flush_to(SEEK_NS), None);
    let after_seek = [0, 1].into_iter().flat_map(|input| {
        [
            PipelinePacket::Flush,
            PipelinePacket::Segment(segment),
            sample(SEEK_NS, 1),
        ]
        .map(|packet| (input, packet))
    });
    let before_seek = [(0, sample(0, 1)), (1, sample(0, 1))];
    let packets = sent(&mut element, before_seek.into_iter().chain(after_seek)).await;
    let [PipelinePacket::DataFrame(_), PipelinePacket::Flush, PipelinePacket::Segment(sent), PipelinePacket::DataFrame(first)] =
        packets.as_slice()
    else {
        panic!("{packets:?}");
    };
    assert_eq!(sent.to_running_time(first.timing.pts_ns), Some(0));
}

#[tokio::test]
async fn the_segment_of_a_seek_places_the_mixed_samples() {
    assert_segment_follows_the_flush(mixer()).await;
    assert_segment_follows_the_flush(Interleave::new(2).with_rate(RATE)).await;
}

// a source that restarts flushes one input of the mix
#[tokio::test]
async fn an_input_that_flushes_alone_does_not_stop_the_others() {
    let playing = |first: u64, input: usize| {
        (first..first + MANY_FRAMES).map(move |ms| (input, sample(ms * MS, 1)))
    };
    let mut packets: Vec<_> = playing(0, 0).chain(playing(0, 1)).collect();
    packets.push((1, PipelinePacket::Flush));
    packets.extend(playing(MANY_FRAMES, 1));
    packets.extend(playing(MANY_FRAMES, 0));

    let mixed = sent(&mut mixer(), packets).await;
    assert!(!mixed
        .iter()
        .any(|packet| matches!(packet, PipelinePacket::Flush)));
    assert_eq!(
        bytes_of(&mixed).concat(),
        2i16.to_le_bytes().repeat(2 * MANY_FRAMES as usize)
    );
}

const PIXEL: usize = 4;

fn picture(pts_ns: u64, value: u8) -> PipelinePacket {
    frame(pts_ns, vec![value, value, value, 255])
}

// one opaque pixel over another
fn overlaid() -> Compositor {
    let mut compositor =
        Compositor::new(1, 1, vec![CompositorPad::at(0, 0), CompositorPad::at(0, 0)]);
    for input in 0..2 {
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(1),
            height: Dim::Fixed(1),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        };
        compositor.configure_pipeline(input, &caps).unwrap();
    }
    compositor
}

fn shown_after_the_flush(packets: &[PipelinePacket]) -> Vec<u8> {
    let flush = packets
        .iter()
        .rposition(|packet| matches!(packet, PipelinePacket::Flush))
        .expect("a Flush");
    let pictures = bytes_of(&packets[flush..]).concat();
    pictures.chunks(PIXEL).map(|pixel| pixel[0]).collect()
}

#[tokio::test]
async fn an_overlay_ahead_in_a_seek_is_shown_from_its_first_picture() {
    let packets = [
        (1, picture(900 * MS, 90)),
        (0, picture(900 * MS, 0)),
        (1, PipelinePacket::Flush),
        (1, picture(0, 1)),
        (1, picture(40 * MS, 2)),
        (1, picture(80 * MS, 3)),
        // from before the seek
        (0, picture(940 * MS, 0)),
        (0, PipelinePacket::Flush),
        (0, picture(0, 0)),
        (0, picture(40 * MS, 0)),
        (0, picture(80 * MS, 0)),
    ];
    let packets = sent(&mut overlaid(), packets).await;
    assert_eq!(shown_after_the_flush(&packets), [1, 2, 3]);
}

#[tokio::test]
async fn a_still_overlay_that_ended_is_shown_after_a_seek() {
    let packets = [
        (1, picture(0, 7)),
        (1, PipelinePacket::Eos),
        (0, picture(0, 0)),
        (0, PipelinePacket::Flush),
        (0, picture(0, 0)),
    ];
    let packets = sent(&mut overlaid(), packets).await;
    assert_eq!(shown_after_the_flush(&packets), [7]);
}
